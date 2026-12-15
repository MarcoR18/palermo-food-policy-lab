"""Desk-based audit of OSM food-retail completeness on a sample of census sections.

Workflow (see docs/osm_audit.md)
--------------------------------
1. :func:`sample_sections` draws a stratified random sample of classified census
   sections (strata = walking distance to healthy/fresh food) plus a few extra
   potential food-desert sections, with a fixed seed and non-overlapping circles.
2. :func:`build_kit` lists the OSM outlets in each audit circle; :func:`write_sheet`
   and :func:`write_map_html` produce the Excel sheet and the HTML map used for the
   manual check. The auditor types, per section and category, how many open shops
   are visible but missing from OSM, and marks each OSM outlet as found or not.
3. :func:`read_sheet` + :func:`completeness` estimate OSM recall and a precision
   proxy per category, with a stratified cluster-bootstrap confidence interval.
4. :func:`simulate_low_access` re-computes the low-access population share after
   adding the estimated missing healthy/fresh outlets under two placement scenarios.

Only counts and yes/no verdicts are entered: nothing copied from web maps (names,
positions) is stored by this code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

from pfpl import access

YES = {"si", "sì", "s", "yes", "y", "x", "1", "true"}
NO = {"no", "n", "0", "false"}
UNSURE = {"incerto", "?", "boh", "forse"}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class AuditConfig:
    seed: int = 20261214
    n_random: int = 30
    n_desert: int = 8
    strata_edges_m: list[float] = field(default_factory=lambda: [300, 600, 1000])
    min_population: int = 20
    radius_m: float = 200.0
    min_spacing_m: float = 400.0
    categories: dict[str, dict[str, Any]] = field(default_factory=dict)
    bootstrap: int = 2000
    ci: float = 0.95
    sens_draws: int = 40
    near_osm_radius_m: float = 300.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AuditConfig":
        c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        s, a = c["sample"], c["area"]
        return cls(
            seed=int(c["seed"]),
            n_random=int(s["n_random"]),
            n_desert=int(s["n_desert"]),
            strata_edges_m=[float(x) for x in s["strata_edges_m"]],
            min_population=int(s["min_population"]),
            radius_m=float(a["radius_m"]),
            min_spacing_m=float(a["min_spacing_m"]),
            categories=c["categories"],
            bootstrap=int(c["results"]["bootstrap"]),
            ci=float(c["results"]["ci"]),
            sens_draws=int(c["sensitivity"]["draws"]),
            near_osm_radius_m=float(c["sensitivity"]["near_osm_radius_m"]),
        )

    @property
    def cats(self) -> list[str]:
        return list(self.categories)

    def label(self, cat: str) -> str:
        return self.categories.get(cat, {}).get("label", cat)


def stratum_names(edges: list[float]) -> list[str]:
    bounds = [0.0, *edges]
    names = [f"{int(lo)}-{int(hi)} m" for lo, hi in zip(bounds[:-1], bounds[1:])]
    return names + [f">{int(edges[-1])} m"]


# --------------------------------------------------------------------------- #
# 1. Sampling
# --------------------------------------------------------------------------- #
def assign_strata(dist: pd.Series, edges: list[float]) -> pd.Series:
    idx = np.searchsorted(np.asarray(edges, float), dist.to_numpy(float), side="right")
    names = stratum_names(edges)
    return pd.Series([names[i] for i in idx], index=dist.index)


def _allocate(sizes: pd.Series, n: int) -> pd.Series:
    """Equal allocation across strata, capped by stratum size, leftovers redistributed."""
    alloc = pd.Series(0, index=sizes.index)
    left = min(n, int(sizes.sum()))
    while left > 0:
        open_ = sizes[alloc < sizes].index
        if not len(open_):
            break
        share = max(1, left // len(open_))
        for h in open_:
            take = min(share, int(sizes[h] - alloc[h]), left)
            alloc[h] += take
            left -= take
            if left == 0:
                break
    return alloc


def _draw_spaced(cands: gpd.GeoDataFrame, k: int, taken: list[tuple[float, float]],
                 spacing: float, rng: np.random.Generator) -> list[Any]:
    """Up to ``k`` candidates in random order whose centres are >= spacing from all taken."""
    order = rng.permutation(len(cands))
    chosen = []
    for i in order:
        if len(chosen) >= k:
            break
        p = cands.geometry.iloc[i]
        if all(math.hypot(p.x - x, p.y - y) >= spacing for x, y in taken):
            taken.append((p.x, p.y))
            chosen.append(cands.index[i])
    return chosen


def sample_sections(sec: gpd.GeoDataFrame, cfg: AuditConfig, metric_crs: str = "EPSG:32633",
                    dist_col: str = "dist_healthy_fresh_m", id_col: str = "zone_id"
                    ) -> gpd.GeoDataFrame:
    """Stratified random sample + extra food-desert sections.

    Returns one row per audit section with ``audit_id``, ``sample`` ("random" or
    "desert"), ``stratum``, the design ``weight`` (N_h / n_h, random sample only),
    the audit centre (``geometry``, metric CRS) and ``lat``/``lon``.
    """
    rng = np.random.default_rng(cfg.seed)
    s = sec.to_crs(metric_crs)
    s = s[(s["pop_total"] >= cfg.min_population) & s[dist_col].notna()].copy()
    s = s.sort_values(id_col).reset_index(drop=True)  # input order must not change the sample
    s["stratum"] = assign_strata(s[dist_col], cfg.strata_edges_m)
    centres = s.copy()
    centres["geometry"] = s.geometry.representative_point()

    sizes = centres.groupby("stratum").size().reindex(stratum_names(cfg.strata_edges_m),
                                                      fill_value=0)
    alloc = _allocate(sizes[sizes > 0], cfg.n_random)
    taken: list[tuple[float, float]] = []
    rows = []
    for h, k in alloc.items():
        idx = _draw_spaced(centres[centres["stratum"] == h], int(k), taken,
                           cfg.min_spacing_m, rng)
        rows += [(i, "random", h) for i in idx]
    got = pd.Series([r[2] for r in rows]).value_counts()

    if "food_desert" in centres:
        fd = centres[centres["food_desert"].fillna(False).astype(bool)]
        fd = fd.drop(index=[r[0] for r in rows], errors="ignore")
        rows += [(i, "desert", "food desert")
                 for i in _draw_spaced(fd, cfg.n_desert, taken, cfg.min_spacing_m, rng)]

    out = centres.loc[[r[0] for r in rows]].copy()
    out["section_geometry"] = s.loc[out.index].geometry
    out["sample"] = [r[1] for r in rows]
    out["stratum"] = [r[2] for r in rows]
    out["stratum_N"] = [int(sizes.get(r[2], 0)) if r[1] == "random" else np.nan for r in rows]
    out["stratum_n"] = [int(got.get(r[2], 0)) if r[1] == "random" else np.nan for r in rows]
    out["weight"] = out["stratum_N"] / out["stratum_n"]
    out = out.sort_values(["sample", "stratum", id_col], ascending=[False, True, True])
    out.insert(0, "audit_id", [f"A{i + 1:02d}" for i in range(len(out))])
    ll = out.geometry.to_crs("EPSG:4326")
    out["lat"], out["lon"] = ll.y.round(6), ll.x.round(6)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Check kit
# --------------------------------------------------------------------------- #
def gmaps_url(lat: float, lon: float, term: str | None = None, zoom: int = 18) -> str:
    if term:
        return f"https://www.google.com/maps/search/{quote(term)}/@{lat},{lon},{zoom}z"
    return f"https://www.google.com/maps/@{lat},{lon},{zoom}z"


def mapillary_url(lat: float, lon: float, zoom: int = 17) -> str:
    return f"https://www.mapillary.com/app/?lat={lat}&lng={lon}&z={zoom}"


def osm_url(lat: float, lon: float, zoom: int = 18) -> str:
    return f"https://www.openstreetmap.org/#map={zoom}/{lat}/{lon}"


def outlets_in_circles(sample: gpd.GeoDataFrame, outlets: gpd.GeoDataFrame, radius: float,
                       metric_crs: str = "EPSG:32633") -> pd.DataFrame:
    """OSM outlets within ``radius`` of each audit centre (one row per outlet)."""
    o = outlets.to_crs(metric_crs).reset_index(drop=True)
    tree = cKDTree(np.column_stack([o.geometry.x, o.geometry.y]))
    rows = []
    for _, r in sample.iterrows():
        for j in tree.query_ball_point([r.geometry.x, r.geometry.y], radius):
            p = o.geometry.iloc[j]
            rows.append({"audit_id": r["audit_id"], "outlet_idx": j,
                         "dist_m": round(math.hypot(p.x - r.geometry.x, p.y - r.geometry.y))})
    hits = pd.DataFrame(rows, columns=["audit_id", "outlet_idx", "dist_m"])
    keep = [c for c in ("osm_uid", "name", "brand", "category", "healthy_fresh",
                        "addr_street", "addr_housenumber") if c in o]
    info = pd.DataFrame(o[keep])
    ll = o.geometry.to_crs("EPSG:4326")
    info["lat"], info["lon"] = ll.y.round(6), ll.x.round(6)
    return (hits.merge(info, left_on="outlet_idx", right_index=True)
            .drop(columns="outlet_idx").sort_values(["audit_id", "category", "dist_m"])
            .reset_index(drop=True))


def build_kit(sample: gpd.GeoDataFrame, outlets: gpd.GeoDataFrame, cfg: AuditConfig,
              metric_crs: str = "EPSG:32633") -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Adds ``osm_<category>`` counts to the sample and returns the outlet list."""
    hits = outlets_in_circles(sample, outlets, cfg.radius_m, metric_crs)
    counts = (hits.groupby(["audit_id", "category"]).size().unstack(fill_value=0)
              .reindex(columns=cfg.cats, fill_value=0))
    sample = sample.copy()
    for c in cfg.cats:
        sample[f"osm_{c}"] = sample["audit_id"].map(counts[c]).fillna(0).astype(int)
    sample["osm_total"] = sample[[f"osm_{c}" for c in cfg.cats]].sum(axis=1)
    return sample, hits


# ---- Excel sheet ---------------------------------------------------------- #
SHEET_SECTIONS = "Sezioni"
SHEET_OUTLETS = "Negozi_OSM"
SHEET_HELP = "Istruzioni"
COL_DONE = "controllata (sì/no)"
COL_MIN = "minuti impiegati"
COL_NOTES = "note (niente nomi di negozi)"
COL_FOUND = "lo vedi? (sì/no/incerto)"


def missing_col(cfg: AuditConfig, cat: str) -> str:
    return f"MANCANTI in OSM: {cfg.label(cat)}"


def osm_col(cfg: AuditConfig, cat: str) -> str:
    return f"OSM: {cfg.label(cat)}"


def instructions(cfg: AuditConfig) -> list[str]:
    terms = "; ".join(f"{cfg.label(c)} → " + ", ".join(f'"{t}"' for t in v["search"])
                      for c, v in cfg.categories.items())
    r = int(cfg.radius_m)
    return [
        "COME CONTROLLARE UNA SEZIONE (circa 5 minuti)",
        "",
        "1. Apri la mappa del kit con 'python scripts/osm_audit_map.py' e clicca la sezione: "
        f"vedi il cerchio di {r} m e i negozi che OpenStreetMap conosce.",
        "2. Clicca 'Google Maps' nella riga della sezione (o i pulsanti di ricerca nel kit): la "
        "mappa si apre centrata sul cerchio.",
        f"3. Cerca, una alla volta, queste parole: {terms}.",
        f"4. Conta solo i negozi di alimentari APERTI che cadono DENTRO il cerchio di {r} m "
        "(se sono sul bordo, decidi guardando l'ingresso). Ignora bar, ristoranti, "
        "pizzerie, tabacchi e negozi segnati 'chiuso definitivamente'.",
        "5. Nel foglio Negozi_OSM, per ogni negozio OSM della sezione scrivi sì / no / incerto "
        "nella colonna 'lo vedi?' (sì = esiste ed è aperto su Google o Street View/Mapillary).",
        "6. Nel foglio Sezioni scrivi, per ogni categoria, QUANTI negozi aperti hai visto che "
        "NON sono nella lista OSM (0 se nessuno). Solo numeri: niente nomi, indirizzi o "
        "coordinate presi da Google.",
        "7. Metti 'sì' in 'controllata' quando hai finito la sezione. Puoi fermarti e "
        "riprendere in giorni diversi: il calcolo usa solo le righe controllate.",
        "",
        "DUBBI FREQUENTI",
        "- Un negozio misto (es. frutta + alimentari): mettilo nella categoria principale, "
        "quella dell'insegna.",
        "- Ambulanti e bancarelle fisse di frutta: 'Frutta e verdura'. Un mercato storico "
        "intero conta 1 in 'Mercato rionale'.",
        "- Street View/Mapillary vecchi: se Google e le foto non concordano, scrivi 'incerto' "
        "e una nota.",
        "- Se un negozio OSM ha la categoria sbagliata ma esiste, è 'sì' "
        "(non conta come mancante).",
        "",
        "REGOLE",
        "- Google Maps è usato solo per questo controllo manuale e privato. Nel repository "
        "vanno solo i conteggi aggregati, mai nomi o posizioni presi da Google.",
        "- Non usare API, estensioni o copia automatica dei dati.",
        "- Le colonne gialle sono da compilare; le altre non vanno modificate.",
        "- Non rigenerare il foglio dopo averlo compilato (lo script si ferma se esiste già).",
    ]


def write_sheet(path: str | Path, sample: gpd.GeoDataFrame, hits: pd.DataFrame,
                cfg: AuditConfig, id_col: str = "zone_id") -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    yellow = PatternFill("solid", fgColor="FFF2CC")
    grey = PatternFill("solid", fgColor="E7E6E6")
    bold = Font(bold=True)
    link = Font(color="0563C1", underline="single")

    wb = Workbook()
    ws = wb.active
    ws.title = SHEET_HELP
    for i, line in enumerate(instructions(cfg), start=1):
        ws.cell(i, 1, line).alignment = Alignment(wrap_text=True, vertical="top")
        if line.isupper():
            ws.cell(i, 1).font = bold
    ws.column_dimensions["A"].width = 120

    # ---- Sezioni
    ws = wb.create_sheet(SHEET_SECTIONS)
    fixed = ["audit_id", "sezione ISTAT", "campione", "strato (distanza OSM)", "abitanti",
             "accesso basso secondo OSM", "Google Maps", "Mapillary", "OSM totale"]
    head = (fixed + [osm_col(cfg, c) for c in cfg.cats] + [missing_col(cfg, c) for c in cfg.cats]
            + [COL_DONE, COL_MIN, COL_NOTES])
    ws.append(head)
    for _, r in sample.iterrows():
        low = r.get("low_access")
        ws.append([r["audit_id"], str(r[id_col]),
                   "casuale" if r["sample"] == "random" else "deserto alimentare",
                   r["stratum"], int(r["pop_total"]),
                   "" if pd.isna(low) else ("sì" if bool(low) else "no"),
                   "apri", "apri", int(r["osm_total"])]
                  + [int(r[f"osm_{c}"]) for c in cfg.cats] + [None] * len(cfg.cats)
                  + [None, None, None])
        row = ws.max_row
        urls = ((7, gmaps_url(r["lat"], r["lon"])), (8, mapillary_url(r["lat"], r["lon"])))
        for col, url in urls:
            ws.cell(row, col).hyperlink = url
            ws.cell(row, col).font = link
    first_in = len(fixed) + len(cfg.cats) + 1
    n = ws.max_row
    for j, h in enumerate(head, start=1):
        c = ws.cell(1, j)
        c.font = bold
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.fill = yellow if j >= first_in else grey
        ws.column_dimensions[get_column_letter(j)].width = 14 if j > 2 else 11
        if j >= first_in:
            for i in range(2, n + 1):
                ws.cell(i, j).fill = yellow
    ws.column_dimensions[get_column_letter(len(head))].width = 40
    ws.row_dimensions[1].height = 75
    ws.freeze_panes = "C2"
    if n > 1:
        dv = DataValidation(type="whole", operator="between", formula1="0", formula2="200",
                            allow_blank=True, showErrorMessage=True,
                            error="Scrivi un numero intero (0 se nessuno)")
        ws.add_data_validation(dv)
        last_in = get_column_letter(first_in + len(cfg.cats) - 1)
        dv.add(f"{get_column_letter(first_in)}2:{last_in}{n}")
        dv2 = DataValidation(type="list", formula1='"sì,no"', allow_blank=True)
        ws.add_data_validation(dv2)
        col_done = get_column_letter(first_in + len(cfg.cats))
        dv2.add(f"{col_done}2:{col_done}{n}")

    # ---- Negozi_OSM
    ws = wb.create_sheet(SHEET_OUTLETS)
    head2 = ["audit_id", "categoria", "nome su OSM", "indirizzo su OSM", "distanza dal centro (m)",
             "OpenStreetMap", "osm_uid", COL_FOUND, COL_NOTES]
    ws.append(head2)
    for _, h in hits.iterrows():
        addr = " ".join(str(x) for x in (h.get("addr_street"), h.get("addr_housenumber"))
                        if isinstance(x, str) and x)
        name = h.get("name") if isinstance(h.get("name"), str) else "(senza nome)"
        ws.append([h["audit_id"], cfg.label(h["category"]), name, addr, int(h["dist_m"]), "apri",
                   h.get("osm_uid", ""), None, None])
        ws.cell(ws.max_row, 6).hyperlink = osm_url(h["lat"], h["lon"], 19)
        ws.cell(ws.max_row, 6).font = link
    m = ws.max_row
    for j, h in enumerate(head2, start=1):
        ws.cell(1, j).font = bold
        ws.cell(1, j).fill = yellow if j >= 8 else grey
        widths = [9, 28, 30, 30, 12, 12, 18, 16, 40]
        ws.column_dimensions[get_column_letter(j)].width = widths[j - 1]
        if j >= 8:
            for i in range(2, m + 1):
                ws.cell(i, j).fill = yellow
    ws.freeze_panes = "A2"
    if m > 1:
        dv3 = DataValidation(type="list", formula1='"sì,no,incerto"', allow_blank=True)
        ws.add_data_validation(dv3)
        dv3.add(f"H2:H{m}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


# ---- HTML map --------------------------------------------------------------- #
_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]


def write_map_html(path: str | Path, sample: gpd.GeoDataFrame, hits: pd.DataFrame,
                   cfg: AuditConfig, id_col: str = "zone_id",
                   extra: pd.DataFrame | None = None, extra_label: str = "Overture") -> Path:
    """Single-file Leaflet map (OSM tiles, loaded in the auditor's browser).

    ``extra``: optional points from another source (``audit_id``, ``category``, ``name``,
    ``lat``, ``lon``, ``dist_m``, optional ``primary``, ``confidence``), drawn hollow and
    listed with a web-map search link each."""
    polys = (gpd.GeoSeries(sample["section_geometry"], crs=sample.crs).to_crs("EPSG:4326")
             if "section_geometry" in sample else None)
    secs = []
    for i, r in sample.reset_index(drop=True).iterrows():
        secs.append({
            "id": r["audit_id"], "sez": str(r[id_col]), "lat": r["lat"], "lon": r["lon"],
            "sample": r["sample"], "stratum": r["stratum"], "pop": int(r["pop_total"]),
            "osm": int(r["osm_total"]),
            "poly": json.loads(gpd.GeoSeries([polys.iloc[i]]).to_json())
            if polys is not None else None,
            "search": [{"term": t, "url": gmaps_url(r["lat"], r["lon"], t)}
                       for c in cfg.cats for t in cfg.categories[c]["search"]],
            "gmaps": gmaps_url(r["lat"], r["lon"]),
            "mapillary": mapillary_url(r["lat"], r["lon"]),
        })
    colors = {c: _COLORS[i % len(_COLORS)] for i, c in enumerate(cfg.cats)}
    shops = [{"a": h["audit_id"], "c": h["category"], "l": cfg.label(h["category"]),
              "n": h["name"] if isinstance(h.get("name"), str) else "(senza nome)",
              "lat": h["lat"], "lon": h["lon"], "d": int(h["dist_m"])}
             for _, h in hits.iterrows()]
    ext = []
    if extra is not None:
        for _, h in extra.iterrows():
            nm = h["name"] if isinstance(h.get("name"), str) and h["name"] else ""
            ext.append({"a": h["audit_id"], "c": h["category"], "l": cfg.label(h["category"]),
                        "n": nm or "(senza nome)", "t": str(h.get("primary", "") or ""),
                        "conf": None if pd.isna(h.get("confidence")) else
                        round(float(h["confidence"]), 2),
                        "lat": h["lat"], "lon": h["lon"], "d": int(h["dist_m"]),
                        "g": gmaps_url(h["lat"], h["lon"], nm, 19) if nm
                        else gmaps_url(h["lat"], h["lon"], None, 20)})
    data = json.dumps({"sections": secs, "shops": shops, "colors": colors, "extra": ext,
                       "extraLabel": extra_label,
                       "labels": {c: cfg.label(c) for c in cfg.cats},
                       "radius": cfg.radius_m}, ensure_ascii=False)
    html = _HTML.replace("__DATA__", data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


_HTML = """<!DOCTYPE html>
<html lang="it"><head><meta charset="utf-8">
<title>OSM food audit - Palermo</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 body{margin:0;font:14px system-ui,sans-serif;display:flex;height:100vh}
 #side{width:340px;overflow:auto;padding:10px;border-right:1px solid #ccc}
 #map{flex:1}
 .sec{padding:4px 6px;cursor:pointer;border-radius:4px}
 .sec:hover,.sec.on{background:#eef}
 .btn{display:inline-block;margin:2px;padding:2px 6px;border:1px solid #888;border-radius:4px;
      text-decoration:none;color:#000;font-size:12px}
 .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}
 small{color:#555}
</style></head><body>
<div id="side"><b>Audit completezza OSM</b><br>
<small>Clicca una sezione. Il cerchio è l'area da controllare. Conta solo i numeri.</small>
<div id="detail"></div><hr><div id="list"></div><hr><div id="legend"></div>
<small>Mappa © OpenStreetMap contributors</small></div>
<div id="map"></div>
<script>
const D = __DATA__;
const map = L.map('map');
// OSM tiles need a Referer: open this page through scripts/osm_audit_map.py (a local
// server), not by double-clicking the file, or tiles show "Access blocked".
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '© OpenStreetMap contributors'}).addTo(map);
const layer = L.layerGroup().addTo(map);
const list = document.getElementById('list');
document.getElementById('legend').innerHTML = Object.keys(D.colors).map(c =>
  `<div><span class="dot" style="background:${D.colors[c]}"></span>${D.labels[c]}</div>`).join('');
D.sections.forEach(s => {
  const el = document.createElement('div');
  el.className = 'sec'; el.id = 'row-' + s.id;
  el.innerHTML = `<b>${s.id}</b> ${s.sample === 'desert' ? '⚠ ' : ''}${s.stratum}
    <small>· ${s.osm} negozi OSM</small>`;
  el.onclick = () => show(s);
  list.appendChild(el);
});
function show(s) {
  document.querySelectorAll('.sec').forEach(e => e.classList.remove('on'));
  document.getElementById('row-' + s.id).classList.add('on');
  layer.clearLayers();
  if (s.poly) L.geoJSON(s.poly, {style: {color: '#555', weight: 1, fillOpacity: 0.05}})
    .addTo(layer);
  L.circle([s.lat, s.lon], {radius: D.radius, color: '#c00', weight: 2, fillOpacity: 0.04})
    .addTo(layer);
  const shops = D.shops.filter(x => x.a === s.id);
  shops.forEach(x => L.circleMarker([x.lat, x.lon], {radius: 7, color: '#000', weight: 1,
      fillColor: D.colors[x.c], fillOpacity: 0.9})
    .bindTooltip(`${x.n}<br><small>${x.l}</small>`).addTo(layer));
  const ext = (D.extra || []).filter(x => x.a === s.id);
  ext.forEach(x => L.circleMarker([x.lat, x.lon], {radius: 7, color: D.colors[x.c] || '#333',
      weight: 3, dashArray: '3', fillColor: '#fff', fillOpacity: 0.9})
    .bindTooltip(`${D.extraLabel}: ${x.n}<br><small>${x.t || x.l}</small>`).addTo(layer));
  map.setView([s.lat, s.lon], 17);
  document.getElementById('detail').innerHTML = `<h3>${s.id} <small>sezione ${s.sez}</small></h3>
    <small>${s.sample === 'desert' ? 'Potenziale deserto alimentare' : 'Campione casuale'} ·
    strato ${s.stratum} · ${s.pop} abitanti</small><br>
    <a class="btn" target="_blank" href="${s.gmaps}">Google Maps</a>
    <a class="btn" target="_blank" href="${s.mapillary}">Mapillary</a><br>
    <small>Cerca su Google Maps:</small><br>` +
    s.search.map(t => `<a class="btn" target="_blank" href="${t.url}">${t.term}</a>`).join('') +
    `<p><b>Negozi OSM nel cerchio (${shops.length})</b></p>` +
    (shops.map(x => `<div><span class="dot" style="background:${D.colors[x.c]}"></span>
      ${x.n} <small>${x.l}, ${x.d} m</small></div>`).join('') || '<small>nessuno</small>') +
    (D.extra && D.extra.length ? `<p><b>${D.extraLabel}, non in OSM (${ext.length})</b><br>
      <small>cerchi vuoti sulla mappa; clicca il nome per cercarlo su Google Maps</small></p>` +
      (ext.map(x => `<div><span class="dot" style="border:2px dashed ${D.colors[x.c]}"></span>
        <a target="_blank" href="${x.g}">${x.n}</a> <small>${x.t || x.l}, ${x.d} m` +
        (x.conf === null ? '' : `, conf. ${x.conf}`) + `</small></div>`).join('') ||
       '<small>nessuno</small>') : '');
}
if (D.sections.length) { map.setView([D.sections[0].lat, D.sections[0].lon], 13); }
</script></body></html>
"""


# --------------------------------------------------------------------------- #
# 3. Reading the filled sheet and estimating completeness
# --------------------------------------------------------------------------- #
def _norm(x: Any) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x).strip().lower()


def read_sheet(path: str | Path, cfg: AuditConfig) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Reads the filled sheet. Returns (sections, outlets, warnings).

    ``sections`` has ``audit_id``, ``done`` and, per category, ``osm_<c>``,
    ``missing_<c>``; ``outlets`` has ``audit_id``, ``category``, ``found``
    ("yes"/"no"/"unsure"/"").
    """
    xl = pd.read_excel(path, sheet_name=[SHEET_SECTIONS, SHEET_OUTLETS], dtype=object)
    s, o = xl[SHEET_SECTIONS], xl[SHEET_OUTLETS]
    warn: list[str] = []
    labels = {cfg.label(c): c for c in cfg.cats}
    sec = pd.DataFrame({"audit_id": s["audit_id"].astype(str),
                        "done": s[COL_DONE].map(_norm).isin(YES)})
    for c in cfg.cats:
        sec[f"osm_{c}"] = pd.to_numeric(s[osm_col(cfg, c)], errors="coerce").fillna(0).astype(int)
        raw = s[missing_col(cfg, c)]
        num = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & num.isna()
        for aid in sec.loc[bad, "audit_id"]:
            warn.append(f"{aid}: '{c}' missing count is not a number, read as 0")
        neg = num < 0
        for aid in sec.loc[neg.fillna(False), "audit_id"]:
            warn.append(f"{aid}: negative missing count for '{c}', read as 0")
        sec[f"missing_{c}"] = num.where(num >= 0).fillna(0).astype(int)
    blank = sec["done"] & s[[missing_col(cfg, c) for c in cfg.cats]].isna().all(axis=1)
    for aid in sec.loc[blank, "audit_id"]:
        warn.append(f"{aid}: marked done but no missing counts typed (read as all 0)")

    def verdict(x: Any) -> str:
        v = _norm(x)
        return "yes" if v in YES else "no" if v in NO else "unsure" if v in UNSURE else (
            "" if not v else "unsure")
    out = pd.DataFrame({"audit_id": o["audit_id"].astype(str),
                        "category": o["categoria"].map(lambda x: labels.get(x, x)),
                        "found": o[COL_FOUND].map(verdict)})
    done_ids = set(sec.loc[sec["done"], "audit_id"])
    pend = out[out["audit_id"].isin(done_ids) & (out["found"] == "")]
    for aid, g in pend.groupby("audit_id"):
        warn.append(f"{aid}: {len(g)} OSM outlet(s) without a verdict (treated as found)")
    return sec, out, warn


def section_table(sec: pd.DataFrame, out: pd.DataFrame, sample: pd.DataFrame,
                  cfg: AuditConfig) -> pd.DataFrame:
    """Per audited section and category: OSM confirmed, OSM not found, missing."""
    sec = sec[sec["done"]]
    o = out[out["audit_id"].isin(sec["audit_id"])]
    nf = (o[o["found"] == "no"].groupby(["audit_id", "category"]).size()
          .unstack(fill_value=0).reindex(columns=cfg.cats, fill_value=0))
    uns = (o[o["found"] == "unsure"].groupby(["audit_id", "category"]).size()
           .unstack(fill_value=0).reindex(columns=cfg.cats, fill_value=0))
    t = sec.merge(sample[["audit_id", "sample", "stratum", "weight", "pop_total"]
                         + [c for c in ("low_access", "food_desert") if c in sample]],
                  on="audit_id", how="left")
    for c in cfg.cats:
        t[f"notfound_{c}"] = t["audit_id"].map(nf[c]).fillna(0).astype(int)
        t[f"unsure_{c}"] = t["audit_id"].map(uns[c]).fillna(0).astype(int)
        t[f"confirmed_{c}"] = (t[f"osm_{c}"] - t[f"notfound_{c}"]).clip(lower=0)
    return t


def _parts(t: pd.DataFrame, cats: list[str]) -> dict[str, np.ndarray]:
    """Per-section totals over ``cats``: confirmed, missing, not found."""
    def tot(prefix: str) -> np.ndarray:
        return t[[f"{prefix}_{c}" for c in cats]].sum(axis=1).to_numpy(float)
    return {"conf": tot("confirmed"), "miss": tot("missing"), "nf": tot("notfound")}


def _rates(p: dict[str, np.ndarray], w: np.ndarray, idx: np.ndarray | None = None
           ) -> tuple[float, float]:
    """(recall, precision) ratio estimators; ``idx`` selects a bootstrap resample."""
    if idx is not None:
        p = {k: v[idx] for k, v in p.items()}
        w = w[idx]
    conf = float((p["conf"] * w).sum())
    real = conf + float((p["miss"] * w).sum())
    osm = conf + float((p["nf"] * w).sum())
    return (conf / real if real > 0 else float("nan"),
            conf / osm if osm > 0 else float("nan"))


def _estimate(t: pd.DataFrame, cats: list[str], weighted: bool, B: int, ci: float,
              rng: np.random.Generator) -> tuple[dict[str, Any], np.ndarray]:
    """Point estimates + stratified cluster bootstrap (sections resampled within strata)."""
    p = _parts(t, cats)
    w = t["weight"].to_numpy(float) if weighted else np.ones(len(t))
    rec, pre = _rates(p, w)
    groups = (list(t.groupby("stratum").indices.values()) if weighted
              else [np.arange(len(t))])
    boot = np.empty((B, 2))
    for b in range(B):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        boot[b] = _rates(p, w, idx)
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2

    def q(a: np.ndarray) -> list[float | None]:
        a = a[~np.isnan(a)]
        return [round(float(np.quantile(a, lo)), 4), round(float(np.quantile(a, hi)), 4)] \
            if len(a) else [None, None]

    def r(x: float) -> float | None:
        return None if math.isnan(x) else round(x, 4)
    conf, miss, nf = (int(p[k].sum()) for k in ("conf", "miss", "nf"))
    return ({"recall": r(rec), "recall_ci": q(boot[:, 0]), "precision": r(pre),
             "precision_ci": q(boot[:, 1]), "osm_confirmed": conf, "missing": miss,
             "osm_not_found": nf, "real_total": conf + miss}, boot[:, 0])


def completeness(t: pd.DataFrame, cfg: AuditConfig,
                 healthy: list[str] | None = None) -> tuple[dict[str, Any], np.ndarray]:
    """Recall / precision by category and pooled, for each sample.

    * ``random``: design-weighted (N_h/n_h) estimate on the stratified random sample:
      the city-level figure.
    * ``desert``: unweighted, the extra food-desert sections only.
    Returns (results dict, bootstrap draws of pooled healthy/fresh recall on the
    random sample, used by the sensitivity analysis).
    """
    rng = np.random.default_rng(cfg.seed)
    groups = {"all_categories": cfg.cats}
    if healthy:
        groups["healthy_fresh"] = [c for c in cfg.cats if c in healthy]
    res: dict[str, Any] = {}
    draws = np.array([])
    for name, part, weighted in (("random", t[t["sample"] == "random"], True),
                                 ("desert", t[t["sample"] == "desert"], False)):
        part = part.reset_index(drop=True)
        r: dict[str, Any] = {"n_sections": int(len(part))}
        if not len(part):
            res[name] = r
            continue
        for gname, cats in {**groups, **{c: [c] for c in cfg.cats}}.items():
            r[gname], rec = _estimate(part, cats, weighted, cfg.bootstrap, cfg.ci, rng)
            if name == "random" and gname == "healthy_fresh":
                draws = rec[~np.isnan(rec)]
        if "low_access" in part:
            la = part[part["low_access"].fillna(False).astype(bool)]
            fresh = [f"missing_{c}" for c in groups.get("healthy_fresh", [])]
            hit = int((la[fresh].sum(axis=1) > 0).sum()) if fresh else 0
            r["low_access_sections_audited"] = int(len(la))
            r["low_access_with_missing_fresh_in_circle"] = hit
        res[name] = r
    return res, draws


# --------------------------------------------------------------------------- #
# 4. Sensitivity of the low-access share
# --------------------------------------------------------------------------- #
def simulate_low_access(G, sec: gpd.GeoDataFrame, outlets: gpd.GeoDataFrame,
                        acfg: access.AccessConfig, recalls: np.ndarray, scenario: str,
                        near_radius_m: float = 300.0, seed: int = 0,
                        id_col: str = "zone_id") -> pd.DataFrame:
    """Low-access population share after adding the estimated missing outlets.

    For each recall ``r`` in ``recalls``, ``n_osm * (1 - r) / r`` healthy/fresh
    outlets are added at street nodes:

    * ``population``: nodes drawn with probability proportional to resident
      population (missing shops are where people live: the largest effect);
    * ``near_osm``: nodes within ``near_radius_m`` of a mapped outlet (missing
      shops cluster on the same shopping streets: the smallest effect).

    ``sec`` needs ``pop_total`` and the census-section polygons.
    """
    if scenario not in {"population", "near_osm"}:
        raise ValueError(scenario)
    rng = np.random.default_rng(seed)
    H = access.simple_walk_graph(G)
    nodes = access.nodes_gdf(H, crs=acfg.crs_metric)
    s = sec.to_crs(acfg.crs_metric)
    origins = access.build_origins(s, nodes, acfg.origin_method, id_col)
    pop = s.set_index(id_col)["pop_total"].fillna(0)
    origins["pop"] = origins[id_col].map(pop) * origins["w"]
    o = outlets.to_crs(acfg.crs_metric)
    src = access.select_outlets(o, acfg.targets[acfg.desert_target])
    src = src.join(access.snap(src.geometry, nodes))[["node", "snap_m"]]
    ok = pop >= acfg.min_population
    total = float(pop.sum())

    node_ids = nodes["node"].to_numpy()
    if scenario == "population":
        p = origins.groupby("node")["pop"].sum()
        cand, prob = p.index.to_numpy(), (p / p.sum()).to_numpy()
    else:
        tree = cKDTree(np.column_stack([nodes.geometry.x, nodes.geometry.y]))
        xy = nodes.set_index("node").loc[src["node"].unique(), "geometry"]
        near = set()
        for lst in tree.query_ball_point(np.column_stack([xy.x, xy.y]), near_radius_m):
            near.update(lst)
        cand = node_ids[sorted(near)]
        prob = np.full(len(cand), 1 / len(cand))

    rows = []
    for r in recalls:
        r = float(np.clip(r, 0.05, 1.0))
        n_add = int(round(len(src) * (1 - r) / r))
        add = pd.DataFrame({"node": rng.choice(cand, size=n_add, p=prob), "snap_m": 0.0})
        dist = access.nearest_distance(H, pd.concat([src, add], ignore_index=True),
                                       acfg.cutoff_m)
        d = (origins["node"].map(dist).astype(float) + origins["snap_m"]).fillna(acfg.cutoff_m)
        d = d.clip(upper=acfg.cutoff_m) * origins["w"]
        sd = d.groupby(origins[id_col]).sum()
        low = (sd > acfg.low_access_m).to_numpy() & ok.reindex(sd.index).fillna(False).to_numpy()
        rows.append({"scenario": scenario, "recall": r, "n_added": n_add,
                     "share_pop_low_access": float(pop.reindex(sd.index)[low].sum() / total)})
    return pd.DataFrame(rows)


def summarise_sensitivity(sim: pd.DataFrame, baseline: float) -> dict[str, Any]:
    out: dict[str, Any] = {"baseline_share_pop_low_access": round(baseline, 4)}
    for sc, g in sim.groupby("scenario"):
        v = g["share_pop_low_access"]
        out[sc] = {"draws": int(len(g)), "median": round(float(v.median()), 4),
                   "p05": round(float(v.quantile(0.05)), 4),
                   "p95": round(float(v.quantile(0.95)), 4),
                   "median_outlets_added": int(g["n_added"].median())}
    return out
