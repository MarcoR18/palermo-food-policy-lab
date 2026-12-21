"""Comparison of OSM food outlets with Overture Maps Places.

Overture Places (CDLA Permissive 2.0 / Apache 2.0 depending on the source; no OSM data) is
an independent, open register of points of interest built mostly from Meta, Microsoft,
Foursquare and other providers. It is not ground truth: it holds closed and misplaced
businesses, so its "extra" places are checked by hand on a sample before being used.

Steps
-----
1. :func:`load_places` reads the downloaded GeoJSON/GeoParquet and flattens the nested
   fields; :func:`classify_places` maps the Overture taxonomy to the OSM food categories
   with the ordered regular expressions in ``config/overture.yaml``.
2. :func:`match` pairs Overture and OSM outlets of the same category within a radius
   (greedy, closest pairs first, one-to-one).
3. :func:`section_counts` counts OSM, matched and Overture-only outlets per census
   section; :func:`city_overlap` gives the city totals by radius and confidence band.
4. :func:`reliability` estimates, from the manual check, the share of Overture-only
   places that are real open food shops, by confidence band (cluster bootstrap CI), and
   :func:`corrected_recall` turns it into an estimate of OSM completeness.
5. :func:`filter_precision` measures fixed filters (confidence threshold, source) on the
   same checked places: precision, share of real shops kept, Wilson and bootstrap CIs.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

METRIC = "EPSG:32633"

# verdicts typed in the check sheet
# no commas: Excel splits list-validation items on commas
V_OK = "sì - alimentare di questa categoria"
V_OTHER_FOOD = "sì - alimentare di altra categoria"
V_NOT_FOOD = "esiste ma non vende alimentari"
V_GONE = "chiuso o non esiste"
V_UNSURE = "incerto"
VERDICTS = [V_OK, V_OTHER_FOOD, V_NOT_FOOD, V_GONE, V_UNSURE]
assert not any("," in v for v in VERDICTS)


@dataclass
class OvertureConfig:
    buffer_deg: float = 0.005
    exclude_tokens: list[str] = field(default_factory=list)
    rules: list[tuple[str, list[str]]] = field(default_factory=list)
    chain_applies_to: list[str] = field(default_factory=list)
    chain_only_primary: list[str] = field(default_factory=list)
    chain_names: list[str] = field(default_factory=list)
    match_groups: list[list[str]] = field(default_factory=list)
    match_radius_m: float = 50.0
    radii_m: list[float] = field(default_factory=lambda: [25, 50, 100])
    same_category: bool = True
    bands: list[float] = field(default_factory=lambda: [0.0, 0.3, 0.5, 0.7, 1.0])
    drop_status: list[str] = field(default_factory=list)
    per_stratum: int = 4
    n_desert: int = 4
    bootstrap: int = 2000
    ci: float = 0.95
    draws: int = 40
    filters: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OvertureConfig":
        c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cl, co, ch = c["classify"], c["compare"], c["check"]
        return cls(
            buffer_deg=float(c["download"]["buffer_deg"]),
            exclude_tokens=list(cl.get("exclude_tokens", [])),
            rules=[(r["category"], list(r["tokens"])) for r in cl["rules"]],
            chain_applies_to=list(cl.get("chains", {}).get("applies_to", [])),
            chain_only_primary=list(cl.get("chains", {}).get("chain_only_primary", [])),
            chain_names=[str(n) for n in cl.get("chains", {}).get("names", [])],
            match_groups=[list(g) for g in co.get("match_groups", [])],
            match_radius_m=float(co["match_radius_m"]),
            radii_m=[float(r) for r in co["radii_m"]],
            same_category=bool(co["same_category"]),
            bands=[float(b) for b in co["confidence_bands"]],
            drop_status=list(co.get("drop_operating_status", [])),
            per_stratum=int(ch["per_stratum"]),
            n_desert=int(ch["n_desert"]),
            bootstrap=int(ch["bootstrap"]),
            ci=float(ch["ci"]),
            draws=int(ch["draws"]),
            filters=[dict(f) for f in c.get("filters", [])],
        )


# --------------------------------------------------------------------------- #
# 1. Loading and classification
# --------------------------------------------------------------------------- #
def _obj(x: Any) -> Any:
    """Nested Overture fields arrive as dicts (GeoParquet) or JSON strings (GeoJSON)."""
    if isinstance(x, str) and x[:1] in "{[":
        try:
            return json.loads(x)
        except ValueError:
            return x
    if isinstance(x, np.ndarray):
        return list(x)
    return x


def _get(d: Any, key: str) -> Any:
    d = _obj(d)
    return d.get(key) if isinstance(d, dict) else None


def _text(x: Any) -> str:
    x = _obj(x)
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, (list, tuple)):
        return " > ".join(_text(v) for v in x if _text(v))
    if isinstance(x, dict):
        return " > ".join(_text(v) for v in x.values() if _text(v))
    return str(x)


def flatten(raw: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One flat row per place: id, name, primary, hierarchy, basic_category, confidence..."""
    def col(name):
        return raw[name] if name in raw else pd.Series([None] * len(raw), index=raw.index)

    tax = col("taxonomy").map(_obj)
    cats = col("categories").map(_obj)  # releases before September 2026
    primary = tax.map(lambda t: _get(t, "primary"))
    primary = primary.where(primary.notna(), cats.map(lambda c: _get(c, "primary")))
    hierarchy = tax.map(lambda t: _text(_get(t, "hierarchy")))
    alternates = tax.map(lambda t: _text(_get(t, "alternates")))
    alternates = alternates.where(alternates != "", cats.map(lambda c: _text(_get(c, "alternate"))))
    out = gpd.GeoDataFrame({
        "ovt_id": col("id").astype(str),
        "name": col("names").map(lambda n: _get(n, "primary")),
        "brand": col("brand").map(lambda b: _get(_get(b, "names"), "primary")),
        "primary": primary.fillna("").astype(str),
        "hierarchy": hierarchy,
        "alternates": alternates.fillna(""),
        "basic_category": col("basic_category").map(_text),
        "confidence": pd.to_numeric(col("confidence"), errors="coerce"),
        "operating_status": col("operating_status").map(_text),
        "sources": col("sources").map(
            lambda s: ";".join(sorted({_text(_get(v, "dataset")) for v in (_obj(s) or [])
                                       if isinstance(_obj(v), dict)}))
            if isinstance(_obj(s), list) else ""),
    }, geometry=raw.geometry.values, crs=raw.crs or "EPSG:4326")
    return out


def load_places(path: str | Path) -> gpd.GeoDataFrame:
    path = Path(path)
    raw = gpd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path)
    return flatten(raw)


def _token_re(tokens: list[str]) -> re.Pattern | None:
    """A token matches a whole part of an underscore label (plural s/es allowed)."""
    if not tokens:
        return None
    alt = "|".join(re.escape(t.lower()) for t in sorted(tokens, key=len, reverse=True))
    return re.compile(rf"(?<![a-z])(?:{alt})(?:e?s)?(?![a-z])")


def _chain_re(names: list[str]) -> re.Pattern | None:
    if not names:
        return None
    alt = "|".join(re.escape(n.lower()) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![\w])(?:{alt})(?![\w])")


def is_chain(name: Any, brand: Any, cfg: OvertureConfig) -> bool:
    rx = _chain_re(cfg.chain_names)
    text = " ".join(str(x) for x in (name, brand) if isinstance(x, str)).lower()
    return bool(rx and text and rx.search(text))


def classify_one(primary: str, hierarchy: str, basic: str, alternates: str,
                 cfg: OvertureConfig, name: Any = None, brand: Any = None) -> str | None:
    """Food category for one place, or None. ``primary`` decides; the last hierarchy level
    and basic_category are used only when ``primary`` matches no rule. Grocery-type places
    whose name/brand is a supermarket chain become ``full_service_grocery``."""
    excl = _token_re(cfg.exclude_tokens)
    p = (primary or "").lower()
    chain = is_chain(name, brand, cfg)
    if p in [c.lower() for c in cfg.chain_only_primary]:
        return "full_service_grocery" if chain else None
    if excl and p and excl.search(p):
        return None
    for text in (p, (hierarchy or "").lower().split(" > ")[-1], (basic or "").lower()):
        if not text or (excl and excl.search(text)):
            continue
        for cat, tokens in cfg.rules:
            if _token_re(tokens).search(text):
                if chain and cat in cfg.chain_applies_to:
                    return "full_service_grocery"
                return cat
    return None


def classify_places(places: gpd.GeoDataFrame, cfg: OvertureConfig,
                    healthy: list[str]) -> gpd.GeoDataFrame:
    p = places.copy()
    p["category"] = [classify_one(a, b, c, d, cfg, n, br) for a, b, c, d, n, br in
                     zip(p["primary"], p["hierarchy"], p["basic_category"], p["alternates"],
                         p["name"], p["brand"])]
    p["healthy_fresh"] = p["category"].isin(healthy)
    p["closed"] = p["operating_status"].str.lower().isin([s.lower() for s in cfg.drop_status])
    return p


FOOD_TOKENS = ["food", "grocery", "grocer", "market", "bakery", "butcher", "meat", "fish",
               "fishmonger", "seafood", "fruit", "vegetable", "produce", "cheese", "dairy",
               "deli", "delicatessen", "pastry", "patisserie", "bread", "organic", "frozen",
               "supermarket", "convenience", "alimentari", "minimarket"]


def category_inventory(places: gpd.GeoDataFrame, cfg: OvertureConfig | None = None
                       ) -> pd.DataFrame:
    """Counts by Overture primary category with the assigned food category (for review).

    ``check`` flags unmapped labels containing a food word and not excluded on purpose,
    i.e. likely missed mappings."""
    food = _token_re(FOOD_TOKENS)
    excl = _token_re(cfg.exclude_tokens) if cfg else None
    g = (places.groupby(["primary", "category"], dropna=False).size()
         .rename("n").reset_index().sort_values("n", ascending=False))
    prim = g["primary"].fillna("").str.lower()
    g["check"] = (g["category"].isna() & prim.map(lambda x: bool(food.search(x)))
                  & ~prim.map(lambda x: bool(excl and excl.search(x))))
    return g


# --------------------------------------------------------------------------- #
# 2. Matching
# --------------------------------------------------------------------------- #
def match(osm: gpd.GeoDataFrame, ovt: gpd.GeoDataFrame, radius: float,
          same_category: bool = True, groups: list[list[str]] | None = None
          ) -> tuple[pd.Series, pd.Series]:
    """Greedy one-to-one matching, closest pairs first. With ``same_category`` a pair
    needs the same category, or two categories of the same group in ``groups``.

    Returns (OSM index matched to each Overture row or NaN, distance in m)."""
    key = {c: i for i, g in enumerate(groups or []) for c in g}
    o = osm.to_crs(METRIC)
    v = ovt.to_crs(METRIC)
    mo = pd.Series(np.nan, index=ovt.index, dtype=object)
    md = pd.Series(np.nan, index=ovt.index, dtype=float)
    if not len(o) or not len(v):
        return mo, md
    tree = cKDTree(np.column_stack([o.geometry.x, o.geometry.y]))
    vx = np.column_stack([v.geometry.x, v.geometry.y])
    pairs = []
    for i, cand in enumerate(tree.query_ball_point(vx, radius)):
        for j in cand:
            ci, cj = v["category"].iloc[i], o["category"].iloc[j]
            if same_category and key.get(ci, ci) != key.get(cj, cj):
                continue
            d = math.hypot(vx[i, 0] - o.geometry.x.iloc[j], vx[i, 1] - o.geometry.y.iloc[j])
            pairs.append((d, i, j))
    used_v, used_o = set(), set()
    for d, i, j in sorted(pairs):
        if i in used_v or j in used_o:
            continue
        used_v.add(i)
        used_o.add(j)
        mo.iloc[i] = o.index[j]
        md.iloc[i] = round(d, 1)
    return mo, md


def food_places(places: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Overture places used in the comparison: a food category and not closed."""
    return places[places["category"].notna() & ~places["closed"]].copy()


def band_labels(bands: list[float]) -> list[str]:
    return [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(bands[:-1], bands[1:])] + ["n/a"]


def assign_band(conf: pd.Series, bands: list[float]) -> pd.Series:
    labels = band_labels(bands)
    idx = np.searchsorted(np.asarray(bands[1:-1]), conf.fillna(-1).to_numpy(), side="right")
    out = pd.Series([labels[i] for i in idx], index=conf.index)
    return out.where(conf.notna(), "n/a")


# --------------------------------------------------------------------------- #
# 3. Counts
# --------------------------------------------------------------------------- #
def city_overlap(osm: gpd.GeoDataFrame, ovt: gpd.GeoDataFrame, cfg: OvertureConfig
                 ) -> dict[str, Any]:
    """City totals by radius: OSM, Overture, matched, OSM-only, Overture-only."""
    out: dict[str, Any] = {"osm_total": int(len(osm)), "overture_food_total": int(len(ovt)),
                           "by_radius": {}}
    for r in cfg.radii_m:
        m, _ = match(osm, ovt, r, cfg.same_category, cfg.match_groups)
        matched = m.notna()
        res: dict[str, Any] = {"matched": int(matched.sum()),
                               "osm_only": int(len(osm) - matched.sum()),
                               "overture_only": int((~matched).sum()), "by_category": {},
                               "overture_only_by_band": {}}
        for c, g in ovt.groupby("category"):
            n_osm = int((osm["category"] == c).sum())
            res["by_category"][c] = {"osm": n_osm, "overture": int(len(g)),
                                     "matched": int(matched[g.index].sum()),
                                     "overture_only": int((~matched[g.index]).sum())}
        band = assign_band(ovt["confidence"], cfg.bands)
        res["overture_only_by_band"] = band[~matched].value_counts().sort_index().to_dict()
        out["by_radius"][str(int(r))] = res
    return out


def section_counts(sections: gpd.GeoDataFrame, osm: gpd.GeoDataFrame,
                   ovt: gpd.GeoDataFrame, id_col: str = "zone_id") -> pd.DataFrame:
    """Per census section: OSM outlets, Overture-only outlets (all and healthy/fresh).

    ``ovt`` must carry the ``matched`` column from :func:`match`."""
    s = sections[[id_col, "geometry"]].to_crs(METRIC)

    def count(points: gpd.GeoDataFrame, name: str) -> pd.Series:
        if not len(points):
            return pd.Series(dtype=int, name=name)
        pts = points.to_crs(METRIC)[["geometry"]].reset_index(drop=True)
        j = gpd.sjoin(pts, s, predicate="intersects")
        j = j[~j.index.duplicated()]  # a point on a shared border counts once
        return j.groupby(id_col).size().rename(name)

    only = ovt[~ovt["matched"]]
    parts = [count(osm, "osm"), count(osm[osm["healthy_fresh"]], "osm_fresh"),
             count(only, "overture_only"),
             count(only[only["healthy_fresh"]], "overture_only_fresh")]
    t = pd.DataFrame({id_col: sections[id_col].to_numpy()}).set_index(id_col)
    for p in parts:
        t[p.name] = p
    return t.fillna(0).astype(int).reset_index()


# --------------------------------------------------------------------------- #
# 4. Manual check: reliability of Overture-only places
# --------------------------------------------------------------------------- #
def reliability(checked: pd.DataFrame, cfg: OvertureConfig, seed: int = 0
                ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Share of Overture-only places that are real open food shops, by confidence band.

    ``checked``: one row per checked place with ``audit_id``, ``band``, ``category``,
    ``healthy_fresh`` and ``verdict``. "Real" = open food shop (any category), "incerto"
    rows are left out. CI: bootstrap over sections. Returns (summary, draws per band)."""
    c = checked[checked["verdict"].isin(VERDICTS) & (checked["verdict"] != V_UNSURE)].copy()
    c["real"] = c["verdict"].isin([V_OK, V_OTHER_FOOD])
    c["right_cat"] = c["verdict"] == V_OK
    rng = np.random.default_rng(seed)
    secs = c["audit_id"].unique()
    lo, hi = (1 - cfg.ci) / 2, 1 - (1 - cfg.ci) / 2
    out: dict[str, Any] = {"n_checked": int(len(checked)), "n_decided": int(len(c)),
                           "n_unsure": int((checked["verdict"] == V_UNSURE).sum()),
                           "n_sections": int(len(secs)), "verdicts":
                           checked["verdict"].value_counts().to_dict(), "by_band": {}}
    draws: dict[str, np.ndarray] = {}
    groups = {"all": c, **{b: g for b, g in c.groupby("band")},
              "healthy_fresh": c[c["healthy_fresh"]]}
    by_sec = {a: g for a, g in c.groupby("audit_id")}
    for name, g in groups.items():
        if not len(g):
            continue
        keys = set(g.index)
        boot = np.empty(cfg.bootstrap)
        for b in range(cfg.bootstrap):
            pick = rng.choice(secs, size=len(secs), replace=True)
            rows = pd.concat([by_sec[a] for a in pick])
            rows = rows[rows.index.isin(keys)]
            boot[b] = rows["real"].mean() if len(rows) else np.nan
        ok = boot[~np.isnan(boot)]
        out["by_band"][name] = {
            "n": int(len(g)), "share_real_food_shop": round(float(g["real"].mean()), 4),
            "share_right_category": round(float(g["right_cat"].mean()), 4),
            "ci": [round(float(np.quantile(ok, lo)), 4), round(float(np.quantile(ok, hi)), 4)]
            if len(ok) else [None, None]}
        draws[name] = ok
    return out, draws


def corrected_recall(osm_n: int, overture_only_by_band: dict[str, int],
                     p_by_band: dict[str, float], p_default: float) -> dict[str, float]:
    """OSM completeness = OSM / (OSM + estimated real Overture-only shops).

    An upper bound: shops missing from both OSM and Overture are not counted."""
    extra = sum(n * p_by_band.get(b, p_default) for b, n in overture_only_by_band.items())
    real = osm_n + extra
    return {"osm": osm_n, "estimated_real_overture_only": round(extra, 1),
            "recall_upper_bound": round(osm_n / real, 4) if real else None}


# --------------------------------------------------------------------------- #
# 5. Fixed filters on Overture-only places (confidence, source)
# --------------------------------------------------------------------------- #
def source_set(sources: Any) -> set[str]:
    """Datasets behind a place, without Overture's own confidence entry."""
    s = sources if isinstance(sources, str) else ""
    return {x.strip() for x in s.split(";") if x.strip()} - {"Overture"}


def filter_mask(places: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Places kept by a filter: ``min_confidence`` (missing confidence = 0) and
    ``drop_only_sources`` (drop a place whose only sources are in that list)."""
    keep = np.ones(len(places), bool)
    if spec.get("min_confidence") is not None:
        keep &= places["confidence"].fillna(0).to_numpy() >= float(spec["min_confidence"])
    drop = set(spec.get("drop_only_sources") or [])
    if drop:
        srcs = places["sources"].map(source_set)
        keep &= ~srcs.map(lambda x: bool(x) and x <= drop).to_numpy()
    return keep


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than the normal one at small n)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def filter_precision(checked: pd.DataFrame, cfg: OvertureConfig, seed: int = 0
                     ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Precision of each filter in ``cfg.filters`` on the checked Overture-only places.

    ``checked`` needs ``audit_id``, ``verdict``, ``confidence``, ``sources`` and
    ``healthy_fresh``; "incerto" rows are left out. Precision = real open food shops / kept;
    kept_real = real shops kept / all real shops checked (what the filter throws away).
    CIs: Wilson (rows independent) and bootstrap over sections (rows clustered).
    Returns (one dict per filter, bootstrap draws of precision per filter)."""
    c = checked[checked["verdict"].isin(VERDICTS) & (checked["verdict"] != V_UNSURE)].copy()
    c["real"] = c["verdict"].isin([V_OK, V_OTHER_FOOD])
    c = c.reset_index(drop=True)
    fresh = c["healthy_fresh"].fillna(False).astype(bool).to_numpy()
    real = c["real"].to_numpy()
    secs = c["audit_id"].unique()
    idx = {a: np.flatnonzero(c["audit_id"].to_numpy() == a) for a in secs}
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([idx[a] for a in rng.choice(secs, len(secs), replace=True)])
             for _ in range(cfg.bootstrap)]
    lo, hi = (1 - cfg.ci) / 2, 1 - (1 - cfg.ci) / 2
    rows, draws = [], {}
    for spec in cfg.filters:
        k = filter_mask(c, spec)
        n, r = int(k.sum()), int((k & real).sum())
        b = np.array([real[i][k[i]].mean() if k[i].any() else np.nan for i in boots])
        b = b[~np.isnan(b)]
        draws[spec["name"]] = b
        w = wilson(r, n)
        rows.append({
            "filter": spec["name"], "n_kept": n, "real_kept": r,
            "precision": round(r / n, 4) if n else None,
            "ci_wilson": [round(w[0], 4), round(w[1], 4)] if n else [None, None],
            "ci_bootstrap_sections": [round(float(np.quantile(b, lo)), 4),
                                      round(float(np.quantile(b, hi)), 4)] if len(b) else
                                     [None, None],
            "kept_real_share": round(r / real.sum(), 4) if real.sum() else None,
            "healthy_fresh_kept": int((k & fresh).sum()),
            "healthy_fresh_real_kept": int((k & fresh & real).sum())})
    return rows, draws


# --------------------------------------------------------------------------- #
# Check kit (20 sections of the OSM audit sample)
# --------------------------------------------------------------------------- #
def check_sample(audit_sample: pd.DataFrame, cfg: OvertureConfig, seed: int) -> pd.DataFrame:
    """``per_stratum`` random sections per stratum + ``n_desert`` food-desert sections,
    drawn from the OSM audit sample (audit_sample.csv) with a fixed seed."""
    rng = np.random.default_rng(seed)
    a = audit_sample.sort_values("audit_id").reset_index(drop=True)
    pick = []
    for (smp, _), g in a.groupby(["sample", "stratum"], sort=True):
        k = cfg.n_desert if smp == "desert" else cfg.per_stratum
        pick += list(rng.choice(g.index, size=min(k, len(g)), replace=False))
    out = a.loc[sorted(pick)].copy()
    # design weight of the check sample: stratum size / sections checked in the stratum
    n = out.groupby("stratum")["audit_id"].transform("size")
    out["check_weight"] = (out["stratum_N"] / n).where(out["sample"] == "random")
    return out.reset_index(drop=True)


def places_in_circles(sample: pd.DataFrame, places: gpd.GeoDataFrame, radius: float
                      ) -> pd.DataFrame:
    """Places within ``radius`` m of each sample centre (``lat``/``lon`` columns)."""
    centres = gpd.GeoSeries(gpd.points_from_xy(sample["lon"], sample["lat"]),
                            crs="EPSG:4326").to_crs(METRIC)
    p = places.to_crs(METRIC).reset_index(drop=True)
    if not len(p):
        return pd.DataFrame(columns=["audit_id", "dist_m"])
    tree = cKDTree(np.column_stack([p.geometry.x, p.geometry.y]))
    rows = []
    for aid, c in zip(sample["audit_id"], centres):
        for j in tree.query_ball_point([c.x, c.y], radius):
            q = p.geometry.iloc[j]
            d = round(math.hypot(q.x - c.x, q.y - c.y))
            rows.append({"audit_id": aid, "_j": j, "dist_m": d})
    hits = pd.DataFrame(rows, columns=["audit_id", "_j", "dist_m"])
    info = pd.DataFrame(p.drop(columns="geometry"))
    ll = p.geometry.to_crs("EPSG:4326")
    info["lat"], info["lon"] = ll.y.round(6), ll.x.round(6)
    return (hits.merge(info, left_on="_j", right_index=True).drop(columns="_j")
            .sort_values(["audit_id", "category", "dist_m"]).reset_index(drop=True))


SHEET_PLACES = "Overture_da_controllare"
SHEET_SECTIONS = "Sezioni"
COL_VERDICT = "esiste? (scegli dal menu)"
COL_BOTH = "negozi visti che mancano sia in OSM sia in Overture (facoltativo)"
COL_DONE = "controllata (sì/no)"
COL_NOTES = "note (niente nomi presi da Google)"


def check_instructions(radius: float) -> list[str]:
    r = int(radius)
    return [
        "COME CONTROLLARE (circa 2-3 minuti a sezione)",
        "",
        "1. Apri la mappa con 'python scripts/osm_audit_map.py --dir data/processed/"
        "overture_compare' e clicca la sezione. Pallini pieni = negozi OSM; cerchi vuoti "
        "tratteggiati = negozi che Overture ha e OSM no.",
        "2. Per ogni riga del foglio Overture_da_controllare clicca 'pin': Google Maps mette "
        "un segnaposto nel punto esatto. Guarda cosa c'è lì (anche con Street View). 'cerca' "
        "cerca invece il nome nella zona.",
        "   Se nel punto esatto (entro ~30 m / stesso civico) c'è un negozio alimentare aperto "
        "con un altro nome, conta come esistente: scrivi 'nome diverso' nelle note.",
        "3. Scegli dal menu nella colonna gialla:",
        f"   - '{V_OK}': esiste, è aperto e la categoria è giusta;",
        f"   - '{V_OTHER_FOOD}': esiste ed è aperto, vende alimentari ma è di un altro tipo "
        "(es. segnato panificio ma è un alimentari);",
        f"   - '{V_NOT_FOOD}': esiste ma è un bar, ristorante, tabacchi, ecc.;",
        f"   - '{V_GONE}': Google lo dà chiuso definitivamente, o non c'è niente;",
        f"   - '{V_UNSURE}': non riesci a capirlo (aggiungi una nota).",
        f"4. Facoltativo, foglio Sezioni: se mentre guardi vedi negozi alimentari aperti dentro "
        f"il cerchio di {r} m che non sono né OSM né Overture, scrivi QUANTI sono.",
        "5. Scrivi 'sì' in 'controllata' quando hai finito la sezione. Puoi fermarti e "
        "riprendere: il calcolo usa solo le sezioni controllate.",
        "",
        "REGOLE",
        "- Google Maps solo come controllo manuale e privato: si scrivono solo scelte dal menu "
        "e numeri, mai nomi, indirizzi o coordinate presi da Google.",
        "- Le colonne gialle sono da compilare; non modificare le altre.",
    ]


COL_PIN = "punto esatto (pin)"


def pin_url(lat: float, lon: float) -> str:
    """Google Maps with a pin on the exact coordinates (unlike a name search, which may
    move the map to other results)."""
    return f"https://www.google.com/maps/search/?api=1&query={lat}%2C{lon}"


def refresh_pin_links(path: str | Path, places: gpd.GeoDataFrame) -> int:
    """Put the exact-point link in column J of an existing check sheet, keeping every
    answer. ``places`` needs ``ovt_id`` and point geometry. Returns rows updated."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font

    ll = places.to_crs("EPSG:4326")
    where = {str(i): (round(g.y, 6), round(g.x, 6)) for i, g in zip(ll["ovt_id"], ll.geometry)}
    wb = load_workbook(path)
    ws = wb[SHEET_PLACES]
    ws.cell(1, 10, COL_PIN)
    n = 0
    for r in range(2, ws.max_row + 1):
        key = str(ws.cell(r, 2).value)
        if key in where:
            ws.cell(r, 10, "pin")
            ws.cell(r, 10).hyperlink = pin_url(*where[key])
            ws.cell(r, 10).font = Font(color="0563C1", underline="single")
            n += 1
    wb.save(path)
    return n


def write_check_sheet(path: str | Path, sample: pd.DataFrame, places_hits: pd.DataFrame,
                      osm_counts: pd.Series, labels: dict[str, str], radius: float) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    from pfpl.osm_audit import gmaps_url

    yellow, grey = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="E7E6E6")
    bold, link = Font(bold=True), Font(color="0563C1", underline="single")
    wb = Workbook()
    ws = wb.active
    ws.title = "Istruzioni"
    for i, line in enumerate(check_instructions(radius), start=1):
        ws.cell(i, 1, line).alignment = Alignment(wrap_text=True, vertical="top")
        if line.isupper():
            ws.cell(i, 1).font = bold
    ws.column_dimensions["A"].width = 120

    def style(ws, head, first_input, widths):
        n = ws.max_row
        for j, h in enumerate(head, start=1):
            c = ws.cell(1, j)
            c.font = bold
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.fill = yellow if j >= first_input else grey
            ws.column_dimensions[get_column_letter(j)].width = widths[j - 1]
            if j >= first_input:
                for i in range(2, n + 1):
                    ws.cell(i, j).fill = yellow
        ws.row_dimensions[1].height = 45
        ws.freeze_panes = "B2"
        return n

    ws = wb.create_sheet(SHEET_PLACES)
    head = ["audit_id", "ovt_id", "categoria", "nome su Overture", "tipo Overture", "confidence",
            "fascia", "distanza dal centro (m)", "cerca su Google Maps", COL_PIN,
            COL_VERDICT, COL_NOTES]
    ws.append(head)
    for _, h in places_hits.iterrows():
        nm = h["name"] if isinstance(h.get("name"), str) and h["name"] else ""
        conf = None if pd.isna(h.get("confidence")) else round(float(h["confidence"]), 2)
        ws.append([h["audit_id"], h["ovt_id"], labels.get(h["category"], h["category"]),
                   nm or "(senza nome)", h.get("primary", ""), conf, h["band"],
                   int(h["dist_m"]), "cerca", "apri", None, None])
        r = ws.max_row
        ws.cell(r, 9).hyperlink = (gmaps_url(h["lat"], h["lon"], nm, 19) if nm
                                   else gmaps_url(h["lat"], h["lon"], None, 20))
        ws.cell(r, 10, "pin")
        ws.cell(r, 10).hyperlink = pin_url(h["lat"], h["lon"])
        ws.cell(r, 9).font = ws.cell(r, 10).font = link
    n = style(ws, head, 11, [9, 14, 24, 30, 24, 11, 9, 11, 12, 11, 36, 36])
    if n > 1:
        dv = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"',
                            allow_blank=True, showErrorMessage=True,
                            error="Scegli una voce dal menu")
        ws.add_data_validation(dv)
        dv.add(f"K2:K{n}")

    ws = wb.create_sheet(SHEET_SECTIONS)
    head = ["audit_id", "sezione ISTAT", "campione", "strato", "negozi OSM nel cerchio",
            "negozi solo Overture nel cerchio", "Google Maps", COL_BOTH, COL_DONE, COL_NOTES]
    ws.append(head)
    n_only = places_hits.groupby("audit_id").size()
    for _, s in sample.iterrows():
        ws.append([s["audit_id"], str(s["zone_id"]),
                   "casuale" if s["sample"] == "random" else "deserto alimentare", s["stratum"],
                   int(osm_counts.get(s["audit_id"], 0)), int(n_only.get(s["audit_id"], 0)),
                   "apri", None, None, None])
        ws.cell(ws.max_row, 7).hyperlink = gmaps_url(s["lat"], s["lon"])
        ws.cell(ws.max_row, 7).font = link
    n = style(ws, head, 8, [9, 14, 16, 12, 11, 11, 11, 22, 12, 36])
    if n > 1:
        dv = DataValidation(type="whole", operator="between", formula1="0", formula2="200",
                            allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"H2:H{n}")
        dv2 = DataValidation(type="list", formula1='"sì,no"', allow_blank=True)
        ws.add_data_validation(dv2)
        dv2.add(f"I2:I{n}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def read_check_sheet(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Returns (checked places of sections marked done, sections, warnings)."""
    xl = pd.read_excel(path, sheet_name=[SHEET_PLACES, SHEET_SECTIONS], dtype=object)
    p, s = xl[SHEET_PLACES], xl[SHEET_SECTIONS]
    warn: list[str] = []
    sec = pd.DataFrame({"audit_id": s["audit_id"].astype(str),
                        "done": s[COL_DONE].astype(str).str.strip().str.lower()
                        .isin({"sì", "si", "s", "yes", "x"}),
                        "missing_both": pd.to_numeric(s[COL_BOTH], errors="coerce")})
    pl = pd.DataFrame({"audit_id": p["audit_id"].astype(str), "ovt_id": p["ovt_id"].astype(str),
                       "verdict": p[COL_VERDICT].map(
                           lambda x: str(x).strip() if isinstance(x, str) else "")})
    bad = pl["verdict"].ne("") & ~pl["verdict"].isin(VERDICTS)
    for _, r in pl[bad].iterrows():
        warn.append(f"{r['audit_id']}: verdict '{r['verdict']}' not in the menu, ignored")
    pl.loc[bad, "verdict"] = ""
    done = set(sec.loc[sec["done"], "audit_id"])
    pend = pl[pl["audit_id"].isin(done) & (pl["verdict"] == "")]
    for aid, g in pend.groupby("audit_id"):
        warn.append(f"{aid}: {len(g)} place(s) without a verdict, left out")
    return pl[pl["audit_id"].isin(done)], sec, warn


# --------------------------------------------------------------------------- #
# Low-access sensitivity with the real Overture-only positions
# --------------------------------------------------------------------------- #
def section_distances_with_extra(G, sec: gpd.GeoDataFrame, osm: gpd.GeoDataFrame,
                                 extra: gpd.GeoDataFrame, acfg, masks: dict[str, np.ndarray],
                                 id_col: str = "zone_id",
                                 far_m: float | None = None) -> pd.DataFrame:
    """Population-weighted mean walking distance (m, censored at the cutoff) to the
    nearest healthy/fresh outlet per section, one column per scenario: the OSM outlets
    plus the Overture-only places selected by each boolean mask in ``masks``.

    With ``far_m``, also a ``far_<scenario>`` column per scenario: the share of the
    section's residents (spread over its origins) whose own walk is above ``far_m``."""
    from pfpl import access

    H = access.simple_walk_graph(G)
    nodes = access.nodes_gdf(H, crs=acfg.crs_metric)
    s = sec.to_crs(acfg.crs_metric)
    origins = access.build_origins(s, nodes, acfg.origin_method, id_col)
    rule = acfg.targets[acfg.desert_target]
    src = access.select_outlets(osm.to_crs(acfg.crs_metric), rule)
    src = src.join(access.snap(src.geometry, nodes))[["node", "snap_m"]]
    ex = extra.to_crs(acfg.crs_metric)
    ex = ex.join(access.snap(ex.geometry, nodes))[["node", "snap_m"]]
    cols = {}
    for name, m in masks.items():
        add = ex[np.asarray(m, bool)]
        dist = access.nearest_distance(H, pd.concat([src, add], ignore_index=True),
                                       acfg.cutoff_m)
        d = (origins["node"].map(dist).astype(float) + origins["snap_m"]).fillna(acfg.cutoff_m)
        cols[name] = (d.clip(upper=acfg.cutoff_m) * origins["w"]).groupby(origins[id_col]).sum()
        if far_m is not None:
            cols[f"far_{name}"] = ((d > far_m) * origins["w"]).groupby(origins[id_col]).sum()
    return pd.DataFrame(cols)


def low_access_with_extra(G, sec: gpd.GeoDataFrame, osm: gpd.GeoDataFrame,
                          extra: gpd.GeoDataFrame, acfg, masks: dict[str, np.ndarray],
                          id_col: str = "zone_id") -> pd.DataFrame:
    """Low-access population share when the Overture-only healthy/fresh places selected
    by each boolean mask in ``masks`` are added to the OSM outlets."""
    sd = section_distances_with_extra(G, sec, osm, extra, acfg, masks, id_col)
    pop = sec.set_index(id_col)["pop_total"].fillna(0)
    ok = (pop >= acfg.min_population).reindex(sd.index).fillna(False).to_numpy()
    total = float(pop.sum())
    p = pop.reindex(sd.index)
    rows = []
    for name, m in masks.items():
        low = (sd[name] > acfg.low_access_m).to_numpy() & ok
        rows.append({"scenario": name, "n_added": int(np.asarray(m, bool).sum()),
                     "share_pop_low_access": float(p[low].sum() / total)})
    return pd.DataFrame(rows)
