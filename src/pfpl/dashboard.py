"""Quartiere-level tables and the static HTML dashboard.

Two separate steps, so the page can change format without recomputing anything:
``scripts/build_dashboard_data.py`` writes the tables (GeoJSON + CSV + meta.json),
``scripts/build_dashboard.py`` turns them into one self-contained HTML page.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import MultiPolygon, Polygon

CITY_ID = "city"


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["quartieri"] = {str(k): v for k, v in cfg["quartieri"].items()}
    return cfg


def _fill_holes(geom):
    if isinstance(geom, Polygon):
        return Polygon(geom.exterior)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([Polygon(p.exterior) for p in geom.geoms])
    return geom


def quartieri_polygons(sections: gpd.GeoDataFrame, zone_field: str, names: dict[str, str],
                       crs_metric: str) -> gpd.GeoDataFrame:
    """Dissolve census sections into quartieri (metric CRS).

    Only sections with census variables are in the input, so unpopulated sections
    inside a quartiere would leave holes: interior rings are filled. Areas outside
    every populated section (e.g. Monte Pellegrino) stay blank on the map.
    """
    s = sections[[zone_field, "geometry"]].to_crs(crs_metric)
    s[zone_field] = s[zone_field].astype(str)
    q = s.dissolve(zone_field).reset_index()
    q["geometry"] = q.geometry.buffer(0.5).buffer(-0.5).apply(_fill_holes)
    q = q.rename(columns={zone_field: "quartiere_id"})
    q["quartiere_name"] = q["quartiere_id"].map(names).fillna(q["quartiere_id"])
    return q[["quartiere_id", "quartiere_name", "geometry"]]


def count_points(polys: gpd.GeoDataFrame, points: gpd.GeoDataFrame) -> pd.Series:
    """Number of points in each quartiere polygon (index quartiere_id)."""
    if not len(points):
        return pd.Series(0, index=polys["quartiere_id"], dtype=int)
    j = gpd.sjoin(points.to_crs(polys.crs)[["geometry"]], polys[["quartiere_id", "geometry"]],
                  predicate="intersects", how="inner").reset_index().drop_duplicates("index")
    return j.groupby("quartiere_id").size().reindex(polys["quartiere_id"]).fillna(0).astype(int)


def _share(num: pd.Series, den: pd.Series) -> float:
    d = float(den.sum())
    return float(num.sum()) / d if d else np.nan


def fresh_food_by_quartiere(sec: pd.DataFrame, dist: pd.DataFrame, zone_field: str,
                            low_access_m: float, min_population: int,
                            n_fresh_osm: pd.Series, n_fresh_overture: pd.Series,
                            precision: float, id_col: str = "zone_id") -> pd.DataFrame:
    """Fresh-food access per quartiere plus a city row.

    ``dist`` holds the section mean walking distance to the nearest healthy/fresh
    outlet (rows = sections, columns = scenarios ``osm_only``, ``all`` and
    ``draw_*``). If it also has ``far_<scenario>`` columns (share of each section's
    residents whose own walk is above ``low_access_m``), the low-access share is
    counted per resident: the residents beyond ``low_access_m``, over the whole
    population. Without them it uses the section rule of the section analysis:
    section mean > ``low_access_m`` in sections with at least ``min_population`` people.
    The central value is the mean over the draws (Overture-only places kept with the
    measured precision), so quartiere values add up to the city value; the band is
    their 5th-95th percentiles; ``osm_only`` and ``all`` are the two bounds.
    """
    df = pd.DataFrame(sec.drop(columns="geometry", errors="ignore")).copy()
    df[id_col] = df[id_col].astype(str)
    df[zone_field] = df[zone_field].astype(str)
    df = df.set_index(id_col).join(dist, how="inner")
    pop = df["pop_total"].fillna(0)
    ok = pop >= min_population
    draws = [c for c in dist.columns if c.startswith("draw_")]
    per_resident = all(f"far_{c}" in dist.columns for c in ["osm_only", "all", *draws])

    def low(g: pd.DataFrame, p: pd.Series, k: pd.Series, sc: str) -> float:
        if per_resident:
            return _share(g[f"far_{sc}"] * p, p)
        return _share(p[(g[sc] > low_access_m) & k], p)

    def summarize(g: pd.DataFrame) -> dict[str, Any]:
        p = g["pop_total"].fillna(0)
        k = ok.loc[g.index]
        r: dict[str, Any] = {"pop_total": int(p.sum()), "n_sections": int(len(g))}
        for sc in ("osm_only", "all"):
            r[f"low_access_{sc}"] = low(g, p, k, sc)
        lows = np.array([low(g, p, k, c) for c in draws])
        means = np.array([_share(g[c] * p, p) for c in draws])
        r["low_access"] = float(np.mean(lows)) if len(lows) else np.nan
        r["low_access_p05"] = float(np.quantile(lows, 0.05)) if len(lows) else np.nan
        r["low_access_p95"] = float(np.quantile(lows, 0.95)) if len(lows) else np.nan
        r["dist_fresh_m"] = float(np.mean(means)) if len(means) else np.nan
        r["dist_fresh_osm_only_m"] = _share(g["osm_only"] * p, p)
        for num, den, name in (("pop_age_65_plus", "pop_total", "share_65_plus"),
                               ("pop_9_plus_low_edu", "pop_9_plus", "share_low_edu")):
            if num in g and den in g:
                r[name] = _share(g[num].fillna(0), g[den].fillna(0))
        return r

    rows = []
    for zone, g in df.groupby(zone_field):
        rows.append({"quartiere_id": zone, **summarize(g)})
    rows.append({"quartiere_id": CITY_ID, **summarize(df)})
    out = pd.DataFrame(rows).set_index("quartiere_id")

    osm_n = n_fresh_osm.reindex(out.index).fillna(0)
    ovt_n = n_fresh_overture.reindex(out.index).fillna(0)
    osm_n[CITY_ID], ovt_n[CITY_ID] = n_fresh_osm.sum(), n_fresh_overture.sum()
    out["n_fresh_osm"] = osm_n.astype(int)
    out["n_fresh_overture_only"] = ovt_n.astype(int)
    out["fresh_per_1000"] = (osm_n + precision * ovt_n) / out["pop_total"] * 1000
    out["fresh_per_1000_osm_only"] = osm_n / out["pop_total"] * 1000
    return out.reset_index()


def _num(v: Any) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def compare_themes(rows: list[dict[str, Any]], city: dict[str, Any]
                   ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Each quartiere against the city figure on the three themes, side by side.

    "Behind" = worse than Palermo's own figure: more residents beyond 1 km (fresh food,
    food aid), fewer primary pupils in tempo pieno. It counts themes and builds no weighted
    score. A comparison is marked unsure when the city figure falls inside the quartiere's
    fresh-food range, or when leaving out the less precise food-aid sites (for the quartiere
    and the city alike) turns the result around. A missing value is not counted as behind.

    Returns the new fields per quartiere_id and a summary for the page."""
    c = {k: _num(city[k]) for k in ("low_access", "share_far_aid", "share_far_aid_strict",
                                    "share_tempo_pieno")}
    out = {}
    for r in rows:
        v = {k: _num(r[k]) for k in (*c, "low_access_p05", "low_access_p95")}
        fresh = None if v["low_access"] is None else v["low_access"] > c["low_access"]
        aid = None if v["share_far_aid"] is None else v["share_far_aid"] > c["share_far_aid"]
        school = (None if v["share_tempo_pieno"] is None
                  else v["share_tempo_pieno"] < c["share_tempo_pieno"])
        out[str(r["quartiere_id"])] = {
            "behind_fresh": fresh, "behind_aid": aid, "behind_canteens": school,
            "unsure_fresh": fresh is not None
            and v["low_access_p05"] <= c["low_access"] <= v["low_access_p95"],
            "unsure_aid": aid is not None
            and aid != (v["share_far_aid_strict"] > c["share_far_aid_strict"]),
            "n_behind": sum(x is True for x in (fresh, aid, school))}
    pop = {str(r["quartiere_id"]): float(r["pop_total"]) for r in rows}
    worst = [q for q, x in out.items() if x["n_behind"] == 3]
    summary = {"n": len(out), "n_all": len(worst),
               "n_all_unsure": sum(out[q]["unsure_fresh"] or out[q]["unsure_aid"]
                                   for q in worst),
               "share_pop_all": sum(pop[q] for q in worst) / sum(pop.values()),
               "n_none": sum(x["n_behind"] == 0 for x in out.values())}
    return out, summary


def to_geojson(polys: gpd.GeoDataFrame, table: pd.DataFrame, simplify_m: float = 15,
               decimals: int = 5) -> dict[str, Any]:
    """WGS84 GeoJSON of the quartieri with the table columns as properties."""
    g = polys.copy()
    g["geometry"] = g.geometry.simplify(simplify_m, preserve_topology=True)
    g = g.merge(table.drop(columns="quartiere_name", errors="ignore"), on="quartiere_id",
                how="left").to_crs("EPSG:4326")
    gj = json.loads(g.to_json(drop_id=True))

    def rnd(c):
        if isinstance(c, (list, tuple)):
            return [rnd(x) for x in c]
        return round(c, decimals) if isinstance(c, float) else c
    for f in gj["features"]:
        f["geometry"]["coordinates"] = rnd(f["geometry"]["coordinates"])
    return gj


def render_html(geojson: dict[str, Any], city: dict[str, Any], meta: dict[str, Any],
                template: str | Path) -> str:
    """Fill the HTML template with the data (inlined, so the page is one file)."""
    t = Path(template).read_text(encoding="utf-8")
    data = {"geojson": geojson, "city": city, "meta": meta}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=float)
    return t.replace("/*__DATA__*/null", blob.replace("</", "<\\/"))


MUFPP_AREAS = ["governance", "diets", "equity", "production", "supply", "waste"]
CITIES = ["Palermo", "Milano", "Torino", "Roma", "Bari"]
CATEGORY_AREA = {"Governance": "governance", "Sustainable diets and nutrition": "diets",
                 "Social and economic equity": "equity", "Food production": "production",
                 "Food supply and distribution": "supply", "Food waste": "waste"}
COMPARABILITY = {"A": "same source, same level (comune) for the five cities",
                 "B": "same source, only at regional level",
                 "C": "Palermo only (this project's method)"}


def load_city_indicators(path: str | Path) -> list[dict[str, Any]]:
    """City-level indicators (long CSV, one row per indicator and place) -> one record per
    indicator with its values in a fixed city order. Every row needs a public source;
    an A indicator must have all five cities, since it is shown as a comparison."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = ["indicator_id", "area", "indicator", "comparability", "place", "value",
            "source_title", "source_url"]
    empty = df[need].eq("").any(axis=1)
    if empty.any():
        raise ValueError(f"{path}: rows with empty {need}: {list(df.index[empty])}")
    bad = (sorted(set(df["area"]) - set(MUFPP_AREAS))
           + sorted(set(df["comparability"]) - set(COMPARABILITY)))
    if bad:
        raise ValueError(f"{path}: unknown area or comparability {bad}")
    out = []
    for iid, g in df.groupby("indicator_id", sort=False):
        first = g.iloc[0]
        if first["comparability"] == "A" and set(g["city"]) - {""} != set(CITIES):
            raise ValueError(f"{path}: {iid} is marked A but lacks {set(CITIES) - set(g['city'])}")
        order = {c: i for i, c in enumerate(CITIES)}
        g = g.assign(o=g["city"].map(order).fillna(len(CITIES))).sort_values("o")
        out.append({k: first[k] for k in ["indicator_id", "area", "indicator", "unit", "year",
                                         "level", "comparability", "better", "source_title",
                                         "source_url", "locator", "note"]}
                   | {"values": [{"place": r.place, "city": r.city, "value": float(r.value),
                                  "raw": r.raw} for r in g.itertuples()]})
    return out


def load_policy_matrix(reviewed: str | Path, indicators: str | Path, manifest: str | Path,
                       root: str | Path = ".") -> dict[str, Any]:
    """Measures from the MUFPP matrix that the author has reviewed, for the dashboard.

    ``reviewed`` lists one extraction CSV per city; a city appears on the page only once
    its file is listed there. Each row gets its MUFPP area, the indicator title and a
    link to the PDF page (``url#page=N``) from the corpus manifest."""
    root = Path(root)
    files = pd.read_csv(reviewed, dtype=str, keep_default_na=False)
    inds = {int(i["id"]): i for i in yaml.safe_load(Path(indicators).read_text(
        encoding="utf-8"))["indicators"]}
    docs = pd.read_csv(manifest, dtype=str, keep_default_na=False).set_index("doc_id")
    rows, cities = [], []
    for f in files.itertuples():
        df = pd.read_csv(root / f.file, dtype=str, keep_default_na=False)
        other = set(df["city"]) - {f.city}
        if other:
            raise ValueError(f"{f.file}: listed for {f.city} but has rows for {sorted(other)}")
        missing = sorted(set(df["doc_id"]) - set(docs.index))
        if missing:
            raise ValueError(f"{f.file}: documents not in the manifest: {missing}")
        for r in df.itertuples():
            ind, doc = inds[int(r.indicator_id)], docs.loc[r.doc_id]
            if not (r.quote and r.measure and r.page):
                raise ValueError(f"{f.file}: {r.row_id} lacks measure, quote or page")
            rows.append({"row_id": r.row_id, "city": r.city,
                         "area": CATEGORY_AREA[ind["category"]],
                         "indicator_id": int(r.indicator_id), "indicator": ind["title"],
                         "measure": r.measure, "status": r.status, "quote": r.quote,
                         "doc_id": r.doc_id, "doc_title": doc["title"],
                         "doc_year": doc["date"][:4], "page": int(r.page),
                         "url": f"{doc['url']}#page={int(r.page)}" if doc["url"] else ""})
        cities.append({"city": f.city, "rows": len(df), "review": f.review})
    return {"cities": cities, "rows": rows}
