"""Food-aid points in Palermo, from public lists with one source per row.

Two lists, kept apart because they describe different services:

* config/food_aid_opt_palermo.csv: the Ministry of Labour list of partner
  organisations (OPT) that distribute EU food aid (FEAD/FSE+ food parcels), February
  2024 update, rows whose operating site is in the Comune di Palermo (212).
* config/food_aid_points.csv: canteens, breakfasts and other services named with an
  address in other public documents (hand list).

OpenStreetMap has no food bank or soup kitchen tagged in the municipality (query of
2026-12-17), so OSM is not a source here.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

REQUIRED = ["point_id", "name", "service", "address", "lat", "lon",
            "location_method", "source_url"]


def load_points(path: str | Path, drop_unlocated: bool = False) -> gpd.GeoDataFrame:
    """Read a point list; fail loudly on a row without source (or coordinates, unless
    ``drop_unlocated``: then those rows are left out and their number is kept in
    ``.attrs["n_unlocated"]``)."""
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    nosrc = df[df["source_url"] == ""]
    if len(nosrc):
        raise ValueError(f"{path}: rows without source: {', '.join(nosrc['point_id'])}")
    unloc = (df["lat"] == "") | (df["lon"] == "")
    if unloc.any() and not drop_unlocated:
        raise ValueError(f"{path}: rows without coordinates: "
                         f"{', '.join(df.loc[unloc, 'point_id'])}")
    n_unlocated = int(unloc.sum())
    df = df[~unloc].copy()
    if df["point_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated point_id")
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    out = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]),
                           crs="EPSG:4326")
    out.attrs["n_unlocated"] = n_unlocated
    return out


def assign_quartiere(points: gpd.GeoDataFrame, polys: gpd.GeoDataFrame,
                     id_col: str = "quartiere_id") -> gpd.GeoDataFrame:
    """Add the quartiere id of each point (NaN if outside every quartiere)."""
    j = gpd.sjoin(points.to_crs(polys.crs), polys[[id_col, "geometry"]],
                  how="left", predicate="intersects")
    j = j[~j.index.duplicated()]
    out = points.copy()
    out[id_col] = j[id_col].values
    return out


def by_quartiere(points: gpd.GeoDataFrame, polys: gpd.GeoDataFrame, city_id: str,
                 col: str = "n_food_aid_points", id_col: str = "quartiere_id") -> pd.DataFrame:
    """Number of points per quartiere, plus a city row (all points, also those that
    fall outside every quartiere polygon)."""
    n = points.groupby(id_col).size()
    out = pd.DataFrame({id_col: polys[id_col].astype(str)})
    out[col] = out[id_col].map(n).fillna(0).astype(int)
    city = pd.DataFrame({id_col: [city_id], col: [int(len(points))]})
    return pd.concat([out, city], ignore_index=True)


def section_distance(G, sec: gpd.GeoDataFrame, points: gpd.GeoDataFrame, acfg,
                     id_col: str = "zone_id", far_m: float | None = None
                     ) -> pd.Series | pd.DataFrame:
    """Population-weighted mean walking distance (m, censored at the cutoff) from each
    census section to the nearest point, on the same network and origins as the
    fresh-food analysis. With ``far_m``, a DataFrame with that distance (``d``) and the
    share of the section's residents whose own walk is above ``far_m`` (``far``)."""
    from pfpl import access

    H = access.simple_walk_graph(G)
    nodes = access.nodes_gdf(H, crs=acfg.crs_metric)
    origins = access.build_origins(sec.to_crs(acfg.crs_metric), nodes, acfg.origin_method,
                                   id_col)
    pts = points.to_crs(acfg.crs_metric)
    src = pts.join(access.snap(pts.geometry, nodes))[["node", "snap_m"]]
    dist = access.nearest_distance(H, src, acfg.cutoff_m)
    d = (origins["node"].map(dist).astype(float) + origins["snap_m"]).fillna(acfg.cutoff_m)
    mean = (d.clip(upper=acfg.cutoff_m) * origins["w"]).groupby(origins[id_col]).sum()
    if far_m is None:
        return mean
    far = ((d > far_m) * origins["w"]).groupby(origins[id_col]).sum()
    return pd.DataFrame({"d": mean, "far": far})


def distance_by_quartiere(sec: pd.DataFrame, dist: pd.Series | pd.DataFrame,
                          zone_field: str, far_m: float, min_population: int, city_id: str,
                          id_col: str = "zone_id") -> pd.DataFrame:
    """Per quartiere (and city): population-weighted mean walk to the nearest food-aid
    point (``dist_aid_m``) and share of residents beyond ``far_m`` (``share_far_aid``).

    ``dist`` is either the Series of section mean walks, and the share counts residents
    of sections with at least ``min_population`` people whose mean walk is above
    ``far_m``; or the DataFrame of ``section_distance(..., far_m=...)``, and the share
    counts residents whose own walk is above ``far_m``."""
    df = pd.DataFrame(sec.drop(columns="geometry", errors="ignore")).copy()
    df[id_col] = df[id_col].astype(str)
    df[zone_field] = df[zone_field].astype(str)
    df = df.set_index(id_col)
    if isinstance(dist, pd.DataFrame):
        df["d"] = dist["d"].reindex(df.index)
        df = df[df["d"].notna()]
        far = dist["far"].reindex(df.index).fillna(0.0)
    else:
        df["d"] = dist.reindex(df.index)
        df = df[df["d"].notna()]
        pop = df["pop_total"].fillna(0)
        far = ((df["d"] > far_m) & (pop >= min_population)).astype(float)

    def summ(g: pd.DataFrame) -> dict:
        p = g["pop_total"].fillna(0)
        tot = float(p.sum())
        return {"dist_aid_m": float((g["d"] * p).sum() / tot) if tot else float("nan"),
                "share_far_aid": float((p * far.loc[g.index]).sum() / tot) if tot
                else float("nan")}

    rows = [{"quartiere_id": z, **summ(g)} for z, g in df.groupby(zone_field)]
    rows.append({"quartiere_id": city_id, **summ(df)})
    return pd.DataFrame(rows)


def popup_records(points: gpd.GeoDataFrame) -> list[dict]:
    """Fields shown on the map, one dict per point."""
    cols = ["point_id", "kind", "name", "operator", "service", "schedule", "address",
            "lat", "lon", "location_method", "source_title", "source_url", "source_note",
            "quartiere_id"]
    df = pd.DataFrame(points.drop(columns="geometry"))
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols].astype(object).where(df[cols].notna(), "")
    df["lat"] = df["lat"].astype(float).round(5)
    df["lon"] = df["lon"].astype(float).round(5)
    df["source_url"] = df["source_url"].str.split()
    return df.to_dict(orient="records")


def street_length_at(points: gpd.GeoDataFrame, G, crs: str, max_snap_m: float = 40
                     ) -> pd.Series:
    """Length (m, both directions counted once) of the named street nearest to each
    point, from the walking network. A point placed "at street level" by a geocoder
    sits somewhere on that street, so the street length bounds the position error."""
    from shapely.geometry import LineString

    by_name: dict[str, float] = {}
    recs = []
    for u, v, d in G.edges(data=True):
        names = d.get("name")
        if not names:
            continue
        for n in (names if isinstance(names, list) else [names]):
            by_name[n] = by_name.get(n, 0.0) + float(d.get("length", 0)) / 2
        geom = d.get("geometry") or LineString([(G.nodes[u]["x"], G.nodes[u]["y"]),
                                                (G.nodes[v]["x"], G.nodes[v]["y"])])
        recs.append({"name": names if isinstance(names, str) else names[0], "geometry": geom})
    edges = gpd.GeoDataFrame(recs, crs=crs)
    pts = points.to_crs(crs)
    j = gpd.sjoin_nearest(pts[["geometry"]], edges, how="left", max_distance=max_snap_m)
    j = j[~j.index.duplicated()]
    return j["name"].map(by_name).reindex(points.index)


def drop_long_street_points(points: gpd.GeoDataFrame, G, crs: str, max_len_m: float
                            ) -> tuple[gpd.GeoDataFrame, int]:
    """Leave out points located only at street level on a street longer than
    ``max_len_m``: their position could be off by more than the distances measured."""
    street = points["location_method"].eq("nominatim_street")
    length = street_length_at(points, G, crs)
    bad = street & (length > max_len_m)
    return points[~bad].copy(), int(bad.sum())
