"""Food-aid points ("known points"): a hand list from public documents.

No open dataset of food-aid points exists for Palermo, and OpenStreetMap has no
food bank or soup kitchen tagged in the municipality (query of 2026-12-17). The list
in config/food_aid_points.csv therefore holds only points named, with address, in a
public document; each row carries its source. It is a floor, not a census: the
diocesan Caritas reports 113 aid centres and 72 parishes distributing EU food aid,
without addresses.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

REQUIRED = ["point_id", "name", "service", "address", "lat", "lon",
            "location_method", "source_url"]


def load_points(path: str | Path) -> gpd.GeoDataFrame:
    """Read the hand list; fail loudly on a row without coordinates or source."""
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    bad = df[(df["lat"] == "") | (df["lon"] == "") | (df["source_url"] == "")]
    if len(bad):
        raise ValueError(f"{path}: rows without coordinates or source: "
                         f"{', '.join(bad['point_id'])}")
    if df["point_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated point_id")
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]),
                            crs="EPSG:4326")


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
                 id_col: str = "quartiere_id") -> pd.DataFrame:
    """Number of known points per quartiere, plus a city row."""
    n = points.groupby(id_col).size()
    out = pd.DataFrame({id_col: polys[id_col].astype(str)})
    out["n_food_aid_points"] = out[id_col].map(n).fillna(0).astype(int)
    city = pd.DataFrame({id_col: [city_id], "n_food_aid_points": [int(len(points))]})
    return pd.concat([out, city], ignore_index=True)


def popup_records(points: gpd.GeoDataFrame) -> list[dict]:
    """Fields shown on the map, one dict per point."""
    cols = ["point_id", "name", "service", "schedule", "address", "lat", "lon",
            "location_method", "source_title", "source_url", "source_note",
            "quartiere_id"]
    df = pd.DataFrame(points.drop(columns="geometry"))
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols].astype(object).where(df[cols].notna(), "")
    df["source_url"] = df["source_url"].str.split()
    return df.to_dict(orient="records")
