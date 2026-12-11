"""Crosswalk census sections -> sub-municipal zones (quartieri, circoscrizioni)."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd


def build_crosswalk(sections: gpd.GeoDataFrame, zones: gpd.GeoDataFrame, zone_id: str,
                    zone_name: str | None = None, method: str = "max_overlap",
                    crs_metric: str = "EPSG:32633", sez_col: str = "zone_id") -> pd.DataFrame:
    """Assign each section to a zone.

    * ``max_overlap``: the zone with the largest area overlap; ``overlap_share``
      is that share of the section area (1.0 = section fully inside one zone).
      Low values flag boundary mismatches worth checking by hand.
    * ``centroid``: the zone containing the section's representative point.
    """
    s = sections[[sez_col, "geometry"]].to_crs(crs_metric)
    cols = [zone_id] + ([zone_name] if zone_name else [])
    z = zones[cols + ["geometry"]].to_crs(crs_metric)

    if method == "centroid":
        pts = s.set_geometry(s.geometry.representative_point())
        j = gpd.sjoin(pts, z, predicate="within", how="left").drop_duplicates(sez_col)
        out = j[[sez_col] + cols].assign(assignment_method="centroid_in_polygon",
                                         overlap_share=1.0)
    elif method == "max_overlap":
        s = s.assign(_area=s.geometry.area)
        inter = gpd.overlay(s, z, how="intersection", keep_geom_type=True)
        inter["share"] = inter.geometry.area / inter["_area"]
        inter = inter.sort_values("share", ascending=False).drop_duplicates(sez_col)
        out = inter[[sez_col] + cols + ["share"]].rename(columns={"share": "overlap_share"})
        out["assignment_method"] = "max_area_overlap"
        missing = set(s[sez_col]) - set(out[sez_col])
        if missing:
            out = pd.concat([out, pd.DataFrame({sez_col: sorted(missing),
                                                "assignment_method": "unassigned",
                                                "overlap_share": 0.0})], ignore_index=True)
    else:
        raise ValueError(f"unknown method {method!r}")

    out = out.rename(columns={sez_col: "sez_id", zone_id: "quartiere_id"})
    if zone_name:
        out = out.rename(columns={zone_name: "quartiere_name"})
    return out.reset_index(drop=True)
