"""Build the census-section population layer from ISTAT open data.

Inputs (download for region Sicilia, see docs/data_sources.md):
* ``basi territoriali`` shapefile of census sections;
* the census-section variables CSV of the same year.

Raw column names come from ``config/istat_variable_map.yaml``; fill the TODO
entries from the official *tracciato record* before running.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml

SCHEMA_INT_FIELDS = ["pop_total", "pop_male", "pop_female", "pop_age_0_14", "pop_age_15_64",
                     "pop_age_65_plus", "pop_age_75_plus", "pop_foreign", "households",
                     "occupied_dwellings"]


def load_variable_map(path: str | Path, year: str) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))[str(year)]
    todo = [k for k, v in cfg["fields"].items()
            if v == "TODO" or (isinstance(v, list) and "TODO" in v)]
    if "TODO" in str(cfg.get("id_field")) or "pop_total" in todo:
        raise ValueError(f"config for {year}: id_field/pop_total still TODO; "
                         "fill them from the ISTAT tracciato record")
    cfg["fields"] = {k: v for k, v in cfg["fields"].items() if k not in todo}
    cfg["todo"] = todo
    return cfg


def read_istat_csv(path: str | Path) -> pd.DataFrame:
    """ISTAT CSVs are usually ';'-separated and latin-1; sniff both."""
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def build_sections(shp_path: str | Path, vars_path: str | Path, var_map: dict[str, Any],
                   year: int, pro_com_t: str = "082053", pro_com_field: str = "PRO_COM_T",
                   crs_metric: str = "EPSG:32633",
                   source_dataset: str = "ISTAT basi territoriali e variabili censuarie"
                   ) -> gpd.GeoDataFrame:
    """Join geometries and variables, map to schema fields, keep one municipality."""
    idf = var_map["id_field"]
    geo = gpd.read_file(shp_path)
    if pro_com_field in geo:
        geo = geo[geo[pro_com_field].astype(str).str.zfill(6) == pro_com_t]
    geo = geo[[idf, "geometry"]].copy()
    geo[idf] = geo[idf].astype(str)

    raw = read_istat_csv(vars_path)
    raw[idf] = raw[idf].astype(str)
    out = pd.DataFrame({"zone_id": raw[idf]})
    for field, cols in var_map["fields"].items():
        cols = cols if isinstance(cols, list) else [cols]
        missing = [c for c in cols if c not in raw]
        if missing:
            raise KeyError(f"{field}: columns {missing} not in {vars_path}")
        out[field] = raw[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)

    gdf = geo.rename(columns={idf: "zone_id"}).merge(out, on="zone_id", how="left")
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].to_crs(crs_metric)
    gdf["zone_level"] = "sezione"
    gdf["zone_name"] = pd.NA
    gdf["pro_com_t"] = pro_com_t
    gdf["ref_year"] = int(year)
    gdf["section_type"] = "ordinary"
    gdf["pop_total"] = gdf["pop_total"].fillna(0)
    gdf["area_km2"] = gdf.geometry.area / 1e6
    gdf["pop_density_km2"] = gdf["pop_total"] / gdf["area_km2"].where(gdf["area_km2"] > 0)
    gdf["source_dataset"] = source_dataset
    for f in SCHEMA_INT_FIELDS:
        if f in gdf:
            gdf[f] = gdf[f].round().astype("Int64")
    return gdf


def to_schema_table(gdf: gpd.GeoDataFrame, schema_fields: list[str]) -> pd.DataFrame:
    """Drop geometry and order/complete columns as in the population schema."""
    df = pd.DataFrame(gdf.drop(columns="geometry"))
    for f in schema_fields:
        if f not in df:
            df[f] = pd.NA
    return df[schema_fields]
