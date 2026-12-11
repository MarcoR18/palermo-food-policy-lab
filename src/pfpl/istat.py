"""Build the census-section population layer from ISTAT open data.

Inputs (region Sicilia = R19, see docs/data_sources.md):
* ``basi territoriali`` shapefile of census sections, e.g. ``data/raw/istat/R19_21/``;
* the census-section variables of the same year, e.g.
  ``data/raw/istat/Dati_regionali_2021/R19_indicatori_2021_sezioni.csv`` (or .xlsx).

Both arguments may be a file or the folder that contains it. Raw column names
come from ``config/istat_variable_map.yaml`` (checked against the official
*tracciato record*).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml

log = logging.getLogger(__name__)

SCHEMA_INT_FIELDS = ["pop_total", "pop_male", "pop_female", "pop_age_0_14", "pop_age_15_64",
                     "pop_age_65_plus", "pop_age_75_plus", "pop_foreign", "households",
                     "occupied_dwellings"]
# municipality-code columns seen in ISTAT shapefiles over the years
GEO_PRO_COM_FIELDS = ["PRO_COM_T", "PRO_COM", "PROCOM"]


def load_variable_map(path: str | Path, year: str) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))[str(year)]

    def is_todo(v):
        return v == "TODO" or (isinstance(v, list) and "TODO" in v)

    todo = [k for k, v in cfg["fields"].items() if is_todo(v)]
    if "TODO" in str(cfg.get("id_field")) or "pop_total" in todo:
        raise ValueError(f"config for {year}: id_field/pop_total still TODO; "
                         "fill them from the ISTAT tracciato record")
    cfg["fields"] = {k: v for k, v in cfg["fields"].items() if k not in todo}
    cfg.setdefault("extra_fields", {})
    cfg.setdefault("zone_fields", [])
    cfg["todo"] = todo
    return cfg


def find_file(path: str | Path, suffixes: tuple[str, ...],
              exclude: tuple[str, ...] = ("tracciato", "legenda", "readme", "metadat"),
              prefer: tuple[str, ...] = ()) -> Path:
    """Return ``path`` if it is a file, else the matching file inside the folder.

    Files whose name contains an ``exclude`` word (case-insensitive: record
    layouts, legends) are skipped. With several candidates, those whose name
    contains a ``prefer`` word win; suffixes are tried in order (csv before xlsx).
    """
    p = Path(path)
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(p)
    for suf in suffixes:
        hits = sorted(q for q in p.rglob(f"*{suf}")
                      if not q.name.startswith("~$")
                      and not any(w in q.name.lower() for w in exclude))
        if len(hits) > 1 and prefer:
            preferred = [h for h in hits if any(w in h.name.lower() for w in prefer)]
            hits = preferred or hits
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"several {suf} files in {p}: {[h.name for h in hits]}; "
                             "pass the file path explicitly")
    raise FileNotFoundError(f"no {suffixes} file in {p}")


def read_istat_table(path: str | Path) -> pd.DataFrame:
    """Read an ISTAT CSV (';' or ',', utf-8 or latin-1) or Excel file as strings."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            import openpyxl  # noqa: F401
        except ImportError as err:
            raise ImportError("reading .xlsx needs openpyxl: run "
                              "`pip install -r requirements.txt`") from err
        return pd.read_excel(path, dtype=str)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


read_istat_csv = read_istat_table  # backwards-compatible name


def norm_code(s: pd.Series) -> pd.Series:
    """Codes may arrive as '082053', '82053', 82053.0 or '8.2053E+04': compare as integers."""
    num = pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce")
    out = num.round().astype("Int64").astype(str)
    return out.where(num.notna(), s.astype(str).str.strip())


def build_sections(shp_path: str | Path, vars_path: str | Path, var_map: dict[str, Any],
                   year: int, pro_com_t: str = "082053", pro_com_field: str | None = None,
                   crs_metric: str = "EPSG:32633",
                   source_dataset: str = "ISTAT basi territoriali e variabili censuarie",
                   report: dict | None = None) -> gpd.GeoDataFrame:
    """Join geometries and variables, map to schema fields, keep one municipality.

    ``report`` (optional dict) is filled with join diagnostics.
    """
    idf = var_map["id_field"]
    shp_path = find_file(shp_path, (".shp", ".gpkg"))
    vars_path = find_file(vars_path, (".csv", ".xlsx", ".txt"),
                          prefer=("indicatori", "sezioni"))
    log.info("geometry: %s | variables: %s", shp_path, vars_path)
    target = str(int(pro_com_t))

    raw = read_istat_table(vars_path)
    raw.columns = [c.strip() for c in raw.columns]
    if idf not in raw:
        raise KeyError(f"{idf} not in {vars_path.name}; columns: {list(raw.columns)[:15]}...")
    vpc = var_map.get("pro_com_field")
    if vpc and vpc in raw:
        raw = raw[norm_code(raw[vpc]) == target]
    if raw.empty:
        raise ValueError(f"no rows for municipality {pro_com_t} in {vars_path.name}")

    out = pd.DataFrame({"zone_id": norm_code(raw[idf])})
    for field, cols in {**var_map["fields"], **var_map.get("extra_fields", {})}.items():
        cols = cols if isinstance(cols, list) else [cols]
        missing = [c for c in cols if c not in raw]
        if missing:
            raise KeyError(f"{field}: columns {missing} not in {vars_path.name}")
        out[field] = raw[cols].apply(
            lambda c: pd.to_numeric(c.str.replace(",", "."), errors="coerce")
        ).sum(axis=1, min_count=1).to_numpy()
    for zf in var_map.get("zone_fields", []):
        if zf in raw:
            out[zf] = raw[zf].str.strip().replace({"": pd.NA}).to_numpy()

    geo = gpd.read_file(shp_path)
    if idf not in geo:
        raise KeyError(f"{idf} not in {shp_path.name}; columns: {list(geo.columns)}")
    gpc = pro_com_field or next((f for f in GEO_PRO_COM_FIELDS if f in geo), None)
    if gpc:
        geo = geo[norm_code(geo[gpc]) == target]
    geo = geo[[idf, "geometry"]].assign(zone_id=lambda d: norm_code(d[idf]))[["zone_id",
                                                                             "geometry"]]
    if geo["zone_id"].duplicated().any():  # multipart sections split into rows
        geo = geo.dissolve("zone_id").reset_index()

    gdf = geo.merge(out, on="zone_id", how="inner")
    if report is not None:
        no_geo = out[~out.zone_id.isin(geo.zone_id)]
        report.update({
            "vars_file": str(vars_path), "geometry_file": str(shp_path),
            "geometry_pro_com_field": gpc,
            "sections_in_variables": int(len(out)), "sections_in_geometry": int(len(geo)),
            "sections_joined": int(len(gdf)),
            "variables_without_geometry": int(len(no_geo)),
            "pop_without_geometry": float(no_geo["pop_total"].fillna(0).sum()),
            "geometry_without_variables": int((~geo.zone_id.isin(out.zone_id)).sum()),
        })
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
    for f in SCHEMA_INT_FIELDS + list(var_map.get("extra_fields", {})):
        if f in gdf:
            gdf[f] = gdf[f].round().astype("Int64")
    if "pop_9_plus_low_edu" in gdf and "pop_9_plus" in gdf:
        gdf["share_low_edu"] = gdf["pop_9_plus_low_edu"] / gdf["pop_9_plus"].where(
            gdf["pop_9_plus"] > 0)
    return gdf


def to_schema_table(gdf: gpd.GeoDataFrame, schema_fields: list[str]) -> pd.DataFrame:
    """Drop geometry and order/complete columns as in the population schema."""
    df = pd.DataFrame(gdf.drop(columns="geometry"))
    for f in schema_fields:
        if f not in df:
            df[f] = pd.NA
    return df[schema_fields]


def crosswalk_from_field(sections: pd.DataFrame, field: str) -> pd.DataFrame:
    """Section -> zone crosswalk from an ISTAT sub-municipal code (e.g. COM_ASC1)."""
    df = sections[["zone_id", field]].dropna()
    return pd.DataFrame({"sez_id": df["zone_id"], "pro_com_t": "082053",
                         "quartiere_id": df[field].astype(str),
                         "quartiere_name": field + " " + df[field].astype(str),
                         "assignment_method": f"istat_{field.lower()}",
                         "overlap_share": 1.0})
