#!/usr/bin/env python
"""Build the census-section population layer (and optionally the quartieri crosswalk).

    # defaults: --shp data/raw/istat/R19_21  --vars data/raw/istat/Dati_regionali_2021
    python scripts/prepare_istat_sections.py

    python scripts/prepare_istat_sections.py \
        --shp  data/raw/istat/R19_21 \
        --vars data/raw/istat/Dati_regionali_2021/R19_indicatori_2021_sezioni.csv --year 2021

    # + crosswalk to quartieri (Comune di Palermo open data)
    python scripts/prepare_istat_sections.py --shp ... --vars ... --year 2021 \
        --zones data/external/quartieri.geojson --zone-id <ID field> --zone-name <NAME field>

Outputs (data/processed/):
    sections_population.gpkg     census sections of Palermo with population fields (EPSG:32633)
    population_by_zone.csv       same, as rows of schemas/istat_population_by_zone.schema.json
    zone_crosswalk.csv           section -> zone: from --zones polygons if given, otherwise
                                 from the ISTAT sub-municipal code --istat-zone-field (COM_ASC1)
    istat_join_report.json       join diagnostics (sections matched, population lost)

Fill config/istat_variable_map.yaml from the ISTAT "tracciato record" first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # noqa: E402

from pfpl import istat, zones  # noqa: E402
from pfpl.validate import validate_population  # noqa: E402

SCHEMA = ROOT / "schemas" / "istat_population_by_zone.schema.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shp", type=Path, default=ROOT / "data" / "raw" / "istat" / "R19_21",
                    help="shapefile or folder containing it")
    ap.add_argument("--vars", type=Path,
                    default=ROOT / "data" / "raw" / "istat" / "Dati_regionali_2021",
                    help="variables CSV/XLSX or folder containing it")
    ap.add_argument("--year", default="2021")
    ap.add_argument("--var-map", type=Path, default=ROOT / "config" / "istat_variable_map.yaml")
    ap.add_argument("--pro-com-field", default=None,
                    help="municipality code field in the shapefile (auto-detected)")
    ap.add_argument("--istat-zone-field", default="COM_ASC1",
                    help="ISTAT sub-municipal code used for the crosswalk when --zones is absent")
    ap.add_argument("--zones", type=Path, help="quartieri/circoscrizioni polygons")
    ap.add_argument("--zone-id")
    ap.add_argument("--zone-name")
    ap.add_argument("--crosswalk-method", default="max_overlap",
                    choices=["max_overlap", "centroid"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    a = ap.parse_args()

    vm = istat.load_variable_map(a.var_map, a.year)
    if vm["todo"]:
        print(f"warning: fields still TODO and left empty: {vm['todo']}", file=sys.stderr)
    rep: dict = {}
    sec = istat.build_sections(a.shp, a.vars, vm, int(a.year), pro_com_field=a.pro_com_field,
                               report=rep)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "istat_join_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    sec.to_file(a.out / "sections_population.gpkg", layer="sections", driver="GPKG")

    fields = [f["name"] for f in json.loads(SCHEMA.read_text(encoding="utf-8"))["fields"]]
    csv = a.out / "population_by_zone.csv"
    istat.to_schema_table(sec, fields).to_csv(csv, index=False)
    errs = validate_population(csv, SCHEMA)
    print(f"{len(sec)} sections, population {int(sec['pop_total'].sum()):,}")
    print("validation:", "OK" if not errs else errs)

    if a.zones:
        if not a.zone_id:
            ap.error("--zone-id is required with --zones")
        cw = zones.build_crosswalk(sec, gpd.read_file(a.zones), a.zone_id, a.zone_name,
                                   method=a.crosswalk_method)
        cw.insert(1, "pro_com_t", "082053")
        cw.to_csv(a.out / "zone_crosswalk.csv", index=False)
        low = (cw["overlap_share"] < 0.9).sum()
        print(f"crosswalk: {len(cw)} sections, {low} with overlap_share < 0.9 (check by hand)")
    elif a.istat_zone_field in sec and sec[a.istat_zone_field].notna().any():
        cw = istat.crosswalk_from_field(sec, a.istat_zone_field)
        cw.to_csv(a.out / "zone_crosswalk.csv", index=False)
        print(f"crosswalk from {a.istat_zone_field}: {cw.quartiere_id.nunique()} zones, "
              f"{len(cw)} of {len(sec)} sections assigned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
