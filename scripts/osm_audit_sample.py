#!/usr/bin/env python
"""Draw the sample of census sections for the OSM completeness audit and build the check kit.

    # offline demo on the synthetic grid city (no downloads needed)
    python scripts/osm_audit_sample.py --demo

    # real run, after scripts/run_accessibility.py
    python scripts/osm_audit_sample.py

Inputs (defaults):
    data/processed/access/sections_access.gpkg    scripts/run_accessibility.py
    data/raw/osm/palermo_food_retail_osm.gpkg     scripts/download_osm_food_retail.py
    config/osm_audit.yaml                         sample size, seed, radius, categories

Outputs (data/processed/osm_audit/, or osm_audit_demo/ with --demo):
    osm_audit_sheet.xlsx    the sheet to fill in (Istruzioni / Sezioni / Negozi_OSM)
    osm_audit_map.html      map with the audit circles and the OSM outlets (open in a browser)
    audit_sample.csv        the sample (ids, strata, design weights, OSM counts)
    sample_meta.json        seed, sizes, inputs

The sheet is never overwritten once it exists (it may already hold your answers):
pass --force only if you really want a fresh one.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402

from pfpl import access, osm_audit, synthetic  # noqa: E402

PROC = ROOT / "data" / "processed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="synthetic grid city, no downloads")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "osm_audit.yaml")
    ap.add_argument("--access-config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--sections", type=Path, default=PROC / "access" / "sections_access.gpkg")
    ap.add_argument("--outlets", type=Path,
                    default=ROOT / "data" / "raw" / "osm" / "palermo_food_retail_osm.gpkg")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    a = ap.parse_args()

    cfg = osm_audit.AuditConfig.from_yaml(a.config)
    acfg = access.AccessConfig.from_yaml(a.access_config)
    out = a.out or PROC / ("osm_audit_demo" if a.demo else "osm_audit")
    sheet = out / "osm_audit_sheet.xlsx"
    if sheet.exists() and not a.force:
        sys.exit(f"{sheet} already exists (it may contain your answers). "
                 "Use --force to overwrite it, or --out to write elsewhere.")

    if a.demo:
        outlets = synthetic.outlets()
        sec, _, _ = access.compute_section_access(synthetic.grid_graph(), synthetic.sections(),
                                                  outlets, acfg)
        cfg.n_random, cfg.n_desert, cfg.min_spacing_m = 6, 2, 300.0
    else:
        for p in (a.sections, a.outlets):
            if not p.exists():
                sys.exit(f"missing input {p}; see the docstring for the script that creates it")
        sec = gpd.read_file(a.sections)
        outlets = gpd.read_file(a.outlets, layer="food_retail")
    sec["zone_id"] = sec["zone_id"].astype(str)

    sample = osm_audit.sample_sections(sec, cfg, acfg.crs_metric)
    sample, hits = osm_audit.build_kit(sample, outlets, cfg, acfg.crs_metric)
    osm_audit.write_sheet(sheet, sample, hits, cfg)
    osm_audit.write_map_html(out / "osm_audit_map.html", sample, hits, cfg)
    keep = [c for c in sample.columns if c not in ("geometry", "section_geometry")]
    pd.DataFrame(sample[keep]).to_csv(out / "audit_sample.csv", index=False)

    meta = {
        "created": date.today().isoformat(), "synthetic_demo": a.demo, "seed": cfg.seed,
        "radius_m": cfg.radius_m, "min_spacing_m": cfg.min_spacing_m,
        "sections_input": str(a.sections) if not a.demo else "synthetic",
        "n_by_sample_stratum": sample.groupby(["sample", "stratum"]).size()
        .rename("n").reset_index().to_dict("records"),
        "osm_outlets_in_circles": int(len(hits)),
        "sections_with_zero_osm_outlets": int((sample["osm_total"] == 0).sum()),
    }
    (out / "sample_meta.json").write_text(json.dumps(meta, indent=2, default=str),
                                          encoding="utf-8")
    print(sample.groupby(["sample", "stratum"]).size().to_string())
    print(f"{len(sample)} sections, {len(hits)} OSM outlets in the audit circles")
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
