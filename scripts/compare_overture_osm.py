#!/usr/bin/env python
"""Compare OSM food outlets with Overture Maps Places and build the manual check kit.

    python scripts/compare_overture_osm.py --demo     # synthetic city, no downloads
    python scripts/compare_overture_osm.py

Inputs (defaults):
    data/raw/osm/palermo_food_retail_osm.gpkg           scripts/download_osm_food_retail.py
    data/raw/overture/palermo_places_overture.parquet   scripts/download_overture_places.py
    data/processed/access/sections_access.gpkg          scripts/run_accessibility.py
    data/processed/osm_audit/audit_sample.csv           scripts/osm_audit_sample.py

Outputs (data/processed/overture_compare/, or overture_compare_demo/):
    category_inventory.csv      Overture categories in Palermo -> food category (CHECK IT)
    summary.json                city totals: matched / OSM-only / Overture-only, by radius
    sections_compare.csv        per census section counts and low-access flag
    overture_food_places.gpkg   classified Overture food places with match info (local)
    overture_check_sheet.xlsx   the sheet for the manual check of ~20 sections
    osm_audit_map.html          map: OSM outlets + Overture-only places in the circles
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from pfpl import access, osm_audit, overture, synthetic  # noqa: E402

PROC = ROOT / "data" / "processed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "overture.yaml")
    ap.add_argument("--audit-config", type=Path, default=ROOT / "config" / "osm_audit.yaml")
    ap.add_argument("--access-config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--osm", type=Path,
                    default=ROOT / "data" / "raw" / "osm" / "palermo_food_retail_osm.gpkg")
    ap.add_argument("--overture", type=Path,
                    default=ROOT / "data" / "raw" / "overture" / "palermo_places_overture.parquet")
    ap.add_argument("--sections", type=Path, default=PROC / "access" / "sections_access.gpkg")
    ap.add_argument("--audit-sample", type=Path, default=PROC / "osm_audit" / "audit_sample.csv")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite an existing check sheet")
    ap.add_argument("--keep-sheet", action="store_true",
                    help="update the comparison but leave the check sheet and map as they are")
    a = ap.parse_args()

    cfg = overture.OvertureConfig.from_yaml(a.config)
    acfg = access.AccessConfig.from_yaml(a.access_config)
    aud = osm_audit.AuditConfig.from_yaml(a.audit_config)
    tags = yaml.safe_load((ROOT / "config" / "osm_food_tags.yaml").read_text(encoding="utf-8"))
    healthy = tags["healthy_fresh_categories"]
    out = a.out or PROC / ("overture_compare_demo" if a.demo else "overture_compare")
    sheet = out / "overture_check_sheet.xlsx"
    if sheet.exists() and not (a.force or a.keep_sheet):
        sys.exit(f"{sheet} already exists (it may contain your answers); use --force to "
                 "overwrite it or --out to write elsewhere")
    out.mkdir(parents=True, exist_ok=True)

    if a.demo:
        osm = synthetic.outlets()
        raw = overture.flatten(synthetic.overture_places())
        sec, _, _ = access.compute_section_access(synthetic.grid_graph(), synthetic.sections(),
                                                  osm, acfg)
        aud.n_random, aud.n_desert, aud.min_spacing_m = 6, 2, 300.0
        smp = osm_audit.sample_sections(sec, aud)
        smp = pd.DataFrame(smp.drop(columns=["geometry", "section_geometry"]))
        cfg.per_stratum, cfg.n_desert = 1, 1
    else:
        for p in (a.osm, a.overture, a.sections, a.audit_sample):
            if not p.exists():
                sys.exit(f"missing input {p}; see the docstring for the script that creates it")
        osm = gpd.read_file(a.osm, layer="food_retail")
        raw = overture.load_places(a.overture)
        sec = gpd.read_file(a.sections)
        smp = pd.read_csv(a.audit_sample, dtype={"zone_id": str})
    sec["zone_id"] = sec["zone_id"].astype(str)

    places = overture.classify_places(raw, cfg, healthy)
    inv = overture.category_inventory(places, cfg)
    inv.to_csv(out / "category_inventory.csv", index=False)
    food = overture.food_places(places)
    m, d = overture.match(osm, food, cfg.match_radius_m, cfg.same_category,
                         cfg.match_groups)
    food["matched"], food["match_dist_m"] = m.notna(), d
    food["matched_osm_index"] = m
    food["band"] = overture.assign_band(food["confidence"], cfg.bands)
    food.drop(columns=["matched_osm_index"]).to_file(out / "overture_food_places.gpkg",
                                                     layer="places", driver="GPKG")

    summary = {"synthetic_demo": a.demo, "match_radius_m": cfg.match_radius_m,
               "overture_places_in_municipality": int(len(places)),
               "overture_food_places_open": int(len(food)),
               "overture_food_places_closed": int((places["category"].notna()
                                                   & places["closed"]).sum()),
               "inventory_rows_to_check": int(inv["check"].sum()),
               **overture.city_overlap(osm, food, cfg)}

    sc = overture.section_counts(sec, osm.assign(healthy_fresh=osm["healthy_fresh"].astype(bool)),
                                 food)
    keep = ["zone_id", "pop_total", "dist_healthy_fresh_m", "low_access", "food_desert"]
    sc = pd.DataFrame(sec[[c for c in keep if c in sec]]).merge(sc, on="zone_id", how="left")
    sc.to_csv(out / "sections_compare.csv", index=False)
    la = sc["low_access"].fillna(0).astype(bool)
    hit = la & (sc["overture_only_fresh"] > 0)
    summary["low_access_sections"] = int(la.sum())
    summary["low_access_sections_with_overture_only_fresh"] = int(hit.sum())
    summary["pop_in_those_sections"] = float(sc.loc[hit, "pop_total"].sum())

    # ---- manual check kit
    if a.keep_sheet and sheet.exists():
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int),
                                          encoding="utf-8")
        n = overture.refresh_pin_links(sheet, food)
        print(f"comparison updated, check sheet kept (exact-point links refreshed on {n} "
              f"rows): {sheet}")
        return 0
    chk = overture.check_sample(smp, cfg, aud.seed)
    chk.to_csv(out / "check_sample.csv", index=False)
    only = food[~food["matched"]]
    hits = overture.places_in_circles(chk, only, aud.radius_m)
    osm_hits = osm_audit.outlets_in_circles(
        gpd.GeoDataFrame(chk, geometry=gpd.points_from_xy(chk["lon"], chk["lat"]),
                         crs="EPSG:4326").to_crs(acfg.crs_metric), osm, aud.radius_m)
    labels = {c: aud.label(c) for c in aud.cats}
    overture.write_check_sheet(sheet, chk, hits, osm_hits.groupby("audit_id").size(), labels,
                               aud.radius_m)
    kit = gpd.GeoDataFrame(chk, geometry=gpd.points_from_xy(chk["lon"], chk["lat"]),
                           crs="EPSG:4326").to_crs(acfg.crs_metric)
    kit["osm_total"] = kit["audit_id"].map(osm_hits.groupby("audit_id").size()).fillna(0)
    poly = sec.set_index("zone_id").to_crs(acfg.crs_metric).geometry
    kit["section_geometry"] = gpd.GeoSeries(kit["zone_id"].map(poly), crs=acfg.crs_metric)
    osm_audit.write_map_html(out / "osm_audit_map.html", kit, osm_hits, aud, extra=hits)
    summary["check_sections"] = int(len(chk))
    summary["check_places_to_verify"] = int(len(hits))

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int),
                                      encoding="utf-8")
    r = summary["by_radius"][str(int(cfg.match_radius_m))]
    print(f"OSM food outlets: {summary['osm_total']}, Overture food places (open): "
          f"{summary['overture_food_places_open']}")
    print(f"within {int(cfg.match_radius_m)} m: matched {r['matched']}, OSM only "
          f"{r['osm_only']}, Overture only {r['overture_only']}")
    for rad, v in summary["by_radius"].items():
        print(f"  radius {rad:>3} m: matched {v['matched']}, Overture only {v['overture_only']}")
    print(f"low-access sections: {summary['low_access_sections']}, of which with an "
          f"Overture-only fresh-food place inside: "
          f"{summary['low_access_sections_with_overture_only_fresh']}")
    print(f"Overture categories to review: {summary['inventory_rows_to_check']} "
          f"(see category_inventory.csv, column 'check')")
    print(f"check kit: {len(chk)} sections, {len(hits)} places to verify -> {sheet}")
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
