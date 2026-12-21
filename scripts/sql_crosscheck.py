#!/usr/bin/env python
"""Recompute the dashboard's quartiere counts in DuckDB spatial SQL and compare.

    python scripts/sql_crosscheck.py           # real data, a few seconds
    python scripts/sql_crosscheck.py --demo    # synthetic city, offline

Same inputs as scripts/build_dashboard_data.py except the walking network (distances
stay in Python: DuckDB spatial has no network routing). The queries are in src/pfpl/sql/.
Compares the SQL table with (1) the geopandas functions run on the same inputs, value by
value, and (2) the published data/processed/dashboard/quartieri.csv when it exists (four
decimals there). The first run downloads the DuckDB spatial extension once.

Outputs in data/processed/sql_crosscheck/: quartieri_sql.csv, comparison.csv and
palermo.duckdb (the tables, to query them directly, e.g. with the duckdb CLI).
Exit code 1 if SQL and geopandas disagree.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402

from pfpl import access, dashboard, food_aid, overture, schools, spatial_sql, synthetic  # noqa: E402

PROC = ROOT / "data" / "processed"
OSM = ROOT / "data" / "raw" / "osm"


def load_demo():
    s = synthetic.sections()
    cw = synthetic.crosswalk_exact(s)
    s["Q"] = s["zone_id"].map(dict(zip(cw.sez_id, cw.quartiere_id)))
    osm = synthetic.outlets()
    return s, "Q", {"fresh_osm": osm[osm["healthy_fresh"]]}, {}


def load_real(a, qcfg, acfg):
    ovt_path = PROC / "overture_compare" / "overture_food_places.gpkg"
    for p in (a.sections, a.osm, ovt_path, a.food_aid, a.food_aid_opt):
        if not p.exists():
            sys.exit(f"missing input {p}; see scripts/build_dashboard_data.py")
    sec = gpd.read_file(a.sections)
    sec["zone_id"] = sec["zone_id"].astype(str)
    osm = gpd.read_file(a.osm, layer="food_retail")
    ocfg = overture.OvertureConfig.from_yaml(a.overture_config)
    spec = next(f for f in ocfg.filters if f["name"] == qcfg["fresh_food"]["overture_filter"])
    ovt = gpd.read_file(ovt_path, layer="places")
    ovt["matched"] = ovt["matched"].astype(bool)
    ovt["healthy_fresh"] = ovt["healthy_fresh"].fillna(False).astype(bool)
    ovt = ovt[overture.filter_mask(ovt, spec)]
    layers = {
        "fresh_osm": access.select_outlets(osm, acfg.targets[acfg.desert_target]),
        "fresh_overture_only": ovt[~ovt["matched"] & ovt["healthy_fresh"]],
        "aid_parcels": food_aid.load_points(a.food_aid_opt, drop_unlocated=True),
        "aid_meals": food_aid.load_points(a.food_aid),
    }
    if a.schools.exists():
        geo = pd.read_csv(a.schools, dtype={"codice_scuola": str})
        layers["schools"] = schools.locate(schools.school_table(a.mim), geo)
    else:
        print(f"no {a.schools}: canteen columns skipped")
    snap = {"schools": float(qcfg.get("schools", {}).get("max_snap_m", 0))}
    return sec, qcfg["zone_field"], layers, snap


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="synthetic city, no downloads")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "quartieri.yaml")
    ap.add_argument("--access-config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--overture-config", type=Path, default=ROOT / "config" / "overture.yaml")
    ap.add_argument("--sections", type=Path, default=PROC / "access" / "sections_access.gpkg")
    ap.add_argument("--osm", type=Path, default=OSM / "palermo_food_retail_osm.gpkg")
    ap.add_argument("--mim", type=Path, default=ROOT / "data" / "raw" / "mim")
    ap.add_argument("--schools", type=Path, default=PROC / "schools" / "schools_geocoded.csv")
    ap.add_argument("--food-aid", type=Path, default=ROOT / "config" / "food_aid_points.csv")
    ap.add_argument("--food-aid-opt", type=Path,
                    default=ROOT / "config" / "food_aid_opt_palermo.csv")
    ap.add_argument("--published", type=Path, default=PROC / "dashboard" / "quartieri.csv")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    acfg = access.AccessConfig.from_yaml(a.access_config)
    out = a.out or PROC / ("sql_crosscheck_demo" if a.demo else "sql_crosscheck")
    out.mkdir(parents=True, exist_ok=True)
    sec, zf, layers, snap = (load_demo() if a.demo
                             else load_real(a, dashboard.load_config(a.config), acfg))
    print(", ".join(f"{k}: {len(v)}" for k, v in layers.items()))

    db = out / "palermo.duckdb"
    db.unlink(missing_ok=True)
    con = spatial_sql.connect(str(db))
    t0 = time.perf_counter()
    sql = spatial_sql.quartiere_table(sec, zf, acfg.crs_metric, layers, snap, con=con)
    t_sql = time.perf_counter() - t0
    t0 = time.perf_counter()
    ref, polys = spatial_sql.reference_table(sec, zf, acfg.crs_metric, layers, snap)
    t_gpd = time.perf_counter() - t0
    print(f"SQL {t_sql:.1f} s, geopandas {t_gpd:.1f} s")

    q = spatial_sql.polygons(con, acfg.crs_metric).set_index("quartiere_id")
    p = polys.set_index("quartiere_id")
    sym = max(q.loc[i].geometry.symmetric_difference(p.loc[i].geometry).area for i in p.index)
    print(f"{len(q)} quartieri; largest polygon difference SQL vs geopandas: {sym:.2f} m2")

    cmp = spatial_sql.compare(sql, ref).assign(reference="geopandas, same run")
    if a.published.exists() and not a.demo:
        pub = pd.read_csv(a.published, dtype={"quartiere_id": str})
        cmp = pd.concat([cmp, spatial_sql.compare(sql, pub, atol=5e-5)
                         .assign(reference=f"published {a.published.name} (4 decimals)")],
                        ignore_index=True)
    sql.to_csv(out / "quartieri_sql.csv", index=False, float_format="%.6f")
    cmp.to_csv(out / "comparison.csv", index=False)
    con.close()

    with pd.option_context("display.width", 120, "display.max_rows", 100):
        print(cmp.to_string(index=False))
    bad = cmp[(cmp["reference"] == "geopandas, same run") & (cmp["rows_different"] > 0)]
    n_pub = int(cmp.loc[cmp["reference"] != "geopandas, same run", "rows_different"].sum())
    print(f"\n{len(cmp)} column checks; differences vs geopandas: "
          f"{int(bad['rows_different'].sum())}, vs published table: {n_pub}")
    print(f"outputs in {out}")
    return 1 if len(bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
