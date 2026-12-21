#!/usr/bin/env python
"""Quartiere tables for the dashboard (fresh-food access, school canteens, food aid).

    python scripts/build_dashboard_data.py           # real data, about 15 s per scenario
    python scripts/build_dashboard_data.py --demo    # synthetic city, offline

Inputs: the walking network, OSM outlets, sections_access.gpkg (run_accessibility.py),
Overture food places and the filled check sheet (compare_overture_osm.py).
Outputs in data/processed/dashboard/: quartieri.geojson, quartieri.csv, meta.json.
Then: python scripts/build_dashboard.py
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pfpl import access, dashboard, food_aid, overture, schools, synthetic  # noqa: E402

PROC = ROOT / "data" / "processed"
OSM = ROOT / "data" / "raw" / "osm"


def load(a, zone_field):
    if a.demo:
        s = synthetic.sections()
        cw = synthetic.crosswalk_exact(s)
        s[zone_field] = s["zone_id"].map(dict(zip(cw.sez_id, cw.quartiere_id)))
        ovt = gpd.GeoDataFrame(  # two fresh shops missing from OSM, in the east
            {"matched": [False, False], "healthy_fresh": [True, True]},
            geometry=gpd.points_from_xy([synthetic.X0 + 1700, synthetic.X0 + 1800],
                                        [synthetic.Y0 + 1600, synthetic.Y0 + 200]),
            crs=synthetic.CRS)
        return synthetic.grid_graph(), s, synthetic.outlets(), ovt, np.array([0.5])
    from pfpl.network import load_walk_network

    d = PROC / "overture_compare"
    for p in (a.graph, a.sections, a.osm, d / "overture_food_places.gpkg",
              d / "overture_check_sheet.xlsx"):
        if not p.exists():
            sys.exit(f"missing input {p}; see the docstring")
    ocfg = overture.OvertureConfig.from_yaml(a.overture_config)
    food = gpd.read_file(d / "overture_food_places.gpkg", layer="places")
    food["ovt_id"] = food["ovt_id"].astype(str)
    food["matched"] = food["matched"].astype(bool)
    food["healthy_fresh"] = food["healthy_fresh"].fillna(False).astype(bool)
    checked, _, _ = overture.read_check_sheet(d / "overture_check_sheet.xlsx")
    checked = checked.merge(food[["ovt_id", "confidence", "sources", "healthy_fresh"]],
                            on="ovt_id", how="inner")
    _, draws = overture.filter_precision(checked, ocfg, seed=1)
    spec = next(f for f in ocfg.filters if f["name"] == a.filter_name)
    food = food[overture.filter_mask(food, spec)]
    return (load_walk_network(a.graph), gpd.read_file(a.sections),
            gpd.read_file(a.osm, layer="food_retail"), food, np.asarray(draws[a.filter_name]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="synthetic city, no downloads")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "quartieri.yaml")
    ap.add_argument("--access-config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--overture-config", type=Path, default=ROOT / "config" / "overture.yaml")
    ap.add_argument("--graph", type=Path, default=OSM / "palermo_walk_network.graphml")
    ap.add_argument("--sections", type=Path, default=PROC / "access" / "sections_access.gpkg")
    ap.add_argument("--osm", type=Path, default=OSM / "palermo_food_retail_osm.gpkg")
    ap.add_argument("--mim", type=Path, default=ROOT / "data" / "raw" / "mim")
    ap.add_argument("--schools", type=Path,
                    default=PROC / "schools" / "schools_geocoded.csv",
                    help="from scripts/geocode_schools.py; the canteen theme is skipped "
                         "if missing")
    ap.add_argument("--food-aid", type=Path, default=ROOT / "config" / "food_aid_points.csv",
                    help="hand list of food-aid points from public documents")
    ap.add_argument("--food-aid-opt", type=Path,
                    default=ROOT / "config" / "food_aid_opt_palermo.csv",
                    help="Ministry of Labour list of EU food-aid distribution sites")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    qcfg = dashboard.load_config(a.config)
    acfg = access.AccessConfig.from_yaml(a.access_config)
    ff = qcfg["fresh_food"]
    a.filter_name = ff["overture_filter"]
    zf = qcfg["zone_field"]
    out = a.out or PROC / ("dashboard_demo" if a.demo else "dashboard")
    out.mkdir(parents=True, exist_ok=True)

    G, sec, osm, ovt, prec_draws = load(a, zf)
    sec["zone_id"] = sec["zone_id"].astype(str)
    names = qcfg["quartieri"] if not a.demo else {"Q01": "West", "Q02": "East"}

    only = ovt[~ovt["matched"] & ovt["healthy_fresh"]].reset_index(drop=True)
    rng = np.random.default_rng(ff["seed"])
    masks = {"osm_only": np.zeros(len(only), bool), "all": np.ones(len(only), bool)}
    for i in range(ff["draws"]):
        p = rng.choice(prec_draws) if len(prec_draws) else 0.0
        masks[f"draw_{i:02d}"] = rng.random(len(only)) < p
    print(f"{len(only)} Overture-only fresh places, {len(masks)} scenarios ...")
    dist = overture.section_distances_with_extra(G, sec, osm, only, acfg, masks,
                                                 far_m=acfg.low_access_m)

    polys = dashboard.quartieri_polygons(sec, zf, names, acfg.crs_metric)
    fresh_osm = access.select_outlets(osm, acfg.targets[acfg.desert_target])
    precision = float(np.median(prec_draws)) if len(prec_draws) else 0.0
    table = dashboard.fresh_food_by_quartiere(
        sec, dist, zf, acfg.low_access_m, acfg.min_population,
        dashboard.count_points(polys, fresh_osm), dashboard.count_points(polys, only),
        precision)
    table.insert(1, "quartiere_name",
                 table["quartiere_id"].map(names).fillna("Palermo" if not a.demo else "City"))

    themes, canteen_meta = ["fresh"], None
    if not a.demo and a.schools.exists():
        geo = pd.read_csv(a.schools, dtype={"codice_scuola": str})
        pts = schools.locate(schools.school_table(a.mim), geo)
        snap = float(qcfg.get("schools", {}).get("max_snap_m", 0))
        table = table.merge(schools.by_quartiere(pts, polys, dashboard.CITY_ID, snap),
                            on="quartiere_id", how="left")
        prim = pts[pts["level"] == "primaria"]
        canteen_meta = {
            "year": "2024/25", "n_schools": int(len(pts)),
            "precision": pts["precision"].value_counts().to_dict(),
            "pupils_primary": int(prim["pupils_primary"].sum()),
            "pupils_primary_located": int(prim.loc[prim["precision"] != "none",
                                                   "pupils_primary"].sum()),
            "pupils_primary_canteen_unknown": int(prim.loc[prim["canteen_space"].isna(),
                                                           "pupils_primary"].sum()),
        }
        themes.append("canteens")
        print(f"canteens: {len(pts)} schools, located {canteen_meta['precision']}")
        qid = schools.assign_quartiere(pts, polys, snap)
        out_q = pts[pts["precision"].ne("none") & pts["codice_scuola"].map(qid).isna()]
        canteen_meta["pupils_primary_in_quartieri"] = int(
            prim.loc[prim["codice_scuola"].map(qid).notna(), "pupils_primary"].sum())
        canteen_meta["n_located_outside"] = int(len(out_q))
        print(f"located more than {snap:.0f} m outside every quartiere: {len(out_q)} schools, "
              f"{int(out_q['pupils_primary'].fillna(0).sum())} primary pupils: "
              + ", ".join(f"{r.codice_scuola} ({r.precision})" for r in out_q.itertuples()))

    aid_meta = None
    if not a.demo and a.food_aid.exists() and a.food_aid_opt.exists():
        opt = food_aid.load_points(a.food_aid_opt, drop_unlocated=True)
        n_unloc = opt.attrs["n_unlocated"]
        strict, n_long = food_aid.drop_long_street_points(opt, G, acfg.crs_metric,
                                                          qcfg["food_aid"]["max_street_m"])
        opt = food_aid.assign_quartiere(opt, polys)
        hand = food_aid.assign_quartiere(food_aid.load_points(a.food_aid), polys)
        allpts = pd.concat([opt, hand], ignore_index=True)
        aid = food_aid.distance_by_quartiere(
            sec, food_aid.section_distance(G, sec, allpts, acfg, far_m=acfg.low_access_m),
            zf, acfg.low_access_m, acfg.min_population, dashboard.CITY_ID)
        aid_strict = food_aid.distance_by_quartiere(
            sec, food_aid.section_distance(G, sec, pd.concat([strict, hand], ignore_index=True),
                                           acfg, far_m=acfg.low_access_m),
            zf, acfg.low_access_m, acfg.min_population, dashboard.CITY_ID)
        aid = aid.merge(aid_strict.rename(columns={"dist_aid_m": "dist_aid_strict_m",
                                                   "share_far_aid": "share_far_aid_strict"}),
                        on="quartiere_id")
        for pts, col in ((opt, "n_aid_parcels"), (hand, "n_aid_meals")):
            aid = aid.merge(food_aid.by_quartiere(pts, polys, dashboard.CITY_ID, col),
                            on="quartiere_id", how="left")
        table = table.merge(aid, on="quartiere_id", how="left")
        table["aid_per_10k"] = (table["n_aid_parcels"] + table["n_aid_meals"]) / \
            table["pop_total"] * 10000
        aid_meta = {
            "n_parcels": int(len(opt)), "n_parcels_listed": int(len(opt) + n_unloc),
            "n_parcels_not_found": n_unloc, "n_parcels_long_street": n_long,
            "max_street_m": qcfg["food_aid"]["max_street_m"],
            "n_meals": int(len(hand)),
            "parcels_precision": opt["location_method"].value_counts().to_dict(),
            "points": food_aid.popup_records(allpts),
        }
        themes.append("aid")
        c = aid.set_index("quartiere_id").loc[dashboard.CITY_ID]
        print(f"food aid: {len(opt)} FEAD sites ({n_long} on long streets) + {len(hand)} "
              f"other points; mean walk {c.dist_aid_m:.0f} m (strict {c.dist_aid_strict_m:.0f}),"
              f" {100 * c.share_far_aid:.1f}% beyond {acfg.low_access_m:.0f} m "
              f"(strict {100 * c.share_far_aid_strict:.1f}%)")

    table.to_csv(out / "quartieri.csv", index=False, float_format="%.4f")
    gj = dashboard.to_geojson(polys, table[table.quartiere_id != dashboard.CITY_ID])
    (out / "quartieri.geojson").write_text(json.dumps(gj, ensure_ascii=False),
                                           encoding="utf-8")
    meta = {
        "date": date.today().isoformat(), "synthetic_demo": a.demo,
        "zone_field": zf, "overture_filter": a.filter_name, "draws": ff["draws"],
        "precision_median": round(precision, 3),
        "low_access_m": acfg.low_access_m, "min_population": acfg.min_population,
        "n_fresh_osm": int(len(fresh_osm)), "n_fresh_overture_only": int(len(only)),
        "themes": themes, "canteens": canteen_meta, "food_aid": aid_meta,
        "method": "Low access = share of residents whose own walk (residents spread "
                  "evenly over the street nodes of their census section) to the nearest "
                  f"healthy/fresh outlet is above {acfg.low_access_m:.0f} m. Central "
                  "value: mean of draws keeping each Overture-only fresh place with the "
                  "precision measured in the manual check; band: 5th-95th percentile; "
                  "bounds: OSM only and OSM + all Overture-only places.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    c = table.set_index("quartiere_id").loc[dashboard.CITY_ID]
    print(f"city low access {100 * c.low_access:.1f}% ({100 * c.low_access_p05:.1f}-"
          f"{100 * c.low_access_p95:.1f}%), OSM only {100 * c.low_access_osm_only:.1f}%")
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
