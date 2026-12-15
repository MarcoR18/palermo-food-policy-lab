#!/usr/bin/env python
"""Read the filled Overture check sheet: reliability of Overture-only places, corrected OSM
completeness and the effect on the low-access share.

    python scripts/overture_check_results.py                 # fast
    python scripts/overture_check_results.py --sensitivity   # + re-run low access (graph)
    python scripts/overture_check_results.py --demo --sensitivity

Only sections marked "controllata = sì" are used. Output: overture_check_results.json
(aggregate counts and rates only) next to the sheet.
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

from pfpl import access, overture, synthetic  # noqa: E402

PROC = ROOT / "data" / "processed"
OSM = ROOT / "data" / "raw" / "osm"


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "overture.yaml")
    ap.add_argument("--access-config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--graph", type=Path, default=OSM / "palermo_walk_network.graphml")
    ap.add_argument("--sections", type=Path, default=PROC / "access" / "sections_access.gpkg")
    ap.add_argument("--osm", type=Path, default=OSM / "palermo_food_retail_osm.gpkg")
    a = ap.parse_args()
    cfg = overture.OvertureConfig.from_yaml(a.config)
    acfg = access.AccessConfig.from_yaml(a.access_config)
    d = a.dir or PROC / ("overture_compare_demo" if a.demo else "overture_compare")
    sheet = d / "overture_check_sheet.xlsx"
    if not sheet.exists():
        sys.exit(f"missing {sheet}; run scripts/compare_overture_osm.py first")

    food = gpd.read_file(d / "overture_food_places.gpkg", layer="places")
    food["ovt_id"] = food["ovt_id"].astype(str)
    food["matched"] = food["matched"].astype(bool)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    checked, secs, warn = overture.read_check_sheet(sheet)
    for w in warn:
        print("WARNING", w)
    checked = checked.merge(food[["ovt_id", "band", "category", "healthy_fresh"]],
                            on="ovt_id", how="inner")  # places no longer food are dropped
    checked["healthy_fresh"] = checked["healthy_fresh"].fillna(False).astype(bool)
    n_done = int(secs["done"].sum())
    print(f"sections done: {n_done} of {len(secs)}, places checked: {len(checked)}")
    if not len(checked):
        sys.exit("no checked places yet")

    rel, draws = overture.reliability(checked, cfg, seed=1)
    p_all = rel["by_band"]["all"]["share_real_food_shop"]
    p_band = {b: v["share_real_food_shop"] for b, v in rel["by_band"].items()
              if b not in ("all", "healthy_fresh")}
    print("\nOverture-only places that are real open food shops:")
    for b, v in rel["by_band"].items():
        print(f"  {b:14s} n={v['n']:3d}  {pct(v['share_real_food_shop'])}  "
              f"95% CI [{pct(v['ci'][0])},{pct(v['ci'][1])}]  right category "
              f"{pct(v['share_right_category'])}")

    only = food[~food["matched"]]
    osm = gpd.read_file(a.osm, layer="food_retail") if not a.demo else synthetic.outlets()
    osm["healthy_fresh"] = osm["healthy_fresh"].astype(bool)
    corr = {"all_categories": overture.corrected_recall(
        len(osm), only["band"].value_counts().to_dict(), p_band, p_all)}
    corr["healthy_fresh"] = overture.corrected_recall(
        int(osm["healthy_fresh"].sum()),
        only[only["healthy_fresh"]]["band"].value_counts().to_dict(), p_band, p_all)
    for c, g in only.groupby("category"):
        corr[c] = overture.corrected_recall(int((osm["category"] == c).sum()),
                                            g["band"].value_counts().to_dict(), p_band, p_all)
    print("\nOSM completeness (upper bound: shops missing from both sources not counted):")
    for k, v in corr.items():
        print(f"  {k:22s} OSM {v['osm']:4d}  + real Overture-only "
              f"{v['estimated_real_overture_only']:7.1f}  ->  {pct(v['recall_upper_bound'])}")

    mb = secs.loc[secs["done"], "missing_both"]
    report = {"date": date.today().isoformat(), "synthetic_demo": a.demo,
              "sections_done": n_done, "sections_planned": int(len(secs)),
              "match_radius_m": summary["match_radius_m"], "reliability": rel,
              "osm_completeness_upper_bound": corr,
              "missing_from_both": {"sections_filled": int(mb.notna().sum()),
                                    "shops_counted": int(mb.fillna(0).sum())},
              "city_overlap": summary["by_radius"], "warnings": warn,
              "method": "Overture-only = Overture food place with no OSM outlet of the same "
                        "category within the match radius; reliability checked by hand on "
                        "a sample of sections (web maps, counts only), bootstrap over sections"}

    if a.sensitivity:
        fresh = only[only["healthy_fresh"]].reset_index(drop=True)
        if a.demo:
            G, s = synthetic.grid_graph(), synthetic.sections()
        else:
            from pfpl.network import load_walk_network
            for p in (a.graph, a.sections):
                if not p.exists():
                    sys.exit(f"missing input {p}")
            G, s = load_walk_network(a.graph), gpd.read_file(a.sections)
        s["zone_id"] = s["zone_id"].astype(str)
        conf = fresh["confidence"].fillna(0).to_numpy()
        masks = {"osm_only": np.zeros(len(fresh), bool),
                 "plus_all_overture_only": np.ones(len(fresh), bool),
                 "plus_conf_ge_0.5": conf >= 0.5, "plus_conf_ge_0.7": conf >= 0.7}
        rng = np.random.default_rng(7)
        for i in range(cfg.draws):
            p = np.array([rng.choice(draws[b]) if b in draws and len(draws[b])
                          else rng.choice(draws["all"]) for b in fresh["band"]])
            masks[f"draw_{i:02d}"] = rng.random(len(fresh)) < p
        res = overture.low_access_with_extra(G, s, osm, fresh, acfg, masks)
        dr = res[res["scenario"].str.startswith("draw_")]["share_pop_low_access"]
        fixed = res[~res["scenario"].str.startswith("draw_")].set_index("scenario")
        report["sensitivity_low_access"] = {
            **{k: round(float(v), 4) for k, v in fixed["share_pop_low_access"].items()},
            "checked_reliability": {"draws": int(len(dr)), "median": round(float(dr.median()), 4),
                                    "p05": round(float(dr.quantile(0.05)), 4),
                                    "p95": round(float(dr.quantile(0.95)), 4)}}
        print("\nlow-access population share:")
        for k, v in report["sensitivity_low_access"].items():
            print(f"  {k:24s} {v if isinstance(v, dict) else pct(v)}")

    (d / "overture_check_results.json").write_text(json.dumps(report, indent=2, default=int),
                                                   encoding="utf-8")
    print(f"\nresults in {d / 'overture_check_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
