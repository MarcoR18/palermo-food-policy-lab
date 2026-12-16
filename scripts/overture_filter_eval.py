#!/usr/bin/env python
"""Do fixed filters (confidence threshold, source) make Overture-only places more reliable,
and how do they change the low-access share?

    python scripts/overture_filter_eval.py                 # precision table only
    python scripts/overture_filter_eval.py --sensitivity   # + low-access share (graph)

Uses the filled check sheet (sections marked "controllata = sì") and the filters in
config/overture.yaml. The filters are measured on the same places used to describe them:
read the precision of filters added after a first look as optimistic. Output:
overture_filter_results.json next to the sheet (aggregate counts and rates only).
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
    return "  n/a" if x is None else f"{100 * x:3.0f}%"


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
    if not cfg.filters:
        sys.exit("no filters in the config")
    d = a.dir or PROC / ("overture_compare_demo" if a.demo else "overture_compare")
    sheet = d / "overture_check_sheet.xlsx"
    if not sheet.exists():
        sys.exit(f"missing {sheet}; run scripts/compare_overture_osm.py first")

    food = gpd.read_file(d / "overture_food_places.gpkg", layer="places")
    food["ovt_id"] = food["ovt_id"].astype(str)
    food["matched"] = food["matched"].astype(bool)
    food["healthy_fresh"] = food["healthy_fresh"].fillna(False).astype(bool)
    checked, _, warn = overture.read_check_sheet(sheet)
    for w in warn:
        print("WARNING", w)
    checked = checked.merge(food[["ovt_id", "confidence", "sources", "healthy_fresh"]],
                            on="ovt_id", how="inner")
    if not len(checked):
        sys.exit("no checked places yet")
    rows, draws = overture.filter_precision(checked, cfg, seed=1)

    only = food[~food["matched"]].reset_index(drop=True)
    for r, spec in zip(rows, cfg.filters):
        k = overture.filter_mask(only, spec)
        r["city_overture_only_kept"] = int(k.sum())
        r["city_overture_only_fresh_kept"] = int((k & only["healthy_fresh"]).sum())

    print(f"checked places decided: {rows[0]['n_kept']} "
          f"(real {rows[0]['real_kept']}), city Overture-only: {len(only)}\n")
    print(f"{'filter':34s} {'kept':>4s} {'real':>4s} {'prec':>5s} {'Wilson 95%':>12s} "
          f"{'sections 95%':>13s} {'real kept':>9s} {'fresh':>7s} {'city kept':>9s}")
    for r in rows:
        w, b = r["ci_wilson"], r["ci_bootstrap_sections"]
        print(f"{r['filter']:34s} {r['n_kept']:4d} {r['real_kept']:4d} {pct(r['precision'])} "
              f"{pct(w[0])}-{pct(w[1])} {pct(b[0])}-{pct(b[1])}   "
              f"{pct(r['kept_real_share'])}   "
              f"{r['healthy_fresh_real_kept']:2d}/{r['healthy_fresh_kept']:2d}   "
              f"{r['city_overture_only_kept']:6d}")

    report = {"date": date.today().isoformat(), "synthetic_demo": a.demo, "filters": rows,
              "config": cfg.filters, "warnings": warn,
              "method": "precision = real open food shops / kept among checked Overture-only "
                        "places ('incerto' left out); Wilson CI treats rows as independent, "
                        "bootstrap CI resamples sections; filters measured on the same rows "
                        "they are described with"}

    if a.sensitivity:
        acfg = access.AccessConfig.from_yaml(a.access_config)
        fresh = only[only["healthy_fresh"]].reset_index(drop=True)
        if a.demo:
            G, s, osm = synthetic.grid_graph(), synthetic.sections(), synthetic.outlets()
        else:
            from pfpl.network import load_walk_network
            for p in (a.graph, a.sections, a.osm):
                if not p.exists():
                    sys.exit(f"missing input {p}")
            G, s = load_walk_network(a.graph), gpd.read_file(a.sections)
            osm = gpd.read_file(a.osm, layer="food_retail")
        s["zone_id"] = s["zone_id"].astype(str)
        rng = np.random.default_rng(7)
        masks = {"osm_only": np.zeros(len(fresh), bool)}
        for spec in cfg.filters:
            k = overture.filter_mask(fresh, spec)
            masks[f"{spec['name']}|all"] = k
            b = draws[spec["name"]]
            for i in range(cfg.draws):
                p = rng.choice(b) if len(b) else 0.0
                masks[f"{spec['name']}|draw_{i:02d}"] = k & (rng.random(len(fresh)) < p)
        print(f"\nlow-access share: {len(masks)} scenarios on the walking network ...")
        res = overture.low_access_with_extra(G, s, osm, fresh, acfg, masks)
        res = res.set_index("scenario")["share_pop_low_access"]
        out = {"osm_only": round(float(res["osm_only"]), 4)}
        print(f"  {'osm_only':34s} {100 * out['osm_only']:.1f}%")
        for spec in cfg.filters:
            n = spec["name"]
            dr = res[[k for k in res.index if k.startswith(f"{n}|draw_")]]
            out[n] = {"all_kept_added": round(float(res[f"{n}|all"]), 4),
                      "precision_weighted": {"draws": int(len(dr)),
                                             "median": round(float(dr.median()), 4),
                                             "p05": round(float(dr.quantile(0.05)), 4),
                                             "p95": round(float(dr.quantile(0.95)), 4)}}
            w = out[n]["precision_weighted"]
            print(f"  {n:34s} all kept {100 * out[n]['all_kept_added']:.1f}%   weighted "
                  f"{100 * w['median']:.1f}% ({100 * w['p05']:.1f}-{100 * w['p95']:.1f}%)")
        report["low_access"] = out
        report["low_access_method"] = (
            "Overture-only healthy/fresh places kept by the filter added to OSM outlets: "
            "'all_kept_added' adds all of them; 'precision_weighted' keeps each with "
            "probability = a bootstrap draw of the filter's precision (all categories)")

    path = d / "overture_filter_results.json"
    path.write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    print(f"\nresults in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
