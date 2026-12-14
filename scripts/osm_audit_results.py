#!/usr/bin/env python
"""Read the filled audit sheet: OSM completeness per category and effect on low access.

    python scripts/osm_audit_results.py                 # completeness only (fast)
    python scripts/osm_audit_results.py --sensitivity   # + re-run low access (needs the graph)
    python scripts/osm_audit_results.py --demo --sensitivity

Only sections marked "controllata = sì" are used, so it can be run while the audit is in
progress. Outputs (next to the sheet):
    audit_results.json    aggregate counts and rates only (safe to publish)
    audit_sections.csv    per-section counts (local working file)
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
import yaml  # noqa: E402

from pfpl import access, osm_audit, synthetic  # noqa: E402

PROC = ROOT / "data" / "processed"
OSM = ROOT / "data" / "raw" / "osm"


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dir", type=Path, help="folder with the sheet and audit_sample.csv")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "osm_audit.yaml")
    ap.add_argument("--access-config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--graph", type=Path, default=OSM / "palermo_walk_network.graphml")
    ap.add_argument("--sections", type=Path, default=PROC / "access" / "sections_access.gpkg")
    ap.add_argument("--outlets", type=Path, default=OSM / "palermo_food_retail_osm.gpkg")
    a = ap.parse_args()

    cfg = osm_audit.AuditConfig.from_yaml(a.config)
    acfg = access.AccessConfig.from_yaml(a.access_config)
    d = a.dir or PROC / ("osm_audit_demo" if a.demo else "osm_audit")
    sheet = d / "osm_audit_sheet.xlsx"
    if not sheet.exists():
        sys.exit(f"missing {sheet}; run scripts/osm_audit_sample.py first")
    sample = pd.read_csv(d / "audit_sample.csv", dtype={"zone_id": str})
    tags = yaml.safe_load((ROOT / "config" / "osm_food_tags.yaml").read_text(encoding="utf-8"))
    healthy = tags["healthy_fresh_categories"]

    sec, outl, warn = osm_audit.read_sheet(sheet, cfg)
    for w in warn:
        print("WARNING", w)
    t = osm_audit.section_table(sec, outl, sample, cfg)
    t.to_csv(d / "audit_sections.csv", index=False)
    res, draws = osm_audit.completeness(t, cfg, healthy)
    n_rand = int((sample["sample"] == "random").sum())
    report = {"date": date.today().isoformat(), "synthetic_demo": a.demo,
              "sections_planned": {"random": n_rand, "desert": int(len(sample) - n_rand)},
              "sections_done": int(sec["done"].sum()), "radius_m": cfg.radius_m,
              "method": "recall = OSM outlets confirmed / (confirmed + open outlets missing "
                        "from OSM); precision = confirmed / OSM outlets checked; random "
                        "sample design-weighted by stratum, stratified cluster bootstrap CI",
              "sources_for_check": "manual desk check on web maps and street-level imagery; "
                                   "counts only, no data copied",
              "completeness": res, "warnings": warn}

    print(f"\nsections done: {report['sections_done']} of {len(sample)}")
    for name in ("random", "desert"):
        r = res.get(name, {})
        if not r.get("n_sections"):
            continue
        print(f"\n[{name}] {r['n_sections']} sections")
        print(f"{'category':24s} {'recall':>7s} {'95% CI':>16s} {'precision':>9s}"
              f" {'confirmed':>9s} {'missing':>7s} {'not found':>9s}")
        for g in ["all_categories", "healthy_fresh"] + cfg.cats:
            e = r.get(g)
            if not e:
                continue
            ci = e["recall_ci"]
            cis = "" if ci[0] is None else f"[{pct(ci[0])},{pct(ci[1])}]"
            print(f"{g:24s} {pct(e['recall']):>7s} {cis:>16s} {pct(e['precision']):>9s}"
                  f" {e['osm_confirmed']:9d} {e['missing']:7d} {e['osm_not_found']:9d}")
        if "low_access_sections_audited" in r:
            print(f"low-access sections audited: {r['low_access_sections_audited']}, with a "
                  f"missing fresh-food shop inside the circle: "
                  f"{r['low_access_with_missing_fresh_in_circle']}")

    if a.sensitivity:
        if not len(draws):
            sys.exit("no recall estimate for healthy_fresh on the random sample yet")
        rng = np.random.default_rng(cfg.seed)
        rec = rng.choice(draws, size=cfg.sens_draws, replace=True)
        if a.demo:
            G, s, o = synthetic.grid_graph(), synthetic.sections(), synthetic.outlets()
        else:
            from pfpl.network import load_walk_network
            for p in (a.graph, a.sections, a.outlets):
                if not p.exists():
                    sys.exit(f"missing input {p}")
            G, s = load_walk_network(a.graph), gpd.read_file(a.sections)
            o = gpd.read_file(a.outlets, layer="food_retail")
        s["zone_id"] = s["zone_id"].astype(str)
        base = osm_audit.simulate_low_access(G, s, o, acfg, np.array([1.0]), "population")
        sims = [osm_audit.simulate_low_access(G, s, o, acfg, rec, sc, cfg.near_osm_radius_m,
                                              seed=cfg.seed)
                for sc in ("population", "near_osm")]
        sim = pd.concat(sims, ignore_index=True)
        sim.to_csv(d / "sensitivity_draws.csv", index=False)
        sens = osm_audit.summarise_sensitivity(sim, base["share_pop_low_access"].iloc[0])
        report["sensitivity_low_access"] = sens
        print(f"\nlow-access population share, OSM as is: "
              f"{pct(sens['baseline_share_pop_low_access'])}")
        for sc in ("population", "near_osm"):
            v = sens[sc]
            print(f"  adding missing fresh outlets ({sc:10s}): median {pct(v['median'])}, "
                  f"90% range {pct(v['p05'])} - {pct(v['p95'])} "
                  f"(+{v['median_outlets_added']} outlets)")

    (d / "audit_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nresults in {d / 'audit_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
