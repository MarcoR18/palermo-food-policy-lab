#!/usr/bin/env python
"""Walking access to food in Palermo: section and quartiere indicators, food deserts, maps.

    # offline demo on a synthetic grid city (no downloads needed)
    python scripts/run_accessibility.py --demo

    # real run, after the download/prepare scripts
    python scripts/run_accessibility.py

Inputs (defaults):
    data/raw/osm/palermo_walk_network.graphml     scripts/download_walk_network.py
    data/raw/osm/palermo_food_retail_osm.gpkg     scripts/download_osm_food_retail.py
    data/processed/sections_population.gpkg       scripts/prepare_istat_sections.py
    data/processed/zone_crosswalk.csv             (optional) same script with --zones

Outputs (data/processed/access/, or data/processed/access_demo/ with --demo):
    sections_access.gpkg / .csv    indicators per census section
    quartieri_access.csv / .gpkg   population-weighted indicators per quartiere
    qa_report.json                 graph/snap QA, city summary, threshold sensitivity, detour index
    maps/*.png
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

from pfpl import access, maps, synthetic  # noqa: E402

OSM = ROOT / "data" / "raw" / "osm"
PROC = ROOT / "data" / "processed"


def load_inputs(a):
    if a.demo:
        sec = synthetic.sections()
        return (synthetic.grid_graph(), sec, synthetic.outlets(),
                synthetic.crosswalk_exact(sec))
    from pfpl.network import load_walk_network

    for p in (a.graph, a.outlets, a.sections):
        if not p.exists():
            sys.exit(f"missing input {p}; see the docstring for the script that creates it")
    cw = pd.read_csv(a.crosswalk, dtype={"sez_id": str}) if a.crosswalk.exists() else None
    return (load_walk_network(a.graph), gpd.read_file(a.sections),
            gpd.read_file(a.outlets, layer="food_retail"), cw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="synthetic grid city, no downloads")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--graph", type=Path, default=OSM / "palermo_walk_network.graphml")
    ap.add_argument("--outlets", type=Path, default=OSM / "palermo_food_retail_osm.gpkg")
    ap.add_argument("--sections", type=Path, default=PROC / "sections_population.gpkg")
    ap.add_argument("--crosswalk", type=Path, default=PROC / "zone_crosswalk.csv")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-maps", action="store_true")
    a = ap.parse_args()

    cfg = access.AccessConfig.from_yaml(a.config)
    out = a.out or PROC / ("access_demo" if a.demo else "access")
    out.mkdir(parents=True, exist_ok=True)

    G, sections, outlets, cw = load_inputs(a)
    sections["zone_id"] = sections["zone_id"].astype(str)
    sec, origins, qa = access.compute_section_access(G, sections, outlets, cfg)
    sec.to_file(out / "sections_access.gpkg", layer="sections", driver="GPKG")
    pd.DataFrame(sec.drop(columns="geometry")).to_csv(out / "sections_access.csv", index=False)

    report = {"synthetic_demo": a.demo, "qa": qa, "city": access.city_summary(sec, cfg),
              "detour_index": {t: access.detour_index(G, origins, outlets, cfg, t)
                               for t in cfg.targets}}

    q = None
    if cw is not None:
        q = access.aggregate_zones(sec, cw, cfg)
        q.to_csv(out / "quartieri_access.csv", index=False)
        geo = sec.merge(cw.rename(columns={"sez_id": "zone_id"})[["zone_id", "quartiere_id"]],
                        on="zone_id")[["quartiere_id", "geometry"]].dissolve("quartiere_id")
        q = geo.reset_index().merge(q, on="quartiere_id")
        q.to_file(out / "quartieri_access.gpkg", layer="quartieri", driver="GPKG")
        report["crosswalk"] = {"sections_unmatched": int((~sec.zone_id.isin(cw.sez_id)).sum())}

    (out / "qa_report.json").write_text(json.dumps(report, indent=2, default=float),
                                        encoding="utf-8")

    if not a.no_maps:
        md = out / "maps"
        note = "SYNTHETIC DEMO DATA, not Palermo" if a.demo else ""
        fresh = access.select_outlets(outlets, cfg.targets[cfg.desert_target])
        maps.distance_classes(sec, cfg.desert_target, md / "distance_healthy_fresh.png", fresh,
                              note=note)
        maps.distance_classes(sec, "any_food", md / "distance_any_food.png", outlets,
                              label="food outlet", note=note)
        maps.food_deserts(sec, md / "food_deserts.png", note=note)
        if q is not None:
            maps.zone_share(q, f"share_pop_within_1000_{cfg.desert_target}",
                            md / "quartieri_within_1km_fresh.png",
                            "Residents within 1 km walk of fresh food",
                            label_col="quartiere_name" if "quartiere_name" in q else None,
                            note=note)

    c = report["city"]
    print(json.dumps({k: c[k] for k in ("pop_total", "mean_dist_healthy_fresh_m",
                                        "share_pop_low_access", "n_food_desert_sections")},
                     indent=2, default=float))
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
