#!/usr/bin/env python
"""Download the OSM walking network for Palermo (municipal boundary + buffer) with osmnx.

Run download_osm_food_retail.py first: it writes the boundary used here.

    python scripts/download_walk_network.py
    python scripts/download_walk_network.py --buffer-m 2000

Output: data/raw/osm/palermo_walk_network.graphml (+ .meta.json), projected to EPSG:32633.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # noqa: E402

from pfpl.access import AccessConfig  # noqa: E402
from pfpl.network import download_walk_network  # noqa: E402
from pfpl.osm import OsmConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boundary", type=Path,
                    default=ROOT / "data" / "raw" / "osm" / "palermo_boundary_osm.geojson")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "access.yaml")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "raw" / "osm" / "palermo_walk_network.graphml")
    ap.add_argument("--buffer-m", type=float, default=None)
    ap.add_argument("--osm-config", type=Path, default=ROOT / "config" / "osm_food_tags.yaml",
                    help="read the Overpass endpoint list from here")
    ap.add_argument("--endpoint", help="Overpass URL to try first (others stay as fallback)")
    a = ap.parse_args()

    cfg = AccessConfig.from_yaml(a.config)
    endpoints = OsmConfig.from_yaml(a.osm_config).with_endpoint(a.endpoint).endpoints
    meta = download_walk_network(gpd.read_file(a.boundary), a.out, cfg.crs_metric,
                                 a.buffer_m if a.buffer_m is not None else cfg.network_buffer_m,
                                 cfg.network_type, endpoints=endpoints)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
