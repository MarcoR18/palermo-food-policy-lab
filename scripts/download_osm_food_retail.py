#!/usr/bin/env python
"""Download food retail outlets in Palermo from OpenStreetMap (Overpass API).

Usage
-----
    python scripts/download_osm_food_retail.py
    python scripts/download_osm_food_retail.py --config config/osm_food_tags.yaml \
        --out data/raw/osm --print-query

Outputs (data/raw/osm/):
    palermo_food_retail_osm.gpkg      layers: food_retail (points), boundary (polygon)
    palermo_food_retail_osm.geojson   points only, EPSG:4326
    palermo_boundary_osm.geojson      municipal boundary
    palermo_food_retail_osm.meta.json counts, coverage metrics, OSM timestamp, query
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from pfpl.osm import OsmConfig, build_poi_query, download  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default=ROOT / "config" / "osm_food_tags.yaml", type=Path)
    ap.add_argument("--out", default=ROOT / "data" / "raw" / "osm", type=Path)
    ap.add_argument("--no-clip", action="store_true", help="Do not clip points to the boundary")
    ap.add_argument("--print-query", action="store_true", help="Print the Overpass query and exit")
    ap.add_argument("--endpoint", help="Overpass URL to try first, e.g. "
                    "https://overpass.private.coffee/api/interpreter (others stay as fallback)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = OsmConfig.from_yaml(args.config).with_endpoint(args.endpoint)

    if args.print_query:
        print(build_poi_query(cfg))
        return 0

    meta = download(cfg, args.out, clip=not args.no_clip)
    summary = {k: meta[k] for k in ("n_pois_final", "counts_by_category",
                                    "share_with_name", "share_with_opening_hours",
                                    "osm_base_timestamp")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
