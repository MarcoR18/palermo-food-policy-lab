#!/usr/bin/env python
"""Download Overture Maps Places for Palermo (bounding box of the OSM municipal boundary).

    pip install overturemaps
    python scripts/download_overture_places.py

Needs the OSM boundary from scripts/download_osm_food_retail.py. Writes
data/raw/overture/palermo_places_overture.parquet (all places inside the municipality)
and a .meta.json with the Overture release and the date. Overture Places is published under
CDLA Permissive 2.0 / Apache 2.0 depending on the source (attribution: Overture Maps
Foundation and the listed sources); the file is git-ignored and not redistributed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # noqa: E402

from pfpl import overture  # noqa: E402

OUT = ROOT / "data" / "raw" / "overture"


def run(args: list[str]) -> str:
    r = subprocess.run([sys.executable, "-m", "overturemaps", *args], capture_output=True,
                       text=True)
    if r.returncode:
        sys.exit(f"overturemaps {' '.join(args)} failed:\n{r.stderr[-2000:]}\n"
                 "Is it installed? Run: pip install overturemaps")
    return r.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "overture.yaml")
    ap.add_argument("--boundary", type=Path,
                    default=ROOT / "data" / "raw" / "osm" / "palermo_food_retail_osm.gpkg")
    ap.add_argument("--out", type=Path, default=OUT / "palermo_places_overture.parquet")
    a = ap.parse_args()
    cfg = overture.OvertureConfig.from_yaml(a.config)
    if not a.boundary.exists():
        sys.exit(f"missing {a.boundary}; run scripts/download_osm_food_retail.py first")
    boundary = gpd.read_file(a.boundary, layer="boundary").to_crs("EPSG:4326")
    x0, y0, x1, y1 = boundary.total_bounds
    b = cfg.buffer_deg
    bbox = f"{x0 - b:.5f},{y0 - b:.5f},{x1 + b:.5f},{y1 + b:.5f}"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".bbox.parquet")
    release = ""
    try:
        release = run(["releases", "latest"]).splitlines()[-1]
    except SystemExit:
        pass
    print(f"downloading Overture places in {bbox} (release {release or 'latest'}) ...")
    run(["download", f"--bbox={bbox}", "-f", "geoparquet", "--type=place", "-o", str(tmp)])
    raw = gpd.read_parquet(tmp)
    inside = raw[raw.within(boundary.union_all())].copy()
    inside.to_parquet(a.out)
    tmp.unlink()
    meta = {"source": "Overture Maps Foundation - Places theme",
            "license": "CDLA Permissive 2.0 / Apache 2.0 depending on the source",
            "release": release, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "bbox": bbox, "n_bbox": int(len(raw)), "n_inside_municipality": int(len(inside)),
            "columns": list(map(str, raw.columns))}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("release", "n_bbox", "n_inside_municipality")},
                     indent=2))
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
