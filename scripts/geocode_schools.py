#!/usr/bin/env python
"""Geocode Palermo's state primary and pre-primary schools with Nominatim (OpenStreetMap).

    python scripts/geocode_schools.py            # about 1 request per second, ~5 minutes

Input: data/raw/mim/ (scripts/download_school_data.py). Each school is placed at the
address of its building(s) in the MIM building registry, or at the school's own address
when it has no building record. Addresses are cleaned (abbreviations, numbers stuck to
the street name), then searched with the house number; if that fails, the street alone
is searched and the result is marked precision = "street".
Results are cached in data/raw/mim/geocode_cache.json, so a rerun only asks for new
addresses. Output: data/processed/schools/schools_geocoded.csv.
Nominatim usage policy: max 1 request/s, identified client; results © OpenStreetMap (ODbL).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402

from pfpl import schools  # noqa: E402

MIM = ROOT / "data" / "raw" / "mim"
URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "open-data-research-script/0.1 (school geocoding, low volume)"}
VIEWBOX = "13.22,38.25,13.45,38.04"   # Palermo municipality, lon/lat


def search(street: str, cache: dict, pause: float) -> dict | None:
    if street in cache:
        return cache[street]
    params = {"street": street, "city": "Palermo", "country": "Italia", "format": "jsonv2",
              "limit": 1, "addressdetails": 1, "viewbox": VIEWBOX, "bounded": 1}
    r = requests.get(URL, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    time.sleep(pause)
    hits = r.json()
    cache[street] = hits[0] if hits else None
    return cache[street]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mim", type=Path, default=MIM)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "processed" / "schools" / "schools_geocoded.csv")
    ap.add_argument("--pause", type=float, default=1.1, help="seconds between requests")
    a = ap.parse_args()

    addr = schools.school_addresses(a.mim)
    cache_path = a.mim / "geocode_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = sorted(set(addr["street_query"]) | set(addr["street_only"]))
    print(f"{len(addr)} addresses for {addr.codice_scuola.nunique()} schools, "
          f"{sum(q not in cache for q in todo)} new queries")
    rows = []
    try:
        for i, r in enumerate(addr.itertuples(index=False), 1):
            hit, precision = None, "none"
            if r.street_query:
                hit = search(r.street_query, cache, a.pause)
                precision = "house" if hit else "none"
            if not hit and r.street_only:
                hit = search(r.street_only, cache, a.pause)
                precision = "street" if hit else "none"
            rows.append({**r._asdict(), "precision": precision,
                         "lat": float(hit["lat"]) if hit else None,
                         "lon": float(hit["lon"]) if hit else None,
                         "osm_type": hit.get("type") if hit else None,
                         "has_house_number": bool(hit and hit.get("address", {})
                                                  .get("house_number"))})
            if i % 25 == 0:
                print(f"  {i}/{len(addr)}", flush=True)
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    finally:
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    import pandas as pd

    out = pd.DataFrame(rows)
    out.loc[(out.precision == "house") & ~out.has_house_number, "precision"] = "street"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out["precision"].value_counts().to_string())
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
