#!/usr/bin/env python
"""Locate the EU food-aid distribution sites of Palermo with Nominatim (OpenStreetMap).

    python scripts/geocode_food_aid.py            # only rows without coordinates
    python scripts/geocode_food_aid.py --all      # every row again (about 10 minutes)

Input and output: config/food_aid_opt_palermo.csv. Its rows are the Comune di Palermo
operating sites in the Ministry of Labour list of partner organisations (OPT) that
distribute EU food aid, update of February 2024 (published as a PDF on lavoro.gov.it;
212 rows with Regione = Sicilia, Provincia = Palermo, Comune = Palermo).
Each address is cleaned (abbreviations, "c/o", "snc"), searched with its house number,
then by street alone; only results inside the Comune di Palermo are kept. Precision:
nominatim_house if the result has a house number, else nominatim_street.
Results are cached in data/raw/food_aid/geocode_cache.json.
Nominatim usage policy: max 1 request/s, identified client; results (c) OpenStreetMap (ODbL).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "open-data-research-script/0.1 (food-aid sites, low volume)"}
PREFIX = [(r"^p\.?zza\b", "Piazza"), (r"^v\.?le\b", "Viale"), (r"^c\.?so\b", "Corso"),
          (r"^v\.?lo\b", "Vicolo"), (r"^c/da\b", "Contrada"), (r"\bG\.ppe\b", "Giuseppe"),
          (r"\bVolont\.", "Volontari")]


def clean(address: str) -> tuple[str, str]:
    """Return (street, house number) from a free-text address."""
    s = re.sub(r"\s+", " ", address).strip()
    s = re.sub(r"\bc/o\b.*$", "", s, flags=re.I)
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\bsnc\b", "", s, flags=re.I)
    s = re.sub(r"\bn\.\s*|\bn\s+(?=\d)", " ", s, flags=re.I)
    for pat, rep in PREFIX:
        s = re.sub(pat, rep, s, flags=re.I)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip().rstrip(",")
    m = re.match(r"^(.*?)[, ]+(\d+[\w/\-]*)(?:\s.*)?$", s)
    street = (m.group(1) if m else s).rstrip(",").strip()
    num = re.sub(r"\D", "", re.split(r"[/\-]", m.group(2))[0]) if m else ""
    return street, num


def search(params: dict, cache: dict, pause: float) -> dict | None:
    key = json.dumps(params, sort_keys=True)
    if key in cache:
        return cache[key]
    q = {"format": "jsonv2", "limit": 5, "addressdetails": 1, "countrycodes": "it", **params}
    r = requests.get(URL, params=q, headers=HEADERS, timeout=60)
    r.raise_for_status()
    time.sleep(pause)
    hits = [h for h in r.json()
            if (h["address"].get("city") or h["address"].get("town")) == "Palermo"]
    cache[key] = hits[0] if hits else None
    return cache[key]


def locate(address: str, cache: dict, pause: float) -> dict:
    street, num = clean(address)
    tries = []
    if num:
        tries.append(({"street": f"{num} {street}", "city": "Palermo"}, True))
    tries += [({"street": street, "city": "Palermo"}, False),
              ({"q": f"{street}, Palermo"}, False)]
    for params, with_num in tries:
        hit = search(params, cache, pause)
        if hit:
            house = with_num and bool(hit["address"].get("house_number"))
            return {"lat": round(float(hit["lat"]), 6), "lon": round(float(hit["lon"]), 6),
                    "location_method": "nominatim_house" if house else "nominatim_street",
                    "location_ref": hit["address"].get("road") or hit.get("name", "")}
    return {"lat": None, "lon": None, "location_method": "not_found", "location_ref": ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=ROOT / "config" / "food_aid_opt_palermo.csv")
    ap.add_argument("--all", action="store_true", help="geocode every row again")
    ap.add_argument("--pause", type=float, default=1.1)
    a = ap.parse_args()
    df = pd.read_csv(a.csv, dtype=str).fillna("")
    cache_path = ROOT / "data" / "raw" / "food_aid" / "geocode_cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = df.index if a.all else df.index[df["lat"] == ""]
    print(f"{len(todo)} of {len(df)} rows to locate")
    try:
        for n, i in enumerate(todo, 1):
            for k, v in locate(df.at[i, "address"], cache, a.pause).items():
                df.at[i, k] = "" if v is None else str(v)
            if n % 20 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    finally:
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    df.to_csv(a.csv, index=False)
    print(df["location_method"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
