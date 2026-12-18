#!/usr/bin/env python
"""Geocode Palermo's state primary and pre-primary schools with Nominatim (OpenStreetMap).

    python scripts/geocode_schools.py            # about 1 request per second, ~5 minutes

Input: data/raw/mim/ (scripts/download_school_data.py). Each school is placed at the
address of its building(s) in the MIM building registry, or at the school's own address
when it has no building record. Addresses are cleaned (abbreviations, numbers stuck to
the street name), then searched with the house number; if that fails, the street alone
is searched and the result is marked precision = "street". If both fail, a last free-form
search drops initials and abbreviations ('Via C. FEDERICO' -> 'Via FEDERICO, Palermo') and
is kept only when the returned road contains that name (precision = "street_name").
Results are cached in data/raw/mim/geocode_cache.json, so a rerun only asks for new
addresses. Output: data/processed/schools/schools_geocoded.csv.
Nominatim usage policy: max 1 request/s, identified client; results © OpenStreetMap (ODbL).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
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


PREFIX = r"^(via|viale|piazza|piazzetta|piazzale|largo|corso|lungomare|passaggio|vicolo)\s+"


def plain(text: str) -> str:
    """Lower case without accents: 'Gesù' -> 'gesu'."""
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def name_key(street: str) -> tuple[str, list[str], list[str]] | None:
    """'Via C. FEDERICO' -> ('via federico', ['federico'], ['c']); None if no name is left.

    Returns the free-form query, the name words the road must contain, and the dropped
    initials, each of which must start another word of the road ('Conte', not 'Re').
    """
    s = plain(street)
    s = re.sub(r"\bz/s ?\d+\b", " ", s)                 # 'Z/S 10' is not a street name
    initials = re.findall(r"\b([a-z])\.", s)
    s = re.sub(r"\b[a-z]{1,2}\.\s*", " ", s)            # initials: C. / G.B. / S.LA
    s = re.sub(r"['?\-]|\bn\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    m = re.match(PREFIX, s)
    rest = s[m.end():] if m else s
    words = [w for w in rest.split()
             if len(w) > 2 and w not in {"del", "dei", "della", "degli", "via"}]
    if not words:
        return None
    return f"{m.group(1) if m else 'via'} {' '.join(words)}", words, initials


def name_matches(label: str, words: list[str], initials: list[str]) -> bool:
    found = re.findall(r"[a-z]+", plain(label))
    if not all(w in found for w in words):
        return False
    others = [w for w in found[1:] if w not in words]
    return all(any(o.startswith(i) for o in others) for i in initials)


def search_name(street: str, cache: dict, pause: float) -> dict | None:
    key = name_key(street)
    if key is None:
        return None
    query, words, initials = key
    ck = f"q:{query}"
    if ck not in cache:
        params = {"q": f"{query}, Palermo", "format": "jsonv2", "limit": 5,
                  "addressdetails": 1, "viewbox": VIEWBOX, "bounded": 1}
        r = requests.get(URL, params=params, headers=HEADERS, timeout=60)
        r.raise_for_status()
        time.sleep(pause)
        cache[ck] = r.json()
    matches = {}
    for hit in cache[ck] or []:
        if hit.get("address", {}).get("city") != "Palermo":
            continue
        label = hit.get("name") or ""   # the street, square or stop the hit is named after
        if name_matches(label, words, initials):
            matches.setdefault(plain(label), hit)
    # two different streets fit the name (e.g. 'Via Emiro ...'): too ambiguous, skip
    return next(iter(matches.values())) if len(matches) == 1 else None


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
            if not hit and r.street_only:
                hit = search_name(r.street_only, cache, a.pause)
                precision = "street_name" if hit else "none"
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
