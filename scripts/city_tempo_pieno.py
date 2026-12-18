#!/usr/bin/env python
"""Share of state primary pupils in tempo pieno for Palermo, Milano, Torino, Roma and Bari.

    python scripts/city_tempo_pieno.py

Reproduces the 'tempo_pieno' rows of config/city_indicators.csv from the national MIM
files (dati.istruzione.it, IODL 2.0): pupils by school time (ALUTEMPOSCUOLASTA), each
school assigned to its comune by the school registry (SCUANAGRAFESTAT) or, for codes
no longer in the registry, by the building registry (EDIANAGRAFESTA), as for the
Palermo dashboard. Downloads about 30 MB; nothing is written to disk.
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_school_data import HEADERS, latest_csv  # noqa: E402

CITIES = {"G273": "Palermo", "F205": "Milano", "L219": "Torino", "H501": "Roma", "A662": "Bari"}
ISTAT = {"082053": "Palermo", "015146": "Milano", "001272": "Torino", "058091": "Roma",
         "072006": "Bari"}
NAMES = {v.upper(): v for v in CITIES.values()}


def rows(code: str, area: str):
    url = latest_csv(code, area)
    if url is None:
        raise SystemExit(f"{code}: no CSV found in the catalogue")
    text = requests.get(url, headers=HEADERS, timeout=300).content.decode("utf-8-sig")
    print(f"{code}: {url.rsplit('/', 1)[1]}")
    return csv.DictReader(io.StringIO(text))


def city_of_school() -> dict[str, str]:
    city = {r["CODICESCUOLA"]: CITIES[r["CODICECOMUNESCUOLA"]]
            for r in rows("SCUANAGRAFESTAT", "Scuole") if r["CODICECOMUNESCUOLA"] in CITIES}
    for r in rows("EDIANAGRAFESTA", "Edilizia Scolastica"):
        c = ISTAT.get(r["CODICECOMUNE"]) or NAMES.get(r["DESCRIZIONECOMUNE"].upper())
        if c:
            city.setdefault(r["CODICESCUOLA"], c)
    return city


def main() -> int:
    city = city_of_school()
    tot = {c: [0, 0] for c in CITIES.values()}
    for r in rows("ALUTEMPOSCUOLASTA", "Studenti"):
        c = city.get(r["CODICESCUOLA"])
        if c is None or r["ORDINESCUOLA"] != "SCUOLA PRIMARIA":
            continue
        n = int(r["ALUNNIMASCHI"]) + int(r["ALUNNIFEMMINE"])
        tot[c][1] += n
        if r["TEMPOSCUOLA"].upper() == "TEMPO PIENO":
            tot[c][0] += n
    for c, (pieno, pupils) in tot.items():
        print(f"{c:8s} {pieno:>7,} of {pupils:>7,} pupils = {100 * pieno / pupils:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
