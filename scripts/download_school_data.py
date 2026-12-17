#!/usr/bin/env python
"""Download the Ministry of Education (MIM) open data on state schools, Palermo rows only.

    python scripts/download_school_data.py

Source: Portale Unico dei Dati della Scuola, dati.istruzione.it/opendata (IODL 2.0).
For each dataset code the script reads the catalogue page, picks the most recent CSV,
streams the national file and keeps only the rows of the municipality of Palermo
(or, for files without a municipality column, the rows of Palermo's schools/buildings).
Writes data/raw/mim/<CODE>.csv and download_meta.json (URLs, years, columns, row counts).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "mim"
BASE = "https://dati.istruzione.it/opendata/opendata/catalogo/elements1/"
HEADERS = {"User-Agent": "palermo-food-policy-lab (open-data research script)"}

# code -> catalogue area. Order matters: the registries come first and give the
# Palermo school / building codes used to filter the files without a municipality column.
DATASETS = [
    ("SCUANAGRAFESTAT", "Scuole"),        # state schools: code, address, level
    ("EDIANAGRAFESTA", "Edilizia Scolastica"),  # buildings: school code <-> building code
    ("EDIAMBFUNZSTA", "Edilizia Scolastica"),   # use of spaces (canteen flag) per building
    ("ALUCORSOINDCLASTA", "Studenti"),    # pupils and classes per school and grade
    ("ALUTEMPOSCUOLASTA", "Studenti"),    # pupils by weekly school time (may be missing)
]
CITY_VALUES = {"PALERMO", "G273", "082053", "82053"}
SCHOOL_COLS = ("CODICESCUOLA", "CODICE_SCUOLA")
BUILDING_COLS = ("CODICEEDIFICIO", "CODICE_EDIFICIO")


def latest_csv(code: str, area: str) -> str | None:
    html = requests.get(BASE, params={"area": area}, headers=HEADERS, timeout=60).text
    files = sorted(set(re.findall(rf"{code}\d{{8,}}\.csv", html)))
    return BASE + files[-1] if files else None


def city_columns(header: list[str]) -> list[int]:
    return [i for i, h in enumerate(header) if "COMUNE" in h.upper()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"date": date.today().isoformat(), "source": BASE, "licence": "IODL 2.0",
            "files": {}}
    schools: set[str] = set()
    buildings: set[str] = set()

    for code, area in DATASETS:
        url = latest_csv(code, area)
        if not url:
            print(f"{code}: not found in the catalogue, skipped")
            meta["files"][code] = {"error": "not in catalogue"}
            continue
        print(f"{code}: {url.rsplit('/', 1)[1]} ...", flush=True)
        r = requests.get(url, headers=HEADERS, timeout=300, stream=True)
        r.raise_for_status()
        lines = (ln.decode("utf-8-sig", errors="replace") for ln in r.iter_lines())
        first = next(lines)
        delim = ";" if first.count(";") > first.count(",") else ","
        header = next(csv.reader([first], delimiter=delim))
        up = [h.strip().upper() for h in header]
        ccols = city_columns(up)
        scol = next((up.index(c) for c in SCHOOL_COLS if c in up), None)
        bcol = next((up.index(c) for c in BUILDING_COLS if c in up), None)
        n_all = n_kept = 0
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(header)
        for row in csv.reader(lines, delimiter=delim):
            if len(row) < len(header):      # blank or truncated line
                continue
            n_all += 1
            if ccols:
                keep = any(row[i].strip().upper() in CITY_VALUES for i in ccols if i < len(row))
            elif scol is not None and schools:
                keep = row[scol].strip() in schools
            elif bcol is not None and buildings:
                keep = row[bcol].strip() in buildings
            else:
                keep = False
            if keep:
                n_kept += 1
                w.writerow(row)
                if scol is not None:
                    schools.add(row[scol].strip())
                if bcol is not None and ccols:
                    buildings.add(row[bcol].strip())
        (a.out / f"{code}.csv").write_text(buf.getvalue(), encoding="utf-8")
        meta["files"][code] = {"url": url, "columns": header, "rows_national": n_all,
                               "rows_palermo": n_kept}
        print(f"   {n_kept} Palermo rows of {n_all}")

    (a.out / "download_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"files in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
