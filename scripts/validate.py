#!/usr/bin/env python
"""Validate project tables.

    python scripts/validate.py eval   eval/rag_eval_set.template.csv            # structure
    python scripts/validate.py eval   eval/rag_eval_set.csv --strict            # before running evals
    python scripts/validate.py population data/processed/population_by_zone.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.validate import validate_eval_set, validate_population  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["eval", "population"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--schema", type=Path,
                    default=ROOT / "schemas" / "istat_population_by_zone.schema.json")
    a = ap.parse_args()

    errs = (validate_eval_set(a.path, strict=a.strict) if a.kind == "eval"
            else validate_population(a.path, a.schema))
    for e in errs:
        print(f"ERROR: {e}")
    print("OK" if not errs else f"{len(errs)} error(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
