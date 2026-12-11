#!/usr/bin/env python
"""Validate project tables.

    python scripts/validate.py eval   eval/rag_eval_set.template.csv            # structure
    python scripts/validate.py eval   eval/rag_eval_set.csv --strict            # before running evals
    python scripts/validate.py population data/processed/population_by_zone.csv
    python scripts/validate.py manifest data/raw/docs/corpus_manifest.csv --eval-set eval/rag_eval_set.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.validate import validate_eval_set, validate_manifest, validate_population  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["eval", "population", "manifest"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--schema", type=Path,
                    default=ROOT / "schemas" / "istat_population_by_zone.schema.json")
    ap.add_argument("--eval-set", type=Path, default=None,
                    help="manifest mode: check that gold doc_ids exist in the manifest")
    a = ap.parse_args()

    if a.kind == "eval":
        errs = validate_eval_set(a.path, strict=a.strict)
    elif a.kind == "manifest":
        errs = validate_manifest(a.path, a.eval_set)
    else:
        errs = validate_population(a.path, a.schema)
    for e in errs:
        print(f"ERROR: {e}")
    print("OK" if not errs else f"{len(errs)} error(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
