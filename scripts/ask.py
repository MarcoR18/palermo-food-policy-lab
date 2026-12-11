#!/usr/bin/env python
"""Ask a question to the food-policy corpus; the answer cites doc_id and page.

python scripts/ask.py "Quali sono le priorità della Food Policy di Milano?"
python scripts/ask.py "Che cos'è il Consiglio del Cibo di Roma?" --backend ollama
python scripts/ask.py "..." --show 5        # also print the top retrieved passages
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag.generate import answer_question  # noqa: E402
from pfpl.rag.pipeline import load_config, open_index  # noqa: E402
from pfpl.rag.retrieval import analyse_query  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--backend", choices=["extractive", "ollama"], default=None)
    ap.add_argument("--show", type=int, default=0, help="print the top-N passages")
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    index = open_index(cfg, dense=not a.no_dense)
    info = analyse_query(a.question, cfg["city_aliases"], cfg["out_of_scope_places"])
    ans = answer_question(a.question, index, cfg, info, a.backend)
    print(f"Cities detected: {info.cities or '-'}  MUFPP: {info.mentions_mufpp}")
    print("\n" + ans.render())
    if ans.abstained:
        print(f"(abstained: {ans.abstain_reason})")
    if ans.invalid_citations:
        print(f"WARNING: {ans.invalid_citations} citation(s) to non-existent passages dropped")
    for h in ans.hits[: a.show]:
        print(
            f"\n--- #{h.rank} {h.cite} dense={h.dense:.3f} bm25={h.bm25:.1f} | {h.chunk.title[:70]}"
        )
        print(h.chunk.text[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
