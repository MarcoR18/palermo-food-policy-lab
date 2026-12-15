#!/usr/bin/env python
"""Ask a question to the food-policy corpus; the answer cites doc_id and page.

python scripts/ask.py "Quali sono le priorità della Food Policy di Milano?"
python scripts/ask.py "Che cos'è il Consiglio del Cibo di Roma?" --backend ollama
python scripts/ask.py "..." --show 5        # also print the top retrieved passages
python scripts/ask.py "..." --rerank         # rerank the candidates with the cross-encoder
python scripts/ask.py "..." --backend anthropic   # optional API backend (needs a key)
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
    ap.add_argument(
        "--backend",
        choices=["extractive", "ollama", "anthropic", "openai_compat"],
        default=None,
    )
    ap.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="force the cross-encoder reranker on/off (default: config)",
    )
    ap.add_argument("--show", type=int, default=0, help="print the top-N passages")
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    index = open_index(cfg, dense=not a.no_dense, rerank=a.rerank)
    info = analyse_query(
        a.question, cfg["city_aliases"], cfg["out_of_scope_places"], cfg.get("all_cities_patterns")
    )
    ans = answer_question(a.question, index, cfg, info, a.backend, rerank=a.rerank)
    print(f"Cities detected: {info.cities or '-'}  MUFPP: {info.mentions_mufpp}")
    print("\n" + ans.render())
    if ans.abstained:
        print(f"(abstained: {ans.abstain_reason})")
    if ans.model_id:
        print(f"(model: {ans.model_id})")
    for d in ans.dropped:
        print(f"DROPPED by the checks -> {d}")
    if ans.invalid_citations:
        print(f"WARNING: {ans.invalid_citations} citation(s) to non-existent passages dropped")
    for h in ans.hits[: a.show]:
        print(
            f"\n--- #{h.rank} {h.cite} dense={h.dense:.3f} bm25={h.bm25:.1f} "
            f"rerank={h.rerank:.2f} | {h.chunk.title[:60]}"
        )
        print(h.chunk.text[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
