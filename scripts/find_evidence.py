#!/usr/bin/env python
"""Help fill the gold answers of the eval set from the corpus (never from memory).

For each question it lists candidate passages with doc_id and page, using BM25 only (a
different method from the hybrid retriever under test) plus an optional regex search, to
limit the bias of building the gold set with the system being evaluated.

    python scripts/find_evidence.py
    python scripts/find_evidence.py --qid Q001 Q021 --k 10
    python scripts/find_evidence.py --grep "TARI|tassa rifiuti" --city Milano

Output: data/processed/rag/evidence_candidates.csv (qid, rank, doc_id, page, text). Read the
page in the PDF, then copy a verbatim passage (<= 60 words) into eval/rag_eval_set.csv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag.pipeline import load_config, open_index, out_dir  # noqa: E402
from pfpl.rag.retrieval import analyse_query  # noqa: E402
from pfpl.tables import read_csv_any  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=ROOT / "eval" / "rag_eval_set.csv")
    ap.add_argument("--qid", nargs="*")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--grep", help="regex searched in every chunk (case-insensitive)")
    ap.add_argument("--city")
    a = ap.parse_args()
    cfg = load_config()
    index = open_index(cfg, dense=False, rerank=False)

    if a.grep:
        rx = re.compile(a.grep, re.I)
        for c in index.chunks:
            if (not a.city or c.city == a.city) and rx.search(c.text):
                m = rx.search(c.text)
                s = max(0, m.start() - 200)
                print(f"{c.doc_id} p.{c.page}: ...{c.text[s : m.end() + 200]}...\n")
        return 0

    path = a.eval if a.eval.exists() else ROOT / "eval" / "rag_eval_set.template.csv"
    ev = read_csv_any(path, dtype=str).fillna("")
    if a.qid:
        ev = ev[ev.qid.isin(a.qid)]
    rows = []
    for r in ev.itertuples():
        info = analyse_query(
            r.question,
            cfg["city_aliases"],
            cfg["out_of_scope_places"],
            cfg.get("all_cities_patterns"),
        )
        hits = index.search(
            r.question,
            top_k=a.k,
            cities=info.cities or None,
            mode="bm25",
            include_mufpp=info.mentions_mufpp or not info.cities,
        )
        for h in hits:
            rows.append(
                {
                    "qid": r.qid,
                    "question": r.question,
                    "rank": h.rank,
                    "doc_id": h.chunk.doc_id,
                    "page": h.chunk.page,
                    "bm25": round(h.bm25, 2),
                    "text": h.chunk.text,
                }
            )
    out = out_dir(cfg) / "evidence_candidates.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(rows)} candidate passages for {len(ev)} questions -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
