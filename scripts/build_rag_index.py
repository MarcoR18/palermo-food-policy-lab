#!/usr/bin/env python
"""Extract the downloaded documents, chunk them by page and build the hybrid index.

    python scripts/build_rag_index.py            # BM25 + embeddings (downloads the model once)
    python scripts/build_rag_index.py --no-dense # BM25 only (fast, no model download)

Outputs in data/processed/rag/: pages.jsonl, chunks.jsonl, embeddings.npy, corpus_qa.csv
(per-document pages, words, empty pages = likely scanned/image pages), index_meta.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag.pipeline import build_index, load_config, out_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--no-dense", action="store_true", help="skip embeddings (BM25 only)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    t0 = time.time()
    index, qa = build_index(cfg, with_embeddings=not a.no_dense)
    print(qa.to_string(index=False))
    ok = qa[qa.status == "ok"]
    print(f"\n{len(ok)} documents, {len(index.chunks)} chunks, {time.time() - t0:.0f} s")
    flagged = ok[ok.empty_share > 0.2]
    if len(flagged):
        print("WARNING - documents with >20% empty pages (scanned images? text not indexed):")
        print("  " + ", ".join(flagged.doc_id))
    missing = qa[qa.status != "ok"]
    if len(missing):
        print("Not indexed: " + ", ".join(f"{r.doc_id} ({r.status})" for r in missing.itertuples()))
    print(f"Index written to {out_dir(cfg)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
