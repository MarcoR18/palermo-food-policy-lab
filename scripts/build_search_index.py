#!/usr/bin/env python
"""Build the keyword-search index used by the dashboard tab "Search the policy documents".

    python scripts/build_search_index.py           # -> site/search/index.json + search.js
    python scripts/build_search_index.py --eval    # + retrieval on the gold set, same code

Needs data/processed/rag/chunks.jsonl (scripts/build_rag_index.py). What each document may
show (full passage, first words only, link only, excluded) is read from
config/search_rights.csv. Written example answers (config/search_examples.csv) are checked
against data/processed/rag/pages.jsonl: every sentence must cite a page, and every number must
be on the cited page. Only examples marked reviewed by the author are published.
The evaluation writes eval/results/browser_search_retrieval.csv (rank of the first gold
passage per question) and prints the totals next to the figures of the full RAG.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag import browser_search as B  # noqa: E402
from pfpl.rag import evaluate as E  # noqa: E402
from pfpl.rag.pipeline import load_config, load_manifest, out_dir  # noqa: E402
from pfpl.rag.text import Chunk  # noqa: E402

KS = (1, 3, 5, 10)
JS = ROOT / "src" / "pfpl" / "templates" / "search.js"


def evaluate(index: dict, ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q in ev.itertuples():
        gold = E.parse_gold(pd.Series(q._asdict()))
        if str(q.answerable).lower() != "true" or not gold:
            continue
        ids = B.search(index, q.question, top_k=10)
        hits = [index["passages"][i] for i in ids]
        ranked = [(index["docs"][d]["id"], page) for d, page, *_ in hits]
        rows.append(
            {
                "qid": q.qid,
                "city": q.city,
                "first_gold_rank": E.first_gold_rank(ranked, gold),
                "retrieved": "; ".join(f"{d} p.{p}" for d, p in ranked),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "search" / "index.json")
    ap.add_argument("--rights", type=Path, default=ROOT / "config" / "search_rights.csv")
    ap.add_argument("--examples", type=Path, default=ROOT / "config" / "search_examples.csv")
    ap.add_argument("--eval", action="store_true", help="evaluate on eval/rag_eval_set.csv")
    ap.add_argument("--eval-set", type=Path, default=ROOT / "eval" / "rag_eval_set.csv")
    a = ap.parse_args()

    cfg = load_config()
    src = out_dir(cfg) / "chunks.jsonl"
    if not src.exists():
        raise SystemExit(f"{src} not found: run scripts/build_rag_index.py first")
    with open(src, encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    manifest = {r["doc_id"]: r for r in load_manifest(cfg).to_dict("records")}
    routing = {k: cfg[k] for k in ("city_aliases", "out_of_scope_places")}
    index = B.build_index(chunks, manifest, B.load_rights(a.rights), routing)
    index["examples"] = examples(a.examples, out_dir(cfg) / "pages.jsonl", manifest)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    a.out.write_text(blob, encoding="utf-8")
    shutil.copyfile(JS, a.out.parent / "search.js")  # the page loads it next to the index
    shown = display_counts(index)
    print(f"{a.out}: {len(index['docs'])} documents, "
          f"{len(index['passages'])} passages ({shown}), {len(blob) / 1e6:.1f} MB, "
          f"{len(gzip.compress(blob.encode('utf-8'))) / 1e6:.2f} MB gzip")

    if a.eval:
        ev = pd.read_csv(a.eval_set, dtype=str, keep_default_na=False)
        res = evaluate(index, ev)
        dest = ROOT / "eval" / "results" / "browser_search_retrieval.csv"
        res.to_csv(dest, index=False)
        r = res["first_gold_rank"]
        line = ", ".join(f"R@{k} {int((r <= k).sum())}/{len(res)}" for k in KS)
        print(f"Browser keyword search: {line}  -> {dest.relative_to(ROOT)}")
        print("Full RAG on the same items (eval/README.md): hybrid R@5 28/36, "
              "hybrid + reranker R@5 31/36")
    return 0


def examples(path: Path, pages_path: Path, manifest: dict) -> list[dict]:
    """Checked example answers; only the reviewed ones are returned for the page."""
    if not path.exists():
        return []
    ex = pd.read_csv(path, dtype=str, keep_default_na=False)
    with open(pages_path, encoding="utf-8") as f:
        pages = {(r["doc_id"], r["page"]): r["text"] for r in map(json.loads, f)}
    titles = {d: m["title"] for d, m in manifest.items()}
    out, bad = [], False
    for r in ex.itertuples():
        problems = B.check_example(r.answer, pages, titles)
        reviewed = r.reviewed.strip().lower() == "true"
        for p in problems:
            print(f"  example {r.qid}: {p}")
        bad |= bool(problems) and reviewed
        if reviewed and not problems:
            out.append({"qid": r.qid, "question": r.question, "title": r.title, "answer": r.answer})
    if bad:
        raise SystemExit("a reviewed example answer fails the checks: fix it or unmark it")
    n_rev = int((ex["reviewed"].str.strip().str.lower() == "true").sum())
    print(f"examples: {len(ex)} written, {n_rev} reviewed, {len(out)} published")
    return out


def display_counts(index: dict) -> str:
    n: dict[str, int] = {}
    for d, *_ in index["passages"]:
        k = index["docs"][d]["display"]
        n[k] = n.get(k, 0) + 1
    return ", ".join(f"{v} {k}" for k, v in sorted(n.items()))


if __name__ == "__main__":
    raise SystemExit(main())
