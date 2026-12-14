#!/usr/bin/env python
"""Evaluate the RAG on eval/rag_eval_set.csv: retrieval, citations, answers, abstention.

    python scripts/eval_rag.py                       # extractive backend, hybrid retrieval
    python scripts/eval_rag.py --backend ollama      # local LLM via Ollama
    python scripts/eval_rag.py --ablation            # + retrieval table: bm25 / dense / hybrid,
                                                     #   with and without city routing
    python scripts/eval_rag.py --calibrate           # suggest the abstention threshold

Outputs in data/processed/rag/eval/<backend>/: items.csv (one row per question, with a
`human_correct` column to grade answers by hand), summary.csv, breakdowns, report.md.
Items whose gold fields are still TODO are excluded from retrieval/citation metrics and
counted in the report.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag import evaluate as E  # noqa: E402
from pfpl.rag.generate import answer_question  # noqa: E402
from pfpl.rag.pipeline import load_config, open_index, out_dir  # noqa: E402
from pfpl.rag.retrieval import analyse_query  # noqa: E402
from pfpl.tables import read_csv_any  # noqa: E402

RET_COLS = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "doc_recall@5"]
ANS_COLS = [
    "citation_precision",
    "citation_recall",
    "token_f1",
    "numbers_match",
    "false_abstention",
]


def run(ev: pd.DataFrame, index, cfg: dict, backend: str) -> pd.DataFrame:
    rows = []
    r = cfg["retrieval"]
    for i, q in enumerate(ev.itertuples(), 1):
        info = analyse_query(q.question, cfg["city_aliases"], cfg["out_of_scope_places"])
        t0 = time.perf_counter()
        ans = answer_question(q.question, index, cfg, info, backend)
        seconds = time.perf_counter() - t0
        # retrieval is evaluated on a deeper list than the generator's context
        hits = ans.hits
        if ans.abstain_reason != "scope_guard":
            hits = index.search_routed(
                q.question,
                info,
                top_k=10,
                city_filter=r["city_filter"],
                per_city_quota=r["per_city_quota"],
                k_bm25=r["k_bm25"],
                k_dense=r["k_dense"],
                rrf_k=r["rrf_k"],
            )
        row = {
            "qid": q.qid,
            "city": q.city,
            "mufpp_category": q.mufpp_category,
            "question_type": q.question_type,
            "answerable": q.answerable == "true",
            "unanswerable_reason": q.unanswerable_reason,
            "question": q.question,
            "expected_answer": q.expected_answer,
            "answer": ans.answer,
            "citations": "; ".join(ans.citations),
            "abstained": ans.abstained,
            "abstain_reason": ans.abstain_reason,
            "seconds": round(seconds, 1),
            "invalid_citations": ans.invalid_citations,
            "stray_marker": ans.stray_marker,
            "top_dense": max((h.dense for h in hits if not math.isnan(h.dense)), default=np.nan),
            "retrieved": "; ".join(h.cite for h in hits),
            "human_correct": "",
        }
        gold = E.parse_gold(pd.Series(q._asdict()))
        row["has_gold"] = bool(gold)
        if row["answerable"]:
            row["false_abstention"] = float(ans.abstained)
            if gold:
                row.update(
                    E.retrieval_metrics([(h.chunk.doc_id, h.chunk.page) for h in hits], gold)
                )
                if not ans.abstained:
                    row.update(E.citation_metrics(ans.citations, gold))
            if not ans.abstained and not q.expected_answer.startswith("TODO"):
                row["token_f1"] = E.token_f1(ans.answer, q.expected_answer)
                row["numbers_match"] = E.numbers_match(ans.answer, q.expected_answer)
        else:
            row["abstention"] = float(ans.abstained)
        rows.append(row)
        print(
            f"[{i}/{len(ev)}] {q.qid} "
            f"{'ABSTAIN ' + ans.abstain_reason if ans.abstained else 'answered'} {seconds:.0f}s",
            flush=True,
        )
    return pd.DataFrame(rows)


def ablation(ev: pd.DataFrame, index, cfg: dict) -> pd.DataFrame:
    r = cfg["retrieval"]
    out = []
    ans = ev[(ev.answerable == "true")]
    for mode in ["bm25", "dense", "hybrid"]:
        if mode != "bm25" and index.emb is None:
            continue
        for routed in [False, True]:
            mets = []
            for q in ans.itertuples():
                gold = E.parse_gold(pd.Series(q._asdict()))
                if not gold:
                    continue
                info = analyse_query(q.question, cfg["city_aliases"], cfg["out_of_scope_places"])
                hits = index.search_routed(
                    q.question,
                    info,
                    top_k=10,
                    city_filter=routed,
                    per_city_quota=routed,
                    mode=mode,
                    k_bm25=r["k_bm25"],
                    k_dense=r["k_dense"],
                    rrf_k=r["rrf_k"],
                )
                mets.append(
                    E.retrieval_metrics([(h.chunk.doc_id, h.chunk.page) for h in hits], gold)
                )
            if mets:
                m = pd.DataFrame(mets).mean().to_dict()
                out.append({"mode": mode, "city_routing": routed, "n": len(mets), **m})
    return pd.DataFrame(out)


def calibrate(items: pd.DataFrame) -> dict:
    """Threshold on top dense similarity that best separates answerable from unanswerable."""
    d = items[items.abstain_reason != "scope_guard"].dropna(subset=["top_dense"])
    if d.answerable.nunique() < 2:
        return {}
    best = (None, -1.0)
    for t in np.unique(d.top_dense):
        pred_answer = d.top_dense >= t
        tpr = (pred_answer & d.answerable).sum() / d.answerable.sum()
        tnr = (~pred_answer & ~d.answerable).sum() / (~d.answerable).sum()
        bal = (tpr + tnr) / 2
        if bal > best[1]:
            best = (float(t), float(bal))
    return {
        "abstain_min_dense": round(best[0], 4),
        "balanced_accuracy": round(best[1], 3),
        "n": len(d),
        "warning": "tuned on the eval set itself: optimistic, use a held-out split",
    }


def report(items: pd.DataFrame, summ: pd.DataFrame, abl: pd.DataFrame | None, meta: dict) -> str:
    L = [
        f"# RAG evaluation – {meta['backend']}",
        "",
        f"Run {meta['time']} · {meta['n_items']} items ({meta['n_answerable']} answerable, "
        f"{meta['n_unanswerable']} unanswerable) · gold filled for {meta['n_gold']} of "
        f"{meta['n_answerable']} answerable items · embedding: {meta['embedding_model']}",
        "",
        "## Summary (mean, bootstrap 95% CI)",
        "",
        "| metric | n | mean | 95% CI |",
        "|---|---|---|---|",
    ]
    for r in summ.itertuples():
        L.append(
            f"| {r.metric} | {r.n} | {E.fmt(r.mean)} | {E.fmt(r.ci95_low)}–{E.fmt(r.ci95_high)} |"
        )
    un = items[~items.answerable]
    if len(un):
        L += [
            "",
            "## Abstention on unanswerable items by reason",
            "",
            "| reason | n | abstained | by scope guard |",
            "|---|---|---|---|",
        ]
        for reason, g in un.groupby("unanswerable_reason"):
            L.append(
                f"| {reason} | {len(g)} | {g.abstained.mean():.2f} | "
                f"{(g.abstain_reason == 'scope_guard').mean():.2f} |"
            )
    if abl is not None and len(abl):
        L += [
            "",
            "## Retrieval ablation (answerable items with gold)",
            "",
            "| mode | city routing | n | R@1 | R@5 | R@10 | MRR@10 |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in abl.iterrows():
            L.append(
                f"| {r['mode']} | {r['city_routing']} | {r['n']} | {E.fmt(r['recall@1'])} | "
                f"{E.fmt(r['recall@5'])} | {E.fmt(r['recall@10'])} | {E.fmt(r['mrr@10'])} |"
            )
    L += [
        "",
        "## Limits",
        "",
        "* 44 items: a proportion has a 95% CI of roughly ±15 pp; "
        "cells with n < 8 are not interpretable.",
        "* Page-level match with ±1 page tolerance; a correct citation to a non-gold page "
        "counts as wrong (citation precision is a lower bound) unless listed in `alt_sources`.",
        "* token_f1 / numbers_match are automatic proxies; grade `human_correct` in items.csv "
        "for the answer-correctness metric.",
        "* Questions about places outside the corpus are refused by a rule (scope guard), "
        "reported separately.",
        "* If thresholds or prompts were tuned on this set, these numbers are optimistic.",
    ]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=ROOT / "eval" / "rag_eval_set.csv")
    ap.add_argument("--backend", choices=["extractive", "ollama"], default=None)
    ap.add_argument("--model", help="Ollama model, overrides config")
    ap.add_argument("--prompt", choices=["v1", "v2"], help="Ollama prompt version")
    ap.add_argument("--qids", help="comma-separated subset of question ids")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    backend = a.backend or cfg["generation"]["backend"]
    g = cfg["generation"]
    g["ollama_model"] = a.model or g["ollama_model"]
    g["prompt_version"] = a.prompt or g.get("prompt_version", "v1")
    run_name = backend
    if backend == "ollama":
        run_name += f"_{g['ollama_model'].replace(':', '-')}_{g['prompt_version']}"
    if not a.eval.exists():
        print(
            f"{a.eval} not found: copy eval/rag_eval_set.template.csv to eval/rag_eval_set.csv"
            " and fill the gold fields (scripts/find_evidence.py helps). Using the template."
        )
        a.eval = ROOT / "eval" / "rag_eval_set.template.csv"
    ev = read_csv_any(a.eval, dtype=str).fillna("")
    if a.qids:
        ev = ev[ev.qid.isin(a.qids.split(","))]
        run_name += "_subset"
    index = open_index(cfg, dense=not a.no_dense)
    items = run(ev, index, cfg, backend)

    od = out_dir(cfg) / "eval" / run_name
    od.mkdir(parents=True, exist_ok=True)
    cols = RET_COLS + ANS_COLS + ["abstention"]
    summ = E.summarise(items, cols)
    items.to_csv(od / "items.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(od / "summary.csv", index=False)
    for by in ["city", "mufpp_category", "question_type"]:
        E.breakdown(items, by, [c for c in cols if c in items]).to_csv(
            od / f"by_{by}.csv", index=False
        )
    abl = ablation(ev, index, cfg) if a.ablation else None
    if abl is not None:
        abl.to_csv(od / "retrieval_ablation.csv", index=False)
    meta = {
        "backend": run_name,
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_items": len(items),
        "n_answerable": int(items.answerable.sum()),
        "n_unanswerable": int((~items.answerable).sum()),
        "n_gold": int(items[items.answerable].has_gold.sum()),
        "embedding_model": cfg["retrieval"]["embedding_model"]
        if index.emb is not None
        else "none (BM25 only)",
    }
    if a.calibrate:
        meta["calibration"] = calibrate(items)
        print("Calibration:", json.dumps(meta["calibration"], indent=2))
    (od / "report.md").write_text(report(items, summ, abl, meta), encoding="utf-8")
    (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n" + summ.to_string(index=False))
    print(f"\nReport: {od / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
