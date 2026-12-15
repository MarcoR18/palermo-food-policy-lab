#!/usr/bin/env python
"""Evaluate the RAG on eval/rag_eval_set.csv: retrieval, citations, answers, abstention.

    python scripts/eval_rag.py                       # extractive backend, hybrid retrieval
    python scripts/eval_rag.py --backend ollama      # local LLM via Ollama
    python scripts/eval_rag.py --ablation            # + retrieval table: bm25 / dense / hybrid,
                                                     #   with and without city routing
    python scripts/eval_rag.py --calibrate           # suggest the abstention threshold
    python scripts/eval_rag.py --retrieval-only      # no answers: compare bm25 / dense /
                                                     #   hybrid / hybrid + reranker (fast)
    python scripts/eval_rag.py --backend ollama --rerank          # answers with reranking
    python scripts/eval_rag.py --backend ollama --prompt v1 --no-constrained   # 2026-12-14 setup
    python scripts/eval_rag.py --backend anthropic --model claude-opus-5-5     # optional API

Outputs in data/processed/rag/eval/<backend>/: items.csv (one row per question, with a
`human_correct` column to grade answers by hand), summary.csv, breakdowns, report.md.
Items whose gold fields are still TODO are excluded from retrieval/citation metrics and
counted in the report.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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
from pfpl.rag.cost import BudgetExceeded  # noqa: E402
from pfpl.rag.generate import answer_question, build_prompt, make_guard  # noqa: E402
from pfpl.rag.pipeline import (  # noqa: E402
    load_config,
    open_index,
    out_dir,
    reranker_cfg,
    search_kwargs,
)
from pfpl.rag.retrieval import CrossEncoderReranker, analyse_query  # noqa: E402
from pfpl.tables import read_csv_any  # noqa: E402

RET_COLS = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "doc_recall@5"]
ANS_COLS = [
    "citation_precision",
    "citation_recall",
    "token_f1",
    "numbers_match",
    "false_abstention",
]


def run(
    ev: pd.DataFrame, index, cfg: dict, backend: str, rerank: bool, guard=None
) -> tuple[pd.DataFrame, str]:
    """Answer every item. Returns (items, stop note); with an API backend the run stops
    before the request that could pass the cost cap, and the note says where."""
    rows = []
    stop = ""
    for i, q in enumerate(ev.itertuples(), 1):
        info = analyse_query(
            q.question,
            cfg["city_aliases"],
            cfg["out_of_scope_places"],
            cfg.get("all_cities_patterns"),
        )
        t0 = time.perf_counter()
        try:
            ans = answer_question(q.question, index, cfg, info, backend, rerank, guard)
        except BudgetExceeded as e:
            stop = f"stopped before {q.qid} ({i - 1} of {len(ev)} items answered): {e}"
            print("COST CAP: " + stop, flush=True)
            break
        seconds = time.perf_counter() - t0
        # retrieval is evaluated on a deeper list than the generator's context
        hits = ans.hits
        if ans.abstain_reason != "scope_guard":
            hits = index.search_routed(q.question, info, top_k=10, **search_kwargs(cfg, rerank))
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
            "model_id": ans.model_id,
            "n_dropped": len(ans.dropped),
            "dropped": " || ".join(ans.dropped),
            "missing_cities": "; ".join(ans.missing_cities),
            "raw_output": ans.raw_output,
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
            f"{'ABSTAIN ' + ans.abstain_reason if ans.abstained else 'answered'} {seconds:.0f}s"
            + (f" | spent ${guard.spent_usd:.3f} of ${guard.max_usd:.2f}" if guard else ""),
            flush=True,
        )
    return pd.DataFrame(rows), stop


def estimate_cost(ev: pd.DataFrame, index, cfg: dict, backend: str, rerank: bool) -> dict:
    """Cost preview without sending any question to the model.

    Prompts are built exactly as in a real run; for Anthropic they are counted with the free
    token-counting endpoint (needs credentials), otherwise at about 3 characters per token.
    Output is reported two ways: a typical length (`typical_output_tokens`, a guess) and the
    worst case (`api_max_output_tokens`), which is what the cost cap enforces.
    """
    g = cfg["generation"]
    guard = make_guard(cfg, backend)
    if guard is None:
        return {"note": "local backend: nothing to pay"}
    model = g["anthropic_model"] if backend == "anthropic" else g["openai_compat"]["model"]
    max_out = int(
        g.get("api_max_output_tokens", 4000)
        if backend == "anthropic"
        else g["openai_compat"].get("max_output_tokens", 1500)
    )
    typical_out = int(g.get("typical_output_tokens", 1200))
    client, counted = None, "approx (3 characters per token)"
    if backend == "anthropic":
        try:
            import anthropic

            client = anthropic.Anthropic()
            counted = "exact (token counting endpoint)"
        except Exception:
            client = None
    n_in, n_q = 0, 0
    for q in ev.itertuples():
        info = analyse_query(
            q.question,
            cfg["city_aliases"],
            cfg["out_of_scope_places"],
            cfg.get("all_cities_patterns"),
        )
        if info.out_of_scope and not info.cities:
            continue  # refused by the scope rule: no request
        hits = index.search_routed(
            q.question, info, top_k=cfg["retrieval"]["top_k"], **search_kwargs(cfg, rerank)
        )
        prompt = build_prompt(
            q.question, hits, g["max_context_passages"], g["prompt_version"], info.cities
        )
        tokens = len(prompt) // 3 + 50
        if client is not None:
            try:
                tokens = client.messages.count_tokens(
                    model=model, messages=[{"role": "user", "content": prompt}]
                ).input_tokens
            except Exception as e:  # no credentials yet: fall back to the approximation
                print(f"Token counting unavailable ({type(e).__name__}): using approximation")
                client, counted = None, "approx (3 characters per token)"
        n_in += tokens
        n_q += 1
    pin, pout = guard.price(model)
    typical = (n_in * pin + n_q * typical_out * pout) / 1e6
    worst = (n_in * pin + n_q * max_out * pout) / 1e6
    return {
        "model": model,
        "requests": n_q,
        "input_tokens": n_in,
        "input_counted": counted,
        "estimate_typical_usd": round(typical, 2),
        "worst_case_usd": round(worst, 2),
        "cap_usd": guard.max_usd,
        "note": "the run stops before the request that could pass the cap"
        if worst > guard.max_usd
        else "the whole run fits under the cap even in the worst case",
    }


RETRIEVAL_CONFIGS = [  # (name, mode, city routing, rerank)
    ("bm25", "bm25", True, False),
    ("dense", "dense", True, False),
    ("hybrid, no city routing", "hybrid", False, False),
    ("hybrid", "hybrid", True, False),
]


def short_name(model: str) -> str:
    return model.split("/")[-1]


def ablation(
    ev: pd.DataFrame, index, cfg: dict, rerank_models: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrieval only, on answerable items with gold, for each configuration.

    `rerank_models` adds one "hybrid + <model>" configuration per cross-encoder; each is
    loaded only for its own pass, to keep memory low. Without it, the reranker already
    attached to the index (if any) is used.

    Returns (one row per configuration, one row per item with the rank of the first gold
    passage under each configuration).
    """
    configs = [(n, m, r, None) for n, m, r, _ in RETRIEVAL_CONFIGS]
    if rerank_models:
        configs += [(f"hybrid + {short_name(m)}", "hybrid", True, m) for m in rerank_models]
    elif index.reranker is not None:
        name = short_name(getattr(index.reranker, "model_name", "reranker"))
        configs.append((f"hybrid + {name}", "hybrid", True, index.reranker))
    out, ranks = [], {}
    ans = ev[(ev.answerable == "true")]
    attached = index.reranker
    for name, mode, routed, rr in configs:
        if mode != "bm25" and index.emb is None:
            continue
        rerank = rr is not None
        if isinstance(rr, str):
            rc = reranker_cfg(cfg)
            print(f"Loading reranker {rr} ...", flush=True)
            try:
                index.reranker = CrossEncoderReranker(rr, rc["max_length"], rc["batch_size"])
            except Exception as e:  # not downloadable here, out of memory...
                print(f"  skipped {rr}: {type(e).__name__}: {e}", flush=True)
                continue
        elif rr is not None:
            index.reranker = rr
        kw = search_kwargs(cfg, rerank)
        kw.update(city_filter=routed, per_city_quota=routed)
        mets, secs = [], []
        print(f"Retrieval: {name}", flush=True)
        for j, q in enumerate(ans.itertuples(), 1):
            gold = E.parse_gold(pd.Series(q._asdict()))
            if not gold:
                continue
            info = analyse_query(
                q.question,
                cfg["city_aliases"],
                cfg["out_of_scope_places"],
                cfg.get("all_cities_patterns"),
            )
            t0 = time.perf_counter()
            hits = index.search_routed(q.question, info, top_k=10, mode=mode, **kw)
            secs.append(time.perf_counter() - t0)
            ranked = [(h.chunk.doc_id, h.chunk.page) for h in hits]
            mets.append(E.retrieval_metrics(ranked, gold))
            ranks.setdefault(q.qid, {"qid": q.qid, "city": q.city, "question": q.question})
            ranks[q.qid][name] = E.first_gold_rank(ranked, gold)
            if rerank:  # slow configurations: show progress
                print(f"  [{j}/{len(ans)}] {q.qid} {secs[-1]:.1f}s", flush=True)
        if mets:
            m = pd.DataFrame(mets).mean().to_dict()
            out.append(
                {
                    "config": name,
                    "mode": mode,
                    "city_routing": routed,
                    "rerank": rerank,
                    "n": len(mets),
                    **m,
                    "seconds_per_query": float(np.median(secs)),
                }
            )
        if isinstance(rr, str):  # free the memory before the next model
            index.reranker = None
            gc.collect()
    index.reranker = attached
    return pd.DataFrame(out), pd.DataFrame(list(ranks.values()))


def paired_change(ranks: pd.DataFrame, a: str, b: str, k: int) -> dict:
    """Items where config `b` finds the gold in the top k and `a` does not (wins), and the
    opposite (losses), with an exact sign test."""
    if a not in ranks or b not in ranks:
        return {}
    ina = ranks[a].fillna(99).astype(float) <= k
    inb = ranks[b].fillna(99).astype(float) <= k
    wins = ranks.qid[inb & ~ina].tolist()
    losses = ranks.qid[ina & ~inb].tolist()
    return {
        "k": k,
        "wins": wins,
        "losses": losses,
        "p_sign_test": E.sign_test(len(wins), len(losses)),
    }


def retrieval_report(abl: pd.DataFrame, ranks: pd.DataFrame, meta: dict) -> str:
    L = [
        "# Retrieval comparison",
        "",
        f"Run {meta['time']} · {meta['n_gold']} answerable items with gold · eval file "
        f"sha256 {meta['eval_sha256']} · embedding {meta['embedding_model']} · reranker "
        f"{meta['reranker']}",
        "",
        "Page-level match with ±1 page tolerance (gold page or `alt_sources`).",
        "",
        "| configuration | n | R@1 | R@3 | R@5 | R@10 | MRR@10 | s/query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in abl.iterrows():
        L.append(
            f"| {r['config']} | {r['n']} | {E.fmt(r['recall@1'])} | {E.fmt(r['recall@3'])} | "
            f"{E.fmt(r['recall@5'])} | {E.fmt(r['recall@10'])} | {E.fmt(r['mrr@10'])} | "
            f"{r['seconds_per_query']:.2f} |"
        )
    for rname in [c for c in abl.config if c.startswith("hybrid + ")]:
        for k in (5, 10):
            c = paired_change(ranks, "hybrid", rname, k)
            if c:
                L += [
                    "",
                    f"**{rname} vs hybrid, top {k}:** gold found only with the reranker: "
                    f"{len(c['wins'])} ({', '.join(c['wins']) or '–'}); only without: "
                    f"{len(c['losses'])} ({', '.join(c['losses']) or '–'}); exact sign test "
                    f"p = {c['p_sign_test']:.2f}.",
                ]
    L += [
        "",
        "Per-item rank of the first gold passage (empty = not in the top 10) is in "
        "`retrieval_items.csv`.",
        "",
        "## Limits",
        "",
        "* 36 answerable items: a difference of 1-3 items is within noise; read the sign test "
        "and the per-item list, not only the means.",
        "* The two rerankers and their settings (pool 30) were chosen before this comparison "
        "and not tuned on these items. Choosing one of them from this table is still a "
        "decision taken on the eval set, so the chosen one's result is slightly optimistic.",
        "* Recall says the right page was retrieved, not that the answer is right.",
    ]
    return "\n".join(L) + "\n"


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
        f"Generator: {meta.get('generator', '–')} · reranker: {meta.get('reranker', '–')} · "
        f"eval file sha256 {meta.get('eval_sha256', '–')}",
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
    if meta.get("cost"):
        c = meta["cost"]
        L += [
            "",
            f"API cost (estimated from reported token usage, prices of {c['prices_checked']}): "
            f"${c['spent_usd_estimated']:.2f} for {c['requests']} requests, cap "
            f"${c['cap_usd']:.2f}.",
        ]
    if meta.get("stopped"):
        L += ["", f"**Run incomplete: {meta['stopped']}**"]
    if "lines_dropped_by_checks" in meta and meta.get("generator", "") != "extractive":
        L += [
            "",
            f"Answer checks: {meta['lines_dropped_by_checks']} lines dropped in "
            f"{meta['items_with_dropped_lines']} items (no valid citation, or a number not in "
            f"the cited passages); {meta['items_with_missing_city']} comparison items with a "
            "city that no kept line covers. Dropped lines are listed in items.csv (`dropped`).",
        ]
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
            "| configuration | n | R@1 | R@5 | R@10 | MRR@10 |",
            "|---|---|---|---|---|---|",
        ]
        for _, r in abl.iterrows():
            L.append(
                f"| {r['config']} | {r['n']} | {E.fmt(r['recall@1'])} | "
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
        "* API models take no sampling parameters, so API runs are not bit-for-bit repeatable; "
        "the model id that answered each item is in items.csv (`model_id`).",
        "* If thresholds or prompts were tuned on this set, these numbers are optimistic.",
    ]
    return "\n".join(L) + "\n"


def ollama_digest(url: str, model: str) -> str:
    """Digest of the local Ollama model, so a run names the exact weights (best effort)."""
    try:
        import requests

        tags = requests.get(f"{url.rstrip('/')}/api/tags", timeout=10).json().get("models", [])
        return next((m.get("digest", "")[:12] for m in tags if m.get("name") == model), "")
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=ROOT / "eval" / "rag_eval_set.csv")
    ap.add_argument(
        "--backend",
        choices=["extractive", "ollama", "anthropic", "openai_compat"],
        default=None,
    )
    ap.add_argument("--model", help="model id for the chosen backend, overrides config")
    ap.add_argument("--max-cost", type=float, help="cost cap in USD for API backends")
    ap.add_argument(
        "--estimate-cost",
        action="store_true",
        help="API backends: print the expected and worst-case cost, send nothing",
    )
    ap.add_argument("--effort", help="Anthropic effort (low|medium|high|xhigh|max)")
    ap.add_argument("--prompt", choices=["v1", "v2", "v3"], help="LLM prompt version")
    ap.add_argument(
        "--constrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="check every answer line in code (default: config)",
    )
    ap.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="cross-encoder reranker on/off (default: config)",
    )
    ap.add_argument("--qids", help="comma-separated subset of question ids")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument(
        "--retrieval-only",
        action="store_true",
        help="no answers: compare retrieval configurations (loads the reranker)",
    )
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    backend = a.backend or cfg["generation"]["backend"]
    g = cfg["generation"]
    if a.model:
        if backend == "anthropic":
            g["anthropic_model"] = a.model
        elif backend == "openai_compat":
            g["openai_compat"]["model"] = a.model
        else:
            g["ollama_model"] = a.model
    if a.max_cost is not None:
        g["max_cost_usd"] = a.max_cost
    if a.effort:
        g["anthropic_effort"] = a.effort
    g["prompt_version"] = a.prompt or g.get("prompt_version", "v1")
    if a.constrained is not None:
        g["constrained"] = a.constrained
    rc = reranker_cfg(cfg)
    rerank = rc["enabled"] if a.rerank is None else a.rerank

    if not a.eval.exists():
        print(
            f"{a.eval} not found: copy eval/rag_eval_set.template.csv to eval/rag_eval_set.csv"
            " and fill the gold fields (scripts/find_evidence.py helps). Using the template."
        )
        a.eval = ROOT / "eval" / "rag_eval_set.template.csv"
    ev = read_csv_any(a.eval, dtype=str).fillna("")
    eval_sha = hashlib.sha256(a.eval.read_bytes()).hexdigest()[:12]
    if a.qids:
        ev = ev[ev.qid.isin(a.qids.split(","))]
    meta = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "eval_file": a.eval.name,
        "eval_sha256": eval_sha,
        "qids": a.qids or "all",
    }

    if a.retrieval_only:
        index = open_index(cfg, dense=not a.no_dense, rerank=False)
        models = rc.get("compare_models") or [rc["model"]]
        abl, ranks = ablation(ev, index, cfg, models)
        od = out_dir(cfg) / "eval" / ("retrieval" + ("_subset" if a.qids else ""))
        od.mkdir(parents=True, exist_ok=True)
        abl.to_csv(od / "retrieval_compare.csv", index=False)
        ranks.to_csv(od / "retrieval_items.csv", index=False, encoding="utf-8-sig")
        meta.update(
            n_gold=int(abl.n.max()) if len(abl) else 0,
            embedding_model=cfg["retrieval"]["embedding_model"]
            if index.emb is not None
            else "none (BM25 only)",
            reranker=f"{', '.join(models)} (pool {rc['pool']})",
        )
        (od / "report.md").write_text(retrieval_report(abl, ranks, meta), encoding="utf-8")
        (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        show = ["config", "n", "recall@1", "recall@5", "recall@10", "mrr@10", "seconds_per_query"]
        print("\n" + abl[show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print(f"\nReport: {od / 'report.md'}")
        return 0

    run_name = backend
    if backend == "ollama":
        run_name += f"_{g['ollama_model'].replace(':', '-')}_{g['prompt_version']}"
    elif backend == "anthropic":
        run_name += f"_{g['anthropic_model']}_{g.get('anthropic_effort', 'medium')}"
        run_name += f"_{g['prompt_version']}"
    elif backend == "openai_compat":
        run_name += f"_{g['openai_compat']['model'].replace(':', '-').replace('/', '-')}"
        run_name += f"_{g['prompt_version']}"
    if backend != "extractive" and g.get("constrained"):
        run_name += "_checked"
    if rerank:
        run_name += "_rerank"
    if a.qids:
        run_name += "_subset"
    index = open_index(cfg, dense=not a.no_dense, rerank=rerank)
    if a.estimate_cost:
        est = estimate_cost(ev, index, cfg, backend, rerank)
        print(json.dumps(est, indent=2))
        return 0
    guard = make_guard(cfg, backend)
    items, stop = run(ev, index, cfg, backend, rerank, guard)
    if items.empty:
        print("No item answered.")
        return 1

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
    abl = None
    if a.ablation:
        abl, ranks = ablation(ev, index, cfg)
        abl.to_csv(od / "retrieval_ablation.csv", index=False)
        ranks.to_csv(od / "retrieval_items.csv", index=False, encoding="utf-8-sig")
    if backend == "ollama":
        gen = f"ollama {g['ollama_model']}"
        digest = ollama_digest(g["ollama_url"], g["ollama_model"])
        gen += f" (digest {digest})" if digest else ""
    elif backend == "openai_compat":
        oc = g["openai_compat"]
        served = sorted({m for m in items.model_id if m})
        gen = f"openai_compat {oc['base_url']}, requested {oc['model']}; answered by "
        gen += ", ".join(served) or "–"
    elif backend == "anthropic":
        served = sorted({m for m in items.model_id if m})
        gen = (
            f"anthropic, requested {g['anthropic_model']}, effort "
            f"{g.get('anthropic_effort', 'medium')}; answered by {', '.join(served) or '–'}"
        )
    else:
        gen = "extractive"
    if backend != "extractive":
        gen += f"; prompt {g['prompt_version']}; constrained {bool(g.get('constrained'))}"
    meta.update(
        backend=run_name,
        generator=gen,
        reranker=f"{rc['model']} (pool {rc['pool']})" if rerank else "off",
        n_items=len(items),
        n_answerable=int(items.answerable.sum()),
        n_unanswerable=int((~items.answerable).sum()),
        n_gold=int(items[items.answerable].has_gold.sum()),
        embedding_model=cfg["retrieval"]["embedding_model"]
        if index.emb is not None
        else "none (BM25 only)",
        cost=guard.summary() if guard else None,
        stopped=stop,
        lines_dropped_by_checks=int(items.n_dropped.sum()),
        items_with_dropped_lines=int((items.n_dropped > 0).sum()),
        items_with_missing_city=int((items.missing_cities != "").sum()),
    )
    if a.calibrate:
        meta["calibration"] = calibrate(items)
        print("Calibration:", json.dumps(meta["calibration"], indent=2))
    (od / "report.md").write_text(report(items, summ, abl, meta), encoding="utf-8")
    (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n" + summ.to_string(index=False))
    if guard:
        print(f"\nCost (from reported token usage): {json.dumps(guard.summary())}")
    if stop:
        print("\nRUN INCOMPLETE: " + stop)
    if backend != "extractive":
        print(
            f"\nLines dropped by the checks: {meta['lines_dropped_by_checks']} in "
            f"{meta['items_with_dropped_lines']} items; compared cities without a supported "
            f"line: {meta['items_with_missing_city']} items"
        )
    print(f"\nReport: {od / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
