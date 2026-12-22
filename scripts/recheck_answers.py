#!/usr/bin/env python
"""Re-apply the answer checks to a saved LLM run, without calling the model again.

    python scripts/recheck_answers.py ollama_qwen2.5-7b-instruct_v3_checked_rerank

Reads data/processed/rag/eval/<run>/items.csv (column `raw_output`), rebuilds the same
retrieved passages (same config, reranker as recorded in the run), applies the current
checks (`generation.constrained`) and writes data/processed/rag/eval/<run>_rechecked/ with
the usual items.csv, summary.csv and report.md. Use it after a fix to the checks: the model
output is unchanged, only the post-processing differs, and the report says so. It stops if
the index has changed since the run, because the saved citations are passage numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_rag import ANS_COLS, RET_COLS, report  # noqa: E402

from pfpl.rag import evaluate as E  # noqa: E402
from pfpl.rag.generate import finish_llm_answer  # noqa: E402
from pfpl.rag.pipeline import load_config, open_index, out_dir, search_kwargs  # noqa: E402
from pfpl.rag.retrieval import analyse_query  # noqa: E402
from pfpl.tables import read_csv_any  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="folder name under data/processed/rag/eval/")
    ap.add_argument("--eval", type=Path, default=ROOT / "eval" / "rag_eval_set.csv")
    a = ap.parse_args()
    cfg = load_config()
    base = out_dir(cfg) / "eval"
    src = base / a.run
    items = pd.read_csv(src / "items.csv", dtype={"raw_output": str}, keep_default_na=False)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    if "raw_output" not in items:
        raise SystemExit("This run has no raw_output column: it predates the checks.")
    rerank = meta.get("reranker", "off") != "off"
    ev = read_csv_any(a.eval, dtype=str).fillna("").set_index("qid")
    index = open_index(cfg, rerank=rerank)
    g = cfg["generation"]
    n_ctx = int(meta.get("max_context_passages", 6))  # runs before 2026-12-22 used 6
    run_backend = meta.get("backend", a.run)
    backend = (
        "openai_compat" if run_backend.startswith("openai_compat") else run_backend.split("_")[0]
    )
    rows = []
    for r in items.to_dict("records"):
        r = {k: v for k, v in r.items() if k not in RET_COLS + ANS_COLS + ["abstention"]}
        answerable = str(r["answerable"]).lower() == "true"
        r["answerable"] = answerable
        if r["abstain_reason"] in ("scope_guard", "no_hits", "refusal"):
            if not answerable:
                r["abstention"] = 1.0
            else:
                r["false_abstention"] = 1.0
            rows.append(r)
            continue
        info = analyse_query(
            r["question"],
            cfg["city_aliases"],
            cfg["out_of_scope_places"],
            cfg.get("all_cities_patterns"),
        )
        hits = index.search_routed(
            r["question"], info, top_k=cfg["retrieval"]["top_k"], **search_kwargs(cfg, rerank)
        )
        # citations in the saved output are passage numbers: they need the same passages
        if [h.cite for h in hits[:n_ctx]] != str(r["retrieved"]).split("; ")[:n_ctx]:
            raise SystemExit(
                f"{r['qid']}: the current index or settings return other passages than the "
                "saved run, so its citations cannot be mapped. Rebuild the index of that run."
            )
        ans = finish_llm_answer(
            r["question"],
            r["raw_output"],
            hits,
            n_ctx,
            backend,
            r.get("model_id", ""),
            constrained=bool(g.get("constrained")),
            cities=info.cities,
            min_token_support=float(g.get("min_token_support", 0.0)),
        )
        r.update(
            answer=ans.answer,
            citations="; ".join(ans.citations),
            abstained=ans.abstained,
            abstain_reason=ans.abstain_reason,
            invalid_citations=ans.invalid_citations,
            n_dropped=len(ans.dropped),
            dropped=" || ".join(ans.dropped),
            missing_cities="; ".join(ans.missing_cities),
        )
        q = ev.loc[r["qid"]]
        gold = E.parse_gold(q)
        if answerable:
            r["false_abstention"] = float(ans.abstained)
            ranked = [tuple(x.rsplit(" p.", 1)) for x in str(r["retrieved"]).split("; ") if x]
            ranked = [(d, int(p)) for d, p in ranked]
            if gold:
                r.update(E.retrieval_metrics(ranked, gold))
                if not ans.abstained:
                    r.update(E.citation_metrics(ans.citations, gold))
            if not ans.abstained and not q.expected_answer.startswith("TODO"):
                r["token_f1"] = E.token_f1(ans.answer, q.expected_answer)
                r["numbers_match"] = E.numbers_match(ans.answer, q.expected_answer)
        else:
            r["abstention"] = float(ans.abstained)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["abstained"] = out.abstained.astype(str).str.lower() == "true"
    od = base / f"{a.run}_rechecked"
    od.mkdir(parents=True, exist_ok=True)
    cols = RET_COLS + ANS_COLS + ["abstention"]
    summ = E.summarise(out, cols)
    out.to_csv(od / "items.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(od / "summary.csv", index=False)
    meta.update(
        backend=f"{meta.get('backend', a.run)}_rechecked",
        rechecked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        recheck_note="same model output as the original run; only the checks were re-applied",
        lines_dropped_by_checks=int(out.n_dropped.fillna(0).sum()),
        items_with_dropped_lines=int((out.n_dropped.fillna(0) > 0).sum()),
        items_with_missing_city=int((out.missing_cities.fillna("") != "").sum()),
    )
    text = report(out, summ, None, meta)
    text = text.replace(
        "\n## Summary",
        f"\nRe-checked {meta['rechecked']} from the saved output of `{a.run}`: the model was "
        "not called again.\n\n## Summary",
        1,
    )
    (od / "report.md").write_text(text, encoding="utf-8")
    (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n" + summ.to_string(index=False))
    print(
        f"\nLines dropped by the checks: {meta['lines_dropped_by_checks']} in "
        f"{meta['items_with_dropped_lines']} items"
    )
    print(f"\nReport: {od / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
