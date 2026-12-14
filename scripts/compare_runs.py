#!/usr/bin/env python
"""Compare evaluation runs side by side (data/processed/rag/eval/<run>/items.csv).

    python scripts/compare_runs.py extractive ollama_qwen2.5-3b-instruct_v2 ...

Answer metrics are reported over ALL answerable items, counting an abstention as a miss, so a
backend cannot look better by answering less. Writes compare.md next to the runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag.evaluate import bootstrap_ci  # noqa: E402
from pfpl.rag.pipeline import load_config, out_dir  # noqa: E402


def frac(x: pd.Series) -> str:
    x = x.astype(float).dropna()
    if not len(x):
        return "–"
    lo, hi = bootstrap_ci(x.to_numpy())
    return f"{int(x.sum())}/{len(x)} ({x.mean():.2f}; {lo:.2f}–{hi:.2f})"


def summarise(items: pd.DataFrame) -> dict:
    a = items[items.answerable & items.has_gold]
    u = items[~items.answerable]
    # an abstention on an answerable item is a miss
    cited = a.citation_recall.fillna(0.0)
    nums = a.numbers_match.where(~a.abstained, 0.0).where(a.numbers_match.notna() | a.abstained)
    nums = nums[a.expected_answer.str.contains(r"\d")]
    by_model = u[u.abstain_reason != "scope_guard"]
    answered = items[~items.abstained]
    return {
        "Right page in top 5 (retrieval)": frac(a["recall@5"]),
        "Right page cited": frac(cited),
        "Citation precision (answered)": f"{a.citation_precision.mean():.2f}",
        "All gold numbers in the answer": frac(nums),
        "Token F1 (answered)": f"{a.token_f1.mean():.2f}",
        "Wrong abstention on answerable": frac(a.abstained.astype(float)),
        "Abstention on unanswerable (all)": frac(u.abstained.astype(float)),
        "  of which not by the scope rule": frac(by_model.abstained.astype(float)),
        "Invalid citation numbers": str(int(items.invalid_citations.sum())),
        "Seconds per question (median)": f"{answered.seconds.median():.0f}"
        if "seconds" in items
        else "–",
    }


def main() -> int:
    runs = sys.argv[1:]
    base = out_dir(load_config()) / "eval"
    cols = {}
    for r in runs:
        items = pd.read_csv(base / r / "items.csv")
        cols[r] = summarise(items)
    df = pd.DataFrame(cols)
    md = [
        "# Backend comparison (same 44 items)",
        "",
        "Counts with share and bootstrap 95% CI. Abstentions on answerable items count as misses.",
        "",
        "| metric | " + " | ".join(runs) + " |",
        "|---|" + "---|" * len(runs),
    ]
    md += [f"| {m} | " + " | ".join(df.loc[m]) + " |" for m in df.index]
    (base / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
