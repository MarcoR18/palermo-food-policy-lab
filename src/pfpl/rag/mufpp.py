"""MUFPP indicator matrix: which of the 44 MUFPP indicators each city's documents address.

The automatic matrix is a *screening* tool, not a verdict: for every (city, indicator) it
retrieves the best passages from that city's documents and labels the cell
``evidence`` / ``weak`` / ``none`` from the dense similarity. Each cell keeps its citations
and a snippet, plus an empty ``status_human`` column (yes / partial / no) for manual review.
`score_human` measures agreement between the automatic label and the human one.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pfpl.rag.retrieval import HybridIndex

HUMAN_TO_AUTO = {"yes": "evidence", "partial": "weak", "no": "none"}


def load_indicators(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return pd.DataFrame(d["indicators"])


def label(score: float, evidence_min: float, weak_min: float, bm25: float) -> str:
    if math.isnan(score):  # BM25-only index: lexical evidence only
        return "weak" if bm25 > 0 else "none"
    if score >= evidence_min:
        return "evidence"
    return "weak" if score >= weak_min else "none"


def build_matrix(
    index: HybridIndex,
    indicators: pd.DataFrame,
    cities: list[str],
    top_k: int = 3,
    evidence_min: float = 0.84,
    weak_min: float = 0.81,
    snippet_words: int = 40,
) -> pd.DataFrame:
    rows = []
    for city in cities:
        for ind in indicators.itertuples():
            query = f"{ind.title} {ind.search_it}"
            hits = index.search(query, top_k=top_k, cities=[city], include_mufpp=False)
            best = max(hits, key=lambda h: h.dense if not math.isnan(h.dense) else -1, default=None)
            dense = best.dense if best else float("nan")
            bm = max((h.bm25 for h in hits), default=0.0)
            rows.append(
                {
                    "city": city,
                    "indicator_id": ind.id,
                    "category": ind.category,
                    "indicator": ind.title,
                    "status_auto": label(dense, evidence_min, weak_min, bm) if hits else "none",
                    "dense_max": round(dense, 4) if not math.isnan(dense) else None,
                    "citations": "; ".join(h.cite for h in hits),
                    "snippet": " ".join(best.chunk.text.split()[:snippet_words]) if best else "",
                    "status_human": "",
                    "notes": "",
                }
            )
    return pd.DataFrame(rows)


def pivot(matrix: pd.DataFrame, col: str = "status_auto") -> pd.DataFrame:
    p = matrix.pivot_table(
        index=["category", "indicator_id"], columns="city", values=col, aggfunc="first"
    )
    return p.reset_index().sort_values("indicator_id")


def coverage(matrix: pd.DataFrame, col: str = "status_auto") -> pd.DataFrame:
    """Share of indicators with evidence per city and MUFPP category."""
    m = matrix.assign(
        ev=(matrix[col] == "evidence").astype(float), any_=(matrix[col] != "none").astype(float)
    )
    out = m.groupby(["city", "category"]).agg(
        n=("ev", "size"), evidence=("ev", "mean"), evidence_or_weak=("any_", "mean")
    )
    return out.reset_index()


def cohen_kappa(a: list[str], b: list[str]) -> float:
    labels = sorted(set(a) | set(b))
    if len(a) == 0:
        return float("nan")
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b, strict=False):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def score_human(matrix: pd.DataFrame) -> dict:
    """Agreement between automatic and human labels on the reviewed cells."""
    rev = matrix[matrix.status_human.fillna("").str.strip().str.lower().isin(HUMAN_TO_AUTO)]
    if rev.empty:
        return {"n_reviewed": 0}
    human = rev.status_human.str.strip().str.lower().map(HUMAN_TO_AUTO).tolist()
    auto = rev.status_auto.tolist()
    h_pos = np.array([h != "none" for h in human])
    a_pos = np.array([a == "evidence" for a in auto])
    tp = int((h_pos & a_pos).sum())
    out = {
        "n_reviewed": len(rev),
        "accuracy_3class": float(np.mean([h == a for h, a in zip(human, auto, strict=False)])),
        "kappa_3class": cohen_kappa(human, auto),
        # binary view: does the city address the indicator at all?
        "precision_evidence": tp / a_pos.sum() if a_pos.sum() else float("nan"),
        "recall_evidence": tp / h_pos.sum() if h_pos.sum() else float("nan"),
    }
    # threshold that best separates human yes/partial from no, for recalibration
    d = rev.dense_max.astype(float).to_numpy()
    if np.isfinite(d).sum() >= 5 and 0 < h_pos.sum() < len(h_pos):
        best = max(
            np.unique(d[np.isfinite(d)]), key=lambda t: _f1(h_pos, np.nan_to_num(d, nan=-1) >= t)
        )
        out["suggested_evidence_min"] = round(float(best), 4)
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in out.items()}


def _f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = (y & p).sum()
    return 2 * tp / (y.sum() + p.sum()) if (y.sum() + p.sum()) else 0.0
