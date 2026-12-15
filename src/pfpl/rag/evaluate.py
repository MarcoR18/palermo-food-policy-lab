"""Evaluation of retrieval, citations, answers and abstention on eval/rag_eval_set.csv.

Gold matching is page-level with tolerance: a retrieved/cited (doc_id, page) is correct if the
doc_id equals a gold doc and |page - gold_page| <= tol, where gold = source_doc_id/source_page
plus every `doc_id:page` in alt_sources. Items whose gold fields are still TODO are skipped
and counted (`n_no_gold`), so the report is honest about coverage while the set is filled.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from pfpl.rag.text import strip_accents

# --------------------------------------------------------------------------- gold parsing


def parse_gold(row: pd.Series) -> list[tuple[str, int]]:
    """[(doc_id, page)] from source_doc_id/source_page and alt_sources."""
    gold: list[tuple[str, int]] = []
    docs = [d.strip() for d in str(row.get("source_doc_id", "")).split(";") if d.strip()]
    pages = [p.strip() for p in str(row.get("source_page", "")).split(";") if p.strip()]
    if docs and not docs[0].startswith("TODO"):
        if len(docs) == 1:
            gold += [(docs[0], int(p)) for p in pages if p.isdigit()]
        else:  # one page per doc, same order
            gold += [(d, int(p)) for d, p in zip(docs, pages, strict=False) if p.isdigit()]
    for alt in str(row.get("alt_sources", "")).split(";"):
        m = re.match(r"\s*([A-Za-z]+_\d+)\s*:\s*(\d+)\s*$", alt)
        if m:
            gold.append((m.group(1), int(m.group(2))))
    return gold


def is_match(doc: str, page: int, gold: list[tuple[str, int]], tol: int = 1) -> bool:
    return any(doc == g and abs(page - p) <= tol for g, p in gold)


def parse_cite(c: str) -> tuple[str, int] | None:
    m = re.match(r"\s*([A-Za-z]+_\d+)\s+p\.(\d+)", c)
    return (m.group(1), int(m.group(2))) if m else None


# --------------------------------------------------------------------------- metrics


def retrieval_metrics(ranked: list[tuple[str, int]], gold, ks=(1, 3, 5, 10), tol=1) -> dict:
    out = {}
    first = next((i for i, (d, p) in enumerate(ranked) if is_match(d, p, gold, tol)), None)
    for k in ks:
        out[f"recall@{k}"] = float(first is not None and first < k)
    out["mrr@10"] = 1.0 / (first + 1) if first is not None and first < 10 else 0.0
    gold_docs = {g for g, _ in gold}
    out["doc_recall@5"] = float(any(d in gold_docs for d, _ in ranked[:5]))
    return out


def first_gold_rank(ranked: list[tuple[str, int]], gold, tol=1) -> int | None:
    """1-based rank of the first retrieved passage that matches the gold, or None."""
    return next((i + 1 for i, (d, p) in enumerate(ranked) if is_match(d, p, gold, tol)), None)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test (ties excluded): is the change better than chance?"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def citation_metrics(cites: list[str], gold, tol=1) -> dict:
    parsed = [p for p in (parse_cite(c) for c in cites) if p]
    if not parsed:
        return {"citation_precision": float("nan"), "citation_recall": 0.0, "n_citations": 0}
    ok = [is_match(d, p, gold, tol) for d, p in parsed]
    return {
        "citation_precision": float(np.mean(ok)),
        "citation_recall": float(any(ok)),
        "n_citations": len(parsed),
    }


def _norm_tokens(s: str) -> list[str]:
    s = re.sub(r"\[[^\]]*\]", " ", s)  # drop citations
    return re.findall(r"[a-z0-9]+", strip_accents(s.lower()))


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm_tokens(pred), _norm_tokens(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def numbers_match(pred: str, gold: str) -> float:
    """1 if every number in the gold answer appears in the prediction (nan if gold has none)."""

    def num(s: str) -> set[str]:
        return set(re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"\[[^\]]*\]", " ", s)))

    g = num(gold)
    if not g:
        return float("nan")
    return float(g <= num(pred))


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in df:
            continue
        x = df[c].astype(float).to_numpy()
        n = int((~np.isnan(x)).sum())
        lo, hi = bootstrap_ci(x)
        rows.append(
            {
                "metric": c,
                "n": n,
                "mean": float(np.nanmean(x)) if n else float("nan"),
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )
    return pd.DataFrame(rows)


def breakdown(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    if by == "city":  # "Milano; Roma" counts for both
        d = d.assign(city=d.city.str.split(";")).explode("city")
        d["city"] = d.city.str.strip()
    g = d.groupby(by)
    out = g[cols].mean(numeric_only=True)
    out.insert(0, "n", g.size())
    return out.reset_index()


def fmt(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"
