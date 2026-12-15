#!/usr/bin/env python
"""Build the MUFPP indicator matrix (4 cities x 44 indicators) from the policy corpus.

    python scripts/build_mufpp_matrix.py                 # automatic screening matrix
    python scripts/build_mufpp_matrix.py --score-human   # agreement with your manual labels

Outputs in data/processed/rag/mufpp/:
  matrix_long.csv   one row per city x indicator: status_auto, citations, snippet,
                    status_human (fill: yes / partial / no), notes
  matrix_wide.csv   indicators x cities (status_auto)
  coverage.csv      share of indicators with evidence per city and MUFPP category
  matrix.md         readable table; matrix.png heatmap

Workflow: build -> open matrix_long.csv in Excel -> for a sample (e.g. all Governance and
Food waste rows, or 40 random rows) read the cited page and fill status_human -> save as
matrix_long_reviewed.csv -> run with --score-human. Never publish the automatic labels as
findings without the review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag.mufpp import build_matrix, coverage, load_indicators, pivot, score_human  # noqa: E402
from pfpl.rag.pipeline import load_config, open_index, out_dir  # noqa: E402
from pfpl.tables import read_csv_any  # noqa: E402

SYMBOL = {"evidence": "●", "weak": "◐", "none": "○"}


def to_markdown(wide: pd.DataFrame, cities: list[str], ind: pd.DataFrame) -> str:
    titles = ind.set_index("id").title
    L = [
        "# MUFPP indicator matrix (automatic screening, to be reviewed)",
        "",
        "● evidence · ◐ weak · ○ none — similarity-based, see docs/rag_method.md",
        "",
        "| # | category | indicator | " + " | ".join(cities) + " |",
        "|---|---|---|" + "---|" * len(cities),
    ]
    for r in wide.itertuples(index=False):
        d = r._asdict()
        t = titles[d["indicator_id"]]
        t = t if len(t) < 90 else t[:87] + "..."
        L.append(
            f"| {d['indicator_id']} | {d['category']} | {t} | "
            + " | ".join(SYMBOL.get(d.get(c, ""), "") for c in cities)
            + " |"
        )
    return "\n".join(L) + "\n"


def heatmap(wide: pd.DataFrame, cities: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    val = {"none": 0, "weak": 1, "evidence": 2}
    m = wide[cities].apply(lambda col: col.map(val)).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(4 + len(cities), 11))
    ax.imshow(
        m, cmap=ListedColormap(["#eeeeee", "#9ecae1", "#08519c"]), vmin=0, vmax=2, aspect="auto"
    )
    ax.set_xticks(range(len(cities)), cities)
    ax.set_yticks(
        range(len(wide)),
        [f"{i} {c[:22]}" for i, c in zip(wide.indicator_id, wide.category, strict=False)],
        fontsize=7,
    )
    ax.set_title(
        "MUFPP indicators – automatic screening\n(light: none, mid: weak, dark: evidence)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-human", action="store_true")
    ap.add_argument(
        "--reviewed",
        type=Path,
        default=None,
        help="reviewed CSV (default: mufpp/matrix_long_reviewed.csv)",
    )
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    od = out_dir(cfg) / "mufpp"
    od.mkdir(parents=True, exist_ok=True)
    ind = load_indicators(ROOT / "config" / "mufpp_indicators.yaml")
    cities = cfg["corpus_cities"]

    if a.score_human:
        path = a.reviewed or od / "matrix_long_reviewed.csv"
        m = read_csv_any(path, dtype={"status_human": str}).fillna({"status_human": ""})
        res = score_human(m)
        (od / "human_agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    index = open_index(cfg, dense=not a.no_dense, rerank=False)
    mc = cfg["mufpp_matrix"]
    m = build_matrix(index, ind, cities, mc["top_k"], mc["evidence_min"], mc["weak_min"])
    m.to_csv(od / "matrix_long.csv", index=False, encoding="utf-8-sig")
    wide = pivot(m)
    wide.to_csv(od / "matrix_wide.csv", index=False)
    cov = coverage(m)
    cov.to_csv(od / "coverage.csv", index=False)
    (od / "matrix.md").write_text(to_markdown(wide, cities, ind), encoding="utf-8")
    heatmap(wide, cities, od / "matrix.png")
    print(cov.pivot(index="category", columns="city", values="evidence").round(2).to_string())
    print(f"\nWritten to {od}. Review a sample before using it (see --help).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
