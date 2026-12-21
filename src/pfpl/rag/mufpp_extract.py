"""Checks for the hand-made MUFPP measure extraction (one row per city measure).

Each row cites `doc_id` + 1-based PDF `page` + an exact `quote`. Before review, every row is
checked automatically; failed rows are flagged, never dropped:

* quote_found   - the quote appears on the cited page (whitespace, hyphenation, quotes and
                  case normalised); `quote_score` gives the best fuzzy match otherwise
* numbers_ok    - every number in `measure` also appears in the quote
* indicator_ok  - indicator_id is one of the 44 MUFPP indicators
* doc_ok        - doc_id is in the manifest and belongs to the row's city
* status_ok     - status is committed / draft / context
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

COLUMNS = [
    "row_id", "city", "indicator_id", "measure", "status", "doc_id", "page", "quote",
    "confidence", "note",
]  # fmt: skip
STATUSES = {"committed", "draft", "context"}
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"'})


def normalize(s: str) -> str:
    """Lower-case text with unified quotes, no line-end hyphenation, single spaces."""
    s = unicodedata.normalize("NFKC", s or "").translate(_QUOTES).replace("­", "")
    s = re.sub(r"(\w) ?-\s*\n\s*(\w)", r"\1\2", s)  # line-end hyphenation
    s = re.sub(r"\s+'", "'", s)  # "L 'acqua" in some PDF text layers
    s = re.sub(r"\s+", " ", s).strip().lower()
    # "Co - mune" after the reader joined lines; applied to quote and page alike, so a real
    # dash ("quotidiana - 32") is joined on both sides and still matches
    return re.sub(r"(\w) - (\w)", r"\1\2", s)


def quote_score(quote: str, page_text: str) -> float:
    """1.0 if the normalised quote is a substring of the page (spaces ignored), else best
    fuzzy ratio."""
    q, t = normalize(quote), normalize(page_text)
    if not q:
        return 0.0
    if q in t:
        return 1.0
    # some text layers split words at random ("a gricola", "sic urezza"): same characters
    # in the same order once spaces and hyphens are ignored still counts as verbatim
    if re.sub(r"[ -]", "", q) in re.sub(r"[ -]", "", t):
        return 1.0
    sm = SequenceMatcher(None, t, q, autojunk=False)
    blocks = sm.get_matching_blocks()
    best = 0.0
    for b in blocks:  # align the quote around each long matching block
        if b.size < 20:
            continue
        start = max(0, b.a - b.b)
        window = t[start : start + len(q) + 20]
        best = max(best, SequenceMatcher(None, window, q, autojunk=False).ratio())
    return round(best, 3)


def numbers(s: str) -> list[str]:
    """Numbers as written (e.g. '54.822', '2015-2020' -> '2015', '2020')."""
    return [n.rstrip(".,") for n in re.findall(r"\d[\d.,]*", s or "")]


def missing_numbers(measure: str, quote: str) -> list[str]:
    q = normalize(quote)
    return [n for n in numbers(measure) if n not in q]


def load_page_texts(pdf: Path, ocr_dir: Path | None = None) -> list[str]:
    """Page texts from the PDF; a page is replaced by `ocr_dir/p-NN.txt` when the OCR text is
    longer (scanned pages only carry a short digital-copy stamp in their text layer). An HTML
    document (e.g. a press release) is one page."""
    import logging

    from .text import extract_html_text, extract_pdf_pages

    if pdf.suffix.lower() in {".html", ".htm"}:
        return [extract_html_text(pdf)]
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    pages = extract_pdf_pages(pdf)
    if ocr_dir and ocr_dir.exists():
        for i, t in enumerate(pages):
            f = ocr_dir / f"p-{i + 1:02d}.txt"
            if f.exists():
                ocr = f.read_text(encoding="utf-8")
                if len(ocr.split()) > 2 * len(t.split()):
                    pages[i] = ocr
    return pages


def check_rows(
    rows: pd.DataFrame,
    page_texts: dict[str, list[str]],
    manifest: pd.DataFrame,
    indicator_ids: set[int],
) -> pd.DataFrame:
    """Add check columns and an `issues` summary; `checks_passed` is True when all pass."""
    city_of = dict(zip(manifest.doc_id, manifest.city))
    out = rows.copy()
    scores, found, nums, ind_ok, doc_ok, st_ok, issues = [], [], [], [], [], [], []
    for r in out.itertuples():
        pages = page_texts.get(r.doc_id)
        page = int(r.page)
        text = pages[page - 1] if pages and 1 <= page <= len(pages) else ""
        sc = quote_score(r.quote, text) if text else 0.0
        miss = missing_numbers(r.measure, r.quote)
        i_ok = int(r.indicator_id) in indicator_ids
        d_ok = city_of.get(r.doc_id) == r.city
        s_ok = r.status in STATUSES
        why = []
        if not text:
            why.append("page text not available")
        elif sc < 1.0:
            why.append(f"quote not found verbatim (best match {sc:.2f})")
        if miss:
            why.append("numbers not in quote: " + ", ".join(miss))
        if not i_ok:
            why.append("unknown indicator")
        if not d_ok:
            why.append("doc not in manifest or other city")
        if not s_ok:
            why.append("bad status")
        scores.append(sc)
        found.append(sc == 1.0)
        nums.append(not miss)
        ind_ok.append(i_ok)
        doc_ok.append(d_ok)
        st_ok.append(s_ok)
        issues.append("; ".join(why))
    out["quote_score"] = scores
    out["quote_found"] = found
    out["numbers_ok"] = nums
    out["indicator_ok"] = ind_ok
    out["doc_ok"] = doc_ok
    out["status_ok"] = st_ok
    out["checks_passed"] = [not w for w in issues]
    out["issues"] = issues
    return out


VERDICTS = ("corretta", "da correggere", "da eliminare")


def correction_rates(reviewed: pd.DataFrame, by: str | None = "city") -> pd.DataFrame:
    """Share of rows confirmed / corrected / removed, per group and overall."""
    df = reviewed.copy()
    df["verdict"] = df["verdict"].fillna("").str.strip().str.lower()
    done = df[df.verdict.isin(VERDICTS)]

    def summarise(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        return pd.Series(
            {
                "rows_reviewed": n,
                **{
                    f"pct_{v.replace(' ', '_')}": round(100 * (g.verdict == v).mean(), 1)
                    for v in VERDICTS
                },
            }
        )

    parts = []
    if by:
        parts.append(done.groupby(by).apply(summarise, include_groups=False).reset_index())
    total = summarise(done).to_frame().T
    if by:
        total.insert(0, by, "all")
    parts.append(total)
    out = pd.concat(parts, ignore_index=True)
    out["rows_reviewed"] = out["rows_reviewed"].astype(int)
    return out
