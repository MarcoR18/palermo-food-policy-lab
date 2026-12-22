"""One extra passage ("card") per indicator of the MUFPP Monitoring Framework.

The framework lists its 44 indicators in a four-column table. In the extracted text the
columns are mixed, and a 180-word passage holds several indicators, so a question about one
of them ("which indicator measures ...") matches the page poorly. A card holds one indicator:

* ``text``: the number, title and description exactly as extracted from the PDF page, so the
  card can be quoted and cited like any other passage (``MUFPP_003 p.N``);
* ``aid``: category and Italian search terms from ``config/mufpp_indicators.yaml``. They are
  written for this project, not by FAO: the search sees them (`chunk_header`), the answer
  generator and the reader do not.

The ordinary passages of the same pages stay in the index.
"""

from __future__ import annotations

import re

from pfpl.rag.text import Chunk, Page, tokenize

NUMBERED = re.compile(r"^\d{1,2}[ab]?\. ")
LONG = 60  # characters: lines of the indicator column are longer, the other columns narrower


def indicator_lines(lines: list[str], start: int) -> list[str]:
    """Lines of the indicator that begins at `start`, without the neighbouring columns.

    The block ends at the next numbered item, or at a short line that does not continue a
    sentence: after a full stop, or after another short line (the end of a paragraph).
    """
    out = [lines[start]]
    for line in lines[start + 1 :]:
        prev = out[-1]
        if not line or NUMBERED.match(line):
            break
        if len(line) < LONG and (len(prev) < LONG or prev.endswith(".")):
            break
        out.append(line)
    return out


def find_indicator(pages: list[Page], number: int, title: str) -> tuple[Page, int] | None:
    """Page and line where indicator `number` starts.

    Recommended actions are numbered too, so the line must also share most of its words with
    the indicator title (whose wording differs slightly between the site and the PDF).
    """
    want = set(tokenize(title))
    best, best_share = None, 0.5
    for p in pages:
        lines = p.text.split("\n")
        for n, line in enumerate(lines):
            if line.startswith(f"{number}. "):
                got = set(tokenize(line.split(". ", 1)[1]))
                share = len(got & want) / max(len(got), 1)
                if share > best_share:  # strict: the first of two identical pages wins
                    best, best_share = (p, n), share
    return best


def indicator_cards(pages: list[Page], indicators: list[dict], doc_id: str) -> list[Chunk]:
    """One card per indicator. Raises if an indicator is not found in the document."""
    doc = [p for p in pages if p.doc_id == doc_id]
    if not doc:
        return []  # document not downloaded: corpus_qa.csv already reports it as missing
    cards, missing = [], []
    for ind in indicators:
        found = find_indicator(doc, ind["id"], ind["title"])
        if found is None:
            missing.append(ind["id"])
            continue
        page, n = found
        cards.append(
            Chunk(
                f"{doc_id}:p{page.page}:i{ind['id']}",
                doc_id,
                page.city,
                page.title,
                page.page,
                " ".join(indicator_lines(page.text.split("\n"), n)),
                aid=f"Indicatore MUFPP {ind['id']}, {ind['category']}: {ind['search_it']}.",
            )
        )
    if missing:
        raise ValueError(f"indicators not found in {doc_id}: {missing}")
    return cards
