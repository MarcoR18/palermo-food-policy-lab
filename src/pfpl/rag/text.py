"""Text extraction (PDF/HTML, page by page), cleaning, tokenisation and chunking.

Every chunk keeps `doc_id` and the 1-based PDF `page`, and never crosses a page boundary,
so a citation `[doc_id p.N]` always points to one physical page.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class Page:
    doc_id: str
    city: str
    title: str
    page: int
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    city: str
    title: str
    page: int
    text: str
    aid: str = ""  # search terms added by this project: indexed, never shown or cited

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- extraction


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("­", "")  # soft hyphen
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)  # de-hyphenate line breaks
    s = re.sub(r"[ \t ]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out = []
    for p in reader.pages:
        try:
            out.append(clean_text(p.extract_text() or ""))
        except Exception:  # malformed page: keep the slot
            out.append("")
    return out


def strip_running_lines(texts: list[str], min_pages: int = 5, share: float = 0.8) -> list[str]:
    """Drop lines repeated on most pages of a document (running headers, digital-copy stamps).

    A stamp printed over a scanned page would otherwise count as page text, hide the scan from
    corpus_qa.csv and fill the index with identical chunks.
    """
    if len(texts) < min_pages:
        return texts
    seen = Counter(line for t in texts for line in set(t.split("\n")))
    running = {line for line, n in seen.items() if line and n >= share * len(texts)}
    return [
        clean_text("\n".join(line for line in t.split("\n") if line not in running)) for t in texts
    ]


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg", "form"}
    BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "tr", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def extract_html_text(path: Path) -> str:
    raw = path.read_bytes().decode("utf-8", errors="replace")
    m = re.search(r"<main\b.*?</main>", raw, flags=re.S | re.I)  # main content if present
    p = _HTMLText()
    p.feed(m.group(0) if m else raw)
    return clean_text("".join(p.parts))


def load_document_pages(doc_id: str, city: str, title: str, path: Path) -> list[Page]:
    if path.suffix.lower() == ".pdf":
        texts = strip_running_lines(extract_pdf_pages(path))
    else:
        texts = [extract_html_text(path)]
    return [Page(doc_id, city, title, i + 1, t) for i, t in enumerate(texts)]


# --------------------------------------------------------------------------- tokenising

STOPWORDS = set(
    """
a ad al alla alle allo agli ai anche che chi ci con cui da dal dalla dalle dallo dagli dai de
degli dei del della delle dello di e ed gli i il in la le lo ma ne nei nel nella nelle nello
negli o per piu quale quali quanto quella quelle quello questa queste questo se si sia sono su
sul sulla sulle sullo sugli sui tra fra un una uno come dove quando non e' è ha hanno essere
essere stato stata viene vengono cosa qual quali secondo
the of and to in for on by with as at from or an be is are was were this that these those it
its which what who how does do did has have
""".split()
)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def tokenize(s: str) -> list[str]:
    """Lower-case, accent-free word tokens without stopwords; light Italian/English stemming."""
    toks = re.findall(r"[a-z0-9]+", strip_accents(s.lower()))
    out = []
    for t in toks:
        if t in STOPWORDS or len(t) < 2:
            continue
        if len(t) > 5:  # crude stemming: mercati/mercato -> mercat
            t = re.sub(r"(zioni|zione|mente|ita|ivi|ive|i|e|o|a|s)$", "", t)
        out.append(t)
    return out


# --------------------------------------------------------------------------- chunking


def chunk_pages(
    pages: list[Page], max_words: int = 180, overlap_words: int = 40, min_words: int = 25
) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks: list[Chunk] = []
    step = max_words - overlap_words
    for pg in pages:
        words = pg.text.split()
        if not words:
            continue
        spans = []
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            spans.append((start, end))
            if end == len(words):
                break
            start += step
        if len(spans) > 1 and spans[-1][1] - spans[-1][0] < min_words + overlap_words:
            spans[-2] = (spans[-2][0], spans[-1][1])  # merge a short tail
            spans.pop()
        for n, (s, e) in enumerate(spans):
            chunks.append(
                Chunk(
                    f"{pg.doc_id}:p{pg.page}:c{n}",
                    pg.doc_id,
                    pg.city,
                    pg.title,
                    pg.page,
                    " ".join(words[s:e]),
                )
            )
    return chunks


def chunk_header(c: Chunk) -> str:
    """Context header prepended to each passage before indexing (city, document title, aid)."""
    return f"[{c.city} | {c.title}] " + (f"{c.aid} " if c.aid else "")
