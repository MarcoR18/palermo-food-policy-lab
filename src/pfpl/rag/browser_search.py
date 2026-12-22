"""Keyword search over the policy corpus that runs in the visitor's browser.

The dashboard is a static page, so the embedding model and the reranker of the full RAG
cannot run there. This module builds a small index that the page searches with BM25 in
plain JavaScript (``src/pfpl/templates/search.js``), and runs the very same search in
Python so that it can be evaluated on the gold set with the code of ``evaluate.py``.

Words are matched on a light stem: accents and case removed, and for words of five letters
or more the final vowel (or -he/-hi) dropped, so "mensa" finds "mense" and "scolastica" finds
"scolastiche", while "ristorazione" and "ristoranti" stay apart. Snowball Italian stemming was
tried first (2026-12-21): one more question in the top 5 of the gold set, within noise, but it
merged words such as "ristorazione"/"ristoranti", and the author found the results off topic.
Common question words ("prevede", "previsti", ...) are dropped from the query only.

What each document may show is set in ``config/search_rights.csv``:

* ``full``: the passage text is published (official acts, open licences);
* ``head``: only the first ``head_words`` words of the passage, the query words found in it
  and the link to the PDF page (documents with no licence found);
* ``link``: no text, only document, page, the query words found and the link;
* ``exclude``: the document is not searchable.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pfpl.rag.text import STOPWORDS, Chunk, strip_accents

DISPLAY = ("full", "head", "link", "exclude")
WORD = re.compile(r"[^\W_]+")


def words(s: str) -> list[str]:
    """Lower-case, accent-free word forms without stopwords (same rule as the page)."""
    out = []
    for w in WORD.findall(s.lower()):
        a = strip_accents(w)
        if len(a) >= 2 and a not in STOPWORDS:
            out.append(a)
    return out


def stem(w: str) -> str:
    """Light stem of an accent-free word (same rule in search.js)."""
    return re.sub(r"(he|hi|[aeio])$", "", w) if len(w) > 4 else w


def terms(s: str) -> list[str]:
    return [stem(w) for w in words(s)]


# Words of questions that say nothing about the topic; dropped from the query only.
QUESTION_WORDS = frozenset(
    "prevede prevedono previsto prevista previsti previste fa fanno fatto fatta fatti citati "
    "citato citata citate esiste esistono ha hanno viene vengono stato stata stati state "
    "sul sulla sui sulle riguardo dice dicono what which does".split()
)


def query_terms(q: str) -> list[str]:
    return list(dict.fromkeys(stem(w) for w in words(q) if w not in QUESTION_WORDS))


def load_rights(path: str | Path) -> dict[str, dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        rows = {r["doc_id"]: r for r in csv.DictReader(f)}
    bad = {d: r["display"] for d, r in rows.items() if r["display"] not in DISPLAY}
    if bad:
        raise ValueError(f"unknown display value in {path}: {bad}")
    return rows


def build_index(
    chunks: list[Chunk],
    manifest: dict[str, dict[str, str]],
    rights: dict[str, dict[str, str]],
    routing: dict[str, Any],
    head_words: int = 40,
    k1: float = 1.2,
    b: float = 0.75,
) -> dict[str, Any]:
    """Everything the page needs, as one JSON-ready dict.

    Every document of the index must have a row in `rights`, so that nothing is published
    by default. The text that BM25 sees is the chunk header (city and title) plus the
    passage, as in the full RAG. The indicator cards of the full RAG (cards.py) are left
    out: they repeat text of pages that are already here.
    """
    missing = sorted({c.doc_id for c in chunks} - set(rights))
    if missing:
        raise ValueError(f"no row in search_rights.csv for: {', '.join(missing)}")
    keep = [c for c in chunks if rights[c.doc_id]["display"] != "exclude" and not c.aid]
    bodies = [f"{c.city} {c.title} {c.text}" for c in keep]
    doc_ids = sorted({c.doc_id for c in keep})
    docs = []
    for d in doc_ids:
        m, r = manifest[d], rights[d]
        docs.append(
            {
                "id": d,
                "city": m["city"],
                "title": m["title"],
                "issuer": m.get("issuer", ""),
                "date": m.get("date", ""),
                "url": m["url"],
                "pdf": m.get("local_path", m["url"]).lower().endswith(".pdf"),
                "display": r["display"],
                "rights": r["basis"],
            }
        )
    pos = {d: i for i, d in enumerate(doc_ids)}
    passages, lengths, inv = [], [], {}
    for pid, (c, body) in enumerate(zip(keep, bodies, strict=True)):
        disp = rights[c.doc_id]["display"]
        ws = c.text.split()
        text = c.text if disp == "full" else " ".join(ws[:head_words]) if disp == "head" else ""
        passages.append([pos[c.doc_id], c.page, text, len(ws) > head_words and disp == "head"])
        tt = terms(body)
        lengths.append(len(tt))
        for t, n in Counter(tt).items():
            inv.setdefault(t, []).extend([pid, n])
    return {
        "version": 1,
        "bm25": {"k1": k1, "b": b, "avgdl": sum(lengths) / max(len(lengths), 1)},
        "stopwords": sorted(STOPWORDS),
        "question_words": sorted(QUESTION_WORDS),
        "routing": routing,
        "docs": docs,
        "passages": passages,
        "lengths": lengths,
        "postings": inv,
    }


# --------------------------------------------------------------------------- search


def analyse(q: str, routing: dict[str, Any]) -> dict[str, Any]:
    """Cities named in the question, MUFPP mention and places outside the corpus.

    Same rules as `retrieval.analyse_query`, restated on plain data so that the page can
    apply them too.
    """
    qn = " " + re.sub(r"[^a-z0-9 ]", " ", strip_accents(q.lower())) + " "
    cities, mufpp = [], False
    for city, aliases in routing["city_aliases"].items():
        if any(f" {strip_accents(a)} " in qn for a in aliases):
            if city == "MUFPP":
                mufpp = True
            else:
                cities.append(city)
    if mufpp and "Milano" in cities and " milano " not in qn:
        cities.remove("Milano")
    oos = [p for p in routing["out_of_scope_places"] if f" {p} " in qn]
    return {"cities": cities, "mufpp": mufpp, "out_of_scope": oos}


def scores(index: dict[str, Any], query: str) -> dict[int, float]:
    """BM25 (Okapi) score of every passage that contains at least one query term."""
    p = index["bm25"]
    n = len(index["lengths"])
    out: dict[int, float] = {}
    for t in query_terms(query):
        post = index["postings"].get(t)
        if not post:
            continue
        df = len(post) // 2
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        for i in range(0, len(post), 2):
            pid, tf = post[i], post[i + 1]
            dl = index["lengths"][pid]
            s = idf * tf * (p["k1"] + 1) / (tf + p["k1"] * (1 - p["b"] + p["b"] * dl / p["avgdl"]))
            out[pid] = out.get(pid, 0.0) + s
    return out


def search(
    index: dict[str, Any], query: str, top_k: int = 10, cities: list[str] | None = None
) -> list[int]:
    """Passage ids, best first, with the city routing of `retrieval.search_routed`.

    `cities` overrides the cities found in the question (the page's city filter).
    A question about a place outside the corpus returns nothing.
    """
    info = analyse(query, index["routing"])
    if info["out_of_scope"] and not cities:
        return []
    sc = scores(index, query)
    city_of = [index["docs"][d]["city"] for d, *_ in index["passages"]]

    def ranked(allowed: set[str] | None) -> list[int]:
        ids = [i for i in sc if allowed is None or city_of[i] in allowed]
        return sorted(ids, key=lambda i: (-sc[i], i))

    named = cities or info["cities"]
    if len(named) <= 1:
        allowed = set(named) | ({"MUFPP"} if info["mufpp"] else set()) if named else None
        return ranked(allowed)[:top_k]
    buckets = list(named) + (["MUFPP"] if info["mufpp"] else [])
    per = max(2, -(-top_k // len(buckets)))
    lists = [ranked({c})[:per] for c in buckets]
    out: list[int] = []
    for r in range(per):
        for lst in lists:
            if r < len(lst) and lst[r] not in out:
                out.append(lst[r])
    return out[:top_k]


# --------------------------------------------------------------------------- examples

CITE = re.compile(r"\[([A-Z]+_\d+) p\.(\d+)\]")
NUMBER = re.compile(r"\d[\d.,]*\d|\d")
SENTENCE = re.compile(r"(?<=[.;!?])\s+(?=[A-Z\"“])")  # "no. 8" does not split: digit follows


def _num(s: str) -> str:
    return re.sub(r"[.,]", "", s.rstrip(".,"))


def check_example(answer: str, pages: dict[tuple[str, int], str],
                  titles: dict[str, str]) -> list[str]:
    """Problems of one written example answer: sentences without a citation, citations of
    pages that are not in the corpus, numbers absent from the cited pages (or the cited
    documents' titles). Thousands separators are ignored, so "85,000" matches "85.000"."""
    problems = []
    for sent in SENTENCE.split(answer.strip()):
        cites = [(d, int(p)) for d, p in CITE.findall(sent)]
        if not cites:
            problems.append(f"no citation: {sent[:60]}")
            continue
        missing = [f"{d} p.{p}" for d, p in cites if (d, p) not in pages]
        if missing:
            problems.append(f"page not in corpus: {', '.join(missing)}")
            continue
        src = " ".join(pages[c] + " " + titles.get(c[0], "") for c in cites)
        found = {_num(t) for t in NUMBER.findall(src)}
        where = ", ".join(f"{d} p.{p}" for d, p in cites)
        for n in NUMBER.findall(CITE.sub("", sent)):
            for part in n.split("/"):
                if part and _num(part) not in found:
                    problems.append(f"number {part} not on {where}")
    return problems
