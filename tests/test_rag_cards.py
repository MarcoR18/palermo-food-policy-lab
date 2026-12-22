"""Indicator cards: one passage per MUFPP indicator (offline, small made-up page)."""

from __future__ import annotations

import pytest

pytest.importorskip("rank_bm25")

from pfpl.rag import pipeline as P  # noqa: E402
from pfpl.rag.cards import indicator_cards  # noqa: E402
from pfpl.rag.generate import build_context  # noqa: E402
from pfpl.rag.retrieval import HybridIndex  # noqa: E402
from pfpl.rag.text import Chunk, Page, chunk_header  # noqa: E402

# Same layout as the framework: narrow columns (outcome, action) around the indicator column.
TABLE = """WORK STREAM OUTCOME AREA RECOMMENDED ACTION INDICATOR
Food waste
11. Convene food system
actors on food waste.
11. Total annual volume of food losses and waste in the municipal area.
Measures the decrease in the total annual volume of food losses and waste over the whole
urban supply chain.
Food loss and waste
policies are developed.
12. Presence of policies that address food waste prevention, recovery and
redistribution.
Measures the presence of policies on safe and nutritious food for human consumption.
References
1. Someone. 2018. A report."""
PAGES = [
    Page("FW", "MUFPP", "Framework", 7, TABLE),
    Page("FW", "MUFPP", "Framework", 8, TABLE),  # the framework prints each table twice
]
IND = [
    {
        "id": 11,
        "category": "Food waste",
        "title": "Total annual volume of food losses & waste",
        "search_it": "spreco alimentare",
    },
    {
        "id": 12,
        "category": "Food waste",
        "title": "Presence of policies that address food waste prevention",
        "search_it": "recupero eccedenze",
    },
]


def test_card_holds_one_indicator_verbatim_from_the_first_page():
    a, b = indicator_cards(PAGES, IND, "FW")
    assert a.text == (
        "11. Total annual volume of food losses and waste in the municipal area. "
        "Measures the decrease in the total annual volume of food losses and waste over the "
        "whole urban supply chain."
    )  # not the action with the same number, nor the column that follows
    assert b.text.startswith("12. Presence of policies") and b.text.endswith("human consumption.")
    assert "redistribution. Measures" in b.text
    assert (a.doc_id, a.page, a.chunk_id) == ("FW", 7, "FW:p7:i11")


def test_missing_indicator_is_an_error_but_a_missing_document_is_not():
    ghost = {"id": 13, "category": "x", "title": "Something never printed", "search_it": "y"}
    with pytest.raises(ValueError, match=r"\[13\]"):
        indicator_cards(PAGES, [*IND, ghost], "FW")
    assert indicator_cards(PAGES, IND, "OTHER") == []


def test_search_terms_are_indexed_but_never_shown():
    cards = indicator_cards(PAGES, IND, "FW")
    index = HybridIndex(cards + [Chunk("X:p1:c0", "X", "MUFPP", "Other", 1, "altro testo")], None)
    hits = index.search("recupero delle eccedenze", top_k=2)
    assert hits[0].chunk.chunk_id == "FW:p7:i12"
    assert "recupero eccedenze" in chunk_header(hits[0].chunk)
    assert "eccedenze" not in build_context(hits, 1)


def test_cards_survive_saving_and_old_indexes_still_load(tmp_path):
    cards = indicator_cards(PAGES, IND, "FW")
    HybridIndex(cards, None).save(tmp_path)
    assert HybridIndex.load(tmp_path).chunks == cards
    old = {k: v for k, v in cards[0].to_dict().items() if k != "aid"}
    assert Chunk(**old).aid == ""


def test_make_chunks_follows_the_config():
    cfg = P.load_config()
    ic = cfg["indicator_cards"]
    assert ic["enabled"] and (P.ROOT / ic["indicators"]).exists()
    page = Page("ZZ", "Bari", "T", 1, "una pagina qualunque")
    assert [c.aid for c in P.make_chunks(cfg, [page])] == [""]  # framework not downloaded
    off = {**cfg, "indicator_cards": {**ic, "enabled": False}}
    assert len(P.make_chunks(off, [page])) == 1
    assert cfg["generation"]["max_context_passages"] <= cfg["retrieval"]["top_k"]
