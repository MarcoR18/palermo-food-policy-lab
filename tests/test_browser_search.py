"""Keyword search for the dashboard: rights per document, routing, Python/JavaScript parity."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pfpl.rag import browser_search as B
from pfpl.rag.text import Chunk

JS = Path(__file__).resolve().parents[1] / "src" / "pfpl" / "templates" / "search.js"
ROUTING = {
    "city_aliases": {"Milano": ["milano"], "Torino": ["torino"], "MUFPP": ["mufpp"]},
    "out_of_scope_places": ["palermo"],
}
MANIFEST = {
    d: {"city": c, "title": t, "url": f"https://example.org/{d}.pdf"}
    for d, c, t in [
        ("MI_1", "Milano", "Linee di indirizzo"),
        ("TO_1", "Torino", "Guida"),
        ("TO_2", "Torino", "Atlante"),
        ("MU_1", "MUFPP", "Framework"),
    ]
}
TEXTS = [
    ("MI_1", 1, "Le mense scolastiche di Milano servono pasti biologici ogni giorno " * 3),
    ("MI_1", 2, "Il recupero delle eccedenze alimentari nei mercati rionali"),
    ("TO_1", 4, "Torino sostiene i mercati rionali e la ristorazione scolastica sostenibile"),
    ("TO_2", 9, "Porta Palazzo è il mercato più grande e recupera eccedenze"),
    ("MU_1", 3, "Indicator: share of school meals with sustainable food"),
]
CHUNKS = [Chunk(f"{d}:p{p}:c0", d, MANIFEST[d]["city"], MANIFEST[d]["title"], p, t)
          for d, p, t in TEXTS]
RIGHTS = {
    "MI_1": {"display": "full", "basis": "act"},
    "TO_1": {"display": "head", "basis": "none found"},
    "TO_2": {"display": "link", "basis": "all rights reserved"},
    "MU_1": {"display": "full", "basis": "CC"},
}


def make(rights=RIGHTS, head_words=5):
    return B.build_index(CHUNKS, MANIFEST, rights, ROUTING, head_words=head_words)


def test_rights_decide_what_text_is_published():
    idx = make()
    text = {idx["docs"][d]["id"]: (t, cut) for d, _, t, cut in idx["passages"]}
    assert text["MI_1"][0].startswith("Il recupero")  # full (last MI_1 passage)
    assert text["TO_1"] == ("Torino sostiene i mercati rionali", True)  # first 5 words only
    assert text["TO_2"] == ("", False)  # link only: no text at all
    blob = json.dumps(idx, ensure_ascii=False)
    assert "Porta Palazzo" not in blob and "ristorazione scolastica sostenibile" not in blob


def test_indicator_cards_are_left_out():
    card = Chunk("MU_1:p3:i1", "MU_1", "MUFPP", "Framework", 3, "1. Card text", aid="mense")
    assert B.build_index(CHUNKS + [card], MANIFEST, RIGHTS, ROUTING, head_words=5) == make()


def test_excluded_and_missing_documents():
    idx = make({**RIGHTS, "TO_2": {"display": "exclude", "basis": "x"}})
    assert "TO_2" not in [d["id"] for d in idx["docs"]]
    with pytest.raises(ValueError, match="TO_2"):
        make({k: v for k, v in RIGHTS.items() if k != "TO_2"})


def test_stemming_and_routing():
    idx = make()
    first = idx["passages"][B.search(idx, "mensa scolastica", 1)[0]]
    assert idx["docs"][first[0]]["id"] == "MI_1"  # "mensa" matches "mense"
    ids = B.search(idx, "eccedenze nei mercati a Torino", 5)
    assert {idx["docs"][idx["passages"][i][0]]["city"] for i in ids} == {"Torino"}
    both = B.search(idx, "mercati rionali a Milano e Torino", 4)
    assert {idx["docs"][idx["passages"][i][0]]["city"] for i in both} == {"Milano", "Torino"}
    assert B.search(idx, "mense scolastiche a Palermo") == []  # outside the corpus
    assert B.search(idx, "parola inesistente") == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_returns_the_same_passages(tmp_path):
    idx = make()
    qs = ["Cosa prevede Milano sulla mensa scolastica?", "mensa scolastica",
          "eccedenze nei mercati a Torino", "mercati rionali a Milano e Torino",
          "school meals MUFPP", "mense scolastiche a Palermo", "Porta Palazzo"]
    (tmp_path / "i.json").write_text(json.dumps(idx), encoding="utf-8")
    (tmp_path / "q.json").write_text(json.dumps(qs), encoding="utf-8")
    run = (f"const S=require({json.dumps(str(JS))}),fs=require('fs');"
           f"const s=S.open(JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 'i.json'))})));"
           f"const q=JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 'q.json'))}));"
           "console.log(JSON.stringify(q.map(x=>s.search(x,10).ids)))")
    out = subprocess.run(["node", "-e", run], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [B.search(idx, q, 10) for q in qs]


def test_light_stem_and_question_words():
    assert B.stem("mensa") == B.stem("mense") == "mens"
    assert B.stem("scolastiche") == B.stem("scolastica")
    assert B.stem("ristorazione") != B.stem("ristoranti")
    assert B.query_terms("Cosa prevede Milano sulla ristorazione scolastica?") == [
        "milan", "ristorazion", "scolastic"]


def test_example_answers_are_checked_against_the_cited_pages():
    pages = {("MI_005", 3): "Milano Ristorazione serve 85.000 pasti al giorno.",
             ("BA_001", 8): "delibera n. 37/25 del 2025"}
    titles = {"MI_005": "Food Policy Milano 2015-2020"}
    ok = ("Milano Ristorazione serves 85,000 meals a day [MI_005 p.3]. "
          "Bari approved resolution no. 37/25 in 2025 [BA_001 p.8].")
    assert B.check_example(ok, pages, titles) == []
    assert B.check_example("It serves 90,000 meals [MI_005 p.3].", pages, titles) == [
        "number 90,000 not on MI_005 p.3"]
    assert B.check_example("It started in 2015 [MI_005 p.3].", pages, titles) == []  # title
    assert B.check_example("A claim with no source.", pages, titles)[0].startswith("no citation")
    assert B.check_example("Wrong page [MI_005 p.4].", pages, titles) == [
        "page not in corpus: MI_005 p.4"]
    two = "An uncited claim. Milano Ristorazione serves 85,000 meals a day [MI_005 p.3]."
    assert B.check_example(two, pages, titles) == ["no citation: An uncited claim."]
