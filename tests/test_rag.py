"""Offline tests for the food-policy RAG (no model download, no network)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rank_bm25")

from pfpl.rag import evaluate as E  # noqa: E402
from pfpl.rag.generate import (  # noqa: E402
    NOT_IN_CORPUS,
    answer_question,
    clean_model_output,
    extractive_answer,
    ollama_answer,
    parse_citations,
)
from pfpl.rag.mufpp import build_matrix, cohen_kappa, coverage, score_human  # noqa: E402
from pfpl.rag.pipeline import load_config  # noqa: E402
from pfpl.rag.retrieval import HybridIndex, analyse_query, rrf  # noqa: E402
from pfpl.rag.text import Page, chunk_pages, extract_html_text, tokenize  # noqa: E402
from pfpl.validate import validate_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (cosine ~ lexical overlap)."""

    dim = 256

    def encode(self, texts, is_query=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


PAGES = [
    Page(
        "MI_001",
        "Milano",
        "Linee di indirizzo Food Policy",
        1,
        "La Food Policy di Milano individua cinque priorità. Garantire cibo sano e acqua "
        "potabile a tutti. Promuovere la sostenibilità del sistema alimentare.",
    ),
    Page(
        "MI_001",
        "Milano",
        "Linee di indirizzo Food Policy",
        2,
        "Gli hub di quartiere contro lo spreco alimentare recuperano le eccedenze dei "
        "supermercati e le redistribuiscono alle famiglie in difficoltà.",
    ),
    Page(
        "RM_001",
        "Roma",
        "Deliberazione AC 38/2021",
        1,
        "Roma Capitale istituisce il Consiglio del Cibo, organo consultivo che definisce e "
        "monitora la food policy della città con le realtà del territorio.",
    ),
    Page(
        "RM_001",
        "Roma",
        "Deliberazione AC 38/2021",
        3,
        "I mercati rionali saranno valorizzati favorendo il rientro dei produttori agricoli "
        "diretti dell'Agro Romano.",
    ),
    Page(
        "MUFPP_001",
        "MUFPP",
        "Milan Urban Food Policy Pact",
        1,
        "The Pact includes a Framework for Action with 37 recommended actions in six "
        "categories, signed in Milan on 15 October 2015.",
    ),
]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def index():
    chunks = chunk_pages(PAGES, max_words=40, overlap_words=10, min_words=5)
    emb = FakeEmbedder()
    return HybridIndex(chunks, HybridIndex.embed_chunks(chunks, emb), emb)


# ------------------------------------------------------------------ text


def test_tokenize_accents_stopwords_stemming():
    toks = tokenize("La città e i Mercati rionali; il mercato")
    assert "citta" in toks and "la" not in toks
    assert tokenize("mercati") == tokenize("mercato")


def test_chunks_never_cross_pages_and_overlap():
    long = Page("X_001", "Milano", "t", 4, " ".join(f"w{i}" for i in range(500)))
    ch = chunk_pages([long, PAGES[0]], max_words=180, overlap_words=40, min_words=25)
    assert {c.page for c in ch if c.doc_id == "X_001"} == {4}
    x = [c for c in ch if c.doc_id == "X_001"]
    assert x[0].text.split()[-40:] == x[1].text.split()[:40]  # overlap
    assert all(len(c.text.split()) <= 180 + 65 for c in x)  # tail merge bound
    assert " ".join(c.text for c in x).split()[-1] == "w499"  # nothing lost
    assert len({c.chunk_id for c in ch}) == len(ch)


def test_chunk_overlap_validation():
    with pytest.raises(ValueError):
        chunk_pages(PAGES, max_words=10, overlap_words=10)


def test_html_extraction_skips_scripts(tmp_path):
    p = tmp_path / "x.html"
    p.write_text(
        "<html><script>var a=1</script><main><h1>Consiglio del cibo</h1>"
        "<p>Istituito con delibera n. 38</p></main><footer>cookie</footer></html>",
        encoding="utf-8",
    )
    t = extract_html_text(p)
    assert "Consiglio del cibo" in t and "delibera n. 38" in t
    assert "var a" not in t and "cookie" not in t


# ------------------------------------------------------------------ query analysis / retrieval


def test_analyse_query(cfg):
    def a(q):
        return analyse_query(q, cfg["city_aliases"], cfg["out_of_scope_places"])

    assert a("Confronta Milano e Roma").cities == ["Milano", "Roma"]
    i = a("Quante categorie ha il Milan Urban Food Policy Pact?")
    assert i.mentions_mufpp and i.cities == []
    assert a("Qual è il budget della food policy di Palermo?").out_of_scope == ["palermo"]
    assert a("Consiglio del Cibo di Roma Capitale").cities == ["Roma"]


def test_rrf_prefers_items_ranked_high_in_both():
    s = rrf([[1, 2, 3], [2, 1, 4]], k=60)
    assert max(s, key=s.get) in (1, 2) and s[4] < s[2]


def test_city_filter_and_quota(index, cfg):
    info = analyse_query("mercati rionali a Roma", cfg["city_aliases"], cfg["out_of_scope_places"])
    hits = index.search_routed("mercati rionali a Roma", info, top_k=3)
    assert hits and all(h.chunk.city == "Roma" for h in hits)
    assert hits[0].chunk.page == 3
    info2 = analyse_query(
        "Confronta Milano e Roma sul cibo", cfg["city_aliases"], cfg["out_of_scope_places"]
    )
    hits2 = index.search_routed("governance del cibo Milano Roma", info2, top_k=4)
    assert {h.chunk.city for h in hits2} == {"Milano", "Roma"}


def test_bm25_only_mode_without_embeddings():
    chunks = chunk_pages(PAGES, 40, 10, 5)
    idx = HybridIndex(chunks, None, None)
    hits = idx.search("hub spreco eccedenze", top_k=2)
    assert hits[0].chunk.doc_id == "MI_001" and hits[0].chunk.page == 2
    assert math.isnan(hits[0].dense)


def test_index_save_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    idx2 = HybridIndex.load(tmp_path, FakeEmbedder())
    assert len(idx2.chunks) == len(index.chunks)
    assert idx2.search("Consiglio del Cibo", 1)[0].chunk.doc_id == "RM_001"


# ------------------------------------------------------------------ generation


def test_extractive_answer_cites_pages(index):
    hits = index.search("Che cosa fanno gli hub di quartiere contro lo spreco?", 3)
    a = extractive_answer(
        "Che cosa fanno gli hub di quartiere contro lo spreco?", hits, abstain_min_dense=0.0
    )
    assert not a.abstained and "MI_001 p.2" in a.citations


def test_extractive_abstains_on_low_similarity(index):
    hits = index.search("prezzo del biglietto dello stadio", 3)
    a = extractive_answer("prezzo del biglietto dello stadio", hits, abstain_min_dense=0.99)
    assert a.abstained and a.answer == NOT_IN_CORPUS


def test_scope_guard(index, cfg):
    q = "Qual è il budget annuale della food policy del Comune di Palermo?"
    info = analyse_query(q, cfg["city_aliases"], cfg["out_of_scope_places"])
    a = answer_question(q, index, cfg, info, "extractive")
    assert a.abstained and a.abstain_reason == "scope_guard"


def test_parse_citations_drops_invalid(index):
    hits = index.search("Consiglio del Cibo", 2)
    cites, invalid = parse_citations("Il Consiglio esiste [1]. Altro [7].", hits, n_ctx=2)
    assert cites == [hits[0].cite] and invalid == 1


# Outputs modelled on real qwen2.5 7B answers (eval run of 2026-12-14).
STRAY_MARKER_OUTPUTS = [
    # real answer, then a bare trailing marker (10 of 36 answers in that run)
    "Il Comune ha introdotto una riduzione della TARI per chi dona [2]. NOT_IN_CORPUS",
    # real answer without citations, then the marker
    "Milano Ristorazione fornisce circa 85.000 pasti al giorno nelle scuole. NOT_IN_CORPUS",
    # real answer, then the marker and a note on an unused passage
    "Stoviglie riutilizzabili e prodotti biologici [1]. NOT_IN_CORPUS [4] non aggiunge "
    "informazioni specifiche sui criteri.",
]
ABSTENTION_OUTPUTS = [
    "NOT_IN_CORPUS",
    "  NOT_IN_CORPUS.\n",
    "[3] NOT_IN_CORPUS",
    "Non lo so (NOT_IN_CORPUS)",
    # refusal written in mixed case, with a note and a second marker (Q019 in that run)
    "Non_in_corpus [4] descrive il sommario del documento senza specificare misure. NOT_IN_CORPUS",
    "not in corpus",
]


@pytest.mark.parametrize("raw", STRAY_MARKER_OUTPUTS)
def test_trailing_marker_after_real_answer_is_removed(raw):
    text, abstained, stray = clean_model_output(raw)
    assert not abstained and stray
    assert "CORPUS" not in text.upper() and "non aggiunge" not in text
    assert len(text.split()) >= 5


@pytest.mark.parametrize("raw", ABSTENTION_OUTPUTS)
def test_marker_alone_is_an_abstention(raw):
    assert clean_model_output(raw) == (NOT_IN_CORPUS, True, False)


def test_answer_without_marker_is_unchanged():
    raw = "Il Consiglio del Cibo è stato istituito nel 2021 [1]."
    assert clean_model_output(raw) == (raw, False, False)


def test_ollama_answer_drops_marker_and_citations_after_it(index, monkeypatch):
    hits = index.search("Consiglio del Cibo", 2)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Il Consiglio esiste [1]. NOT_IN_CORPUS [2] non è pertinente."}

    monkeypatch.setattr("pfpl.rag.generate.requests.post", lambda *a, **k: FakeResponse())
    a = ollama_answer("Consiglio del Cibo?", hits, "http://localhost:11434", "m", n_ctx=2)
    assert not a.abstained and a.stray_marker
    assert a.citations == [hits[0].cite]
    assert a.answer == f"Il Consiglio esiste [{hits[0].cite}]."


def test_ollama_answer_abstains_on_marker(index, monkeypatch):
    hits = index.search("Consiglio del Cibo", 2)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Non_in_corpus"}

    monkeypatch.setattr("pfpl.rag.generate.requests.post", lambda *a, **k: FakeResponse())
    a = ollama_answer("Consiglio del Cibo?", hits, "http://localhost:11434", "m", n_ctx=2)
    assert a.abstained and a.abstain_reason == "model" and a.answer == NOT_IN_CORPUS


# ------------------------------------------------------------------ evaluation


def test_gold_parsing_and_metrics():
    row = pd.Series({"source_doc_id": "RM_001", "source_page": "3;4", "alt_sources": "RM_002:7"})
    gold = E.parse_gold(row)
    assert gold == [("RM_001", 3), ("RM_001", 4), ("RM_002", 7)]
    assert E.parse_gold(pd.Series({"source_doc_id": "TODO", "source_page": "TODO"})) == []
    m = E.retrieval_metrics([("MI_001", 1), ("RM_001", 5), ("RM_002", 7)], gold)
    assert m["recall@1"] == 0 and m["recall@3"] == 1 and m["mrr@10"] == pytest.approx(0.5)
    c = E.citation_metrics(["RM_001 p.2", "MI_001 p.1"], gold)  # p.2 within ±1 of 3
    assert c["citation_precision"] == 0.5 and c["citation_recall"] == 1.0


def test_answer_proxies():
    assert E.token_f1("Il Consiglio del Cibo [RM_001 p.1]", "Consiglio del Cibo") > 0.8
    assert E.numbers_match("approvata nel 2021 con delibera 38", "delibera n. 38 del 2021") == 1.0
    assert math.isnan(E.numbers_match("x", "nessun numero"))


def test_bootstrap_ci_contains_mean():
    x = np.array([0, 1] * 20, dtype=float)
    lo, hi = E.bootstrap_ci(x)
    assert lo < 0.5 < hi


# ------------------------------------------------------------------ MUFPP matrix


def test_mufpp_matrix_and_agreement(index):
    ind = pd.DataFrame(
        [
            {
                "id": 2,
                "category": "Governance",
                "actions": [2],
                "title": "Presence of an active multi-stakeholder food policy and planning",
                "search_it": "consiglio del cibo consulta",
            },
            {
                "id": 44,
                "category": "Food waste",
                "actions": [37],
                "title": "Total annual volume of surplus food recovered and redistributed",
                "search_it": "eccedenze recuperate redistribuzione hub",
            },
        ]
    )
    m = build_matrix(index, ind, ["Milano", "Roma"], top_k=2, evidence_min=0.3, weak_min=0.1)
    assert len(m) == 4 and set(m.status_auto) <= {"evidence", "weak", "none"}
    roma_council = m[(m.city == "Roma") & (m.indicator_id == 2)].iloc[0]
    assert roma_council.citations.startswith("RM_001 p.1")
    assert set(coverage(m).city) == {"Milano", "Roma"}
    m["status_human"] = ["no", "yes", "yes", "no"]
    res = score_human(m)
    assert res["n_reviewed"] == 4 and 0 <= res["accuracy_3class"] <= 1


def test_cohen_kappa_perfect_and_chance():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohen_kappa(list("abab"), list("aabb")) == pytest.approx(0.0)


# ------------------------------------------------------------------ repository files


def test_manifest_valid_and_covers_eval_cities():
    errs = validate_manifest(
        ROOT / "data" / "raw" / "docs" / "corpus_manifest.csv",
        ROOT / "eval" / "rag_eval_set.template.csv",
    )
    assert errs == []


def test_mufpp_indicators_complete():
    import yaml

    d = yaml.safe_load((ROOT / "config" / "mufpp_indicators.yaml").read_text(encoding="utf-8"))
    ids = [i["id"] for i in d["indicators"]]
    assert ids == list(range(1, 45))
    assert {i["category"] for i in d["indicators"]} == {
        "Governance",
        "Sustainable diets and nutrition",
        "Social and economic equity",
        "Food production",
        "Food supply and distribution",
        "Food waste",
    }


def test_read_csv_any_handles_excel_semicolon_cp1252(tmp_path):
    from pfpl.tables import read_csv_any

    p = tmp_path / "x.csv"
    p.write_bytes("qid;question\nQ001;Città e priorità\n".encode("cp1252"))
    df = read_csv_any(p, dtype=str)
    assert list(df.columns) == ["qid", "question"] and df.question[0] == "Città e priorità"


def test_split_sentences_keeps_legal_abbreviations():
    from pfpl.rag.generate import split_sentences

    s = (
        "Consulta istituita con Deliberazione n. 38 del 27 aprile 2021. "
        "Tiene insieme oggi 205 realtà."
    )
    assert split_sentences(s) == [
        "Consulta istituita con Deliberazione n. 38 del 27 aprile 2021.",
        "Tiene insieme oggi 205 realtà.",
    ]
    assert len(split_sentences("Articolo 1 Consiglio del Cibo 1. Roma Capitale istituisce")) == 1


def test_strip_running_lines_reveals_stamped_scans():
    from pfpl.rag.text import strip_running_lines

    stamp = "La presente copia informatica è conforme al documento originale"
    assert strip_running_lines([stamp] * 5 + [stamp + "\ntesto vero"]) == [""] * 5 + ["testo vero"]
    assert strip_running_lines([stamp] * 2) == [stamp] * 2  # too few pages to tell


# ------------------------------------------------------------------ reranker


class FakeReranker:
    """Scores a passage by how many times it contains `word` (a stand-in cross-encoder)."""

    def __init__(self, word):
        self.word, self.calls = word, 0

    def score(self, query, passages):
        self.calls += 1
        return np.array([p.lower().count(self.word) for p in passages], dtype=np.float32)


def test_reranker_reorders_pool_and_reports_scores():
    chunks = chunk_pages(PAGES, 40, 10, 5)
    emb = FakeEmbedder()
    plain = HybridIndex(chunks, HybridIndex.embed_chunks(chunks, emb), emb)
    rr = FakeReranker("agro")
    idx = HybridIndex(chunks, plain.emb, emb, rr)
    q = "Roma cibo"
    base = idx.search(q, top_k=3)  # rerank_pool=0: same as without a reranker
    assert [h.chunk.chunk_id for h in base] == [h.chunk.chunk_id for h in plain.search(q, 3)]
    assert rr.calls == 0 and math.isnan(base[0].rerank)
    hits = idx.search(q, top_k=3, rerank_pool=10)
    assert rr.calls == 1
    assert hits[0].chunk.doc_id == "RM_001" and hits[0].chunk.page == 3  # "Agro Romano"
    assert hits[0].rerank >= hits[1].rerank and [h.rank for h in hits] == [1, 2, 3]


def test_reranker_runs_per_city_on_comparison_questions(cfg):
    chunks = chunk_pages(PAGES, 40, 10, 5)
    emb = FakeEmbedder()
    idx = HybridIndex(chunks, HybridIndex.embed_chunks(chunks, emb), emb, FakeReranker("cibo"))
    info = analyse_query("Confronta Milano e Roma", cfg["city_aliases"], cfg["out_of_scope_places"])
    hits = idx.search_routed("governance del cibo", info, top_k=4, rerank_pool=10)
    assert {h.chunk.city for h in hits} == {"Milano", "Roma"}
    assert idx.reranker.calls == 2


def test_search_kwargs_follow_config(cfg):
    from pfpl.rag.pipeline import reranker_cfg, search_kwargs

    rc = reranker_cfg(cfg)
    assert search_kwargs(cfg, rerank=True)["rerank_pool"] == rc["pool"] > 0
    assert search_kwargs(cfg, rerank=False)["rerank_pool"] == 0
    expected = rc["pool"] if rc["enabled"] else 0
    assert search_kwargs(cfg)["rerank_pool"] == expected


# ------------------------------------------------------------------ constrained answers


def test_split_claims_handles_lists_and_citation_after_full_stop():
    from pfpl.rag.generate import split_claims

    raw = (
        "- Il Consiglio è istituito con Deliberazione n. 38 del 2021. [1]\n"
        "- Ha 205 realtà [1, 2]. Si riunisce ogni anno [2].\n"
        "1. Terzo fatto [3]"
    )
    assert split_claims(raw) == [
        "Il Consiglio è istituito con Deliberazione n. 38 del 2021 [1].",
        "Ha 205 realtà [1, 2].",
        "Si riunisce ogni anno [2].",
        "Terzo fatto [3]",
    ]


def test_numbers_in_normalises_separators():
    from pfpl.rag.generate import numbers_in

    assert numbers_in("16.987.305 pasti, l'84% [3]") == {"16987305", "84"}
    assert numbers_in("1,50 euro e 2.0 kg") == {"1.5", "2"}
    assert numbers_in("dal 2015 al 2021") == {"2015", "2021"}


def _hits_for(index, q, n=3):
    return index.search(q, n)


def test_constrain_output_drops_unsupported_lines(index):
    from pfpl.rag.generate import constrain_output

    hits = _hits_for(index, "Consiglio del Cibo Roma deliberazione")
    k = next(i for i, h in enumerate(hits, 1) if h.chunk.doc_id == "RM_001" and h.chunk.page == 1)
    raw = (
        f"- Roma Capitale istituisce il Consiglio del Cibo [{k}].\n"
        "- È un organo consultivo.\n"  # no citation
        f"- Ha un bilancio di 500.000 euro [{k}].\n"  # number not in the passage
        f"- Delibera 38/2021 [{k}]."  # number from the document title: kept
    )
    c = constrain_output(raw, hits, n_ctx=3, question="Che cos'è il Consiglio del Cibo?")
    assert not c["abstained"]
    assert c["answer"].count("\n") == 1 and "RM_001 p.1" in c["answer"]
    assert len(c["dropped"]) == 2
    assert c["dropped"][0].startswith("no_citation")
    assert c["dropped"][1].startswith("number_not_in_source (500000)")
    assert c["citations"] == ["RM_001 p.1", "RM_001 p.1"]


def test_constrain_output_abstentions(index):
    from pfpl.rag.generate import constrain_output

    hits = _hits_for(index, "Consiglio del Cibo")
    c = constrain_output("NOT_IN_CORPUS", hits, 3)
    assert c["abstained"] and c["abstain_reason"] == "model"
    c = constrain_output("- Un fatto senza fonte.\n- Altro fatto [9].", hits, 3)
    assert c["abstained"] and c["abstain_reason"] == "no_supported_claim" and c["invalid"] == 1


def test_constrain_output_flags_missing_city(index, cfg):
    from pfpl.rag.generate import constrain_output

    q = "Confronta Milano e Roma sugli sprechi"
    info = analyse_query(q, cfg["city_aliases"], cfg["out_of_scope_places"])
    hits = index.search_routed("hub spreco eccedenze consiglio", info, top_k=4)
    k = next(i for i, h in enumerate(hits, 1) if h.chunk.city == "Milano")
    raw = f"- Gli hub recuperano le eccedenze [{k}].\n- Roma: NOT_IN_CORPUS"
    c = constrain_output(raw, hits, n_ctx=4, question=q, cities=info.cities)
    assert c["missing_cities"] == ["Roma"]
    assert c["answer"].endswith("Roma: i passaggi recuperati non contengono questa informazione.")
    assert not c["dropped"]


def test_prompt_v3_names_cities_only_for_comparisons(index):
    from pfpl.rag.generate import build_prompt

    hits = _hits_for(index, "Consiglio del Cibo")
    p1 = build_prompt("Domanda?", hits, 2, "v3", ["Roma"])
    p2 = build_prompt("Domanda?", hits, 2, "v3", ["Milano", "Roma"])
    assert "ciascuna città" not in p1 and "Milano e Roma" in p2
    assert "[1]" in p1 and "[3]" not in p1  # only n_ctx passages
    assert "{" not in build_prompt("Domanda?", hits, 2, "v1")


def test_ollama_constrained_answer(index, monkeypatch):
    hits = index.search("Consiglio del Cibo", 2)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "- Il Consiglio del Cibo esiste [1].\n- Inventato 1999 [1].",
                "model": "qwen2.5:7b-instruct",
            }

    monkeypatch.setattr("pfpl.rag.generate.requests.post", lambda *a, **k: FakeResponse())
    a = ollama_answer("Consiglio?", hits, "http://x", "m", n_ctx=2, constrained=True)
    assert not a.abstained and a.model_id == "qwen2.5:7b-instruct"
    assert a.answer == f"- Il Consiglio del Cibo esiste [{hits[0].cite}]."
    assert len(a.dropped) == 1 and "1999" in a.dropped[0]
    assert "Inventato" in a.raw_output


# ------------------------------------------------------------------ Anthropic backend (faked)


class FakeAnthropic:
    """Stands in for anthropic.Anthropic(): records the request, returns a canned reply."""

    def __init__(self, text, stop_reason="end_turn", model="claude-opus-5-5", usage=(2000, 300)):
        from types import SimpleNamespace as NS

        outer = self
        self.kwargs = None
        self.sent = 0
        resp = NS(
            content=[NS(type="text", text=text)],
            stop_reason=stop_reason,
            model=model,
            usage=NS(input_tokens=usage[0], output_tokens=usage[1]),
        )

        class _Messages:
            def create(self, **kw):
                outer.kwargs = kw
                outer.sent += 1
                return resp

            def count_tokens(self, **kw):
                return NS(input_tokens=usage[0])

        self.beta = NS(messages=_Messages())
        self.messages = _Messages()


def test_anthropic_answer_logs_model_and_checks_lines(index):
    from pfpl.rag.generate import anthropic_answer

    hits = index.search("Consiglio del Cibo", 2)
    client = FakeAnthropic("- Il Consiglio del Cibo esiste [1].")
    a = anthropic_answer("Consiglio?", hits, "claude-opus-5-5", n_ctx=2, client=client)
    assert not a.abstained and a.backend == "anthropic" and a.model_id == "claude-opus-5-5"
    assert a.citations == [hits[0].cite]
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["output_config"] == {"effort": "medium"}
    assert "temperature" not in kw and kw["fallbacks"] == "default"
    assert "PASSAGGI" in kw["messages"][0]["content"]


def test_anthropic_refusal_is_an_abstention(index):
    from pfpl.rag.generate import anthropic_answer

    hits = index.search("Consiglio del Cibo", 2)
    a = anthropic_answer("x", hits, "m", client=FakeAnthropic("", stop_reason="refusal"))
    assert a.abstained and a.abstain_reason == "refusal"


# ------------------------------------------------------------------ retrieval comparison


def test_first_gold_rank_and_sign_test():
    gold = [("RM_001", 3)]
    assert E.first_gold_rank([("MI_001", 1), ("RM_001", 4)], gold) == 2
    assert E.first_gold_rank([("MI_001", 1)], gold) is None
    assert E.sign_test(0, 0) == 1.0
    assert E.sign_test(5, 0) == pytest.approx(0.0625)
    assert E.sign_test(3, 3) == 1.0


def test_all_cities_rule_routes_to_every_city_plus_mufpp(index, cfg):
    pats = cfg.get("all_cities_patterns") or cfg["all_cities_patterns_proposed"]
    q = "Quale indicatore MUFPP misura lo spreco, e quali città del corpus lo usano?"
    info = analyse_query(q, cfg["city_aliases"], cfg["out_of_scope_places"], pats)
    assert info.all_cities and info.cities == ["Milano", "Torino", "Bari", "Roma"]
    assert info.mentions_mufpp
    hits = index.search_routed("spreco eccedenze consiglio categories", info, top_k=6)
    assert {"Milano", "Roma", "MUFPP"} <= {h.chunk.city for h in hits}
    named = analyse_query("Quale città tra Milano e Roma?", cfg["city_aliases"], [], pats)
    assert named.cities == ["Milano", "Roma"] and not named.all_cities


# ------------------------------------------------------------------ cost cap


def test_cost_guard_never_lets_a_request_pass_the_cap():
    from pfpl.rag.cost import BudgetExceeded, CostGuard

    g = CostGuard(0.10, {"m": (4.0, 20.0)})
    g.check("m", 2000, 4000)  # worst case 0.008 + 0.08 = 0.088 <= 0.10
    g.add("m", 2000, 1000)  # real cost 0.028
    with pytest.raises(BudgetExceeded):
        g.check("m", 2000, 4000)  # 0.028 + 0.088 > 0.10
    assert g.summary()["spent_usd_estimated"] == pytest.approx(0.028)
    assert g.price("unknown") == (4.0, 20.0)  # unknown model: dearest known price


def test_anthropic_run_stops_at_the_cap(index):
    from pfpl.rag.cost import BudgetExceeded
    from pfpl.rag.generate import anthropic_answer, make_guard

    cfg = {"generation": {"max_cost_usd": 0.12}}
    guard = make_guard(cfg, "anthropic")
    hits = index.search("Consiglio del Cibo", 2)
    client = FakeAnthropic("- Il Consiglio del Cibo esiste [1].", usage=(2000, 300))
    # worst case per request at the dearest price (5/25 $/MTok): 0.01 + 0.1 = 0.11;
    # after one request (0.014 spent) a second one no longer fits under 0.12
    anthropic_answer("q", hits, "claude-opus-5-5", n_ctx=2, client=client, guard=guard)
    assert guard.spent_usd == pytest.approx(2000 * 4e-6 + 300 * 20e-6)
    with pytest.raises(BudgetExceeded):
        anthropic_answer("q", hits, "claude-opus-5-5", n_ctx=2, client=client, guard=guard)
    assert client.sent == 1  # the second request was never sent
    assert guard.spent_usd <= 0.12


def test_openai_compat_backend(index, monkeypatch):
    from pfpl.rag.generate import make_guard, openai_compat_answer

    hits = index.search("Consiglio del Cibo", 2)
    seen = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "mistral-small-2509",
                "choices": [{"message": {"content": "- Il Consiglio del Cibo esiste [1]."}}],
                "usage": {"prompt_tokens": 1500, "completion_tokens": 40},
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, body=json)
        return FakeResponse()

    monkeypatch.setattr("pfpl.rag.generate.requests.post", fake_post)
    oc = {
        "base_url": "https://api.example.eu/v1",
        "model": "mistral-small-latest",
        "price_in_usd_per_mtok": 0.1,
        "price_out_usd_per_mtok": 0.3,
    }
    guard = make_guard({"generation": {"max_cost_usd": 1.0, "openai_compat": oc}}, "openai_compat")
    a = openai_compat_answer(
        "Consiglio?", hits, oc["base_url"], oc["model"], "k3y", n_ctx=2, guard=guard
    )
    assert seen["url"] == "https://api.example.eu/v1/chat/completions"
    assert seen["headers"] == {"Authorization": "Bearer k3y"}
    assert a.model_id == "mistral-small-2509" and a.citations == [hits[0].cite]
    assert guard.spent_usd == pytest.approx(1500 * 0.1e-6 + 40 * 0.3e-6)
    local = {"generation": {"openai_compat": {"base_url": "http://localhost:11434/v1"}}}
    assert make_guard(local, "openai_compat") is None
    with pytest.raises(SystemExit):  # paid endpoint without prices: refuse to run
        make_guard(
            {"generation": {"openai_compat": {**oc, "price_in_usd_per_mtok": None}}},
            "openai_compat",
        )


# Citation styles written by qwen2.5 7B in the 2026-12-15 run (prompt v3)
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("- Garantire cibo sano (2)", "Garantire cibo sano [2]"),
        ("- Ufficio Food Policy. (2)", "Ufficio Food Policy [2]."),
        ("- Hub di quartiere. ([1])", "Hub di quartiere [1]."),
        ("- 85.000 pasti. ([1], [3], [5])", "85.000 pasti [1, 3, 5]."),
        ("- Un fatto (1, 4)", "Un fatto [1, 4]"),
        ("- Un fatto (passaggio 3)", "Un fatto [3]"),
        ("- 1. Garantire cibo sano (2)", "Garantire cibo sano [2]"),
        ("- 6. Azioni [2]", "Azioni [2]"),
    ],
)
def test_split_claims_reads_parenthesised_citations(raw, expected):
    from pfpl.rag.generate import split_claims

    assert split_claims(raw) == [expected]


def test_parentheses_inside_text_are_not_citations():
    from pfpl.rag.generate import split_claims

    assert split_claims("- Approvato nel 2016 (2016) con l'art. (2) del regolamento") == [
        "Approvato nel 2016 (2016) con l'art. (2) del regolamento"
    ]


def test_number_check_ignores_doc_ids_and_reads_month_names(index):
    from pfpl.rag.generate import constrain_output, numbers_in

    assert {"5", "10", "2015"} <= numbers_in("Seduta del 5 ottobre 2015", months=True)
    hits = index.search("Milan Urban Food Policy Pact categories", 3)
    k = next(i for i, h in enumerate(hits, 1) if h.chunk.doc_id == "MUFPP_001")
    raw = f"- Firmato il 15-10-2015 (MUFPP_001 p.1) [{k}]\n- Sei categorie, MUFPP_001 [{k}]"
    c = constrain_output(raw, hits, 3)
    assert not c["dropped"] and c["answer"].count("\n") == 1


def test_split_claims_keeps_mecc_abbreviation():
    from pfpl.rag.generate import split_claims

    out = split_claims("- Torino lo ha introdotto con la Deliberazione C.C. mecc. 2015 04117, (1)")
    assert out == ["Torino lo ha introdotto con la Deliberazione C.C. mecc. 2015 04117, [1]"]


def test_bare_trailing_number_citations_only_when_every_line_has_one():
    from pfpl.rag.generate import normalise_citations

    two = "- favorire la sicurezza alimentare (food safety) 3\n- favorire il recupero del cibo 3"
    assert normalise_citations(two) == (
        "- favorire la sicurezza alimentare (food safety) [3]\n- favorire il recupero del cibo [3]"
    )
    assert normalise_citations("- Le organizzazioni sono 3") == "- Le organizzazioni sono 3"
    mixed = "- Sono 3 enti\n- Altro fatto [2] e 4"
    assert normalise_citations(mixed) == mixed
