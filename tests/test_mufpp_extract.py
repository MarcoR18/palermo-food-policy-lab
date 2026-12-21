import pandas as pd

from pfpl.rag.mufpp_extract import (
    check_rows,
    correction_rates,
    missing_numbers,
    normalize,
    quote_score,
)

PAGE = (
    "In questa prospettiva il Co -\nmune si impegna a limitare il consumo di\nsuolo. "
    "L ’acqua è un diritto."
)


def test_normalize_joins_hyphenation_and_quotes():
    assert "il comune si impegna" in normalize(PAGE)
    assert "l'acqua" in normalize(PAGE)


def test_quote_score_exact_and_fuzzy():
    assert quote_score("il Comune si impegna a limitare il consumo", PAGE) == 1.0
    assert 0.7 < quote_score("il Comune si impegna a ridurre il consumo", PAGE) < 1.0
    # words split by the PDF text layer still match; a different word does not
    assert quote_score("la produzione agricola", "per la produzione a gricola, in primis") == 1.0
    assert quote_score("la produzione agraria", "per la produzione a gricola, in primis") < 1.0


def test_missing_numbers():
    assert missing_numbers("54.822 kg di pane nel 2014", "fornire 54.822 kg di pane") == ["2014"]


def test_check_rows_flags_bad_rows():
    rows = pd.DataFrame(
        [
            ["M1", "Milano", 27, "limitare il consumo di suolo", "committed", "MI_002", 1,
             "il Comune si impegna a limitare il consumo di suolo", "high", ""],
            ["M2", "Roma", 99, "misura 2020", "adopted", "MI_002", 1, "non c'è", "low", ""],
        ],
        columns=["row_id", "city", "indicator_id", "measure", "status", "doc_id", "page",
                 "quote", "confidence", "note"],
    )  # fmt: skip
    man = pd.DataFrame({"doc_id": ["MI_002"], "city": ["Milano"]})
    out = check_rows(rows, {"MI_002": [PAGE]}, man, set(range(1, 45)))
    assert out.checks_passed.tolist() == [True, False]
    assert "unknown indicator" in out.issues[1] and "other city" in out.issues[1]


def test_correction_rates():
    df = pd.DataFrame(
        {"city": ["Milano"] * 4, "verdict": ["corretta", "corretta", "da correggere", ""]}
    )
    out = correction_rates(df)
    total = out[out.city == "all"].iloc[0]
    assert total.rows_reviewed == 3
    assert total.pct_corretta == 66.7


def test_html_document_is_one_page(tmp_path):
    from pfpl.rag.mufpp_extract import load_page_texts

    f = tmp_path / "press.html"
    f.write_text("<html><body><p>La giunta ha approvato</p><p>il documento</p></body></html>",
                 encoding="utf-8")
    pages = load_page_texts(f)
    assert len(pages) == 1 and quote_score("la giunta ha approvato", pages[0]) == 1.0
