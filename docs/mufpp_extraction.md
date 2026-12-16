# MUFPP matrix by measure extraction – method, checks, review

Replaces similarity screening (`build_mufpp_matrix.py`, decision 24) as the source of the
published matrix: every filled cell is a **measure** of the city, with an exact quote and the
PDF page, checked in code and then reviewed by the author.

## Row format (`eval/mufpp/extraction_v*.csv`)

`row_id, city, indicator_id, measure, status, doc_id, page, quote, confidence, note`

* `indicator_id`: one of the 44 indicators in `config/mufpp_indicators.yaml`; secondary
  indicators go in `note`.
* `status`: `adopted` (act, body or service in force), `planned` (action listed in an adopted
  document, implementation not shown), `draft` (draft plan or participatory process, e.g.
  Bari BA_001), `context` (other body or level, e.g. Città Metropolitana di Bari).
* `page`: 1-based PDF page, not the printed number. MI_002 has two printed pages per PDF page.
* An empty cell means "no evidence in this corpus", not "the city does nothing".

## Extraction

Pilot (v0.1, 2026-12-16): MI_002 (food policy guidelines, 17 pp.) and MI_003 (Giunta resolution
1041/2016, 11 pp., scanned). Every page read in full by Claude (Opus 5.5) in a chat session,
not by a script: the rows are reproducible to check, not to regenerate. MI_003 and MI_001
have no text layer; they were read through Tesseract OCR (Italian), so they are also missing
from the RAG index (see `rag_method.md`).

## Automatic checks (`python scripts/mufpp_extraction.py check <csv>`)

| check | rule |
|---|---|
| quote found | quote is a substring of the cited page after normalising case, spaces, quotes and line-end hyphens; otherwise best fuzzy ratio shown |
| numbers | every number in `measure` appears in the quote |
| indicator, doc, city, status | valid id, doc in manifest, doc belongs to the row's city, allowed status |

Rows that fail are flagged in red in the review sheet, never dropped.

Pilot: 52 rows. The first run flagged 3 rows of mine whose `measure` held a number absent from
the quote (e.g. "2016-2018" taken from a different line); fixed before review. The 13 "quote not
found" flags of the first run were checker problems, not wrong quotes: 7 PDF-reader artefacts
(`Co -\nmune`, `L ’acqua`), now handled by the normaliser, and 6 MI_003 rows checked against the
text layer instead of the OCR text. After the fixes 52/52 rows pass.

## Review and reliability metric

`*_review.xlsx`: the author sets `verdict` = corretta / da correggere / da eliminare for every
row. `python scripts/mufpp_extraction.py score <xlsx>` gives the share of each verdict per city
and per document: this correction rate is the reliability figure published with the matrix.

## Limits

* Coverage differs by city (Milano 10 documents, Bari 7 listed, Roma 6, Torino 4); more pages give more
  rows mechanically.
* Documents are snapshots (dates in the manifest); a `planned` row says nothing about later
  implementation.
* Indicators are in English, documents in Italian: the mapping is a judgement, kept visible in
  `confidence` and `note`.
* One extractor (an LLM) and one reviewer (the author): no inter-rater agreement.
