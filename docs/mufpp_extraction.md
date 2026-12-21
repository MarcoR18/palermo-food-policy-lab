# MUFPP matrix by measure extraction – method, checks, review

Replaces similarity screening (`build_mufpp_matrix.py`, decision 24) as the source of the
published matrix: every filled cell is a **measure** of the city, with an exact quote and the
PDF page, checked in code and then reviewed by the author.

## Row format (`eval/mufpp/extraction_v*.csv`)

`row_id, city, indicator_id, measure, status, doc_id, page, quote, confidence, note`

* `indicator_id`: one of the 44 indicators in `config/mufpp_indicators.yaml`; secondary
  indicators go in `note`.
* `status`: `committed` (action, body, rule or service in a document adopted by the city),
  `draft` (draft plan or participatory process, e.g. Bari BA_001), `context` (other body or
  level, e.g. Città Metropolitana di Bari). v0.1 split `committed` into `adopted` (in force) and
  `planned` (listed, implementation not shown); the author merged them in v0.2 because the other
  cities serve as examples for Palermo, not as a ranking of implementation.
* `page`: 1-based PDF page, not the printed number. MI_002 has two printed pages per PDF page.
* An empty cell means "no evidence in this corpus", not "the city does nothing".

## Extraction

Pilot (2026-12-16): MI_002 (food policy guidelines, 17 pp.) and MI_003 (Giunta resolution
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
row, judging only whether the row is a city measure matching its quote and whether the
indicator fits. The quote's presence on the page is left to the code, so the PDF is opened only
in case of doubt (about 30 s per row instead of 1-2 min). `python scripts/mufpp_extraction.py score <xlsx>` gives the share of each verdict per city
and per document: this correction rate is the reliability figure published with the matrix.

## Pilot result (MI_002 + MI_003, reviewed by the author 2026-12-17)

| | rows | corretta | da correggere | da eliminare |
|---|---|---|---|---|
| all | 52 | 41 (79%) | 7 (13%) | 4 (8%) |
| confidence high | 25 | 23 | 2 | 0 |
| confidence medium | 21 | 18 | 3 | 0 |
| confidence low | 6 | 0 | 2 | 4 |

Corrections: 4 wrong indicators, 2 quotes cut before the words that tie them to the indicator,
1 measure saying more than its quote. Every `low` row was corrected or removed, so `low` rows
are discarded from Torino on (decision 40). Rules fixed during the review: a measure acting on a
quantitative indicator (people, households, kg) counts even without the figure; a wrong
indicator is `da correggere`, not `da eliminare`; wording slips in `measure` are noted but do not
count as corrections. Files: `extraction_v0.2_reviewed.csv` (verdicts), `extraction_v0.3.csv`
(48 rows after corrections, 25 indicators).

## Torino (TO_001 + TO_002, reviewed by the author 2026-12-18)

40 rows extracted, 5 `low` discarded before review (decision 40), 35 reviewed: 34 corretta
(97%), 1 da correggere (3%, wrong indicator: T010 36 -> 37), 0 da eliminare. Milano, same
rule applied after the fact (only `high`/`medium` rows): 41 of 46 corretta (89%). Files:
`extraction_torino_v0.1_reviewed.csv` (verdicts), `extraction_torino_v0.2.csv` (35 rows, 19
indicators).

## Roma (RM_001 + RM_002, reviewed by the author 2026-12-21)

38 rows extracted, 5 `low` discarded before review, 33 reviewed: 31 corretta (94%), 1 da
correggere (3%, wrong indicator: R026 30 -> 24), 1 da eliminare (3%, R020: agricultural area
of Roma, a figure, not a measure). Files: `extraction_roma_v0.1_reviewed.csv` (verdicts),
`extraction_roma_v0.2.csv` (32 rows, 20 indicators).

## Bari (BA_001 + BA_005, reviewed by the author 2026-12-21)

25 rows extracted, 2 `low` discarded before review, 23 reviewed: 23 corretta (100%). Files:
`extraction_bari_v0.1_reviewed.csv` (verdicts), `extraction_bari_v0.2.csv` (23 rows, 13
indicators; 17 `draft`, 6 `committed`).

Across the four cities, `high`/`medium` rows only: 129 of 137 corretta (94%), 7 corrected,
1 removed.

## Limits

* Coverage differs by city (Milano 10 documents, Bari 7 listed, Roma 6, Torino 4); more pages give more
  rows mechanically.
* Documents are snapshots (dates in the manifest); a `committed` row says nothing about later
  implementation.
* Indicators are in English, documents in Italian: the mapping is a judgement, kept visible in
  `confidence` and `note`.
* One extractor (an LLM) and one reviewer (the author): no inter-rater agreement.
* `low`-confidence rows are discarded unreviewed (decision 40): Torino 5 of 40. Some real
  measures may be lost; the discarded rows stay in `*_checked.csv` and can be reviewed later.
* Torino rows come only from the two acts of the Città (TO_001, TO_002). The two university
  reports (TO_003 Food Metrics, TO_004 Atlante del Cibo) were not read, by the author's choice
  (2026-12-18): they describe the food system, not measures adopted by the city.
* Roma rows come only from the two Assemblea Capitolina acts (RM_001 Del. 38/2021, RM_002
  Del. 68/2023), by the author's choice; RM_003-RM_006 (civil-society proposal, Food Council
  proposals and note, web page) not read. Roma: 5 of 38 `low` rows discarded. Many Roma rows
  are aims of an adopted act ("promuovere..."), not services already running.
* From Roma on, a quote also counts as found when it matches the page with spaces and hyphens
  ignored: the RM PDFs split words at random ("a gricola").
* Bari has no adopted municipal food policy: rows come from the Giunta's 2025 press release
  (BA_005, one HTML page) and the draft report of the participatory process (BA_001), by the
  author's choice; BA_002-BA_004, BA_006, BA_007 not read. Proposals in BA_001 are `draft`;
  facts it reports as already done by the Comune (organic school canteen 2019, Via Bernardini
  market 2025, Orti di Puglia) are `committed`. Pilot-project pages of BA_001 are images: their
  quotes come from OCR (tesseract, ita). Bari: 2 of 25 `low` rows discarded.
