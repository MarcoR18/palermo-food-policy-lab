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

Pilot: 52 rows. The first run flagged 3 rows whose `measure` held a number absent from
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

## Results (reviewed by the author, 2026-12-17 to 2026-12-21)

| city | documents read | extracted | `low` discarded | reviewed | corretta | da correggere | da eliminare | final rows | indicators |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Milano | MI_002, MI_003 | 52 | 6 * | 46 | 41 (89%) | 5 | 0 | 48 | 25 |
| Torino | TO_001, TO_002 | 40 | 5 | 35 | 34 (97%) | 1 | 0 | 35 | 19 |
| Roma | RM_001, RM_002 | 38 | 5 | 33 | 31 (94%) | 1 | 1 | 32 | 20 |
| Bari | BA_001, BA_005 | 25 | 2 | 23 | 23 (100%) | 0 | 0 | 23 | 13 |
| **all** | | 155 | 18 | 137 | **129 (94%)** | 7 | 1 | 138 | |

\* Milano was the pilot: its 6 `low` rows were reviewed (0 corretta, 2 da correggere, 4 da
eliminare), and that result is why `low` rows are discarded from Torino on (decision 40).
The table counts Milano's `high`/`medium` rows only, so the four cities follow one rule.
Files per city: [`eval/mufpp/README.md`](../eval/mufpp/README.md).

What the corrections were (Milano counted on all 52 rows): wrong indicator (Milano 4, Torino
T010 36 -> 37, Roma R026 30 -> 24), quotes cut before the words that tie them to the indicator
(Milano 2), one measure saying more than its quote (Milano), and one figure that is not a
measure (Roma R020, agricultural area). Rules fixed during the Milano review: a measure acting on a quantitative indicator
(people, households, kg) counts even without the figure; a wrong indicator is `da correggere`,
not `da eliminare`; wording slips in `measure` are noted but do not count as corrections.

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
* Torino rows come only from the two acts of the Città (TO_001, TO_002). TO_001, the 2023
  guide, was approved by the Giunta comunale (city press release in the corpus manifest and
  [Torino Vivibile](https://www.torinovivibile.it/la-citta-di-torino-approva-la-guida-per-la-politica-del-cibo/)),
  so its rows count as `committed`. The two university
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
