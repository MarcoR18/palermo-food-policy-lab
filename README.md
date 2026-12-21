# Palermo Food Policy Lab

[![tests](https://github.com/MarcoR18/palermo-food-policy-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/MarcoR18/palermo-food-policy-lab/actions/workflows/tests.yml)

**Where is Palermo's food system uncovered, and what have Milano, Torino, Roma and Bari done
on the same themes?**

<!-- AUTHOR LINE: name, role sought, link (to be filled in by the author) -->

The project answers this in two layers, joined on the six areas of the
[Milan Urban Food Policy Pact](https://www.milanurbanfoodpolicypact.org/) (MUFPP):

1. **Palermo, measured.** Open data (OpenStreetMap, Overture Maps, ISTAT, ministry files)
   per quartiere and for the whole city: [dashboard](https://marcor18.github.io/palermo-food-policy-lab/).
2. **The other four cities, read.** 138 policy measures extracted with AI from the cities' public
   food-policy documents and checked row by row by the author, plus a question-answering tool
   (RAG) over 30 public documents that cites the page. In the dashboard, each MUFPP area shows Palermo's figures next to
   "What the other cities do", with the quote and a link to the PDF page.

Only open data and public documents. Data date: dashboard 2026-12-18, matrix 2026-12-21.

**In short**

- School meals are the widest gap: 5.9% of Palermo's state primary pupils have *tempo pieno*
  (the 40-hour week with lunch), against 87.7–96.8% in Milano, Torino and Roma (same Ministry file).
- Waste and income set Palermo apart too: 22.4% separate collection (others 48.7–64.1%), 37.4% of
  residents in low-income families (others 18.3–22.9%).
- Fresh food is within walking reach for most residents (4.8% in low-access sections), but not
  in the periphery: 45% in Boccadifalco.

[![Dashboard: share of residents in low-access sections per quartiere](docs/img/dashboard.png)](https://marcor18.github.io/palermo-food-policy-lab/)

## Findings

Palermo figures from the dashboard; sources for each value in
[`config/city_indicators.csv`](config/city_indicators.csv) and the method docs linked below.
Measures from the reviewed matrix (`doc_id p.N` = document and PDF page).

| theme | Palermo | what the other cities do |
|---|---|---|
| Fresh-food access | 4.8% of 635,439 residents (range 3.4–6.5%) live in census sections where the average walk to the nearest supermarket, greengrocer, butcher, fishmonger or market is above 1 km. Worst quartiere: Boccadifalco, 45%. With OSM alone the city figure would be 13.1% | Milano: food within walking distance in every quartiere, several sales channels per quartiere ([MI_002 p.8][mi8]). Torino: 32 daily neighbourhood markets with space for direct sales ([TO_001 p.5][to5]). Roma: links between the wholesale food centre, markets and shops for fresh food ([RM_002 p.14][rm14]) |
| School canteens | 5.9% of state primary pupils (1,583 of 26,772) have *tempo pieno*, the 40-hour week that includes lunch. Milano 96.8%, Roma 88.9%, Torino 87.7%, Bari 26.4% (same Ministry file). 0% in 16 of 25 quartieri | Milano: about 85,000 meals a day through the city's catering company ([MI_002 p.8][mi8]). Torino: about 43,000 school-meal users in 2022/23 ([TO_001 p.7][to7]). Bari (draft proposal): back to 100% organic in the next canteen tender ([BA_001 p.30][ba30]) |
| Food aid | 212 sites distribute EU food aid, 33.6 per 100,000 residents, the most of the five cities (Torino 20.7, Milano 11.2). Yet 10.6% of residents live in census sections where the average walk to the nearest one is above 1 km; Boccadifalco 94% | Torino: 17 local hubs of the "Torino Solidale" network ([TO_001 p.6][to6]) and charity canteens coordinated so that at least one is open every day ([TO_002 p.8][to2p8]). Milano: social cards and shopping vouchers for healthy food ([MI_002 p.8][mi8]) |
| Waste | Separate collection 22.4% of municipal waste (other four: 48.7–64.1%); organic waste collected 43.6 kg per resident (71.6–105.4) | Torino: unserved school-canteen bread and fruit go to charities ([TO_002 p.7][to2p7]). Roma: schools sign agreements with volunteer groups to donate uneaten food ([RM_002 p.16][rm16]) |
| Governance | No adopted municipal food policy or food council found for Palermo | Milano: food policy guidelines approved by the city council in 2015 ([MI_002 p.2][mi2]). Bari: participatory food plan, still a draft (2025, [BA_001][ba1]) |

Context: 37.4% of Palermo residents live in low-income families (ISTAT 2023; the other four
cities 18.3–22.9%). The dashboard has 13 city-level indicators in five areas; 9 are compared with
the other cities at comune level from the same source, 1 at regional level, and the rest are
shown for Palermo or Sicilia only.

[mi2]: https://www.comune.milano.it/documents/20118/834126/Linee+di+indirizzo_Food+Policy.pdf/0edc073b-ce54-f65f-b0df-03f15e397999?version=1.0&download=true#page=2
[mi8]: https://www.comune.milano.it/documents/20118/834126/Linee+di+indirizzo_Food+Policy.pdf/0edc073b-ce54-f65f-b0df-03f15e397999?version=1.0&download=true#page=8
[to5]: https://www.torinovivibile.it/wp-content/uploads/2024/01/Guida-per-una-Politica-del-cibo-della-Citta-di-Torino.pdf#page=5
[to6]: https://www.torinovivibile.it/wp-content/uploads/2024/01/Guida-per-una-Politica-del-cibo-della-Citta-di-Torino.pdf#page=6
[to7]: https://www.torinovivibile.it/wp-content/uploads/2024/01/Guida-per-una-Politica-del-cibo-della-Citta-di-Torino.pdf#page=7
[to2p7]: https://servizi.comune.torino.it/consiglio/prg/documenti1/atti/testi/2015_04117.pdf#page=7
[to2p8]: https://servizi.comune.torino.it/consiglio/prg/documenti1/atti/testi/2015_04117.pdf#page=8
[rm14]: https://www.comune.roma.it/web-resources/cms/documents/Deliberazione_AC_n._68_2023.pdf#page=14
[rm16]: https://www.comune.roma.it/web-resources/cms/documents/Deliberazione_AC_n._68_2023.pdf#page=16
[ba1]: https://www.politichedelcibo.bari.it/cms/wp-content/uploads/slide/report_conclusivo.pdf
[ba30]: https://www.politichedelcibo.bari.it/cms/wp-content/uploads/slide/report_conclusivo.pdf#page=30

## How far the AI output can be trusted

| task | result | source |
|---|---|---|
| Measures extracted by Claude (quote + page per row), each row checked by the author | 129 of 137 correct (94%): Milano 89%, Torino 97%, Roma 94%, Bari 100%; 7 corrected, 1 removed. Rows: 155 extracted, 18 low-confidence discarded, 137 reviewed, 136 kept, plus 2 corrected rows from Milano's low-confidence pilot = 138 in the matrix | [`docs/mufpp_extraction.md`](docs/mufpp_extraction.md) |
| RAG retrieval, 36 answerable test questions | right page in the top 5 for 31 of 36 with the reranker on by default (26 of 36 before it) | [`eval/README.md`](eval/README.md) |
| RAG answers by a local 7B model (qwen2.5), graded by the author | 13 correct, 14 partial, 9 wrong with the current prompt and answer checks (first prompt: 14, 13, 9: the stricter prompt and checks did not improve the grades); all 8 questions with no answer in the documents refused | [`eval/README.md`](eval/README.md#results-with-the-current-default) |

Because about 1 answer in 4 from the local model was wrong, the default answer mode stays
extractive (it quotes the passages, it does not write). Matrix rows enter the dashboard only
after the author's review.

## Choices made by the author

From the decision log ([`docs/decisions.md`](docs/decisions.md)), which gives the reason for
each:

- Fresh-food access is shown as a range, not one number: OSM misses about half of the shops,
  and Overture fills the gap only in part (45% of the places found only in Overture were real
  shops in a manual check of 20 census sections). Decisions 31, 34.
- Cities are compared only where the same source gives the same figure at the same level;
  regional figures are labelled as such.
- Bari's rows are kept but marked as draft: Bari has no adopted municipal food policy yet.
- A "committed" measure means it is written in an adopted act, not that it was carried out.

## Limits

- **Google Maps** was used only by the author, by hand and in private, to check OpenStreetMap
  completeness. No Places API, no scraping; only aggregate counts are in the repository.
- The Overture check covers 20 census sections and was done by one person; the 4 sampled
  food-desert sections had no Overture places to check.
- School data cover state schools only (Ministry of Education 2024/25); 89% of primary pupils are
  in schools located on the map, the rest count only in the city figure. *Tempo pieno* is a proxy for school meals,
  not a count of meals served.
- Food-aid points are sites, not people helped; 27 of the 212 sites could not be located.
- Walking distance ignores prices, opening hours, cars and delivery. Quartiere averages hide
  small pockets of low access.
- The corpus is uneven (Milano 10 documents, Torino 4) and documents are snapshots; the RAG
  test set has 44 questions, so intervals are wide (about ±15 points).

## Reproduce

```bash
pip install -r requirements.txt && pip install -e .
python scripts/run_accessibility.py --demo     # offline check of the install
python scripts/build_dashboard.py              # rebuild site/index.html from the tables
python scripts/ask.py "Che cos'è il Consiglio del Cibo di Roma?" --show 3
```

Downloads, the full pipeline, the folder layout and all settings:
[`docs/reproduce.md`](docs/reproduce.md). Methods: [walking access](docs/accessibility_method.md),
[OSM audit](docs/osm_audit.md), [Overture comparison](docs/overture_compare.md),
[RAG](docs/rag_method.md), [MUFPP extraction](docs/mufpp_extraction.md),
[sources and licences](docs/data_sources.md). CI runs `ruff` and `pytest` on every push; it
checks the code, not the analysis, which needs the downloads.

## How this was built (AI assistance)

This project was developed with [Claude Code](https://claude.com/claude-code), Anthropic's
AI coding assistant, which wrote the code. The author directed the work and checked the AI's
output by hand; the checks are in the repository:

- **73 Overture places** in 20 census sections checked one by one against web maps: only 45% were
  real shops, so Overture is weighted, not trusted
  ([`docs/overture_compare.md`](docs/overture_compare.md#results)).
- **143 extracted policy measures** reviewed row by row (137 plus Milano's 6-row low-confidence
  pilot), with the verdicts saved ([`eval/mufpp/review/`](eval/mufpp/review/), `*_reviewed.csv`). The pilot result (0 of 6 correct)
  is why low-confidence rows are now discarded (decision 40); the rules for what counts as a
  correction were set during the Milano review.
- **44 test questions** for the RAG reviewed, and **88 answers** of the local model graded with a
  written rubric (`eval/results/*_human_grades.csv`). Because about 1 in 4 was wrong, the tool
  stays extractive by default.
- **Choices against the easy option**: the smaller reranker kept because the large one was no
  better and 18 times slower; cities compared only on the same source and level; Google Maps used
  only for a private manual check, never as data.

Who did what:

- **Author ([MarcoR18](https://github.com/MarcoR18))**: project idea and research questions; scope and constraints
  (Palermo, the four comparison cities, open data and public documents only, no Google
  Places); choice of data sources; running the pipelines on real data; review of the
  results, their interpretation and limits; final decision on every change (all pull
  requests are reviewed and merged by the author).
- **Claude Code**: wrote the code (`src/`, `scripts/`, `tests/`) and the configuration
  files, under the author's direction. Commits authored by `Claude` in the git history
  are this code.
- **Documentation** (this README, `docs/`, `eval/README.md`, the evaluation questions in
  `eval/rag_eval_set.csv`) and the list of policy documents in
  `data/raw/docs/corpus_manifest.csv`: drafted with Claude and reviewed by the author.

## Licences

Code: MIT. Data keep their original licences: OSM data © OpenStreetMap contributors (ODbL 1.0);
ISTAT data CC BY 4.0. See [`docs/data_sources.md`](docs/data_sources.md).
