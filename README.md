# Palermo Food Policy Lab

[![tests](https://github.com/MarcoR18/palermo-food-policy-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/MarcoR18/palermo-food-policy-lab/actions/workflows/tests.yml)

**Where does Palermo's food system fall short, and what have Milano, Torino, Roma and Bari done
on the same themes?**

In plain terms: public data show where in Palermo people live far from fresh food, school
lunches or food aid, and the policy documents of four other Italian cities, read with an AI
tool whose output was checked by hand, show what those cities have committed to on the same
themes.

Tools: Python (pandas, GeoPandas, NetworkX), SQL (DuckDB spatial, cross-check of the district
counts), OpenStreetMap and Overture Maps data, ISTAT census data, a retrieval-augmented
question-answering tool (RAG) with a local LLM, a static Leaflet dashboard, pytest and GitHub
Actions.

The project has two layers, joined on the six areas of the
[Milan Urban Food Policy Pact](https://www.milanurbanfoodpolicypact.org/) (MUFPP), the 2015
international pact on urban food policy; Palermo is one of its cities:

1. **Palermo, measured.** Open data (OpenStreetMap, Overture Maps, ISTAT, ministry files)
   per district (Palermo's 25 *quartieri*) and for the whole city:
   [dashboard](https://marcor18.github.io/palermo-food-policy-lab/).
2. **The other four cities, read.** 138 policy measures extracted with AI from the cities' public
   food-policy documents, each with its quote and PDF page, checked row by row by the author,
   plus a question-answering tool over 30 public documents that cites the page. In the
   dashboard, each MUFPP area shows Palermo's figures next to what the other cities' documents
   say.

Only open data and public documents. Data date: dashboard and matrix 2026-12-21.

**In short**

- The largest gap with the other cities is the school day with lunch: 5.9% of Palermo's state
  primary pupils have *tempo pieno* (the 40-hour week that includes lunch), against 87.7–96.8% in
  Milano, Torino and Roma and 26.4% in Bari (same Ministry file). *Tempo pieno* is a proxy for
  school meals, and it depends both on teacher posts assigned by the State school system and on
  the Comune's canteen service.
- Waste and income set Palermo apart too: 22.4% separate collection (others 48.7–64.1%), 37.4% of
  residents in low-income families (others 18.3–22.9%).
- Most residents can walk to fresh food: 5.4% walk more than 1 km to the nearest shop, but 37%
  in Boccadifalco, on the edge of the city.
- The gaps overlap: 8 of 25 districts, with 30% of the residents, are behind Palermo's own figure
  on fresh food, food aid and *tempo pieno* together (in two of them, Borgo Nuovo and Cruillas,
  the fresh-food comparison is uncertain). It is a count of themes, not a score:
  [table and map](https://marcor18.github.io/palermo-food-policy-lab/#all).

[![Dashboard: share of residents with low walking access to fresh food per district](docs/img/dashboard-v2.png)](https://marcor18.github.io/palermo-food-policy-lab/)

## Findings

Palermo figures from the dashboard; sources for each value in
[`config/city_indicators.csv`](config/city_indicators.csv) and the method docs linked below.
Measures from the reviewed matrix (`doc_id p.N` = document and PDF page, with the document's
year): what a document says or commits to, not proof that it was carried out.

| theme | Palermo | what the other cities' documents say |
|---|---|---|
| Fresh-food access | 5.4% of 635,439 residents (range 4.1–7.0%) walk more than 1 km on the street network to the nearest supermarket, greengrocer, butcher, fishmonger or market. Worst district: Boccadifalco, 37% (17–88%). With OSM alone the city figure would be 13.5% | Milano (2015 guidelines): aims for food within walking distance in every district, with several sales channels ([MI_002 p.8][mi8]). Torino (2023 guide): lists 32 daily neighbourhood markets with space for direct sales ([TO_001 p.5][to5]). Roma (2023 act): aims to link the wholesale food centre, markets and shops ([RM_002 p.14][rm14]) |
| School canteens | 5.9% of state primary pupils (1,583 of 26,772) have *tempo pieno*. Milano 96.8%, Roma 88.9%, Torino 87.7%, Bari 26.4% (same Ministry file). 0% in 16 of 25 districts | Milano (2015 guidelines): about 85,000 meals a day through the city's catering company ([MI_002 p.8][mi8]). Torino (2023 guide): about 43,000 school-meal users in 2022/23 ([TO_001 p.7][to7]). Bari (2025 draft): proposes going back to 100% organic in the next canteen tender ([BA_001 p.30][ba30]) |
| Food aid | 212 sites distribute EU food aid, 33.6 per 100,000 residents, the most of the five cities (Torino 20.7, Milano 11.2). Yet 11.1% of residents walk more than 1 km to the nearest one; Boccadifalco 89% | Torino (2023 guide): 17 local hubs of the "Torino Solidale" network ([TO_001 p.6][to6]); (2016 council act) charity canteens coordinated so that at least one is open every day ([TO_002 p.8][to2p8]). Milano (2015 guidelines): aims at social cards and shopping vouchers for healthy food ([MI_002 p.8][mi8]) |
| Waste | Separate collection 22.4% of municipal waste (other four: 48.7–64.1%); organic waste collected 43.6 kg per resident (71.6–105.4). | Torino (2016 council act): unserved school-canteen bread and fruit go to charities ([TO_002 p.7][to2p7]). Roma (2023 act): aims to promote agreements between schools and volunteer groups to donate uneaten food ([RM_002 p.16][rm16]) |
| Governance | Palermo is listed among the MUFPP cities ([MUFPP city map][mufpp-pa]), but no adopted municipal food policy or food council was found on the Comune's website (search of 2026-12-21 for "food policy", "politica/politiche del cibo", "consiglio del cibo"); the closest instrument found is the national "Reddito alimentare" pilot, run with third-sector partners ([Comune di Palermo][pa-ra]). Council resolutions were not searched one by one | Milano (2015): food policy guidelines approved by the city council ([MI_002 p.2][mi2]). Roma (2023): Food Council set up by the city assembly ([RM_002][rm2]). Bari: participatory food plan, still a draft (2025, [BA_001][ba1]) |

Context: 37.4% of Palermo residents live in low-income families (ISTAT 2023; the other four
cities 18.3–22.9%). The dashboard has 13 city-level indicators in five areas; 8 are compared with
the other cities at comune level from the same source, 1 at regional level, and the rest are
shown for Palermo or Sicilia only.

[rm2]: https://www.comune.roma.it/web-resources/cms/documents/Deliberazione_AC_n._68_2023.pdf
[mufpp-pa]: https://milanurbanfoodpolicypact.org/location-map/palermo/
[pa-ra]: https://www.comune.palermo.it/novita/avviso-pubblico-progetto-reddito-alimentare-riapertura-termini/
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
| Measures extracted by Claude (quote + page per row), each row checked by the author | 129 of 137 reviewed rows correct (94%): Milano 89%, Torino 97%, Roma 94%, Bari 100%; 7 corrected, 1 removed. This is the precision of the rows kept, judged by one reviewer; measures the extraction missed were not counted. Row counts from extraction to the 138 published: see the method doc | [`docs/mufpp_extraction.md`](docs/mufpp_extraction.md) |
| RAG retrieval, 36 answerable test questions | right page in the top 5 for 32 of 36 with the reranker and one passage per MUFPP indicator (26 of 36 in the first version); also 32 of 36 when only the exact page counts (the default allows ±1 page) | [`eval/README.md`](eval/README.md) |
| Keyword search in the dashboard (no AI model, runs in the browser) | right page in the top 5 for 25 of 36; it finds passages, it does not write answers | [`eval/README.md`](eval/README.md) |
| RAG answers by a local 7B model (qwen2.5), graded by the author before the retrieval change of 2026-12-22 | 13 correct, 14 partial, 9 wrong with the current prompt and answer checks (first prompt: 14, 13, 9: the stricter prompt and checks did not improve the grades); all 8 questions with no answer in the documents refused: 6 by the model, 2 by the rule that stops questions on cities outside the corpus | [`eval/README.md`](eval/README.md#results-with-the-current-default) |

Because about 1 answer in 4 from the local model was wrong, the default answer mode stays
extractive (it quotes the passages, it does not write). Matrix rows enter the dashboard only
after the author's review.

## Choices made by the author

From the decision log ([`docs/decisions.md`](docs/decisions.md)), which gives the reason for
each:

- Fresh-food access is shown as a range, not one number: OSM misses about half of the shops,
  and Overture fills the gap only in part (45% of the places found only in Overture were real
  shops in a manual check of 20 census sections). Each resident counts by their own walk, and
  district values add up to the city value. Decisions 31, 34, 41.
- Cities are compared only where the same source gives the same figure at the same level;
  regional figures are labelled as such.
- Bari's rows are kept but marked as draft: Bari has no adopted municipal food policy yet.
- A "committed" measure means it is written in an adopted act, not that it was carried out.

## Limits

- **Google Maps** was used only by the author, by hand and in private, to check OpenStreetMap
  completeness. No Places API, no scraping; only aggregate counts are in the repository.
- The Overture check covers 20 census sections and was done by one person; the 4 sampled
  food-desert sections had no Overture places to check. The range draws the overall precision
  (45%, section bootstrap) for every Overture-only fresh place, although the 18 fresh places
  checked were real more often (78%, 95% CI 63–94%): the low-access figure is more likely too
  high than too low.
- School data cover state schools only (Ministry of Education 2024/25); 89% of primary pupils
  (23,810 of 26,772) are in schools located on the map and 85% (22,698) in schools assigned to a
  district (inside one or within 100 m of its edge); 8 schools placed 1–5 km outside the city,
  most likely on a street of the same name elsewhere, count only in the city figure, like the
  schools not located. *Tempo pieno* is a proxy for school meals,
  not a count of meals served.
- Food-aid points are sites, not people helped; 27 of the 212 sites could not be located.
- Walking distance ignores prices, opening hours, cars and delivery. Residents are spread
  evenly over the streets of their census section, not placed by building. District averages
  hide small pockets of low access.
- Comparisons between cities show different levels of government at work: *tempo pieno* depends
  on State teacher posts as well as municipal canteens, and waste collection on regional
  planning as well as the Comune.
- The organic school-canteen counts of the national fund are not comparable between cities (each
  comune registers canteens differently), so the dashboard shows Palermo's only.
- The dashboard's document search publishes passages only where the licence allows: full
  text for official acts and openly licensed documents, the first 40 words for the 12
  documents with no licence stated, no text for the Atlante del Cibo di Torino (all rights
  reserved). Per document: [`config/search_rights.csv`](config/search_rights.csv). This is a
  quick check by the author, not legal advice.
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

## How this was built

The author directed the work and checked the AI's output by hand; the checks are in the repository:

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
- **[Claude Code](https://claude.com/claude-code)** (Anthropic's AI coding assistant): wrote the code (`src/`, `scripts/`, `tests/`) and the configuration
  files, under the author's direction. Commits authored by `Claude` in the git history
  are this code.
- **Documentation** (this README, `docs/`, `eval/README.md`, the evaluation questions in
  `eval/rag_eval_set.csv`) and the list of policy documents in
  `data/raw/docs/corpus_manifest.csv`: drafted with Claude and reviewed by the author.

## Licences

Code: MIT. Data keep their original licences: OSM data © OpenStreetMap contributors (ODbL 1.0);
ISTAT data CC BY 4.0. See [`docs/data_sources.md`](docs/data_sources.md).
