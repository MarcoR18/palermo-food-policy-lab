# Reproducing the analysis

Full commands, folder layout and settings. The [README](../README.md) gives the question,
the findings and the limits. OSM, ISTAT, Overture and the policy documents are downloaded
by the scripts; nothing proprietary is needed.

## Repository layout

```
.
├── config/
│   ├── osm_food_tags.yaml          # OSM tag -> food category mapping, study area, Overpass endpoints
│   ├── access.yaml                 # walking-access parameters (speeds, thresholds, food-desert rule)
│   ├── osm_audit.yaml              # completeness audit: sample size, seed, radius, categories
│   ├── overture.yaml               # Overture category mapping, match radius, check sample
│   ├── istat_variable_map.yaml     # raw ISTAT variable codes -> schema fields (2011 / 2021)
│   ├── rag.yaml                    # RAG parameters (chunking, embedding model, LLM backend)
│   └── mufpp_indicators.yaml       # the 44 MUFPP monitoring-framework indicators
├── data/
│   ├── raw/osm/                    # Overpass downloads (git-ignored)
│   ├── raw/istat/                  # ISTAT census-section files (git-ignored)
│   ├── raw/docs/                   # corpus_manifest.csv (versioned) + policy PDFs (git-ignored)
│   ├── external/                   # optional zone polygons (prepare_istat_sections.py --zones)
│   └── processed/                  # analysis-ready outputs
├── docs/
│   ├── decisions.md                # short design-decision log
│   ├── accessibility_method.md     # access method, QA metrics, limits
│   ├── osm_audit.md                # OSM completeness audit: design, metrics, limits
│   ├── overture_compare.md         # automatic OSM vs Overture comparison: method, limits
│   ├── rag_method.md               # RAG + MUFPP matrix: method, metrics, limits
│   ├── mufpp_extraction.md         # MUFPP measures: row format, checks, review
│   ├── data_sources.md             # sources, licences, known limits
│   └── reproduce.md                # this file
├── eval/
│   ├── rag_eval_set.csv            # 44 test questions with gold answers (36 answerable, 8 unanswerable)
│   ├── dev_questions.txt           # questions for prompt wording only, never scored
│   ├── results/                    # the author's grades of the 7B answers, error diagnosis
│   ├── mufpp/                      # MUFPP extraction rows, review sheets and reviewed rows
│   └── README.md                   # how the set was built, results, limits
├── schemas/
│   ├── istat_population_by_zone.schema.json   # Frictionless-style table schema
│   ├── istat_population_by_zone.template.csv
│   └── zone_crosswalk.template.csv            # census section -> district / circoscrizione
├── scripts/
│   ├── download_osm_food_retail.py
│   ├── download_walk_network.py    # osmnx pedestrian graph (boundary + 1.5 km buffer)
│   ├── prepare_istat_sections.py   # census sections + population, crosswalk to districts
│   ├── run_accessibility.py        # indicators, food deserts, maps (--demo runs offline)
│   ├── download_school_data.py     # MIM open data on state schools, Palermo rows
│   ├── geocode_schools.py          # school addresses -> points (Nominatim)
│   ├── build_dashboard_data.py     # district tables for the dashboard
│   ├── build_dashboard.py          # renders site/index.html from those tables
│   ├── build_search_index.py       # keyword-search index for the dashboard's document tab
│   ├── sql_crosscheck.py           # district counts recomputed in DuckDB spatial SQL
│   ├── city_tempo_pieno.py         # tempo pieno share for the five cities (MIM national files)
│   ├── osm_audit_sample.py         # OSM completeness audit: sample, Excel sheet, map kit
│   ├── osm_audit_map.py            # serves the audit map locally (OSM tiles need a Referer)
│   ├── osm_audit_results.py        # completeness (recall, CI) and low-access sensitivity
│   ├── download_overture_places.py # Overture Maps Places for Palermo (pip install overturemaps)
│   ├── compare_overture_osm.py     # OSM vs Overture: matches, gaps per section, check kit
│   ├── overture_check_results.py   # reliability of Overture-only places, corrected completeness
│   ├── overture_filter_eval.py     # precision of confidence/source filters, effect on low access
│   ├── download_policy_docs.py     # policy corpus from the manifest (hashes, pages, status)
│   ├── build_rag_index.py          # extraction, page-level chunks, indicator cards, BM25 + embeddings
│   ├── ask.py                      # question -> answer with [doc_id p.N] citations
│   ├── find_evidence.py            # candidate passages to fill the eval gold answers
│   ├── eval_rag.py                 # retrieval / citation / abstention metrics, ablation
│   ├── build_mufpp_matrix.py       # 4 cities x 44 MUFPP indicators, with citations
│   ├── mufpp_extraction.py         # OCR, quote checks, review sheet, correction rate
│   └── validate.py                 # validates eval set and population table
├── site/                           # the published dashboard (GitHub Pages)
├── src/pfpl/                       # reusable package code (SQL queries in src/pfpl/sql/)
└── tests/                          # offline tests (Overpass mocked)
```

Continuous integration: `.github/workflows/tests.yml` runs `ruff check` and `pytest`
(Python 3.10 and 3.12) on every push and pull request, installing the lighter
`requirements-ci.txt` (no PyTorch / sentence-transformers). CI checks the code only: it does
not download OSM/ISTAT data, policy documents or models, so it does not re-run the analysis.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# 1. OSM food retail (writes data/raw/osm/*.gpkg, *.geojson, *.meta.json)
python scripts/download_osm_food_retail.py --print-query   # inspect the Overpass query
python scripts/download_osm_food_retail.py

# 2. Checks
pytest
ruff check .
python scripts/validate.py eval eval/rag_eval_set.csv --strict
```

## Walking access to food

```bash
# offline demo on a synthetic grid city (checks the install, no downloads)
python scripts/run_accessibility.py --demo

# real data
python scripts/download_osm_food_retail.py
python scripts/download_walk_network.py
# ISTAT 2021, Sicilia: unzip into data/raw/istat/R19_21/ (shapefile) and
# data/raw/istat/Dati_regionali_2021/ (R19_indicatori_2021_sezioni.csv)
python scripts/prepare_istat_sections.py
# optional: crosswalk to districts polygons instead of ISTAT COM_ASC1 codes
#   --zones data/external/<quartieri>.geojson --zone-id <ID> --zone-name <NAME>
python scripts/run_accessibility.py
```

Outputs in `data/processed/access/`: indicators per census section and per district
(walking distance and time to the nearest food / fresh-food outlet / supermarket, share of
residents within 300–1500 m, outlets within 1 km, low-access and potential food-desert flags),
`qa_report.json` (network and snapping checks, threshold sensitivity, detour index) and maps.
Method, metrics and limits: [`accessibility_method.md`](accessibility_method.md).

The OSM metadata file reports counts per category and the share of features with `name`
and `opening_hours`, a first proxy of mapping completeness.

## Dashboard (districts)

```bash
python scripts/download_school_data.py    # MIM open data on state schools (Palermo rows)
python scripts/geocode_schools.py         # school addresses -> points (Nominatim, ~7 min)
python scripts/build_dashboard_data.py    # tables per district (needs the access + Overture steps)
python scripts/build_dashboard.py         # -> site/index.html, published on GitHub Pages
python -m http.server -d site             # preview at http://localhost:8000
```

Districts (quartieri) are the 25 ISTAT sub-municipal areas (`COM_ASC2`); census sections nest in them
exactly. Fresh-food access per district is reported as a range: OSM only (upper bound),
OSM plus Overture-only places kept with the precision measured in the manual check
(central value and 5th–95th percentile), OSM plus all Overture-only places (lower bound).
School canteens per district (state primary schools, MIM 2024/25): share of pupils in
full-time schooling (tempo pieno, 40 h/week incl. lunch period) and share in schools
with a canteen room; 251 of 282 schools located by address (decision 36). Food aid: OSM tags no
food bank or soup kitchen in Palermo, so the points come from public lists: the Ministry
of Labour list of sites that distribute EU food aid (February 2024, 212 in the Comune,
[`config/food_aid_opt_palermo.csv`](../config/food_aid_opt_palermo.csv), located with
`python scripts/geocode_food_aid.py`) plus canteens named in other public documents
([`config/food_aid_points.csv`](../config/food_aid_points.csv)); walking distance to the
nearest point per district, same network and 1 km rule as fresh food. Settings: [`config/quartieri.yaml`](../config/quartieri.yaml).

All three themes: `build_dashboard.py` compares each district with the city figure on fresh
food, food aid and tempo pieno and counts the themes on which it is behind (decision 46). It
uses the tables already built, so no figure is recomputed.

City level: 13 indicators across five MUFPP areas (Governance has no open indicator; the
page states that no adopted food policy or food council has been found for Palermo), taken
from a list of public indicators. Each value, with its
source link and the table or page it was read from, is in [`config/city_indicators.csv`](../config/city_indicators.csv). Milano, Torino,
Roma and Bari are shown only where the same source gives the same figure at the same level
(9 indicators); two are regional (ISS OKkio, PASSI) and two are this project's own
Palermo-only figures. `python scripts/city_tempo_pieno.py` recomputes the school figures.
Under each area, "What the other cities' policy documents say" lists the measures of the MUFPP matrix
(measure, quote, document page) for the cities whose extraction the author has reviewed;
a city is added by listing its reviewed file in
[`config/matrix_reviewed.csv`](../config/matrix_reviewed.csv).

Document search tab: `python scripts/build_search_index.py --eval` writes
`site/search/index.json` and `site/search/search.js` from `data/processed/rag/chunks.jsonl`
(build the RAG index first) and scores the search on the gold set. What each document shows
is set in [`config/search_rights.csv`](../config/search_rights.csv); a document missing from
that file stops the build.

### SQL cross-check (DuckDB spatial)

```bash
python scripts/sql_crosscheck.py --demo   # synthetic city, offline
python scripts/sql_crosscheck.py          # real data, after build_dashboard_data.py
```

The district counts of the dashboard are recomputed in SQL from the same inputs:
sections dissolved into districts ([`quartieri.sql`](../src/pfpl/sql/quartieri.sql)),
outlets, food-aid points and schools assigned to districts with the 100 m snap for schools
([`assign_points.sql`](../src/pfpl/sql/assign_points.sql)), population, counts and canteen
shares per district plus the city row in one `GROUPING SETS` query
([`quartiere_table.sql`](../src/pfpl/sql/quartiere_table.sql)). The script compares every
value with the geopandas functions run on the same inputs and with the published
`quartieri.csv`. Run of 2026-12-21 on the author's data: 15 columns x 26 rows, 0
differences from geopandas, 0 from the published table beyond its 4th decimal; polygons
identical (largest difference 0.00 m²). Walking distances stay in Python: DuckDB spatial
has no routing on a street network. The tables are also saved in
`data/processed/sql_crosscheck/palermo.duckdb` for querying. The first run downloads the
spatial extension; on a machine that cannot reach extensions.duckdb.org,
`pip install duckdb-extension-spatial` provides it.

## OSM completeness audit

```bash
python scripts/osm_audit_sample.py        # sample + osm_audit_sheet.xlsx + osm_audit_map.html
python scripts/osm_audit_map.py           # opens the map via a local server (Ctrl+C to stop)
# fill the sheet by hand (counts only), then:
python scripts/osm_audit_results.py --sensitivity
```

Outputs in `data/processed/osm_audit/`; `audit_results.json` holds aggregate rates only.
Both scripts accept `--demo`. Method and limits: [`osm_audit.md`](osm_audit.md).

Faster variant, automatic comparison with [Overture Maps Places](https://docs.overturemaps.org/guides/places/)
(needs Python 3.11+ for the `overturemaps` client):

```bash
pip install overturemaps
python scripts/download_overture_places.py
python scripts/compare_overture_osm.py          # matches, gaps per section, 20-section check kit
python scripts/osm_audit_map.py --dir data/processed/overture_compare
# check the Overture-only places in overture_check_sheet.xlsx, then:
python scripts/overture_check_results.py --sensitivity
python scripts/overture_filter_eval.py --sensitivity   # confidence/source filters
```

Method and limits: [`overture_compare.md`](overture_compare.md).

## Food-policy RAG and MUFPP matrix

Local and free: BM25 + `intfloat/multilingual-e5-small` embeddings on CPU; answers are
extractive by default, or generated by a local LLM through [Ollama](https://ollama.com).

```bash
python scripts/download_policy_docs.py          # public documents listed in the manifest
python scripts/build_rag_index.py               # first run downloads the embedding model (~470 MB)
python scripts/ask.py "Che cos'è il Consiglio del Cibo di Roma?" --show 3
python scripts/find_evidence.py                 # candidate pages to fill eval/rag_eval_set.csv
python scripts/eval_rag.py --ablation
python scripts/build_mufpp_matrix.py
```

Optional local LLM: install Ollama, `ollama pull qwen2.5:7b-instruct`, then add
`--backend ollama` to `ask.py` / `eval_rag.py`. LLM answers are written one fact per line and
checked in code (citation present, numbers found in the cited passage). An index built before
2026-12-22 has no indicator cards: run `build_rag_index.py` again.

Optional extras, all off by default:

```bash
python scripts/eval_rag.py --retrieval-only                 # compare retrieval incl. two rerankers
python scripts/ask.py "..." --rerank                         # rerank candidates with a cross-encoder
pip install anthropic                                        # optional API backend
python scripts/eval_rag.py --backend anthropic --estimate-cost   # cost preview, sends nothing
python scripts/eval_rag.py --backend anthropic               # stops before passing max_cost_usd
```

API keys are read from environment variables only. `--backend openai_compat` works with any
OpenAI-compatible endpoint configured in `config/rag.yaml`. Method, metrics and limits:
[`rag_method.md`](rag_method.md).

## Food categories (OSM)

| category | OSM tags | healthy_fresh |
|---|---|---|
| full_service_grocery | `shop=supermarket` | yes |
| small_grocery | `shop=convenience/general/food/deli` | no |
| fresh_produce | `shop=greengrocer/farm` | yes |
| fresh_protein | `shop=butcher/seafood/cheese/dairy` | yes |
| bakery | `shop=bakery/pastry` | no |
| specialty | `shop=health_food/organic/frozen_food` | no |
| market | `amenity=marketplace` | yes |
