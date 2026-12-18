# Palermo Food Policy Lab

[![tests](https://github.com/MarcoR18/palermo-food-policy-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/MarcoR18/palermo-food-policy-lab/actions/workflows/tests.yml)

Open-data portfolio project with two strands:

1. **Food access in Palermo** – a geospatial pipeline on OpenStreetMap food retail and ISTAT
   census-section population, to measure walking access to (fresh) food by neighbourhood.
2. **Food policy document analysis** – a RAG system with page-level citations over public
   food policy documents of Milano, Torino, Bari and Roma, plus a matrix mapping each city
   to the Milan Urban Food Policy Pact (MUFPP) indicators.

Only open data and public documents are used (OSM – ODbL, ISTAT – CC BY 4.0, Overture Maps
Places – CDLA Permissive 2.0 / Apache 2.0, public municipal acts). No Google Places API, no scraping, no proprietary data. Google Maps is used
only by the author, by hand, to check OSM completeness; only aggregate counts reach the repo
(see [`docs/osm_audit.md`](docs/osm_audit.md)).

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
│   ├── external/                   # other open data (e.g. Comune di Palermo quartieri)
│   └── processed/                  # analysis-ready outputs
├── docs/
│   ├── decisions.md                # short design-decision log
│   ├── accessibility_method.md     # access method, QA metrics, limits
│   ├── osm_audit.md                # OSM completeness audit: design, metrics, limits
│   ├── overture_compare.md         # automatic OSM vs Overture comparison: method, limits
│   ├── rag_method.md               # RAG + MUFPP matrix: method, metrics, limits
│   ├── mufpp_extraction.md         # MUFPP measures: row format, checks, review
│   └── data_sources.md             # sources, licences, known limits
├── eval/
│   ├── rag_eval_set.template.csv   # 44 questions (36 answerable, 8 unanswerable)
│   └── README.md                   # column spec, workflow, metrics
├── notebooks/                      # exploration only
├── schemas/
│   ├── istat_population_by_zone.schema.json   # Frictionless-style table schema
│   ├── istat_population_by_zone.template.csv
│   └── zone_crosswalk.template.csv            # census section -> quartiere / circoscrizione
├── scripts/
│   ├── download_osm_food_retail.py
│   ├── download_walk_network.py    # osmnx pedestrian graph (boundary + 1.5 km buffer)
│   ├── prepare_istat_sections.py   # census sections + population, crosswalk to quartieri
│   ├── run_accessibility.py        # indicators, food deserts, maps (--demo runs offline)
│   ├── download_school_data.py     # MIM open data on state schools, Palermo rows
│   ├── geocode_schools.py          # school addresses -> points (Nominatim)
│   ├── build_dashboard_data.py     # quartiere tables for the dashboard
│   ├── build_dashboard.py          # renders site/index.html from those tables
│   ├── city_tempo_pieno.py         # tempo pieno share for the five cities (MIM national files)
│   ├── osm_audit_sample.py         # OSM completeness audit: sample, Excel sheet, map kit
│   ├── osm_audit_map.py            # serves the audit map locally (OSM tiles need a Referer)
│   ├── osm_audit_results.py        # completeness (recall, CI) and low-access sensitivity
│   ├── download_overture_places.py # Overture Maps Places for Palermo (pip install overturemaps)
│   ├── compare_overture_osm.py     # OSM vs Overture: matches, gaps per section, check kit
│   ├── overture_check_results.py   # reliability of Overture-only places, corrected completeness
│   ├── overture_filter_eval.py     # precision of confidence/source filters, effect on low access
│   ├── download_policy_docs.py     # policy corpus from the manifest (hashes, pages, status)
│   ├── build_rag_index.py          # extraction, page-level chunks, BM25 + embeddings
│   ├── ask.py                      # question -> answer with [doc_id p.N] citations
│   ├── find_evidence.py            # candidate passages to fill the eval gold answers
│   ├── eval_rag.py                 # retrieval / citation / abstention metrics, ablation
│   ├── build_mufpp_matrix.py       # 4 cities x 44 MUFPP indicators, with citations
│   ├── mufpp_extraction.py         # OCR, quote checks, review sheet, correction rate
│   └── validate.py                 # validates eval set and population table
├── site/                           # the published dashboard (GitHub Pages)
├── src/pfpl/                       # reusable package code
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
python scripts/validate.py eval eval/rag_eval_set.template.csv
```

### Walking access to food

```bash
# offline demo on a synthetic grid city (checks the install, no downloads)
python scripts/run_accessibility.py --demo

# real data
python scripts/download_osm_food_retail.py
python scripts/download_walk_network.py
# ISTAT 2021, Sicilia: unzip into data/raw/istat/R19_21/ (shapefile) and
# data/raw/istat/Dati_regionali_2021/ (R19_indicatori_2021_sezioni.csv)
python scripts/prepare_istat_sections.py
# optional: crosswalk to quartieri polygons instead of ISTAT COM_ASC1 codes
#   --zones data/external/<quartieri>.geojson --zone-id <ID> --zone-name <NAME>
python scripts/run_accessibility.py
```

Outputs in `data/processed/access/`: indicators per census section and per quartiere
(walking distance and time to the nearest food / fresh-food outlet / supermarket, share of
residents within 300–1500 m, outlets within 1 km, low-access and potential food-desert flags),
`qa_report.json` (network and snapping checks, threshold sensitivity, detour index) and maps.
Method, metrics and limits: [`docs/accessibility_method.md`](docs/accessibility_method.md).

The OSM metadata file reports counts per category and the share of features with `name`
and `opening_hours`, a first proxy of mapping completeness.

### Dashboard (quartieri)

```bash
python scripts/download_school_data.py    # MIM open data on state schools (Palermo rows)
python scripts/geocode_schools.py         # school addresses -> points (Nominatim, ~7 min)
python scripts/build_dashboard_data.py    # tables per quartiere (needs the access + Overture steps)
python scripts/build_dashboard.py         # -> site/index.html, published on GitHub Pages
python -m http.server -d site             # preview at http://localhost:8000
```

Quartieri are the 25 ISTAT sub-municipal areas (`COM_ASC2`); census sections nest in them
exactly. Fresh-food access per quartiere is reported as a range: OSM only (upper bound),
OSM plus Overture-only places kept with the precision measured in the manual check
(central value and 5th–95th percentile), OSM plus all Overture-only places (lower bound).
School canteens per quartiere (state primary schools, MIM 2024/25): share of pupils in
full-time schooling (tempo pieno, 40 h/week incl. lunch period) and share in schools
with a canteen room; 251 of 282 schools located by address (decision 36). Food aid: OSM tags no
food bank or soup kitchen in Palermo, so the points come from public lists: the Ministry
of Labour list of sites that distribute EU food aid (February 2024, 212 in the Comune,
[`config/food_aid_opt_palermo.csv`](config/food_aid_opt_palermo.csv), located with
`python scripts/geocode_food_aid.py`) plus canteens named in other public documents
([`config/food_aid_points.csv`](config/food_aid_points.csv)); walking distance to the
nearest point per quartiere, same network and 1 km rule as fresh food. Settings: [`config/quartieri.yaml`](config/quartieri.yaml).

City level: 13 indicators across five MUFPP areas (Governance waits for the policy
matrix), chosen by the author from his list of public indicators. Each value, with its
source link and the table or page it was read from, is in [`config/city_indicators.csv`](config/city_indicators.csv). Milano, Torino,
Roma and Bari are shown only where the same source gives the same figure at the same level
(9 indicators); two are regional (ISS OKkio, PASSI) and two are this project's own
Palermo-only figures. `python scripts/city_tempo_pieno.py` recomputes the school figures.
Under each area, "What the other cities do" lists the measures of the MUFPP matrix
(measure, quote, document page) for the cities whose extraction the author has reviewed;
a city is added by listing its reviewed file in
[`config/matrix_reviewed.csv`](config/matrix_reviewed.csv).

### OSM completeness audit

```bash
python scripts/osm_audit_sample.py        # sample + osm_audit_sheet.xlsx + osm_audit_map.html
python scripts/osm_audit_map.py           # opens the map via a local server (Ctrl+C to stop)
# fill the sheet by hand (counts only), then:
python scripts/osm_audit_results.py --sensitivity
```

Outputs in `data/processed/osm_audit/`; `audit_results.json` holds aggregate rates only.
Both scripts accept `--demo`. Method and limits: [`docs/osm_audit.md`](docs/osm_audit.md).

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

Method and limits: [`docs/overture_compare.md`](docs/overture_compare.md).

First result (2026-12-15, 20 checked sections): about 45% of the places that only Overture has
are real food shops (78% for healthy/fresh ones); OSM holds at most about half of Palermo's
food shops, and the share of residents more than 1 km on foot from healthy/fresh food falls
from 13.1% with OSM alone to about 4% (3–6%). Details in the
[results section](docs/overture_compare.md#results-palermo-run-of-2026-12-15). A confidence
filter (≥ 0.6–0.8) raises that 45% to about 60–67% but drops a quarter to a third of the real
shops; the low-access share stays at 4.5–5.3% with any filter
([filters](docs/overture_compare.md#filters-on-overture-only-places-run-of-2026-12-16)).

### Food-policy RAG and MUFPP matrix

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
checked in code (citation present, numbers found in the cited passage).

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
[`docs/rag_method.md`](docs/rag_method.md).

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

## Roadmap

- [x] Repository skeleton, OSM downloader, ISTAT schema, eval template
- [x] Walking network (osmnx) and network distance from each section to nearest fresh-food outlet
- [x] Access indicators per quartiere (population within 500 m / 1 km, 65+ share), food-desert flags, maps
- [x] ISTAT 2021 variable codes in `config/istat_variable_map.yaml` (from the regional tracciato record)
- [x] First real run on Palermo data
- [ ] Outlets in the 1.5 km buffer outside the municipality (boundary effect)
- [ ] OSM completeness audit (random sample of sections): tooling ready, check in progress
- [x] Policy corpus manifest (30 public documents) + download script with hashes
- [x] Page-level chunking, hybrid retrieval (BM25 + multilingual embeddings, RRF), city routing
- [x] Cited answers (extractive or local LLM via Ollama), abstention, scope guard
- [ ] Reranker comparison, checked one-fact-per-line answers, optional API backends: code
      ready, runs pending
- [x] Evaluation script (retrieval, citations, abstention, bootstrap CIs, ablation)
- [x] MUFPP indicator matrix (automatic screening + human-agreement scoring)
- [ ] Download the corpus and build the index on real documents
- [ ] Fill and freeze eval set; run and publish the evaluation report
- [ ] Review a sample of the MUFPP matrix by hand; publish reviewed cells only

## How this was built (AI assistance)

This project was developed with [Claude Code](https://claude.com/claude-code), Anthropic's
AI coding assistant. To be transparent about who did what:

- **Author ([MarcoR18](https://github.com/MarcoR18))**: project idea and research questions; scope and constraints
  (Palermo, the four comparison cities, open data and public documents only, no Google
  Places); choice of data sources; running the pipelines on real data; review of the
  results, their interpretation and limits; final decision on every change (all pull
  requests are reviewed and merged by the author).
- **Claude Code**: wrote the code (`src/`, `scripts/`, `tests/`) and the configuration
  files, under the author's direction. Commits authored by `Claude` in the git history
  are this code.
- **Documentation** (this README, `docs/`, `eval/README.md`, the evaluation questions in
  `eval/rag_eval_set.template.csv`) and the list of policy documents in
  `data/raw/docs/corpus_manifest.csv`: drafted with Claude and reviewed by the author.

## Licences

Code: MIT. Data keep their original licences: OSM data © OpenStreetMap contributors (ODbL 1.0);
ISTAT data CC BY 4.0. See `docs/data_sources.md`.
