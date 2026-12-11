# Palermo Food Policy Lab

Open-data portfolio project with two strands:

1. **Food access in Palermo** – a geospatial pipeline on OpenStreetMap food retail and ISTAT
   census-section population, to measure walking access to (fresh) food by neighbourhood.
2. **Food policy document analysis** – a RAG system with page-level citations over public
   food policy documents of Milano, Torino, Bari and Roma, plus a matrix mapping each city
   to the Milan Urban Food Policy Pact (MUFPP) indicators.

Only open data and public documents are used (OSM – ODbL, ISTAT – CC BY 4.0, public
municipal acts). No Google Places, no proprietary data.

## Repository layout

```
.
├── config/
│   ├── osm_food_tags.yaml          # OSM tag -> food category mapping, study area, Overpass endpoints
│   ├── access.yaml                 # walking-access parameters (speeds, thresholds, food-desert rule)
│   └── istat_variable_map.yaml     # raw ISTAT variable codes -> schema fields (2011 / 2021)
├── data/
│   ├── raw/osm/                    # Overpass downloads (git-ignored)
│   ├── raw/istat/                  # ISTAT census-section files (git-ignored)
│   ├── raw/docs/                   # policy PDFs + corpus_manifest.csv
│   ├── external/                   # other open data (e.g. Comune di Palermo quartieri)
│   └── processed/                  # analysis-ready outputs
├── docs/
│   ├── decisions.md                # short design-decision log
│   ├── accessibility_method.md     # access method, QA metrics, limits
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
│   └── validate.py                 # validates eval set and population table
├── src/pfpl/                       # reusable package code
└── tests/                          # offline tests (Overpass mocked)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# 1. OSM food retail (writes data/raw/osm/*.gpkg, *.geojson, *.meta.json)
python scripts/download_osm_food_retail.py --print-query   # inspect the Overpass query
python scripts/download_osm_food_retail.py

# 2. Checks
pytest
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
- [ ] First real run on Palermo data
- [ ] Outlets in the 1.5 km buffer outside the municipality (boundary effect)
- [ ] OSM completeness audit (random sample of sections)
- [ ] Policy corpus + manifest, chunking with page metadata, hybrid retrieval (BM25 + embeddings)
- [ ] Fill and freeze eval set; report retrieval, answer, citation and abstention metrics
- [ ] MUFPP indicator matrix for Milano, Torino, Bari, Roma

## Licences

Code: MIT. Data keep their original licences: OSM data © OpenStreetMap contributors (ODbL 1.0);
ISTAT data CC BY 4.0. See `docs/data_sources.md`.
