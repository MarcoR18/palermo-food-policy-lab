# Design decisions (short log)

| # | decision | why |
|---|---|---|
| 1 | Overpass API, not osmnx, for POIs | one dependency less, full control over the query; the exact query is stored in the metadata for reproducibility |
| 2 | Study area via `ref:ISTAT=082053` relation | robust vs. name matching; same code joins to ISTAT tables |
| 3 | Ways/relations reduced to `center` | one point per store, no double counting of building outlines |
| 4 | Food categories in `config/osm_food_tags.yaml` | categories are an analytical choice, kept out of the code and versioned |
| 5 | `healthy_fresh` flag | food-desert literature distinguishes fresh-food outlets from convenience stores |
| 6 | EPSG:4326 in raw, EPSG:32633 for analysis | raw stays as served; metric CRS for distances/areas |
| 7 | Census sections as atomic unit, quartieri by aggregation | finest open population grid; avoids areal-weighting error where crosswalk is exact |
| 8 | Eval answers filled only from corpus passages | gold answers from memory would leak model knowledge and break citation metrics |
| 9 | Explicit unanswerable items with typed reasons | measures hallucination/abstention, not just accuracy |
| 10 | No Google Places, no non-public material | public portfolio; open licences only |
