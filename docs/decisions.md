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
| 11 | Network distance on the OSM walking graph, not straight-line buffers | buffers overstate access where the street pattern, railways or the ring road force detours |
| 12 | Population spread over street nodes inside each section | a single centroid misplaces people in large peripheral sections |
| 13 | Exact nearest-outlet distance via a virtual super-source (snap distance included) | one Dijkstra per outlet group, no approximation |
| 14 | Low access = > 1 km to healthy/fresh food (500 m reported for 65+) | common walking thresholds in food-access literature; sensitivity 300-1500 m always reported |
| 15 | "Potential food desert" = low access AND top-quartile 65+ share | income is not available by section; label kept cautious |
| 16 | Distances censored at 3 km, censored share reported | keeps Dijkstra local; makes truncation visible instead of silent |
