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
| 17 | Corpus = official municipal/MUFPP/FAO sources, listed in a versioned manifest with sha256; PDFs not committed | public, reproducible, no redistribution issues (FAO is NC-SA) |
| 18 | Chunks never cross a PDF page; citation = `doc_id p.N` (1-based PDF page) | citations verifiable by opening one page; page-level eval metrics |
| 19 | Hybrid retrieval BM25 + `multilingual-e5-small`, fused with RRF | BM25 catches exact terms (delibera numbers, TARI), embeddings catch paraphrase and IT/EN; RRF needs no score calibration |
| 20 | City routing with per-city quota for comparisons | without it, the richest city (Milano) crowds out the others in the context |
| 21 | Default generator is extractive; LLM optional and local (Ollama) | free, offline, no hallucination baseline; LLM gain is then measurable against it |
| 22 | Rule-based scope guard for out-of-corpus places, reported apart | cheap and reliable, but must not inflate the model's abstention metric |
| 23 | Gold candidates found with BM25 + regex, not with the hybrid retriever | limits the bias of building the gold set with the system under test |
| 24 | MUFPP matrix = similarity screening + human review, agreement reported (kappa) | similarity ≠ policy adoption; only reviewed cells are findings |
| 25 | MUFPP indicator titles copied verbatim from the official site; Italian search terms kept in a separate field | official wording stays traceable; search aids are clearly ours |
| 26 | OSM completeness measured by a desk audit of 30 random sections (+8 food-desert), 200 m circles, counts only | gives a measured, not assumed, limit; Google Maps only as the author's manual check, nothing copied into the repo |
| 27 | OSM completeness also checked automatically against Overture Maps Places (same category within 50 m; 25/100 m reported), manual check reduced to 20 sections and to Overture-only places | city-wide picture in minutes; manual effort goes where it measures something (reliability of the external source). Alternatives (Foursquare OS Places, both, manual only) presented to and chosen by the author |
| 28 | Optional cross-encoder reranker; two models compared on retrieval only before one is switched on | reorders candidates with a model that reads question and passage together; choice made on measured Recall@5/10, with the per-item list and a sign test because n = 36 |
| 29 | LLM answers written one fact per line and checked in code (citation present, numbers present in the cited passage), compared cities without a supported line flagged | the human grading of the 7B run found unsourced extra sentences, a wrong indicator number and comparisons covering one city; a check in code is cheaper and more predictable than a second model |
| 30 | Optional API backends (Anthropic, any OpenAI-compatible endpoint) next to the local default, under a hard cost cap | a stronger model as a quality reference without making the project depend on a paid service; the cap makes the maximum spend known before a run |
| 31 | Overture check results published as a range: low-access share 13.1% (OSM only) and about 4.2% (3.1–6.0%) with checked Overture places; the main map stays on OSM for now | the correction is measured but rests on 20 sections; showing both keeps the OSM-only figure reproducible. Alternatives presented to the author: widen the check (narrower interval, 1–2 h of manual work) or switch the base map to OSM + Overture ≥ 0.7 (later step) |
| 32 | Overture filters (confidence 0.5–0.8, dropping BrightQuery-only places) all reported with Wilson and section-bootstrap CIs; none chosen as best | the same 73 checked places describe and measure the filters, so picking a winner on them would overstate its precision. Alternatives presented to the author: leave-one-section-out choice of the threshold (unstable with 13 sections), a new independent check (2–3 h of manual work), waiting for the next Overture release |
| 33 | MUFPP matrix built from measures read page by page (exact quote + PDF page), checked in code and reviewed row by row; correction rate published | similarity screening (decision 24) finds topics, not measures. Alternatives presented to the author: extraction script with the Claude API (reproducible, paid), local 7B (free, about 1 answer in 3 wrong in the RAG eval), screening only. Pilot on MI_002 + MI_003 before the other documents |
| 34 | Dashboard: static HTML page (Leaflet) generated by Python and published on GitHub Pages; quartieri = ISTAT COM_ASC2; fresh-food access per quartiere shown with OSM-only and OSM + Overture bounds and the precision-weighted range | the author chose it among static HTML, Streamlit and Quarto: free hosting, no server, opens instantly. Tables and page are built by two separate scripts, so the format can change without recomputing. COM_ASC2 matches the Comune's 25 quartieri section by section (checked against PalermoHub polygons) and needs no external boundary file |
| 35 | Food-aid points = Ministry of Labour list of EU food-aid distribution sites (OPT, February 2024, 212 in the Comune) plus a hand list of canteens from public documents, one source per row; walking distance per quartiere with the fresh-food network and 1 km rule | no open dataset; OSM has no food bank or soup kitchen tagged in Palermo (2026-12-17). The author chose OSM/Overture plus a hand list and a distance only with at least 20-30 points; the official list (found in the author's indicator file) gives 212, so the distance is computed. Sites, not people helped: a site may serve only referred families |
