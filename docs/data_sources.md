# Data sources and licences

| source | content | licence | where |
|---|---|---|---|
| OpenStreetMap (Overpass API) | food retail POIs, municipal boundary | ODbL 1.0 – attribution "© OpenStreetMap contributors", share-alike on derived databases | `data/raw/osm/` |
| ISTAT – Basi territoriali e variabili censuarie (2021, 2023) | census-section geometries and population variables | CC BY 4.0 | `data/raw/istat/` – https://www.istat.it/notizia/basi-territoriali-e-variabili-censuarie/ |
| Comune di Palermo open data | quartieri / circoscrizioni boundaries | check licence on the portal (typically CC BY) | `data/external/` |
| Food policy documents (Milano, Torino, Bari, Roma), MUFPP texts | PDFs for the RAG corpus | public documents – record URL and retrieval date in `corpus_manifest.csv` | `data/raw/docs/` |

## Known limits and risks
* **OSM completeness** varies by neighbourhood; small shops (alimentari, street markets) are typically under-mapped, which biases access measures *against* poorer areas. Mitigate: report `share_with_name`/`opening_hours`, compare counts with an independent source (e.g. Camera di Commercio ATECO 47.1–47.2 aggregates if public), manual audit of a random sample of sections.
* **Mercati storici** (Ballarò, Capo, Vucciria) may be mapped as areas or streets, not as `amenity=marketplace`: check manually.
* **ISTAT 2021/2023 section data**: fictitious sections (`888888x` homeless, `999999x` disputed areas) must be excluded; variable codes differ from 2011 – always check the record layout. Comparability with 2011 is not guaranteed (ISTAT note).
* **Crosswalk sections → quartieri** may not be exact if boundaries differ; record `assignment_method` and `overlap_share`.
