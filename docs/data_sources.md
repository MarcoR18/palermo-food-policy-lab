# Data sources and licences

| source | content | licence | where |
|---|---|---|---|
| OpenStreetMap (Overpass API) | food retail POIs, municipal boundary | ODbL 1.0 – attribution "© OpenStreetMap contributors", share-alike on derived databases | `data/raw/osm/` |
| Overture Maps Places (Overture Maps Foundation) | places of interest used to check OSM completeness | CDLA Permissive 2.0 / Apache 2.0 depending on the source; attribution to Overture Maps Foundation and its sources | `data/raw/overture/` (not redistributed; only aggregates published) |
| ISTAT – Basi territoriali e variabili censuarie (2021, 2023) | census-section geometries and population variables | CC BY 4.0 | `data/raw/istat/` – https://www.istat.it/notizia/basi-territoriali-e-variabili-censuarie/ |
| Comune di Palermo open data | quartieri / circoscrizioni boundaries | check licence on the portal (typically CC BY) | `data/external/` |
| Food policy documents (Milano, Torino, Bari, Roma) | municipal acts, guidelines, reports for the RAG corpus | public documents; URL, sha256 and retrieval date in `corpus_manifest.csv`; files not redistributed | `data/raw/docs/<city>/` |
| MUFPP – Pact text and Framework for Action | EN/IT texts, 37 recommended actions | public document | milanurbanfoodpolicypact.org |
| FAO – MUFPP Monitoring Framework (2019) and handbook (2021) | the 44 indicators | CC BY-NC-SA 3.0 IGO | openknowledge.fao.org |

## Known limits and risks
* **OSM completeness** varies by neighbourhood; small shops (alimentari, street markets) are typically under-mapped, which biases access measures *against* poorer areas. Mitigate: report `share_with_name`/`opening_hours`, compare counts with an independent source (e.g. Camera di Commercio ATECO 47.1–47.2 aggregates if public), desk audit of a random sample of sections (`docs/osm_audit.md`; Google Maps used only as the author's manual check, counts only).
* **Mercati storici** (Ballarò, Capo, Vucciria) may be mapped as areas or streets, not as `amenity=marketplace`: check manually.
* **ISTAT 2021/2023 section data**: fictitious sections (`888888x` homeless, `999999x` disputed areas) must be excluded; variable codes differ from 2011 – always check the record layout. Comparability with 2011 is not guaranteed (ISTAT note).
* **Policy corpus**: unbalanced across cities (Milano 10 documents, Torino 4); Bari's municipal food policy is a 2025 *draft*, its adopted food policy is the Città Metropolitana's (different level). Municipal portals move files (old Milano links now 404): use `landing_page` in the manifest. `foodpolicymilano.org` is no longer an official site.
* **Crosswalk sections → quartieri** may not be exact if boundaries differ; record `assignment_method` and `overlap_share`.
