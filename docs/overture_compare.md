# OSM vs Overture Maps Places: automatic completeness check

A faster alternative to counting shops by hand in every audit section: compare the OSM food
outlets with an independent open register of places across the whole city, then check by hand
only whether the places that Overture has and OSM lacks are real.

## Data

**Overture Maps Places** (Overture Maps Foundation), downloaded for the bounding box of the
municipal boundary and clipped to it (`scripts/download_overture_places.py`, Python client
`overturemaps`). Licence: CDLA Permissive 2.0 or Apache 2.0 depending on the source; no
OpenStreetMap data inside. Most records come from Meta, Microsoft, Foursquare and other
providers. The release used is stored in `palermo_places_overture.meta.json`. Raw files are not
redistributed; only aggregate counts and rates are published.

Alternatives considered (decision of the author, 2026-12-15): Foursquare Open Source Places
(Apache 2.0, but a registered account/token or gated Hugging Face access is needed, and part of
it is already in Overture), both datasets (most coverage, about twice the work), or only the
manual count (no download, many hours, no city-wide picture).

## Method (`scripts/compare_overture_osm.py`)

1. **Classification**: the Overture taxonomy (`taxonomy.primary`, then the last hierarchy
   level and `basic_category`; the old `categories` field for releases before September 2026)
   is mapped to the OSM food categories with token rules in `config/overture.yaml` (a token
   must be a whole part of the label: `deli` does not match `altering_and_remodeling`).
   Restaurants, bars, cafés, wholesale, hunting/fishing and similar are excluded first.
   Places whose `operating_status` says closed are dropped. `category_inventory.csv` lists
   every Overture category found in Palermo with its mapping; rows flagged `check` are
   food-like labels that no rule caught.
   * **Supermarkets**: Overture has no supermarket category (Palermo, 2026-12 release: no
     `supermarket` label, 618 `grocery_store`). A grocery-type place whose name or brand is a
     supermarket chain (Conad, Lidl, Eurospin, Despar, MD, Decò, Ard, Paghi Poco, ... or
     "supermercato") becomes `full_service_grocery`; `discount_store` is kept only for chains.
     Alternatives considered: one merged "grocery" group, or no change (author's choice,
     2026-12-15).
   * **Out of scope**, as on the OSM side: sweets, olive oil, spices, pasta shops,
     specialty/gourmet stores, wine/beer (author's choice, 2026-12-15).
2. **Matching**: an Overture place matches an OSM outlet of the **same category within 50 m**
   (greedy, closest pairs first, one-to-one); supermarkets and small groceries may match each
   other, since the chain list cannot catch every supermarket. Results are also reported at
   25 and 100 m.
3. **Counts**: matched, OSM-only and Overture-only outlets for the city and per census section;
   number of low-access sections with an Overture-only fresh-food place inside.
4. **Manual check** (`overture_check_sheet.xlsx`): 20 of the 38 sections of the OSM audit
   sample (4 per distance stratum + 4 food-desert sections, fixed seed). For every
   Overture-only place within 200 m of the section centre the author picks one verdict from a
   menu (real food shop / other food category / not food / closed or missing / unsure), using
   web maps by hand. No names or positions are copied from Google.
5. **Results** (`scripts/overture_check_results.py`):
   * **reliability** of Overture-only places = share that are real open food shops, by
     confidence band, with a 95% bootstrap CI over sections ("unsure" left out);
   * **OSM completeness (upper bound)** = OSM outlets / (OSM outlets + Overture-only places ×
     reliability of their band), overall, for healthy/fresh food and per category;
   * **low-access share** recomputed on the walking network after adding the Overture-only
     healthy/fresh places: all of them, confidence ≥ 0.5, ≥ 0.7, and 40 random draws where each
     place is kept with the checked reliability of its band.

## Limits and risks

* **Upper bound**: shops missing from both OSM and Overture are not counted, so true OSM
  completeness is lower. The optional per-section count of such shops shows how large this is.
* **OSM precision assumed 1** in the completeness formula: closed shops still in OSM are not
  subtracted (the original audit sheet can measure it).
* **Chain list**: a supermarket with an unknown or missing name stays a small grocery, and an
  "alimentari" franchised under a chain brand becomes a supermarket; it affects which
  Overture places count as healthy/fresh in the sensitivity analysis.
* **Category mapping** depends on Overture's taxonomy, which changes between releases: review
  `category_inventory.csv` each time; mixed shops may be in another category and then fail
  to match (the "other food category" verdict measures this).
* **Matching radius**: Overture positions can be off by tens of metres (geocoded addresses);
  too small a radius inflates Overture-only places, too large merges different shops on the
  same street. Hence the 25/50/100 m comparison.
* **Confidence** scores are not comparable across Overture sources: used only as bands, with
  reliability measured per band.
* **Sample of 20 sections**, one auditor, web maps as reference (can be outdated): intervals
  are wide; Google Maps is used only as a manual, private check and declared here.
* **Licences**: combining OSM (ODbL) with Overture in a derived database would trigger ODbL
  share-alike; the repository publishes only aggregate statistics, not the joined data.
