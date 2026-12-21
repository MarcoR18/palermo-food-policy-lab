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
     place is kept with the checked reliability (overall, or of its confidence band).

## Results

Overture release 2026-11-18.0 (stored in `palermo_places_overture.meta.json`); OSM download of
2026-12-11; manual check 2026-12-15. Only aggregate numbers are reported.

**City-wide overlap.** 41,137 Overture places in the municipality, 1,665 open food places
after classification (74 more flagged closed and dropped); 572 OSM food outlets.

| match radius | matched | OSM-only | Overture-only |
|---|---:|---:|---:|
| 25 m | 243 | 329 | 1,422 |
| 50 m (main) | 292 | 280 | 1,373 |
| 100 m | 368 | 204 | 1,297 |

**Manual check.** 20 of 20 sections done; 81 Overture-only places inside the 200 m circles
(13 sections had at least one, 7 had none, including all 4 food-desert sections).

| verdict | places |
|---|---:|
| real food shop, same category | 27 |
| real food shop, other category | 6 |
| exists, not a food shop (bar, rosticceria, pastry shop, supplements...) | 11 |
| closed or not there | 29 |
| unsure (left out of the rates) | 8 |

**Reliability of Overture-only places** (share that are real open food shops, 95% bootstrap CI
over sections):

| group | n | real food shop | 95% CI | right category |
|---|---:|---:|---|---:|
| all | 73 | 45.2% | 32.1 – 55.4% | 37.0% |
| confidence 0.0–0.3 | 4 | 0.0% | – | 0.0% |
| confidence 0.3–0.5 | 9 | 44.4% | 16.7 – 80.0% | 33.3% |
| confidence 0.5–0.7 | 25 | 28.0% | 9.1 – 34.8% | 20.0% |
| confidence 0.7–1.0 | 35 | 62.9% | 42.3 – 76.0% | 54.3% |
| healthy/fresh categories | 18 | 77.8% | 62.5 – 93.8% | 77.8% |

The 0.3–0.5 band scoring above 0.5–0.7 is noise from small numbers (9 places), not a finding.

**OSM completeness (upper bound)**: OSM / (OSM + Overture-only × reliability).

| category | OSM | est. real Overture-only | OSM completeness ≤ |
|---|---:|---:|---:|
| all food categories | 572 | 677 | 46% |
| healthy/fresh | 304 | 235 | 56% |
| full-service grocery | 164 | 84 | 66% |
| market | 12 | 3 | 78% |
| fresh produce | 53 | 38 | 58% |
| bakery | 164 | 163 | 50% |
| fresh protein | 75 | 109 | 41% |
| small grocery | 102 | 254 | 29% |
| specialty (organic, frozen) | 2 | 26 | 7% |

**Low-access population share** (section rule: residents of sections whose mean walking
distance > 1 km to the nearest healthy/fresh outlet; the dashboard now counts per resident,
decision 41), recomputed on the walking network after adding Overture-only healthy/fresh places:

| outlets used | low-access share |
|---|---:|
| OSM only (first run) | 13.1% |
| OSM + all Overture-only healthy/fresh places | 2.0% |
| OSM + Overture-only, each kept with the overall precision, 45% (40 draws) — **published** | **4.8%** (5th–95th pct 3.4–6.5%) |
| OSM + Overture-only, each kept with the precision of its confidence band (40 draws) | 4.2% (3.1–6.0%) |
| OSM + Overture-only after any of the filters below, precision-weighted | 4.5–5.3% |

**Reading.** OSM holds roughly half of Palermo's food shops (less for minimarkets), so the
OSM-only figure of 13.1% is a strong overestimate. The best estimate is about 5% of residents
(3.4–6.5%). Even the upper end is about half of the OSM-only figure, so the conclusion does not
depend on the weighting or on the filter. The overall precision (45%) is lower than the
healthy/fresh one (14 of 18), so the published share leans high. Food-desert sections found
with OSM alone are candidates, not findings.

**Filters on Overture-only places** (`scripts/overture_filter_eval.py`, `config/overture.yaml`;
same 73 decided places). Every filter is reported and none is picked as "best" on these places
(author's decision, 2026-12-16, decision 32). `operating_status` adds nothing (the 74 places
marked closed are already dropped; places marked "open", all from BrightQuery, were real 10
times in 30, those without a status 23 in 43), and source update dates are the same for every
place in this release.

| filter | checked kept | real | precision | 95% CI (Wilson) | 95% CI (sections) | real shops kept | fresh real/kept | city Overture-only kept | low-access share |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| none | 73 | 33 | 45% | 34–57% | 32–55% | 100% | 14/18 | 1,373 | 4.8% (3.4–6.5%) |
| confidence ≥ 0.5 | 60 | 29 | 48% | 36–61% | 33–59% | 88% | 13/16 | 1,262 | 4.6% (3.4–7.0%) |
| confidence ≥ 0.6 * | 42 | 25 | 60% | 44–73% | 38–73% | 76% | 12/13 | 904 | 4.8% (3.1–8.1%) |
| confidence ≥ 0.7 | 35 | 22 | 63% | 46–77% | 43–76% | 67% | 11/12 | 830 | 4.8% (3.4–7.3%) |
| confidence ≥ 0.8 * | 33 | 22 | 67% | 50–80% | 44–81% | 67% | 11/12 | 709 | 4.5% (3.2–6.3%) |
| drop BrightQuery-only * | 48 | 25 | 52% | 38–66% | 34–64% | 76% | 12/13 | 976 | 4.9% (4.0–9.0%) |
| both (≥ 0.6, no BrightQuery-only) * | 34 | 21 | 62% | 45–76% | 40–75% | 64% | 11/11 | 789 | 5.3% (3.5–7.4%) |

\* added after a first look at the checked places: their precision is optimistic. Low-access
share: each kept place added with probability equal to the filter's precision (40 draws, median
and 5th–95th percentile).

A threshold of 0.6–0.8 raises precision from 45% to 60–67% but drops a quarter to a third of
the real shops, and neighbouring filters' intervals overlap. A filter matters only if Overture
places are drawn on a map one by one.

## Limits and risks

* **Upper bound**: shops missing from both OSM and Overture are not counted (the optional
  per-section count was not filled), so true OSM completeness is lower and the low-access share
  may still be slightly high.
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
* **Sample of 20 sections**, 73 decided places, one auditor: per-band intervals are wide, and
  filters are described and measured on the same places (no independent test set; only 18
  are healthy/fresh). 40 draws make the 95th percentiles noisy.
* **No Overture place in the 4 food-desert sections sampled**: the precision applied in
  peripheral low-access areas is borrowed from the rest of the city.
* **Reference**: Google Maps (pin, reviews, Street View), by hand and in private, no names or
  positions copied; listings and imagery can be years old. Borderline rules: the activity at
  the Overture pin (about 30 m) counts; "real" needs no "permanently closed" label and a sign of
  activity in the last 1–2 years; the main activity decides (bakery with deli = food;
  rosticceria, friggitoria, bar, pastry shop = not food).
* **Classifier errors** (e.g. one supplements shop among small groceries) are caught by the
  check as "not food" but lower the measured precision.
* **Licences**: combining OSM (ODbL) with Overture in a derived database would trigger ODbL
  share-alike; the repository publishes only aggregate statistics, not the joined data.
