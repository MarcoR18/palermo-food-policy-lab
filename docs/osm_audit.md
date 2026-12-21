# OSM completeness audit: method, metrics, limits

**Status: designed and coded, not run.** The author replaced the full count with the automatic
comparison against Overture Maps and a manual check of 20 of these 38 sections, limited to the
places Overture has and OSM lacks (decision 27, results in
[`overture_compare.md`](overture_compare.md)). The scripts below still work if someone wants
the full audit, e.g. to measure the shops missing from both sources.

The walking-access results count only the food outlets mapped in OpenStreetMap (572 in
Palermo at the first run, about 0.9 per 1,000 residents). Missing shops make distances look
longer than they are, so the low-access share is an upper bound. This audit measures how
large the gap is on a random sample of census sections and propagates it to the headline
indicator.

## Design

* **Sample** (`scripts/osm_audit_sample.py`, `config/osm_audit.yaml`): 30 census sections
  drawn at random among the classified ones (population >= 20), stratified by walking
  distance to the nearest OSM healthy/fresh outlet (0–300, 300–600, 600–1000, >1000 m), equal
  allocation; plus 8 extra sections drawn among the potential food deserts. Fixed seed: the
  same inputs always give the same sample, whatever the row order.
* **Audit unit**: a circle of 200 m around the section's representative point (census
  sections are often a single block, too small to count shops reliably). Circles are at least
  400 m apart, so no shop is counted twice.
* **Desk check, counts only**: for each circle the author compares the OSM outlets with what
  is visible on web maps and street-level imagery (Mapillary; Google Maps/Street View used
  only as a manual, private check). For each OSM outlet they mark *found / not found /
  unsure*; for each category they type how many open food shops are visible but missing
  from OSM. No names, positions or other content are copied from Google or any other source;
  the repository only receives aggregate counts and rates.

## Metrics (`scripts/osm_audit_results.py`)

* **Recall** (OSM completeness) = OSM outlets confirmed / (confirmed + open outlets missing
  from OSM), per category, for healthy/fresh categories pooled and for all categories.
* **Precision proxy** = OSM outlets confirmed / OSM outlets checked (closed or wrong shops
  still in OSM).
* The random sample is **design-weighted** (N_h / n_h per stratum) and the 95% confidence
  intervals come from a **stratified cluster bootstrap** over sections (2,000 resamples).
  The food-desert sample is reported apart, unweighted.
* **Direct check of low-access flags**: number of audited low-access sections with at least
  one missing healthy/fresh shop inside the circle. Those sections are certainly
  misclassified (a shop within ~200 m), whatever the model assumptions.
* **Sensitivity of the low-access share** (`--sensitivity`): for 40 bootstrap draws of the
  healthy/fresh recall *r*, `n_osm × (1 − r) / r` outlets are added to the walking network and
  the low-access population share is recomputed with the same rule as the main analysis.
  Two placement scenarios bracket the result:
  * `population`: missing shops placed with probability proportional to residents (they are
    where people live) – largest correction;
  * `near_osm`: missing shops within 300 m of a mapped one (same shopping streets) –
    smallest correction.

## Limits and risks

* **Reference standard is imperfect**: web maps and imagery can be out of date (closed shops
  still listed, new ones missing, Street View years old). "Unsure" verdicts are counted as
  found in the precision proxy and listed in the warnings; the audit date is recorded.
* **Use of Google Maps**: declared here and in the report. It was used only by the author,
  by hand, to check presence; no Google Places API, no scraping, no Google content in the
  repository.
* **Small sample**: 30 sections, a few hundred shops at most; per-category intervals are wide,
  especially for supermarkets and markets (few per circle). Report the intervals, not only
  the point estimates.
* **Single auditor**, no double coding: inter-rater agreement is not measured. A second pass
  on 5–10 sections by another person would allow it.
* **Circle vs. section**: completeness is measured around the section centre, not over the
  whole section, and may differ in large peripheral sections.
* **Sensitivity assumes one city-wide recall**; if under-mapping is worse in the periphery
  (likely), the `population` scenario is the more realistic of the two. Simulated shops are
  placed on street nodes, not at real addresses.
* **Category mapping**: mixed shops are counted in their main category; small greengrocer
  stalls may be missed both in OSM and on web maps.
