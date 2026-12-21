# Walking access to food: method, metrics, limits

Code: `src/pfpl/access.py`. Parameters: `config/access.yaml`. Runner: `scripts/run_accessibility.py`.

## Pipeline

```
download_osm_food_retail.py  ->  data/raw/osm/palermo_food_retail_osm.gpkg  (outlets + boundary)
download_walk_network.py     ->  data/raw/osm/palermo_walk_network.graphml  (osmnx "walk", +1.5 km buffer)
prepare_istat_sections.py    ->  data/processed/sections_population.gpkg, population_by_zone.csv,
                                  zone_crosswalk.csv (if quartieri polygons are given)
run_accessibility.py         ->  data/processed/access/  (indicators, QA report, maps)
```

## Steps

1. **Network.** OSM pedestrian graph (osmnx `network_type="walk"`), projected to EPSG:32633,
   collapsed to an undirected simple graph (shortest parallel edge kept).
2. **Outlets.** Each OSM outlet is snapped to its nearest network node; the snap distance is
   added to the network distance (virtual super-source, one multi-source Dijkstra per outlet
   group). Groups (`targets`): `any_food`, `healthy_fresh`, `supermarket`.
3. **Origins.** The population of each census section is spread evenly over the network nodes
   that fall inside it (`origins.method: nodes`); sections with no node fall back to their
   representative point snapped to the network. This reduces the error of a single centroid in
   large peripheral sections.
4. **Section indicators** (means over the section's origins = population-weighted under the
   even-spread assumption):
   * `dist_<target>_m`, `walk_min_<target>`: walking distance/time to the nearest outlet
     (4.5 km/h, i.e. 500 m ≈ 7 min, 1 km ≈ 13 min);
   * `share_within_<T>_<target>`, `pop_within_<T>_<target>` for T in 300/500/800/1000/1500 m;
   * `n_1000_<target>`: outlets reachable within 1 km (choice, not just proximity);
   * `share_censored_<target>`: share of origins with no outlet within the 3 km cutoff.
5. **Low access / potential food desert** (sections with ≥ 20 residents):
   * `low_access`: `dist_healthy_fresh_m` > 1000 m;
   * `low_access_older`: > 500 m (about 10 min at 3 km/h), reported for the 65+ population;
   * `vulnerable`: share of residents aged 65+ in the top quartile of sections;
   * `food_desert` = `low_access` AND `vulnerable`.
   The label is "potential": it is a screening rule on open data, not a field diagnosis.
   The dashboard and README report a different, per-resident figure (decision 41): the share
   of residents whose own walk is above 1 km, with residents spread evenly over the origins
   (street nodes) of their section. The section rule above stays for labelling sections.
6. **Quartieri.** Population-weighted aggregation through `zone_crosswalk.csv`
   (`overlap_share` scales the section population when a section straddles two quartieri).

## Metrics reported in `qa_report.json`

| metric | what it checks | what to look for |
|---|---|---|
| `graph_components` | connectivity of the pedestrian graph | 1 (osmnx keeps the largest component) |
| `outlets_snap_gt_max`, `outlets_snap_median_m` | outlets far from any walkable street | few; inspect those > 250 m (e.g. inside malls, private areas) |
| `origins_by_type`, `origins_snap_gt_max` | sections without street nodes | centroid fallbacks should be rare and small |
| `sensitivity_<target>` | share of residents within 300…1500 m | conclusions should not flip between neighbouring thresholds |
| `share_pop_censored_<target>` | residents beyond the 3 km cutoff | ~0 inside the city; otherwise raise `cutoff_m` |
| `detour_index` | network / straight-line distance, sample of 200 origins | median ~1.2–1.5 in cities; < 1 would be a bug |
| `crosswalk.sections_unmatched` | sections not assigned to a quartiere | 0 |

Synthetic tests (`tests/test_access.py`) check the distance engine against hand-computed
Manhattan distances on a grid, monotonicity of the threshold shares, population conservation in
the aggregation and the food-desert rule.

## Limits and risks

* **OSM completeness** is the main threat: under-mapped small shops and street markets inflate
  distances, likely more in peripheral and poorer areas.
  Measured on 2026-12-15 against Overture Maps Places plus a manual check of 20 sections
  ([`overture_compare.md`](overture_compare.md#results)): OSM holds at most
  about 46% of food shops (56% of healthy/fresh ones), and the low-access share drops from 13.1%
  (OSM only) to about 4.8% (3.4–6.5%) once checked Overture places are added (section rule; counted
  per resident as on the dashboard, 13.5% and 5.4% (4.1–7.0%), decision 41). Report both.
* **Boundary effect**: the network is buffered by 1.5 km but outlets are clipped to the
  municipality, so residents near Monreale/Villabate/Isola delle Femmine may look worse off
  than they are. Not fixed: outlets for the buffered area would have to be downloaded too.
* **Even spread of population** over street nodes ignores where buildings actually are; large
  sections with parks or industrial areas are the most affected.
* **No slope, no barriers in time**: the network ignores gradients (Monte Pellegrino, upper
  districts), traffic lights and opening hours. Distances are lower bounds of effort.
* **`healthy_fresh` is a proxy** based on shop type, not on what is sold or at what price;
  affordability (income) is not measured, because ISTAT does not publish income by section.
* **Vulnerability = age only** in this first version; ISTAT 2021 section variables on
  education/employment can be added once the record layout is confirmed.
* **Temporal mismatch**: OSM snapshot (download date) vs census reference year.
