#!/usr/bin/env python
"""Render the dashboard page from the tables of build_dashboard_data.py.

    python scripts/build_dashboard.py          # -> site/index.html (published on GitHub Pages)
    python scripts/build_dashboard.py --demo   # -> data/processed/dashboard_demo/index.html

Only aggregate district figures are embedded in the page. Open it through a local server
(python -m http.server -d site) so the map tiles load; double-clicking shows no basemap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pfpl import dashboard  # noqa: E402

PROC = ROOT / "data" / "processed"
TEMPLATE = ROOT / "src" / "pfpl" / "templates" / "dashboard.html"

SOURCES = [
    "Shops: &copy; OpenStreetMap contributors (ODbL) and Overture Maps Foundation places "
    "(CDLA Permissive 2.0), aggregated per district",
    "Population and districts (sub-municipal areas): ISTAT census 2021 (CC BY 4.0)",
    "Schools: Ministero dell'Istruzione e del Merito open data (IODL 2.0), located with "
    "Nominatim / &copy; OpenStreetMap contributors",
    "Food-aid points: Ministero del Lavoro e delle Politiche Sociali, list of FEAD partner "
    "organisations (February 2024), and public documents listed per point; located with "
    "Nominatim / &copy; OpenStreetMap contributors",
    "District names: Comune di Palermo via PalermoHub/opendatasicilia (CC BY-SA 4.0)",
]


def canteen_limits(c: dict) -> list[str]:
    located = c["pupils_primary_located"] / c["pupils_primary"]
    house = c["precision"].get("house", 0)
    street = c["precision"].get("street", 0) + c["precision"].get("street_name", 0)
    none = c["precision"].get("none", 0)
    return [
        f"Source: Ministry of Education open data, school year {c['year']}, state schools "
        "only. Municipal and private (paritarie) schools are not included.",
        "Tempo pieno (40 hours a week) includes the lunch period, so it is the closest "
        "open-data proxy for pupils who eat at school; the meal itself is a separate service, "
        "and some pupils on shorter timetables also eat at school. The canteen-space "
        "indicator only says that a building has a canteen room, as declared by the school; "
        "it does not say meals are served.",
        f"{100 * c['pupils_primary_canteen_unknown'] / c['pupils_primary']:.0f}% of primary "
        "pupils are in schools with no record of their spaces: they are left out of the "
        "canteen-space share.",
        f"Schools were placed on the map from their address with OpenStreetMap's Nominatim: "
        f"{house} of {c['n_schools']} at house-number level, {street} on the right street "
        f"(a point that can be a few hundred metres from the school), {none} not found; "
        f"{100 * located:.0f}% of primary pupils are in located schools. Schools not "
        "located count only in the city figure.",
        "Most districts have 1 to 13 state primary schools, so one school can move a "
        "district's share by tens of points: read the map as a pattern, not as a ranking.",
        "Pupils are counted where the school is, not where they live.",
    ]


def aid_limits(f: dict, meta: dict) -> list[str]:
    prec = f["parcels_precision"]
    return [
        f"Main source: the Ministry of Labour list of partner organisations that hand out EU "
        f"food aid (FEAD, now FSE+), update of February 2024: {f['n_parcels_listed']} "
        "operating sites in the Comune di Palermo. It lists sites, not opening days, people "
        "helped or amounts; a site may serve only families referred to it.",
        f"Canteens, breakfasts and a food bank named in other public documents are added "
        f"({f['n_meals']} points: an undated University of Palermo brochure and the Caritas "
        "report 2023-24). Most also appear in the Ministry list.",
        f"Sites were placed from their address with Nominatim: {prec.get('nominatim_house', 0)} "
        f"at house-number level, {prec.get('nominatim_street', 0)} at street level (a point "
        f"on the right street); {f['n_parcels_not_found']} addresses were not found and are "
        f"left out. {f['n_parcels_long_street']} sites sit only at street level on a street "
        f"longer than {f['max_street_m'] / 1000:g} km, where the point can be far from the "
        "door: the range shown recomputes the distances without them.",
        "OpenStreetMap has no food bank or soup kitchen tagged in Palermo (query of "
        "17 December 2026); the diocesan Caritas counts 113 aid centres without publishing "
        "addresses. The map is therefore what public lists show, not every place that helps.",
        f"The share beyond {meta['low_access_m'] / 1000:g} km is counted per resident on the "
        "street network, the same rule as for fresh food.",
    ]


def compare_limits(city: dict) -> list[str]:
    return [
        "Behind means worse than Palermo's own figure, not worse than a target: more residents "
        "beyond 1 km from fresh food or from a food-aid point, or fewer state primary pupils in "
        "tempo pieno. A district that is not behind can still be badly served: the city "
        f"figure for tempo pieno is only {100 * city['share_tempo_pieno']:.1f}%.",
        "The three themes are counted, not combined into a score: a score would need weights "
        "that the data do not give. A district just past the city figure counts as much as "
        "one far from it, so read the values, not only the count.",
        "\"?\" marks an uncertain comparison: for fresh food, the city figure lies inside the "
        "district's range; for food aid, the result turns around when the less precise "
        "sites are left out. The city figure has a range of its own "
        f"({100 * city['low_access_p05']:.1f}-{100 * city['low_access_p95']:.1f}% for fresh "
        "food), which the mark does not consider.",
        "Tempo pieno is counted where the school is, not where pupils live, and it is a proxy "
        "for school meals. Where a district has one or two schools, a single class can change "
        "the comparison: the number of schools is under each value.",
        "The limits of each figure are on its own tab.",
    ]


CITY_LIMITS = [
    "Each value was read at the source linked under it (December 2026). The four other "
    "cities are compared only where the same source gives the same figure at the same "
    "level (A); for B the source only has regional figures, so the region is shown.",
    "These are context indicators: most do not measure food directly (income, land, "
    "waste). The district tabs measure food access itself, for Palermo only.",
    "Per-resident rates use the ISTAT residents (POP_TOT) of the same IDISE 2023 file for "
    "every city, also for the 2024 counts.",
]

MATRIX_LIMIT = (
    "Other cities' measures come from the MUFPP matrix: extracted from the cities' public "
    "documents with an AI model, then checked row by row by the author against the quoted "
    "page. A city appears only after that review. A measure listed is what a document "
    "commits to, not proof that it was carried out; no measure found does not mean none "
    "exists, only that the documents in the corpus do not state it.")


def city_level(rows: list[dict], city: dict) -> list[dict]:
    """External city indicators plus this project's two Palermo-only figures."""
    ours = [
        {"indicator_id": "low_access", "area": "diets",
         "indicator": "Residents who walk more than 1 km to the nearest fresh-food shop",
         "unit": "%", "year": "2026 shops, 2021 residents", "level": "comune",
         "comparability": "C", "better": "lower",
         "source_title": "This project, fresh-food tab (OSM + Overture Maps + ISTAT)",
         "source_url": "#fresh", "locator": "",
         "note": f"Range {100 * city['low_access_p05']:.1f}-{100 * city['low_access_p95']:.1f}%; "
                 "the same calculation does not exist for the other cities.",
         "values": [{"place": "Palermo", "city": "Palermo",
                     "value": round(100 * city["low_access"], 1), "raw": ""}]},
        {"indicator_id": "fresh_per_1000", "area": "supply",
         "indicator": "Fresh-food shops per 1,000 residents", "unit": "per 1,000",
         "year": "2026", "level": "comune", "comparability": "C", "better": "",
         "source_title": "This project, fresh-food tab (OSM + Overture Maps + ISTAT)",
         "source_url": "#fresh", "locator": "",
         "note": "Supermarkets, greengrocers, butchers, fishmongers and markets; "
                 f"OSM alone gives {city['fresh_per_1000_osm_only']:.2f}.",
         "values": [{"place": "Palermo", "city": "Palermo",
                     "value": round(city["fresh_per_1000"], 2), "raw": ""}]},
    ]
    return rows + ours


def limits(meta: dict, check: dict | None) -> list[str]:
    out = []
    if check:
        r = check["reliability"]["by_band"]["all"]
        comp = check["osm_completeness_upper_bound"]["healthy_fresh"]["recall_upper_bound"]
        out += [
            f"OpenStreetMap contains at most about {100 * comp:.0f}% of the fresh-food shops, "
            "so OSM alone overstates low access. Overture Maps fills part of the gap.",
            f"Places found only in Overture were checked by hand ({r['n']} places in "
            f"{check['sections_done']} sampled census sections): "
            f"{100 * r['share_real_food_shop']:.0f}% "
            f"were real, open food shops (95% interval {100 * r['ci'][0]:.0f}-"
            f"{100 * r['ci'][1]:.0f}%). Each one is therefore kept at random with that "
            f"probability, {meta['draws']} times; the range shown is the spread of those runs.",
            "The check was done by one person on web maps; Google Maps was used only as a "
            "private, manual reference, and only aggregate counts are published.",
        ]
    out += [
        f"Low access means a walk of more than {meta['low_access_m'] / 1000:g} km on the "
        "street network to the nearest supermarket, greengrocer, butcher, fishmonger or "
        "market. It is counted per resident; residents are spread evenly over the streets of "
        "their census section, not placed by building. Prices, opening hours, cars and "
        "delivery are not considered.",
        "A district figure is an average: small pockets of low access inside a well-served "
        "district do not show here. Population: census 2021.",
    ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--city-indicators", type=Path,
                    default=ROOT / "config" / "city_indicators.csv")
    ap.add_argument("--matrix-reviewed", type=Path,
                    default=ROOT / "config" / "matrix_reviewed.csv",
                    help="reviewed MUFPP extraction files, one per city (other-cities panel)")
    ap.add_argument("--check-results", type=Path,
                    default=PROC / "overture_compare" / "overture_check_results.json")
    a = ap.parse_args()
    d = a.dir or PROC / ("dashboard_demo" if a.demo else "dashboard")
    out = a.out or (d / "index.html" if a.demo else ROOT / "site" / "index.html")
    for f in ("quartieri.geojson", "quartieri.csv", "meta.json"):
        if not (d / f).exists():
            sys.exit(f"missing {d / f}; run scripts/build_dashboard_data.py first")

    gj = json.loads((d / "quartieri.geojson").read_text(encoding="utf-8"))
    table = pd.read_csv(d / "quartieri.csv", dtype={"quartiere_id": str})
    city = table.set_index("quartiere_id").loc[dashboard.CITY_ID].to_dict()
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    check = None
    if not a.demo and a.check_results.exists():
        check = json.loads(a.check_results.read_text(encoding="utf-8"))
    meta["limits"] = {"fresh": limits(meta, check)}
    if meta.get("canteens"):
        meta["limits"]["canteens"] = canteen_limits(meta["canteens"])
    if meta.get("food_aid"):
        meta["limits"]["aid"] = aid_limits(meta["food_aid"], meta)
    if {"fresh", "canteens", "aid"} <= set(meta["themes"]):
        rows = table[table["quartiere_id"] != dashboard.CITY_ID].to_dict("records")
        behind, meta["compare"] = dashboard.compare_themes(rows, city)
        for f in gj["features"]:
            f["properties"].update(behind[f["properties"]["quartiere_id"]])
        meta["themes"].append("all")
        meta["limits"]["all"] = compare_limits(city)
    meta["sources"] = SOURCES
    if not a.demo and a.city_indicators.exists():
        meta["city_level"] = city_level(dashboard.load_city_indicators(a.city_indicators), city)
        meta["limits"]["city"] = CITY_LIMITS
        if a.matrix_reviewed.exists():
            meta["policy_matrix"] = dashboard.load_policy_matrix(
                a.matrix_reviewed, ROOT / "config" / "mufpp_indicators.yaml",
                ROOT / "data" / "raw" / "docs" / "corpus_manifest.csv", ROOT)
            meta["limits"]["city"] = CITY_LIMITS + [MATRIX_LIMIT]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dashboard.render_html(gj, city, meta, TEMPLATE), encoding="utf-8")
    print(f"dashboard written to {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
