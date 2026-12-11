"""Offline tests for the OSM downloader (Overpass responses are mocked)."""

from pathlib import Path

import pytest

from pfpl import osm

ROOT = Path(__file__).resolve().parents[1]
CFG = osm.OsmConfig.from_yaml(ROOT / "config" / "osm_food_tags.yaml")

SQUARE = [(13.30, 38.10), (13.40, 38.10), (13.40, 38.20), (13.30, 38.20), (13.30, 38.10)]

BOUNDARY = {
    "elements": [{
        "type": "relation", "id": 39150, "tags": {"name": "Palermo"},
        "members": [
            {"type": "way", "role": "outer",
             "geometry": [{"lon": x, "lat": y} for x, y in SQUARE[:3]]},
            {"type": "way", "role": "outer",
             "geometry": [{"lon": x, "lat": y} for x, y in SQUARE[2:]]},
        ],
    }]
}

POIS = {
    "osm3s": {"timestamp_osm_base": "2026-12-01T00:00:00Z"},
    "elements": [
        {"type": "node", "id": 1, "lat": 38.11, "lon": 13.35,
         "tags": {"shop": "supermarket", "name": "Super A"}},
        {"type": "way", "id": 2, "center": {"lat": 38.12, "lon": 13.36},
         "tags": {"shop": "greengrocer"}},
        {"type": "node", "id": 3, "lat": 38.13, "lon": 13.37,
         "tags": {"amenity": "marketplace", "name": "Mercato"}},
        {"type": "node", "id": 4, "lat": 38.14, "lon": 13.38,
         "tags": {"shop": "clothes"}},                      # not food -> dropped
        {"type": "node", "id": 5, "lat": 38.50, "lon": 13.50,
         "tags": {"shop": "bakery"}},                       # outside boundary -> clipped
        {"type": "node", "id": 1, "lat": 38.11, "lon": 13.35,
         "tags": {"shop": "supermarket", "name": "Super A"}},  # duplicate
    ],
}


def test_query_contains_area_and_tags():
    q = osm.build_poi_query(CFG)
    assert '"ref:ISTAT"="082053"' in q
    assert "supermarket" in q and "greengrocer" in q and "marketplace" in q
    assert "out center tags" in q


def test_classify():
    assert osm.classify({"shop": "butcher"}, CFG) == ("fresh_protein", "shop=butcher")
    assert osm.classify({"shop": "clothes"}, CFG) == (None, None)


def test_boundary_assembly():
    poly, rel = osm.boundary_polygon(BOUNDARY)
    assert rel["id"] == 39150
    assert poly.area == pytest.approx(0.01)


def test_download_end_to_end(tmp_path, monkeypatch):
    gpd = pytest.importorskip("geopandas")

    def fake_run(query, cfg, retries=3):
        return BOUNDARY if "out geom" in query else POIS

    monkeypatch.setattr(osm, "run_overpass", fake_run)
    meta = osm.download(CFG, tmp_path)
    assert meta["n_pois_classified"] == 5          # clothes dropped
    assert meta["n_pois_final"] == 3               # duplicate + outside removed
    assert meta["counts_by_category"] == {"full_service_grocery": 1, "fresh_produce": 1, "market": 1}
    gdf = gpd.read_file(tmp_path / "palermo_food_retail_osm.gpkg", layer="food_retail")
    assert gdf.crs.to_epsg() == 4326 and len(gdf) == 3
