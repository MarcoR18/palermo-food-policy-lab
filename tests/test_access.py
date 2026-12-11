"""Offline tests of the access pipeline on a synthetic grid with hand-checkable distances."""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from pfpl import access, synthetic, zones

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    c = access.AccessConfig.from_yaml(ROOT / "config" / "access.yaml")
    return c


@pytest.fixture(scope="module")
def G():
    return synthetic.grid_graph()


@pytest.fixture(scope="module")
def H(G):
    return access.simple_walk_graph(G)


def node_at(H, dx, dy):
    for n, d in H.nodes(data=True):
        if d["x"] == synthetic.X0 + dx and d["y"] == synthetic.Y0 + dy:
            return n
    raise KeyError((dx, dy))


def test_config_loads(cfg):
    assert cfg.low_access_m == 1000
    assert set(cfg.targets) == {"any_food", "healthy_fresh", "supermarket"}
    assert cfg.minutes(1000) == pytest.approx(1000 / 75)  # 4.5 km/h = 75 m/min


def test_simple_graph_keeps_shortest_parallel_edge():
    G = synthetic.grid_graph(n=2)
    G.add_edge(0, 1, length=40.0)
    H = access.simple_walk_graph(G)
    assert H[0][1]["length"] == 40.0
    assert H.number_of_edges() == 4


def test_nearest_distance_manhattan(H):
    src = pd.DataFrame({"node": [node_at(H, 0, 0)], "snap_m": [0.0]})
    d = access.nearest_distance(H, src, cutoff=5000)
    assert d[node_at(H, 200, 300)] == pytest.approx(500)


def test_snap_offset_is_added(H):
    nodes = access.nodes_gdf(H, synthetic.CRS)
    pt = gpd.GeoSeries([Point(synthetic.X0 + 30, synthetic.Y0)], crs=synthetic.CRS)
    s = access.snap(pt, nodes)
    assert s["snap_m"].iloc[0] == pytest.approx(30)
    d = access.nearest_distance(H, s, cutoff=5000)
    assert d[node_at(H, 100, 0)] == pytest.approx(100 + 30)  # 70 m off node 100 -> 30 + 100


def test_cutoff_censors(H):
    src = pd.DataFrame({"node": [node_at(H, 0, 0)], "snap_m": [0.0]})
    d = access.nearest_distance(H, src, cutoff=300)
    assert node_at(H, 200, 200) not in d and node_at(H, 100, 200) in d


def test_count_within(H):
    src = pd.DataFrame({"node": [node_at(H, 0, 0), node_at(H, 200, 0)], "snap_m": [0.0, 0.0]})
    c = access.count_within(H, src, radius=200)
    assert c[node_at(H, 100, 0)] == 2 and c[node_at(H, 0, 200)] == 1
    assert c[node_at(H, 500, 500)] == 0


def test_origins_cover_every_section_once(H):
    sec = synthetic.sections()
    nodes = access.nodes_gdf(H, synthetic.CRS)
    o = access.build_origins(sec, nodes, "nodes")
    assert set(o.zone_id) == set(sec.zone_id)
    assert o.groupby("zone_id")["w"].sum().round(9).eq(1).all()
    assert not o["node"].duplicated().any()
    oc = access.build_origins(sec, nodes, "centroid")
    assert len(oc) == len(sec) and (oc.origin_type == "centroid").all()


@pytest.fixture(scope="module")
def result(G, cfg):
    return access.compute_section_access(G, synthetic.sections(), synthetic.outlets(), cfg)


def test_section_indicators(result, cfg):
    sec, origins, qa = result
    assert qa["outlets_healthy_fresh"] == 3 and qa["outlets_total"] == 5
    assert qa["graph_components"] == 1
    for t in cfg.targets:
        assert sec[f"dist_{t}_m"].between(0, cfg.cutoff_m).all()
        # nearest any-food outlet can never be farther than nearest fresh outlet
    assert (sec["dist_any_food_m"] <= sec["dist_healthy_fresh_m"] + 1e-9).all()
    # shares are monotone in the threshold
    s = sec[[f"share_within_{t}_healthy_fresh" for t in cfg.thresholds_m]]
    assert (s.diff(axis=1).iloc[:, 1:] >= -1e-12).all().all()
    # the south-west section contains supermarket A: everyone within 1 km
    sw = sec.set_index("zone_id").loc["S00"]
    assert sw["share_within_1000_healthy_fresh"] == pytest.approx(1.0)
    # the north-east corner is far from all fresh food
    ne = sec.set_index("zone_id").loc["S33"]
    assert ne["dist_healthy_fresh_m"] > 1000 and bool(ne["low_access"])


def test_food_desert_rule(result, cfg):
    sec, _, _ = result
    fd = sec["food_desert"].fillna(False).astype(bool)
    assert (fd <= sec["low_access"].fillna(False).astype(bool)).all()
    assert (fd <= sec["vulnerable"].fillna(False).astype(bool)).all()
    small = sec.copy()
    small.loc[0, "pop_total"] = 5
    small = access.classify_low_access(small, cfg)
    assert pd.isna(small.loc[0, "low_access"])


def test_aggregate_conserves_population(result, cfg):
    sec, _, _ = result
    cw = synthetic.crosswalk_exact(sec)
    q = access.aggregate_zones(sec, cw, cfg)
    assert q["pop_total"].sum() == sec["pop_total"].sum()
    assert q.set_index("quartiere_id").loc["Q01", "dist_healthy_fresh_m"] < \
        q.set_index("quartiere_id").loc["Q02", "dist_healthy_fresh_m"]
    assert q.filter(like="share_pop_within").stack().between(0, 1).all()


def test_city_summary_and_detour(result, G, cfg):
    sec, origins, _ = result
    s = access.city_summary(sec, cfg)
    sens = s["sensitivity_healthy_fresh"]
    assert list(sens.values()) == sorted(sens.values())
    di = access.detour_index(G, origins, synthetic.outlets(), cfg, "healthy_fresh")
    assert di["n"] > 0 and di["share_below_1"] == 0
    assert 1.0 <= di["median"] <= 1.5  # grid: Manhattan / Euclid in [1, sqrt(2)]


def test_crosswalk_methods():
    sec = synthetic.sections()
    q = synthetic.quartieri()
    for m in ("max_overlap", "centroid"):
        cw = zones.build_crosswalk(sec, q, "quartiere_id", "quartiere_name", method=m)
        exp = synthetic.crosswalk_exact(sec).set_index("sez_id")["quartiere_id"]
        assert cw.set_index("sez_id")["quartiere_id"].sort_index().equals(exp.sort_index())
        assert cw["overlap_share"].tolist() == pytest.approx([1.0] * len(sec))


def test_maps_render(result, tmp_path):
    from pfpl import maps

    sec, _, _ = result
    out = maps.distance_classes(sec, "healthy_fresh", tmp_path / "d.png", synthetic.outlets())
    assert out.stat().st_size > 10_000
    assert maps.food_deserts(sec, tmp_path / "fd.png").exists()


def test_runner_on_files(tmp_path):
    """The non-demo path: GraphML + GPKG inputs, as produced by the download scripts."""
    import subprocess
    import sys

    import osmnx as ox

    ox.save_graphml(synthetic.grid_graph(), tmp_path / "g.graphml")
    o = synthetic.outlets()
    o.to_crs("EPSG:4326").to_file(tmp_path / "o.gpkg", layer="food_retail", driver="GPKG")
    sec = synthetic.sections()
    sec.to_file(tmp_path / "s.gpkg", layer="sections", driver="GPKG")
    synthetic.crosswalk_exact(sec).to_csv(tmp_path / "cw.csv", index=False)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_accessibility.py"),
                        "--graph", tmp_path / "g.graphml", "--outlets", tmp_path / "o.gpkg",
                        "--sections", tmp_path / "s.gpkg", "--crosswalk", tmp_path / "cw.csv",
                        "--out", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    q = pd.read_csv(out / "quartieri_access.csv")
    assert len(q) == 2 and (out / "maps" / "food_deserts.png").exists()
    sa = pd.read_csv(out / "sections_access.csv")
    assert sa["dist_healthy_fresh_m"].notna().all()
    import json

    qa = json.loads((out / "qa_report.json").read_text())["qa"]
    assert qa["outlets_healthy_fresh"] == 3  # boolean flag survives the GPKG round trip


def test_walk_network_falls_back(tmp_path, monkeypatch):
    import json

    import osmnx as ox

    from pfpl import network

    tried = []

    def fake_graph(poly, **kw):
        tried.append(ox.settings.overpass_url)
        if "overpass-api.de" in ox.settings.overpass_url:
            raise ConnectionError("502 Bad Gateway")
        G = synthetic.grid_graph(n=3)
        G.graph["crs"] = "EPSG:32633"
        return G

    for k in ("overpass_url", "overpass_rate_limit", "use_cache", "log_console"):
        monkeypatch.setattr(ox.settings, k, getattr(ox.settings, k))  # restored after test
    monkeypatch.setattr(ox, "graph_from_polygon", fake_graph)
    monkeypatch.setattr(ox, "project_graph", lambda G, to_crs=None: G)
    boundary = gpd.GeoDataFrame(geometry=[synthetic.quartieri().union_all()], crs=synthetic.CRS)
    eps = ["https://overpass-api.de/api/interpreter",
           "https://overpass.private.coffee/api/interpreter"]
    meta = network.download_walk_network(boundary, tmp_path / "g.graphml", endpoints=eps)
    assert tried == ["https://overpass-api.de/api", "https://overpass.private.coffee/api"]
    assert meta["overpass_endpoint"] == eps[1]
    assert json.loads((tmp_path / "g.meta.json").read_text())["n_nodes"] == 9
