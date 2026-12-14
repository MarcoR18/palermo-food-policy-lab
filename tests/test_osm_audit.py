"""Offline tests of the OSM completeness audit on the synthetic grid city."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from shapely.geometry import box

from pfpl import access, osm_audit, synthetic

ROOT = Path(__file__).resolve().parents[1]
CATS = ["full_service_grocery", "small_grocery", "fresh_produce", "fresh_protein", "bakery",
        "market", "specialty"]
HEALTHY = ["full_service_grocery", "fresh_produce", "fresh_protein", "market"]


@pytest.fixture(scope="module")
def acfg():
    return access.AccessConfig.from_yaml(ROOT / "config" / "access.yaml")


@pytest.fixture()
def cfg():
    c = osm_audit.AuditConfig.from_yaml(ROOT / "config" / "osm_audit.yaml")
    c.n_random, c.n_desert, c.min_spacing_m, c.bootstrap = 6, 2, 300.0, 200
    return c


@pytest.fixture(scope="module")
def sec(acfg):
    s, _, _ = access.compute_section_access(synthetic.grid_graph(), synthetic.sections(),
                                            synthetic.outlets(), acfg)
    return s


def big_city(n=12, size=250.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = [{"zone_id": f"Z{i:02d}{j:02d}", "pop_total": int(rng.integers(0, 400)),
             "dist_healthy_fresh_m": float(rng.uniform(0, 2000)),
             "food_desert": bool(rng.random() < 0.1),
             "geometry": box(synthetic.X0 + i * size, synthetic.Y0 + j * size,
                             synthetic.X0 + (i + 1) * size, synthetic.Y0 + (j + 1) * size)}
            for i in range(n) for j in range(n)]
    return gpd.GeoDataFrame(rows, crs=synthetic.CRS)


def test_config_categories_match_osm_tags(cfg):
    import yaml
    tags = yaml.safe_load((ROOT / "config" / "osm_food_tags.yaml").read_text(encoding="utf-8"))
    used = {v for d in tags["categories"].values() for v in d.values()}
    assert used == set(cfg.cats)


def test_strata():
    s = osm_audit.assign_strata(pd.Series([0, 299, 300, 999, 1000, 5000]), [300, 600, 1000])
    assert list(s) == ["0-300 m", "0-300 m", "300-600 m", "600-1000 m", ">1000 m", ">1000 m"]


def test_sample_reproducible_spaced_weighted(cfg):
    city = big_city()
    cfg.n_random, cfg.n_desert, cfg.min_spacing_m = 12, 3, 400.0
    a = osm_audit.sample_sections(city, cfg)
    b = osm_audit.sample_sections(city.sample(frac=1, random_state=3), cfg)
    assert list(a["zone_id"]) == list(b["zone_id"])            # seed, not input order
    assert (a["sample"] == "random").sum() == 12
    assert (a["sample"] == "desert").sum() == 3
    assert a["zone_id"].is_unique
    xy = np.column_stack([a.geometry.x, a.geometry.y])
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    assert d[np.triu_indices(len(a), 1)].min() >= 400
    assert (a.loc[a["sample"] == "random", "pop_total"] >= cfg.min_population).all()
    r = a[a["sample"] == "random"]
    elig = city[city["pop_total"] >= cfg.min_population]
    # design weights add up to the eligible population of sections
    assert r["weight"].sum() == pytest.approx(len(elig))
    cfg.seed += 1
    assert list(osm_audit.sample_sections(city, cfg)["zone_id"]) != list(a["zone_id"])


def test_kit_counts(cfg, sec):
    sample = osm_audit.sample_sections(sec, cfg)
    pts = gpd.GeoDataFrame({"category": ["bakery", "bakery", "market"], "name": ["a", "b", None]},
                           geometry=gpd.points_from_xy(
                               [sample.geometry.iloc[0].x + 50, sample.geometry.iloc[0].x + 199,
                                sample.geometry.iloc[0].x + 201],
                               [sample.geometry.iloc[0].y] * 3), crs=synthetic.CRS)
    s2, hits = osm_audit.build_kit(sample.iloc[:1], pts, cfg)
    assert s2["osm_bakery"].iloc[0] == 2 and s2["osm_market"].iloc[0] == 0
    assert s2["osm_total"].iloc[0] == 2


def test_links():
    u = osm_audit.gmaps_url(38.1, 13.3, "frutta e verdura")
    assert u == "https://www.google.com/maps/search/frutta%20e%20verdura/@38.1,13.3,18z"
    assert "lat=38.1&lng=13.3" in osm_audit.mapillary_url(38.1, 13.3)


def fill(path, cfg, missing, verdict="sì", done_rows=None):
    wb = load_workbook(path)
    ws = wb[osm_audit.SHEET_SECTIONS]
    head = [c.value for c in ws[1]]
    for i in range(2, ws.max_row + 1):
        if done_rows is not None and i - 2 not in done_rows:
            continue
        for cat, n in missing.items():
            ws.cell(i, head.index(osm_audit.missing_col(cfg, cat)) + 1, n)
        ws.cell(i, head.index(osm_audit.COL_DONE) + 1, "sì")
    wo = wb[osm_audit.SHEET_OUTLETS]
    h2 = [c.value for c in wo[1]]
    for i in range(2, wo.max_row + 1):
        wo.cell(i, h2.index(osm_audit.COL_FOUND) + 1, verdict)
    wb.save(path)


def make_kit(tmp_path, cfg, sec):
    sample = osm_audit.sample_sections(sec, cfg)
    # one OSM outlet of each category in every circle
    pts = [(c, r.geometry.x + 10 * k, r.geometry.y) for _, r in sample.iterrows()
           for k, c in enumerate(CATS)]
    o = gpd.GeoDataFrame({"category": [p[0] for p in pts], "name": "x"},
                         geometry=gpd.points_from_xy([p[1] for p in pts], [p[2] for p in pts]),
                         crs=synthetic.CRS)
    sample, hits = osm_audit.build_kit(sample, o, cfg)
    path = osm_audit.write_sheet(tmp_path / "s.xlsx", sample, hits, cfg)
    osm_audit.write_map_html(tmp_path / "m.html", sample, hits, cfg)
    return path, pd.DataFrame(sample.drop(columns=["geometry", "section_geometry"]))


def test_sheet_roundtrip_and_recall(tmp_path, cfg, sec):
    path, sample = make_kit(tmp_path, cfg, sec)
    assert "Google Maps" in (tmp_path / "m.html").read_text(encoding="utf-8")
    # every section: 1 OSM per category, all found; 3 missing bakeries, 1 missing greengrocer
    fill(path, cfg, {"bakery": 3, "fresh_produce": 1})
    s, o, warn = osm_audit.read_sheet(path, cfg)
    assert s["done"].all() and not warn
    t = osm_audit.section_table(s, o, sample, cfg)
    res, draws = osm_audit.completeness(t, cfg, HEALTHY)
    r = res["random"]
    assert r["bakery"]["recall"] == pytest.approx(0.25)
    assert r["fresh_produce"]["recall"] == pytest.approx(0.5)
    assert r["market"]["recall"] == pytest.approx(1.0)
    assert r["healthy_fresh"]["recall"] == pytest.approx(4 / 5)
    assert r["all_categories"]["precision"] == pytest.approx(1.0)
    # constant per-section values -> degenerate bootstrap interval at the point estimate
    assert r["bakery"]["recall_ci"] == pytest.approx([0.25, 0.25])
    assert len(draws) == cfg.bootstrap


def test_partial_sheet_and_not_found(tmp_path, cfg, sec):
    path, sample = make_kit(tmp_path, cfg, sec)
    fill(path, cfg, {"bakery": 0}, verdict="no", done_rows={0, 1})
    s, o, _ = osm_audit.read_sheet(path, cfg)
    assert s["done"].sum() == 2
    t = osm_audit.section_table(s, o, sample, cfg)
    assert len(t) == 2
    res, _ = osm_audit.completeness(t, cfg, HEALTHY)
    tot = res["random"].get("all_categories") or res["desert"]["all_categories"]
    assert tot["precision"] == 0.0 and tot["osm_not_found"] == 2 * len(CATS)


def test_bad_values_warn(tmp_path, cfg, sec):
    path, _ = make_kit(tmp_path, cfg, sec)
    fill(path, cfg, {"bakery": "tre"})
    _, _, warn = osm_audit.read_sheet(path, cfg)
    assert any("not a number" in w for w in warn)


def test_sensitivity_monotone(acfg, sec):
    G, s, o = synthetic.grid_graph(), synthetic.sections(), synthetic.outlets()
    base = osm_audit.simulate_low_access(G, s, o, acfg, np.array([1.0]), "population")
    share = float(sec.loc[sec["low_access"].fillna(False).astype(bool), "pop_total"].sum()
                  / sec["pop_total"].sum())
    assert base["share_pop_low_access"].iloc[0] == pytest.approx(share)
    assert base["n_added"].iloc[0] == 0
    for sc in ("population", "near_osm"):
        sim = osm_audit.simulate_low_access(G, s, o, acfg, np.array([0.5, 0.2]), sc, seed=1)
        assert (sim["share_pop_low_access"] <= share + 1e-9).all()
        assert list(sim["n_added"]) == [3, 12]  # 3 healthy outlets in the synthetic city
    summ = osm_audit.summarise_sensitivity(sim, share)
    assert summ["near_osm"]["draws"] == 2
