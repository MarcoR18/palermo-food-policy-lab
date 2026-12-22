import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from pfpl import access, dashboard, overture, synthetic

ROOT = Path(__file__).resolve().parents[1]


def _sections():
    s = synthetic.sections()
    cw = synthetic.crosswalk_exact(s)
    s["Q"] = s["zone_id"].map(dict(zip(cw.sez_id, cw.quartiere_id)))
    return s


def test_polygons_fill_holes_and_keep_names():
    s = synthetic.sections(n_side=3)
    s["Q"] = "Q01"
    s.loc[s.zone_id == "S22", "Q"] = "Q02"
    s = s[s.zone_id != "S11"]          # an unpopulated section in the middle of Q01
    q = dashboard.quartieri_polygons(s, "Q", {"Q01": "West"}, synthetic.CRS).set_index(
        "quartiere_id")
    assert q.loc["Q01", "quartiere_name"] == "West"
    assert q.loc["Q01"].geometry.area == pytest.approx(8 * 500 * 500, rel=1e-3)  # hole filled
    assert q.loc["Q02", "quartiere_name"] == "Q02"


def test_count_points_counts_boundary_points_once():
    polys = gpd.GeoDataFrame({"quartiere_id": ["A", "B"]},
                             geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)], crs=synthetic.CRS)
    pts = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(10, 5), Point(15, 5), Point(50, 50)],
                           crs=synthetic.CRS)
    n = dashboard.count_points(polys, pts)
    assert n.sum() == 3 and n["B"] >= 1


def test_fresh_food_table_bounds_and_city_row():
    s = _sections()
    acfg = access.AccessConfig.from_yaml(ROOT / "config" / "access.yaml")
    extra = gpd.GeoDataFrame(geometry=[Point(synthetic.X0 + 1700, synthetic.Y0 + 1600)],
                             crs=synthetic.CRS)
    rng = np.random.default_rng(0)
    masks = {"osm_only": np.array([False]), "all": np.array([True])}
    masks.update({f"draw_{i:02d}": rng.random(1) < 0.5 for i in range(20)})
    dist = overture.section_distances_with_extra(synthetic.grid_graph(), s, synthetic.outlets(),
                                                 extra, acfg, masks)
    t = dashboard.fresh_food_by_quartiere(
        s, dist, "Q", acfg.low_access_m, acfg.min_population,
        pd.Series({"Q01": 3, "Q02": 0}), pd.Series({"Q01": 0, "Q02": 1}), 0.5).set_index(
        "quartiere_id")
    assert set(t.index) == {"Q01", "Q02", dashboard.CITY_ID}
    for _, r in t.iterrows():
        assert r.low_access_all <= r.low_access_p05 <= r.low_access <= r.low_access_p95 \
            <= r.low_access_osm_only
    east, city = t.loc["Q02"], t.loc[dashboard.CITY_ID]
    assert east.low_access_osm_only > east.low_access_all
    assert city.pop_total == s.pop_total.sum()
    assert city.fresh_per_1000 == pytest.approx((3 + 0.5) / city.pop_total * 1000)
    # the city share matches the section-level rule used elsewhere
    base = overture.low_access_with_extra(synthetic.grid_graph(), s, synthetic.outlets(), extra,
                                          acfg, {"osm_only": np.array([False])})
    assert city.low_access_osm_only == pytest.approx(base.loc[0, "share_pop_low_access"])


def test_fresh_food_per_resident_adds_up():
    s = _sections()
    acfg = access.AccessConfig.from_yaml(ROOT / "config" / "access.yaml")
    extra = gpd.GeoDataFrame(geometry=[Point(synthetic.X0 + 1700, synthetic.Y0 + 1600)],
                             crs=synthetic.CRS)
    rng = np.random.default_rng(0)
    masks = {"osm_only": np.array([False]), "all": np.array([True])}
    masks.update({f"draw_{i:02d}": rng.random(1) < 0.5 for i in range(20)})
    dist = overture.section_distances_with_extra(synthetic.grid_graph(), s, synthetic.outlets(),
                                                 extra, acfg, masks, far_m=acfg.low_access_m)
    far = [c for c in dist.columns if c.startswith("far_")]
    assert len(far) == len(masks) and dist[far].ge(0).all().all() and dist[far].le(1).all().all()
    t = dashboard.fresh_food_by_quartiere(
        s, dist, "Q", acfg.low_access_m, acfg.min_population,
        pd.Series({"Q01": 3, "Q02": 0}), pd.Series({"Q01": 0, "Q02": 1}), 0.5).set_index(
        "quartiere_id")
    q = t.drop(dashboard.CITY_ID)
    city = t.loc[dashboard.CITY_ID]
    # the central value is a mean over draws, so quartiere values add up to the city one
    for col in ("low_access", "low_access_osm_only", "dist_fresh_m"):
        assert (q[col] * q.pop_total).sum() / q.pop_total.sum() == pytest.approx(city[col])
    assert city.low_access_all <= city.low_access <= city.low_access_osm_only


def test_food_aid_distance_per_resident():
    from pfpl import food_aid

    sec = pd.DataFrame({"zone_id": ["s1", "s2"], "Q": ["A", "B"], "pop_total": [100, 300]})
    dist = pd.DataFrame({"d": [900.0, 200.0], "far": [0.4, 0.0]}, index=["s1", "s2"])
    t = food_aid.distance_by_quartiere(sec, dist, "Q", 1000, 20, "city").set_index(
        "quartiere_id")
    # a section whose mean walk is under 1 km still counts its residents beyond 1 km
    assert t.loc["A", "share_far_aid"] == pytest.approx(0.4)
    assert t.loc["city", "share_far_aid"] == pytest.approx(40 / 400)
    assert t.loc["city", "dist_aid_m"] == pytest.approx((900 * 100 + 200 * 300) / 400)


def test_render_html_inlines_data_safely(tmp_path):
    tpl = tmp_path / "t.html"
    tpl.write_text("<script>const DATA = /*__DATA__*/null;</script>", encoding="utf-8")
    html = dashboard.render_html({"features": []}, {"x": 1}, {"note": "a</script>b"}, tpl)
    assert "/*__DATA__*/" not in html and "a<\\/script>b" in html


def test_demo_end_to_end(tmp_path):
    for script, extra in (("build_dashboard_data.py", ["--out", str(tmp_path)]),
                          ("build_dashboard.py", ["--dir", str(tmp_path),
                                                  "--out", str(tmp_path / "i.html")])):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--demo", *extra],
                       check=True, capture_output=True)
    gj = json.loads((tmp_path / "quartieri.geojson").read_text(encoding="utf-8"))
    assert len(gj["features"]) == 2
    assert '"synthetic_demo":true' in (tmp_path / "i.html").read_text(encoding="utf-8")


def test_food_aid_lists_are_complete_and_inside_palermo():
    from pfpl import food_aid

    for name in ("food_aid_points.csv", "food_aid_opt_palermo.csv"):
        pts = food_aid.load_points(ROOT / "config" / name, drop_unlocated=True)
        assert pts["point_id"].is_unique
        assert pts["source_url"].str.startswith("https://").all()
        assert pts["lat"].between(38.04, 38.25).all()
        assert pts["lon"].between(13.22, 13.45).all()


def test_food_aid_rejects_rows_without_source(tmp_path):
    from pfpl import food_aid

    p = tmp_path / "pts.csv"
    p.write_text("point_id,name,service,address,lat,lon,location_method,source_url\n"
                 "X1,a,meals,b,38.1,13.3,nominatim_street,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="X1"):
        food_aid.load_points(p)


def test_food_aid_counts_per_quartiere():
    from pfpl import food_aid

    polys = gpd.GeoDataFrame({"quartiere_id": ["A", "B"]},
                             geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)], crs=synthetic.CRS)
    pts = gpd.GeoDataFrame({"point_id": ["p1", "p2", "p3"]},
                           geometry=[Point(1, 1), Point(2, 2), Point(50, 50)], crs=synthetic.CRS)
    pts = food_aid.assign_quartiere(pts, polys)
    t = food_aid.by_quartiere(pts, polys, "city").set_index("quartiere_id")["n_food_aid_points"]
    assert t.to_dict() == {"A": 2, "B": 0, "city": 3}


def test_food_aid_address_cleaning():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gfa", ROOT / "scripts" / "geocode_food_aid.py")
    gfa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gfa)
    assert gfa.clean("Via Ammiraglio Rizzo,68") == ("Via Ammiraglio Rizzo", "68")
    assert gfa.clean("p.zza Kalsa, 31") == ("Piazza Kalsa", "31")
    assert gfa.clean("via Girolamo Scaccia, 13/A") == ("via Girolamo Scaccia", "13")
    assert gfa.clean("via sant'Oliva 3 C/O PARROCCHIA SAN FRANCESCO DI PAOLA") == (
        "via sant'Oliva", "3")
    assert gfa.clean("Via Consolare, snc") == ("Via Consolare", "")
    assert gfa.clean("Via Brancaccio n.210") == ("Via Brancaccio", "210")


def test_food_aid_distance_by_quartiere():
    from pfpl import food_aid

    sec = pd.DataFrame({"zone_id": ["s1", "s2", "s3"], "Q": ["A", "A", "B"],
                        "pop_total": [100, 300, 50]})
    dist = pd.Series({"s1": 1500.0, "s2": 200.0, "s3": 900.0})
    t = food_aid.distance_by_quartiere(sec, dist, "Q", 1000, 20, "city").set_index(
        "quartiere_id")
    assert t.loc["A", "share_far_aid"] == pytest.approx(0.25)
    assert t.loc["A", "dist_aid_m"] == pytest.approx((1500 * 100 + 200 * 300) / 400)
    assert t.loc["B", "share_far_aid"] == 0
    assert t.loc["city", "share_far_aid"] == pytest.approx(100 / 450)


def test_school_street_name_fallback():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gs", ROOT / "scripts" / "geocode_schools.py")
    gs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gs)
    assert gs.name_key("Via C. FEDERICO") == ("via federico", ["federico"], ["c"])
    assert gs.name_key("VIA F.P. E G.B. PALAZZOTTO")[1:] == (["palazzotto"], ["f", "p", "g", "b"])
    assert gs.name_key("Via Z/S 10") is None
    words, ini = ["federico"], ["c"]
    assert gs.name_matches("Via Conte Federico", words, ini)
    assert not gs.name_matches("Via Re Federico", words, ini)
    assert not gs.name_matches("Via Basile", ["basile"], ["c"])     # initial with no first name
    assert gs.name_matches("Piazza Santa Maria di Gesù", ["santa", "maria", "gesu"], [])

    def hit(name):
        return {"lat": "38.1", "lon": "13.3", "name": name, "address": {"city": "Palermo"}}

    cache = {"q:via emiro": [hit("Via Eugenio l'Emiro"), hit("Via Emiro Giafar")],
             "q:via giorgi": [hit("Via Ferdinando Di Giorgi"), hit("Via Enrica di Giorgi")]}
    assert gs.search_name("Via E. EMIRO", cache, 0)["name"] == "Via Eugenio l'Emiro"
    assert gs.search_name("Via F. DI GIORGI", cache, 0)["name"] == "Via Ferdinando Di Giorgi"
    cache["q:via emiro"].append(hit("Via Eduardo Emiro"))           # two fits: skip
    assert gs.search_name("Via E. EMIRO", cache, 0) is None


def test_city_indicators_complete_and_sourced(tmp_path):
    from pfpl import dashboard as d

    rows = d.load_city_indicators(ROOT / "config" / "city_indicators.csv")
    # governance has no card: its status comes from the policy matrix (decision 38)
    assert {r["area"] for r in rows} == set(d.MUFPP_AREAS) - {"governance"}
    for r in rows:
        assert r["source_url"].startswith("https://")
        if r["comparability"] == "A":
            assert [v["city"] for v in r["values"]][:5] == d.CITIES
    bad = (ROOT / "config" / "city_indicators.csv").read_text(encoding="utf-8").splitlines()
    no_bari = "\n".join(line for line in bad if ",Bari,Bari," not in line)
    p = tmp_path / "c.csv"
    p.write_text(no_bari, encoding="utf-8")
    with pytest.raises(ValueError, match="marked A"):
        d.load_city_indicators(p)
    url = rows[0]["source_url"]
    p.write_text(bad[0] + "\n" + bad[1].replace(url, ""), encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        d.load_city_indicators(p)


def test_policy_matrix_panel_reads_only_reviewed_cities(tmp_path):
    from pfpl import dashboard as d

    cfg = ROOT / "config"
    m = d.load_policy_matrix(cfg / "matrix_reviewed.csv", cfg / "mufpp_indicators.yaml",
                             ROOT / "data" / "raw" / "docs" / "corpus_manifest.csv", ROOT)
    listed = pd.read_csv(cfg / "matrix_reviewed.csv").city.tolist()
    assert [c["city"] for c in m["cities"]] == listed and "Milano" in listed
    assert {r["area"] for r in m["rows"]} <= set(d.MUFPP_AREAS)
    assert all(r["quote"] and r["url"].startswith("https://") for r in m["rows"])
    assert all(r["url"].endswith(f"#page={r['page']}") for r in m["rows"])
    # a file listed under the wrong city is refused
    bad = tmp_path / "reviewed.csv"
    bad.write_text("file,city,review\neval/mufpp/extraction_v0.3.csv,Torino,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="listed for Torino"):
        d.load_policy_matrix(bad, cfg / "mufpp_indicators.yaml",
                             ROOT / "data" / "raw" / "docs" / "corpus_manifest.csv", ROOT)


def test_page_text_matches_the_per_resident_rule():
    """Decision 41: shares count residents by their own walk, central value = mean of draws."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("bd", ROOT / "scripts" / "build_dashboard.py")
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    meta = {"low_access_m": 1000, "min_population": 20, "draws": 40}
    aid = {"parcels_precision": {}, "n_parcels_listed": 1, "n_meals": 1, "n_parcels_not_found": 0,
           "n_parcels_long_street": 0, "max_street_m": 1000}
    city = {"low_access": 0.05, "low_access_p05": 0.04, "low_access_p95": 0.07,
            "fresh_per_1000": 0.8, "fresh_per_1000_osm_only": 0.5}
    text = " ".join(bd.limits(meta, None) + bd.aid_limits(aid, meta)
                    + [r["indicator"] for r in bd.city_level([], city)])
    template = (ROOT / "src" / "pfpl" / "templates" / "dashboard.html").read_text(encoding="utf-8")
    assert text.count("per resident") >= 2
    for old in ("an average walk", "not classified", "median over the draws"):
        assert old not in text and old not in template


def test_compare_themes_counts_and_marks_uncertain():
    city = {"low_access": 0.05, "share_far_aid": 0.11, "share_far_aid_strict": 0.16,
            "share_tempo_pieno": 0.06}

    def row(qid, low, p05, p95, aid, strict, tp, pop=100):
        return {"quartiere_id": qid, "low_access": low, "low_access_p05": p05,
                "low_access_p95": p95, "share_far_aid": aid, "share_far_aid_strict": strict,
                "share_tempo_pieno": tp, "pop_total": pop}

    rows = [row("A", 0.20, 0.10, 0.30, 0.30, 0.40, 0.0),              # behind on all, clear
            row("B", 0.07, 0.03, 0.12, 0.12, 0.13, 0.0, 200),         # behind on all, unsure
            row("C", 0.05, 0.06, 0.07, 0.11, 0.16, 0.06),             # equal is not behind
            row("D", 0.01, 0.0, 0.02, 0.01, 0.01, float("nan"), 600)]  # no school data
    q, s = dashboard.compare_themes(rows, city)
    assert [q[k]["n_behind"] for k in "ABCD"] == [3, 3, 0, 0]
    assert not q["A"]["unsure_fresh"] and not q["A"]["unsure_aid"]
    assert q["B"]["unsure_fresh"] and q["B"]["unsure_aid"]
    assert q["D"]["behind_canteens"] is None
    assert s == {"n": 4, "n_all": 2, "n_all_unsure": 1, "n_none": 2,
                 "share_pop_all": pytest.approx(0.3)}
