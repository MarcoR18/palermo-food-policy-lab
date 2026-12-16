"""Offline tests of the OSM vs Overture comparison (synthetic city, no downloads)."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from shapely.geometry import Point

from pfpl import access, overture, synthetic

ROOT = Path(__file__).resolve().parents[1]
HEALTHY = ["full_service_grocery", "fresh_produce", "fresh_protein", "market"]


@pytest.fixture()
def cfg():
    c = overture.OvertureConfig.from_yaml(ROOT / "config" / "overture.yaml")
    c.bootstrap = 200
    return c


@pytest.fixture()
def food(cfg):
    p = overture.classify_places(overture.flatten(synthetic.overture_places()), cfg, HEALTHY)
    return overture.food_places(p)


@pytest.mark.parametrize("primary,expected", [
    ("supermarket", "full_service_grocery"), ("grocery_store", "small_grocery"),
    ("superstore", None), ("produce_store", "fresh_produce"),
    ("fishmonger", "fresh_protein"), ("public_market", "market"),
    ("food_and_beverage_store", "small_grocery"), ("korean_grocery_store", "small_grocery"),
    ("altering_and_remodeling_contractor", None), ("hunting_and_fishing_store", None),
    ("fishing_charter", None), ("poultry_farm", None), ("frozen_yogurt_shop", None),
    ("wholesale_grocer", None), ("warehouse_club_store", None), ("discount_store", None),
    ("specialty_foods_store", None), ("candy_store", None), ("flea_market", None),
    ("food_court", None),
    ("convenience_store", "small_grocery"), ("fruits_and_vegetables_store", "fresh_produce"),
    ("butcher_shop", "fresh_protein"), ("seafood_market", "fresh_protein"),
    ("bakery", "bakery"), ("pastry_shop", "bakery"), ("farmers_market", "market"),
    ("health_food_store", "specialty"), ("italian_restaurant", None),
    ("seafood_restaurant", None), ("coffee_shop", None), ("bakery_cafe", None),
    ("delivery_service", None), ("wine_bar", None), ("fish_and_chips_shop", None),
    ("clothing_store", None), ("", None)])
def test_classify(cfg, primary, expected):
    assert overture.classify_one(primary, "", "", "", cfg) == expected


@pytest.mark.parametrize("primary,name,expected", [
    ("grocery_store", "Conad City", "full_service_grocery"),
    ("convenience_store", "Ard Discount", "full_service_grocery"),
    ("discount_store", "MD", "full_service_grocery"),
    ("discount_store", "Tiger", None),
    ("grocery_store", "Supermercato Da Pino", "full_service_grocery"),
    ("grocery_store", "Prezzemolo & Vitale", "full_service_grocery"),
    ("grocery_store", "Alimentari Mdina", "small_grocery"),      # "md" only as a word
    ("bakery", "Panificio Conad", "bakery"),                     # chains only for groceries
])
def test_chains(cfg, primary, name, expected):
    assert overture.classify_one(primary, "", "", "", cfg, name) == expected


def test_match_groups(food):
    osm = synthetic.outlets()   # "supermarket A" is full_service_grocery
    g = food.assign(category="small_grocery")
    assert overture.match(osm, g, 50)[0].notna().sum() == 0
    m, _ = overture.match(osm, g, 50, groups=[["full_service_grocery", "small_grocery"]])
    assert m.notna().sum() == 1


def test_inventory_flags_only_food_like(cfg):
    pl = pd.DataFrame({"primary": ["clothing_store", "food_court", "pasta_store", "fish_shop_x",
                                   "bakery"], "category": [None, None, None, None, "bakery"]})
    inv = overture.category_inventory(pl, cfg).set_index("primary")
    assert inv["check"].to_dict() == {"clothing_store": False, "food_court": False,
                                      "pasta_store": False, "fish_shop_x": True,
                                      "bakery": False}


def test_classify_falls_back_to_hierarchy(cfg):
    assert overture.classify_one("some_new_label", "shopping > food > greengrocer", "", "",
                                 cfg) == "fresh_produce"


def test_flatten_handles_json_strings():
    raw = gpd.GeoDataFrame({"id": ["x"], "names": ['{"primary": "Panificio"}'],
                            "taxonomy": ['{"primary": "bakery", "hierarchy": ["shopping", '
                                         '"bakery"]}'], "confidence": [0.7]},
                           geometry=[Point(13.36, 38.11)], crs="EPSG:4326")
    f = overture.flatten(raw)
    assert f.loc[0, "name"] == "Panificio" and f.loc[0, "primary"] == "bakery"
    assert f.loc[0, "hierarchy"] == "shopping > bakery"


def test_old_categories_schema(cfg):
    raw = gpd.GeoDataFrame({"id": ["x"], "categories": [{"primary": "butcher_shop",
                                                          "alternate": ["meat_shop"]}]},
                           geometry=[Point(13.36, 38.11)], crs="EPSG:4326")
    f = overture.classify_places(overture.flatten(raw), cfg, HEALTHY)
    assert f.loc[0, "category"] == "fresh_protein"


def test_closed_and_non_food_dropped(food):
    assert set(food["ovt_id"]) == {"ovt1", "ovt2", "ovt3", "ovt4"}


def test_match_one_to_one_same_category(food):
    osm = synthetic.outlets()
    m, d = overture.match(osm, food, 50)
    got = dict(zip(food["ovt_id"], m))
    assert got["ovt1"] == 0 and d[food["ovt_id"] == "ovt1"].iloc[0] == pytest.approx(18.0, 0.1)
    assert all(pd.isna(got[k]) for k in ("ovt2", "ovt3", "ovt4"))
    # same place, other category: no match
    other = food.assign(category="specialty")
    assert overture.match(osm, other, 50)[0].isna().all()
    # two Overture duplicates of one OSM shop: only the closest is matched
    dup = pd.concat([food[food["ovt_id"] == "ovt1"]] * 2, ignore_index=True)
    dup = dup.set_geometry(gpd.GeoSeries(
        [Point(synthetic.X0 + 5, synthetic.Y0), Point(synthetic.X0 + 20, synthetic.Y0)],
        crs=synthetic.CRS).to_crs(dup.crs))
    m2, _ = overture.match(osm, dup, 50)
    assert m2.notna().tolist() == [True, False]


def test_bands():
    b = overture.assign_band(pd.Series([0.1, 0.3, 0.69, 0.7, 1.0, None]),
                             [0.0, 0.3, 0.5, 0.7, 1.0])
    assert list(b) == ["0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-1.0", "0.7-1.0", "n/a"]


def test_city_and_section_counts(cfg, food):
    osm = synthetic.outlets()
    s = overture.city_overlap(osm, food, cfg)
    r = s["by_radius"]["50"]
    assert (r["matched"], r["osm_only"], r["overture_only"]) == (1, 4, 3)
    m, _ = overture.match(osm, food, 50)
    sc = overture.section_counts(synthetic.sections(), osm, food.assign(matched=m.notna()))
    assert sc["osm"].sum() == 5 and sc["overture_only"].sum() == 3
    assert sc["overture_only_fresh"].sum() == 2


def test_reliability_and_corrected_recall(cfg):
    rows = []
    for s, verdicts in {"A01": [overture.V_OK, overture.V_GONE],
                        "A02": [overture.V_OTHER_FOOD, overture.V_NOT_FOOD, overture.V_UNSURE]
                        }.items():
        rows += [{"audit_id": s, "band": "0.5-0.7", "category": "bakery",
                  "healthy_fresh": False, "verdict": v} for v in verdicts]
    rel, draws = overture.reliability(pd.DataFrame(rows), cfg)
    assert rel["by_band"]["all"]["share_real_food_shop"] == 0.5   # 2 real of 4 decided
    assert rel["by_band"]["all"]["share_right_category"] == 0.25
    assert rel["n_unsure"] == 1
    lo, hi = rel["by_band"]["all"]["ci"]
    assert 0 <= lo <= 0.5 <= hi <= 1
    c = overture.corrected_recall(60, {"0.5-0.7": 40, "0.0-0.3": 10}, {"0.5-0.7": 0.5}, 0.2)
    assert c["estimated_real_overture_only"] == 22 and c["recall_upper_bound"] == round(60 / 82, 4)


def test_check_sample(cfg):
    a = pd.DataFrame({"audit_id": [f"A{i:02d}" for i in range(1, 39)],
                      "sample": ["random"] * 30 + ["desert"] * 8,
                      "stratum": ["s1"] * 8 + ["s2"] * 8 + ["s3"] * 7 + ["s4"] * 7 + ["fd"] * 8,
                      "stratum_N": [100] * 30 + [np.nan] * 8})
    c1, c2 = overture.check_sample(a, cfg, 1), overture.check_sample(a, cfg, 1)
    assert len(c1) == 20 and list(c1["audit_id"]) == list(c2["audit_id"])
    assert c1.groupby("stratum").size().to_dict() == {"fd": 4, "s1": 4, "s2": 4, "s3": 4, "s4": 4}


def test_end_to_end_demo(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "o"
    run = [sys.executable, str(ROOT / "scripts" / "compare_overture_osm.py"), "--demo", "--out",
           str(out)]
    assert subprocess.run(run, capture_output=True).returncode == 0
    wb = load_workbook(out / "overture_check_sheet.xlsx")
    ws = wb[overture.SHEET_PLACES]
    for i in range(2, ws.max_row + 1):
        ws.cell(i, 11, overture.V_OK)
    for i in range(2, wb[overture.SHEET_SECTIONS].max_row + 1):
        wb[overture.SHEET_SECTIONS].cell(i, 9, "sì")
    wb.save(out / "overture_check_sheet.xlsx")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "overture_check_results.py"),
                        "--demo", "--dir", str(out), "--sensitivity"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "overture_check_results.json").read_text(encoding="utf-8"))
    s = res["sensitivity_low_access"]
    assert s["plus_all_overture_only"] <= s["plus_conf_ge_0.5"] <= s["osm_only"]
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "overture_filter_eval.py"),
                        "--demo", "--dir", str(out), "--sensitivity"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    f = json.loads((out / "overture_filter_results.json").read_text(encoding="utf-8"))
    assert [x["filter"] for x in f["filters"]][0] == "none"
    assert f["filters"][0]["precision"] == 1.0   # every place marked real above
    la = f["low_access"]
    assert la["none"]["all_kept_added"] <= la["conf_ge_0.8"]["all_kept_added"] <= la["osm_only"]


def test_low_access_with_no_extra_equals_baseline():
    acfg = access.AccessConfig.from_yaml(ROOT / "config" / "access.yaml")
    sec, _, _ = access.compute_section_access(synthetic.grid_graph(), synthetic.sections(),
                                              synthetic.outlets(), acfg)
    base = float(sec.loc[sec["low_access"].fillna(False).astype(bool), "pop_total"].sum()
                 / sec["pop_total"].sum())
    ex = gpd.GeoDataFrame(geometry=[Point(synthetic.X0 + 1900, synthetic.Y0 + 1900)],
                          crs=synthetic.CRS)
    r = overture.low_access_with_extra(synthetic.grid_graph(), synthetic.sections(),
                                       synthetic.outlets(), ex, acfg,
                                       {"none": np.array([False]), "one": np.array([True])})
    assert r.loc[0, "share_pop_low_access"] == pytest.approx(base)
    assert r.loc[1, "share_pop_low_access"] < base


def test_verdict_menu_survives_excel(tmp_path):
    from openpyxl import load_workbook
    sample = pd.DataFrame({"audit_id": ["A01"], "zone_id": ["1"], "sample": ["random"],
                           "stratum": ["s"], "lat": [38.1], "lon": [13.3]})
    hits = pd.DataFrame({"audit_id": ["A01"], "ovt_id": ["x"], "category": ["bakery"],
                         "name": ["P"], "primary": ["bakery"], "confidence": [0.5],
                         "band": ["0.5-0.7"], "dist_m": [10], "lat": [38.1], "lon": [13.3]})
    path = overture.write_check_sheet(tmp_path / "c.xlsx", sample, hits, pd.Series(dtype=int),
                                      {}, 200)
    dv = load_workbook(path)[overture.SHEET_PLACES].data_validations.dataValidation[0]
    assert dv.formula1.strip('"').split(",") == overture.VERDICTS


def test_refresh_pin_links_keeps_answers(tmp_path):
    from openpyxl import load_workbook
    sample = pd.DataFrame({"audit_id": ["A01"], "zone_id": ["1"], "sample": ["random"],
                           "stratum": ["s"], "lat": [38.1], "lon": [13.3]})
    hits = pd.DataFrame({"audit_id": ["A01"], "ovt_id": ["x"], "category": ["bakery"],
                         "name": ["P"], "primary": ["bakery"], "confidence": [0.5],
                         "band": ["0.5-0.7"], "dist_m": [10], "lat": [38.1], "lon": [13.3]})
    path = overture.write_check_sheet(tmp_path / "c.xlsx", sample, hits, pd.Series(dtype=int),
                                      {}, 200)
    wb = load_workbook(path)
    wb[overture.SHEET_PLACES].cell(2, 10).hyperlink = "https://old"
    wb[overture.SHEET_PLACES].cell(2, 11, overture.V_OK)
    wb.save(path)
    pl = gpd.GeoDataFrame({"ovt_id": ["x"]}, geometry=[Point(13.30001, 38.10002)],
                          crs="EPSG:4326")
    assert overture.refresh_pin_links(path, pl) == 1
    ws = load_workbook(path)[overture.SHEET_PLACES]
    assert ws.cell(2, 10).hyperlink.target == overture.pin_url(38.10002, 13.30001)
    assert ws.cell(2, 11).value == overture.V_OK
    assert ws.cell(1, 10).value == overture.COL_PIN


def test_filter_mask_confidence_and_source():
    p = pd.DataFrame({"confidence": [0.9, 0.4, None, 0.9, 0.9],
                      "sources": ["BrightQuery;Overture", "Overture;meta", "meta",
                                  "BrightQuery;Overture;meta", ""]})
    assert overture.filter_mask(p, {"name": "none"}).all()
    assert list(overture.filter_mask(p, {"min_confidence": 0.5})) == [1, 0, 0, 1, 1]
    # only-BrightQuery dropped, BrightQuery + Meta kept, unknown source kept
    assert list(overture.filter_mask(p, {"drop_only_sources": ["BrightQuery"]})) == \
        [0, 1, 1, 1, 1]


def test_wilson_interval():
    lo, hi = overture.wilson(33, 73)
    assert lo == pytest.approx(0.343, abs=1e-3) and hi == pytest.approx(0.566, abs=1e-3)
    assert all(np.isnan(overture.wilson(0, 0)))


def test_filter_precision(cfg):
    cfg.filters = [{"name": "none"}, {"name": "hi", "min_confidence": 0.7}]
    rows = []
    for s, items in {"A01": [(0.9, overture.V_OK), (0.4, overture.V_GONE)],
                     "A02": [(0.8, overture.V_OTHER_FOOD), (0.9, overture.V_NOT_FOOD),
                             (0.3, overture.V_OK), (0.9, overture.V_UNSURE)]}.items():
        rows += [{"audit_id": s, "verdict": v, "confidence": c, "sources": "meta",
                  "healthy_fresh": True} for c, v in items]
    res, draws = overture.filter_precision(pd.DataFrame(rows), cfg)
    none, hi = res
    assert (none["n_kept"], none["real_kept"], none["precision"]) == (5, 3, 0.6)
    assert (hi["n_kept"], hi["real_kept"]) == (3, 2) and hi["kept_real_share"] == round(2 / 3, 4)
    assert set(draws) == {"none", "hi"} and len(draws["hi"]) > 0

