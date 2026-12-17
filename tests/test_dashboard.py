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
