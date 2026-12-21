"""DuckDB spatial SQL vs the geopandas code of the dashboard, on the synthetic city."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from pfpl import synthetic

spatial_sql = pytest.importorskip("pfpl.spatial_sql")
X0, Y0, CRS = synthetic.X0, synthetic.Y0, synthetic.CRS


@pytest.fixture(scope="module")
def con():
    try:
        return spatial_sql.connect()
    except Exception as e:  # no network and no wheel: nothing to test against
        pytest.skip(f"DuckDB spatial extension not available: {e}")


def _sections(drop_middle=False):
    s = synthetic.sections()
    cw = synthetic.crosswalk_exact(s)
    s["Q"] = s["zone_id"].map(dict(zip(cw.sez_id, cw.quartiere_id)))
    if drop_middle:                     # unpopulated section inside Q01 -> a hole to fill
        s = s[s.zone_id != "S01"]
    return s


def _pts(xy, crs=CRS, **cols):
    return gpd.GeoDataFrame(cols, geometry=[Point(X0 + x, Y0 + y) for x, y in xy], crs=crs)


def _layers():
    osm = synthetic.outlets()
    fresh = osm[osm["healthy_fresh"]]
    ovt = _pts([(1700, 1600), (1800, 200), (1000, 900)])          # last one on the boundary
    parcels = _pts([(100, 100), (1000, 500), (1200, 1900), (5000, 5000)])  # last one outside
    meals = _pts([(250, 750)])
    sch = gpd.GeoDataFrame(
        {"codice_scuola": ["A", "B", "C", "D", "E", "F"],
         "level": ["primaria", "primaria", "primaria", "infanzia", "primaria", "infanzia"],
         "pupils_primary": [200, 150, 90, 0, 60, 0],
         "pupils_tempo_pieno": [20, 0, 90, 0, 0, 0],
         "canteen_space": [True, np.nan, False, True, True, False],
         "precision": ["house", "street", "street", "house", "none", "street"]},
        geometry=[Point(X0 + 300, Y0 + 300), Point(X0 + 1500, Y0 + 1500),
                  Point(X0 + 2050, Y0 + 1000),     # 50 m outside Q02: snapped
                  Point(X0 + 700, Y0 + 1800), Point(), Point(X0 - 900, Y0 + 900)],  # F: far
        crs=CRS).to_crs("EPSG:4326")
    return {"fresh_osm": fresh, "fresh_overture_only": ovt, "aid_parcels": parcels,
            "aid_meals": meals, "schools": sch}


@pytest.mark.parametrize("drop_middle", [False, True])
def test_sql_table_matches_geopandas(con, drop_middle):
    s, layers, snap = _sections(drop_middle), _layers(), {"schools": 100.0}
    sql = spatial_sql.quartiere_table(s, "Q", CRS, layers, snap, con=con)
    ref, polys = spatial_sql.reference_table(s, "Q", CRS, layers, snap)
    cmp = spatial_sql.compare(sql, ref)
    assert len(cmp) >= 15 and (cmp["rows"] == 3).all()
    assert cmp["rows_different"].sum() == 0, cmp[cmp.rows_different > 0]
    # the polygons agree too (holes filled the same way)
    q = spatial_sql.polygons(con, CRS).set_index("quartiere_id")
    p = polys.set_index("quartiere_id")
    for qid in p.index:
        assert q.loc[qid].geometry.symmetric_difference(p.loc[qid].geometry).area < 1.0


def test_sql_table_known_values(con):
    sql = spatial_sql.quartiere_table(_sections(), "Q", CRS, _layers(), {"schools": 100.0},
                                      con=con).set_index("quartiere_id")
    # the outlet on the outer corner of the city falls outside: the -0.5 m buffer that
    # closes slivers rounds the corners (geopandas does the same)
    assert sql.loc["Q01", "n_fresh_osm"] == 2 and sql.loc["Q02", "n_fresh_osm"] == 0
    # the boundary place counts once, in the first quartiere by id
    assert sql.loc["Q01", "n_fresh_overture_only"] == 1
    assert sql.loc["city", "n_fresh_overture_only"] == 3
    # the parcel point outside every quartiere counts only in the city row
    assert sql.loc[["Q01", "Q02"], "n_aid_parcels"].sum() == 3
    assert sql.loc["city", "n_aid_parcels"] == 4
    # school C is 50 m outside Q02 and snapped; E is not located; F is too far
    assert sql.loc["Q02", "n_primary_schools"] == 2
    assert sql.loc["city", "n_primary_schools"] == 4
    assert sql.loc["Q02", "share_tempo_pieno"] == pytest.approx(90 / 240)
    assert sql.loc["city", "share_pupils_canteen_space"] == pytest.approx(260 / 350)
    assert sql.loc["Q02", "pupils_primary_canteen_unknown"] == 150
    assert sql.loc["Q02", "share_pupils_canteen_space"] == 0  # B unknown, C without
    assert sql.loc["city", "share_infanzia_canteen_space"] == pytest.approx(0.5)


def test_compare_reports_differences():
    a = pd.DataFrame({"quartiere_id": ["Q1", "city"], "n_x": [1, 2], "share": [0.5, np.nan]})
    b = pd.DataFrame({"quartiere_id": ["Q1", "city"], "n_x": [1, 3], "share": [0.5, np.nan]})
    c = spatial_sql.compare(a, b).set_index("column")
    assert c.loc["n_x", "rows_different"] == 1 and c.loc["n_x", "max_abs_diff"] == 1
    assert c.loc["share", "rows_different"] == 0
