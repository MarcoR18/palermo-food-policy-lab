import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from pfpl import istat
from pfpl.validate import validate_population

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "schemas" / "istat_population_by_zone.schema.json"


def test_map_refuses_todo(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text('"2021":\n  id_field: "TODO"\n  fields:\n    pop_total: "TODO"\n')
    with pytest.raises(ValueError, match="TODO"):
        istat.load_variable_map(p, "2021")


def test_2021_map_complete():
    vm = istat.load_variable_map(ROOT / "config" / "istat_variable_map.yaml", "2021")
    assert vm["todo"] == [] and vm["fields"]["pop_total"] == "P1"


def test_build_sections_2011_layout(tmp_path):
    vm = istat.load_variable_map(ROOT / "config" / "istat_variable_map.yaml", "2011")
    geo = gpd.GeoDataFrame(
        {"SEZ2011": ["820530000001", "820530000002", "820010000001"],
         "PRO_COM_T": ["082053", "082053", "082001"]},
        geometry=[box(355000, 4220000, 355100, 4220100), box(355100, 4220000, 355200, 4220100),
                  box(0, 0, 1, 1)], crs="EPSG:32633")
    geo.to_file(tmp_path / "sez.shp")
    cols = ["P1", "P2", "P3", *[f"P{i}" for i in range(14, 30)], "ST1", "PF1"]
    vals = {c: [0, 0] for c in cols}
    vals.update({"P1": [100, 50], "P2": [48, 25], "P3": [52, 25], "P14": [20, 10],
                 "P17": [60, 30], "P27": [10, 5], "P28": [6, 3], "P29": [4, 2]})
    raw = pd.DataFrame({"SEZ2011": ["820530000001", "820530000002"], **vals})
    raw.to_csv(tmp_path / "vars.csv", sep=";", index=False)

    gdf = istat.build_sections(tmp_path / "sez.shp", tmp_path / "vars.csv", vm, 2011)
    assert len(gdf) == 2  # other municipality dropped
    assert gdf["pop_age_65_plus"].tolist() == [20, 10]
    assert gdf["area_km2"].iloc[0] == pytest.approx(0.01)

    fields = [f["name"] for f in json.loads(SCHEMA.read_text())["fields"]]
    out = tmp_path / "pop.csv"
    istat.to_schema_table(gdf, fields).to_csv(out, index=False)
    assert validate_population(out, SCHEMA) == []


def _fake_2021(tmp_path, fmt="csv"):
    """Mimic Dati_regionali_2021/R19_indicatori_2021_sezioni + R19_21 shapefile."""
    shp_dir = tmp_path / "R19_21"
    shp_dir.mkdir()
    geo = gpd.GeoDataFrame(
        {"SEZ21_ID": [190820530000001, 190820530000002, 190820010000001],
         "PRO_COM": [82053, 82053, 82001]},
        geometry=[box(355000, 4220000, 355100, 4220100), box(355100, 4220000, 355200, 4220100),
                  box(300000, 4200000, 300100, 4200100)], crs="EPSG:32633")
    geo.to_file(shp_dir / "R19_21.shp")
    vm = istat.load_variable_map(ROOT / "config" / "istat_variable_map.yaml", "2021")
    cols = sorted({c for v in {**vm["fields"], **vm["extra_fields"]}.values()
                   for c in (v if isinstance(v, list) else [v])})
    rows = []
    for sez, procom, p1 in [("190820530000001", "82053", 100), ("190820530000002", "82053", 40),
                            ("190820530000003", "82053", 7),   # no geometry
                            ("190820010000001", "82001", 999)]:
        r = dict.fromkeys(cols, 0)
        r.update({"P1": p1, "P2": p1 // 2, "P3": p1 - p1 // 2, "P14": p1 // 4,
                  "P17": p1 // 2, "P27": p1 - p1 // 4 - p1 // 2, "P83": p1, "P86": 1})
        rows.append({"CODREG": "19", "PROCOM": procom, "SEZ21_ID": sez,
                     "COM_ASC1": "3", "COM_ASC2": "", **r})
    df = pd.DataFrame(rows)
    vdir = tmp_path / "Dati_regionali_2021"
    vdir.mkdir()
    if fmt == "csv":
        df.to_csv(vdir / "R19_indicatori_2021_sezioni.csv", sep=";", index=False,
                  encoding="latin-1")
    else:
        df.to_excel(vdir / "R19_indicatori_2021_sezioni.xlsx", index=False)
    return shp_dir, vdir, vm


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_build_sections_2021_regional_files(tmp_path, fmt):
    shp_dir, vdir, vm = _fake_2021(tmp_path, fmt)
    rep = {}
    gdf = istat.build_sections(shp_dir, vdir, vm, 2021, report=rep)  # folders, not files
    assert sorted(gdf.zone_id) == ["190820530000001", "190820530000002"]
    assert rep["variables_without_geometry"] == 1 and rep["pop_without_geometry"] == 7
    assert rep["geometry_pro_com_field"] == "PRO_COM"
    assert gdf["pop_total"].sum() == 140
    assert gdf["share_low_edu"].notna().all()
    cw = istat.crosswalk_from_field(gdf, "COM_ASC1")
    assert set(cw.quartiere_id) == {"3"} and len(cw) == 2
    fields = [f["name"] for f in json.loads(SCHEMA.read_text())["fields"]]
    out = tmp_path / "pop.csv"
    istat.to_schema_table(gdf, fields).to_csv(out, index=False)
    assert validate_population(out, SCHEMA) == []


def test_norm_code():
    s = pd.Series(["082053", "82053", "82053.0", " 82053 "])
    assert istat.norm_code(s).tolist() == ["82053"] * 4


def test_find_file_skips_record_layout(tmp_path):
    for name in ["R19_indicatori_2021_sezioni.xlsx", "TRACCIATO FILE REGIONALI.xlsx"]:
        (tmp_path / name).write_bytes(b"x")
    hit = istat.find_file(tmp_path, (".csv", ".xlsx"), prefer=("indicatori",))
    assert hit.name == "R19_indicatori_2021_sezioni.xlsx"
    (tmp_path / "other.xlsx").write_bytes(b"x")
    assert istat.find_file(tmp_path, (".xlsx",), prefer=("indicatori",)).name.startswith("R19")
    with pytest.raises(ValueError, match="several"):
        istat.find_file(tmp_path, (".xlsx",))
