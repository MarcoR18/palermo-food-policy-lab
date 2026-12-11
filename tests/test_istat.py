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


def test_2021_map_refuses_todo():
    with pytest.raises(ValueError, match="TODO"):
        istat.load_variable_map(ROOT / "config" / "istat_variable_map.yaml", "2021")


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
