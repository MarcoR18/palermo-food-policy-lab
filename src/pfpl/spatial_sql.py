"""The quartiere counts of the dashboard, recomputed in SQL with DuckDB spatial.

A cross-check of the geopandas code, not a second pipeline: the dashboard is built by
``scripts/build_dashboard_data.py``; ``scripts/sql_crosscheck.py`` runs the queries in
``src/pfpl/sql/`` on the same inputs and compares the two tables value by value.

What moves to SQL: sections dissolved into quartieri (``quartieri.sql``), point-in-polygon
assignment of outlets, food-aid points and schools with the 100 m snap for schools
(``assign_points.sql``), and the per-quartiere and city aggregates (``quartiere_table.sql``).
What stays in Python: the walking distances. DuckDB spatial has no routing on a street
network, so the Dijkstra step in ``pfpl.access`` has no SQL counterpart here.

Python only prepares the inputs (filters from the config files, projection to the metric
CRS, geometry as WKB); every spatial operation and aggregate is in the SQL files.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd

SQL_DIR = Path(__file__).parent / "sql"
STEPS = ("quartieri", "assign_points", "quartiere_table")


def connect(database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    """DuckDB connection with the spatial extension loaded.

    Order: an already installed extension; the ``duckdb-extension-spatial`` wheel from
    PyPI if present (for machines that cannot reach extensions.duckdb.org); otherwise
    ``INSTALL spatial`` downloads it once."""
    con = duckdb.connect(database)
    try:
        con.execute("LOAD spatial")
        return con
    except duckdb.Error:
        pass
    wheel = _wheel_extension()
    if wheel is not None:
        con.execute(f"LOAD '{wheel.as_posix()}'")
        return con
    con.execute("INSTALL spatial")
    con.execute("LOAD spatial")
    return con


def _wheel_extension() -> Path | None:
    try:
        import duckdb_extension_spatial as ext
    except ImportError:
        return None
    files = sorted(Path(ext.__file__).parent.glob("extensions/*/spatial.duckdb_extension"))
    return files[-1] if files else None


def _wkb(geoms: gpd.GeoSeries) -> list[bytes | None]:
    """WKB of each geometry; missing or empty geometries (not located) become NULL."""
    return [None if g is None or g.is_empty else g.wkb for g in geoms]


def load_sections(con: duckdb.DuckDBPyConnection, sections: gpd.GeoDataFrame,
                  zone_field: str, crs_metric: str, id_col: str = "zone_id") -> None:
    """Table ``sections(sez_id, quartiere_id, pop_total, geom)`` in the metric CRS."""
    s = sections.to_crs(crs_metric)
    df = pd.DataFrame({"sez_id": s[id_col].astype(str),
                       "quartiere_id": s[zone_field].astype(str),
                       "pop_total": s["pop_total"].fillna(0).astype("int64"),
                       "wkb": _wkb(s.geometry)})
    con.register("sections_in", df)
    con.execute("CREATE OR REPLACE TABLE sections AS SELECT sez_id, quartiere_id, pop_total, "
                "ST_GeomFromWKB(wkb) AS geom FROM sections_in")
    con.unregister("sections_in")


def load_points(con: duckdb.DuckDBPyConnection, layers: dict[str, gpd.GeoDataFrame],
                crs_metric: str, max_snap_m: dict[str, float] | None = None) -> None:
    """Table ``points(layer, pid, max_snap_m, geom)``: one row per point of every layer;
    ``pid`` is the row position in the layer. Schools also go to a ``schools`` table with
    the canteen attributes (pid, level, pupils_primary, pupils_tempo_pieno,
    canteen_space)."""
    snap = max_snap_m or {}
    frames = []
    for name, g in layers.items():
        g = g.reset_index(drop=True)
        geoms = g.geometry.to_crs(crs_metric) if len(g) else g.geometry
        frames.append(pd.DataFrame({"layer": name, "pid": np.arange(len(g), dtype="int64"),
                                    "max_snap_m": float(snap.get(name, 0.0)),
                                    "wkb": _wkb(geoms)}))
    con.register("points_in", pd.concat(frames, ignore_index=True))
    con.execute("CREATE OR REPLACE TABLE points AS SELECT layer, pid, max_snap_m, "
                "ST_GeomFromWKB(wkb) AS geom FROM points_in")
    con.unregister("points_in")

    sch = layers.get("schools")
    cols = ["level", "pupils_primary", "pupils_tempo_pieno", "canteen_space"]
    if sch is None:
        sch = pd.DataFrame(columns=cols)
    sch = pd.DataFrame(sch.drop(columns="geometry", errors="ignore")).reset_index(drop=True)
    sdf = pd.DataFrame({"pid": np.arange(len(sch), dtype="int64"),
                        "level": sch["level"].astype(str),
                        "pupils_primary": pd.to_numeric(sch["pupils_primary"]).astype("float64"),
                        "pupils_tempo_pieno": pd.to_numeric(sch["pupils_tempo_pieno"])
                        .astype("float64"),
                        "canteen_space": sch["canteen_space"].map(
                            lambda v: None if pd.isna(v) else bool(v)).astype("boolean")})
    con.register("schools_in", sdf)
    con.execute("CREATE OR REPLACE TABLE schools AS SELECT * FROM schools_in")
    con.unregister("schools_in")


def run(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Run the SQL steps in order and return the quartiere table (with a ``city`` row)."""
    for step in STEPS:
        con.execute((SQL_DIR / f"{step}.sql").read_text(encoding="utf-8"))
    return con.execute("SELECT * FROM quartiere_table").df()


def quartiere_table(sections: gpd.GeoDataFrame, zone_field: str, crs_metric: str,
                    layers: dict[str, gpd.GeoDataFrame],
                    max_snap_m: dict[str, float] | None = None,
                    con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Load the inputs and run the queries. Layers: ``fresh_osm``,
    ``fresh_overture_only``, ``aid_parcels``, ``aid_meals``, ``schools`` (any may be
    missing or empty)."""
    con = con or connect()
    load_sections(con, sections, zone_field, crs_metric)
    load_points(con, layers, crs_metric, max_snap_m)
    return run(con)


def polygons(con: duckdb.DuckDBPyConnection, crs_metric: str) -> gpd.GeoDataFrame:
    """The quartiere polygons built by ``quartieri.sql``."""
    df = con.execute("SELECT quartiere_id, ST_AsWKB(geom) AS wkb FROM quartieri "
                     "ORDER BY quartiere_id").df()
    return gpd.GeoDataFrame({"quartiere_id": df["quartiere_id"]},
                            geometry=gpd.GeoSeries.from_wkb(df["wkb"].map(bytes)),
                            crs=crs_metric)


def reference_table(sections: gpd.GeoDataFrame, zone_field: str, crs_metric: str,
                    layers: dict[str, gpd.GeoDataFrame],
                    max_snap_m: dict[str, float] | None = None
                    ) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """The same table from the geopandas functions the dashboard uses, and their
    quartiere polygons. Schools need ``codice_scuola`` and ``precision``."""
    from pfpl import dashboard, food_aid, schools

    city = dashboard.CITY_ID
    polys = dashboard.quartieri_polygons(sections, zone_field, {}, crs_metric)
    sec = pd.DataFrame(sections.drop(columns="geometry"))
    sec[zone_field] = sec[zone_field].astype(str)
    g = sec.groupby(zone_field)["pop_total"]
    t = pd.DataFrame({"pop_total": g.sum(), "n_sections": g.size()})
    t.loc[city] = [sec["pop_total"].sum(), len(sec)]
    t.index.name = "quartiere_id"
    for name in ("fresh_osm", "fresh_overture_only"):
        n = dashboard.count_points(polys, layers.get(name, polys.iloc[:0]))
        t[f"n_{name}"] = n.reindex(t.index).fillna(0)
        t.loc[city, f"n_{name}"] = n.sum()
    t["fresh_per_1000_osm_only"] = t["n_fresh_osm"] / t["pop_total"] * 1000
    t = t.reset_index()
    for name in ("aid_parcels", "aid_meals"):
        pts = layers.get(name)
        if pts is not None and len(pts):
            t = t.merge(food_aid.by_quartiere(food_aid.assign_quartiere(pts, polys), polys,
                                              city, f"n_{name}"), on="quartiere_id", how="left")
        else:
            t[f"n_{name}"] = 0
    t["aid_per_10k"] = (t["n_aid_parcels"] + t["n_aid_meals"]) / t["pop_total"] * 10000
    sch = layers.get("schools")
    if sch is not None and len(sch):
        snap = float((max_snap_m or {}).get("schools", 0.0))
        t = t.merge(schools.by_quartiere(sch, polys, city, snap), on="quartiere_id",
                    how="left")
    return t, polys


def compare(sql: pd.DataFrame, ref: pd.DataFrame, columns: list[str] | None = None,
            atol: float = 1e-9, key: str = "quartiere_id") -> pd.DataFrame:
    """Value-by-value comparison on the shared columns and rows: per column, rows
    compared, rows that differ by more than ``atol`` (both missing counts as equal) and
    the largest absolute difference. A count column missing on one side for a quartiere
    with nothing in it (no school, say) is read as 0."""
    a = sql.copy()
    b = ref.copy()
    a[key], b[key] = a[key].astype(str), b[key].astype(str)
    a, b = a.set_index(key), b.set_index(key)
    rows = a.index.intersection(b.index)
    cols = columns or [c for c in a.columns if c in b.columns]
    out = []
    for c in cols:
        x = pd.to_numeric(a.loc[rows, c], errors="coerce").astype(float)
        y = pd.to_numeric(b.loc[rows, c], errors="coerce").astype(float)
        if c.startswith(("n_", "pupils_")):
            x, y = x.fillna(0), y.fillna(0)
        diff = (x - y).abs()
        same = (x.isna() & y.isna()) | (diff <= atol)
        out.append({"column": c, "rows": int(len(rows)), "rows_different": int((~same).sum()),
                    "max_abs_diff": float(diff.max()) if diff.notna().any() else 0.0})
    return pd.DataFrame(out)
