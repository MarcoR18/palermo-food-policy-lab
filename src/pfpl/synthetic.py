"""Small synthetic city for tests and the offline demo (NOT real data).

A regular street grid in EPSG:32633 near Palermo's coordinates, square
"census sections", two "quartieri" and a handful of outlets, with known
network distances so results can be checked by hand.
"""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import Point, box

CRS = "EPSG:32633"
X0, Y0 = 355000.0, 4220000.0


def grid_graph(n: int = 21, step: float = 100.0) -> nx.MultiDiGraph:
    """n x n street grid, both directions, osmnx-like attributes."""
    G = nx.MultiDiGraph(crs=CRS)
    for i in range(n):
        for j in range(n):
            G.add_node(i * n + j, x=X0 + i * step, y=Y0 + j * step)
    for i in range(n):
        for j in range(n):
            u = i * n + j
            for v in ((i + 1) * n + j if i + 1 < n else None, u + 1 if j + 1 < n else None):
                if v is not None:
                    G.add_edge(u, v, length=step)
                    G.add_edge(v, u, length=step)
    return G


def sections(n_side: int = 4, size: float = 500.0, seed: int = 0) -> gpd.GeoDataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_side):
        for j in range(n_side):
            pop = int(rng.integers(150, 600))
            rows.append({
                "zone_id": f"S{i}{j}",
                "pop_total": pop,
                "pop_age_65_plus": int(pop * (0.12 + 0.04 * (i + j) + rng.uniform(0, 0.05))),
                "geometry": box(X0 + i * size, Y0 + j * size,
                                X0 + (i + 1) * size, Y0 + (j + 1) * size),
            })
    return gpd.GeoDataFrame(rows, crs=CRS)


def quartieri(n_side: int = 4, size: float = 500.0) -> gpd.GeoDataFrame:
    half = n_side * size / 2
    return gpd.GeoDataFrame(
        {"quartiere_id": ["Q01", "Q02"], "quartiere_name": ["West", "East"]},
        geometry=[box(X0, Y0, X0 + half, Y0 + n_side * size),
                  box(X0 + half, Y0, X0 + 2 * half, Y0 + n_side * size)],
        crs=CRS,
    )


def outlets() -> gpd.GeoDataFrame:
    """Fresh food concentrated in the west, a bakery and a minimarket in the east."""
    pts = [
        ("supermarket A", "full_service_grocery", True, 0, 0),
        ("greengrocer", "fresh_produce", True, 300, 700),
        ("market", "market", True, 600, 1200),
        ("bakery", "bakery", False, 1500, 1500),
        ("minimarket", "small_grocery", False, 1900, 300),
    ]
    df = pd.DataFrame(pts, columns=["name", "category", "healthy_fresh", "dx", "dy"])
    return gpd.GeoDataFrame(df.drop(columns=["dx", "dy"]),
                            geometry=gpd.points_from_xy(X0 + df.dx, Y0 + df.dy), crs=CRS)


def crosswalk_exact(sec: gpd.GeoDataFrame, n_side: int = 4) -> pd.DataFrame:
    west = sec["zone_id"].str[1].astype(int) < n_side // 2
    return pd.DataFrame({"sez_id": sec["zone_id"],
                         "quartiere_id": np.where(west, "Q01", "Q02"),
                         "quartiere_name": np.where(west, "West", "East"),
                         "overlap_share": 1.0})


def overture_places() -> gpd.GeoDataFrame:
    """Overture-like raw places (nested fields as in GeoParquet) for the synthetic city:
    one duplicate of an OSM outlet, food shops missing from OSM, a closed shop, a restaurant."""
    pts = [
        ("ovt1", "Supermercato A", "supermarket", 0.9, 10, 15, None),   # = OSM supermarket A
        ("ovt2", "Frutta Est", "fruits_and_vegetables_store", 0.6, 1700, 1600, None),
        ("ovt3", "Macelleria Sud", "butcher_shop", 0.4, 1800, 200, None),
        ("ovt4", "Alimentari Nord", "grocery_store", 0.8, 1450, 1500, None),
        ("ovt5", "Old fish", "seafood_market", 0.2, 1900, 1900, "permanently_closed"),
        ("ovt6", "Trattoria", "italian_restaurant", 0.9, 300, 700, None),
    ]
    rows = [{"id": i, "names": {"primary": n}, "taxonomy": {"primary": p, "hierarchy":
             ["shopping", p], "alternates": []}, "basic_category": p, "confidence": c,
             "operating_status": s, "sources": [{"dataset": "synthetic"}],
             "geometry": Point(X0 + dx, Y0 + dy)} for i, n, p, c, dx, dy, s in pts]
    return gpd.GeoDataFrame(rows, crs=CRS).to_crs("EPSG:4326")
