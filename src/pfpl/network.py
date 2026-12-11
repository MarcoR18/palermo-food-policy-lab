"""Download / load the OSM walking network with osmnx.

The network is downloaded for the municipal boundary buffered by
``buffer_m`` so that residents near the border can reach outlets and streets
just outside it, then projected to the metric CRS and saved as GraphML.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx


def download_walk_network(boundary: gpd.GeoDataFrame, out_path: str | Path,
                          crs_metric: str = "EPSG:32633", buffer_m: float = 1500,
                          network_type: str = "walk") -> dict[str, Any]:
    """Download, project and save the walking graph. Returns metadata."""
    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.log_console = True
    area = boundary.to_crs(crs_metric).buffer(buffer_m).to_crs("EPSG:4326").union_all()
    G = ox.graph_from_polygon(area, network_type=network_type, retain_all=False)
    G = ox.project_graph(G, to_crs=crs_metric)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, out_path)
    meta = {
        "source": "OpenStreetMap via osmnx/Overpass",
        "license": "ODbL 1.0 - (c) OpenStreetMap contributors",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "network_type": network_type,
        "buffer_m": buffer_m,
        "crs": crs_metric,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "total_length_km": round(sum(d["length"] for *_, d in G.edges(data=True)) / 2000, 1),
        "osmnx_version": ox.__version__,
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_walk_network(path: str | Path) -> nx.MultiDiGraph:
    import osmnx as ox

    return ox.load_graphml(path)
