"""Walking access to food outlets on an OSM pedestrian network.

Method (see docs/accessibility_method.md)
----------------------------------------
1. The walking graph is collapsed to an undirected, simple graph with edge
   ``length`` in metres (EPSG:32633).
2. Outlets are snapped to the nearest graph node. The snap distance is kept and
   added to the network distance through a virtual super-source, so one
   multi-source Dijkstra gives the exact distance from every node to the
   *nearest* outlet of a group.
3. Origins: each census section's population is spread evenly over the graph
   nodes that fall inside the section (``method="nodes"``); sections with no
   node fall back to their representative point snapped to the network.
4. Section indicators are means over the section's origins, i.e. population
   weighted under the even-spread assumption. Distances beyond ``cutoff_m``
   are censored at ``cutoff_m`` and the censored share is reported.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

_SUPER_SOURCE = "__super_source__"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class AccessConfig:
    crs_metric: str = "EPSG:32633"
    speed_kmh: float = 4.5
    speed_kmh_older: float = 3.0
    origin_method: str = "nodes"
    max_snap_m: float = 250.0
    cutoff_m: float = 3000.0
    thresholds_m: list[int] = field(default_factory=lambda: [300, 500, 800, 1000, 1500])
    count_radius_m: float = 1000.0
    targets: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"any_food": {}, "healthy_fresh": {"healthy_fresh": True}}
    )
    desert_target: str = "healthy_fresh"
    low_access_m: float = 1000.0
    low_access_m_older: float = 500.0
    vulnerability_indicator: str = "share_65_plus"
    vulnerability_quantile: float = 0.75
    min_population: int = 20
    network_type: str = "walk"
    network_buffer_m: float = 1500.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AccessConfig":
        c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        fd = c["food_desert"]
        return cls(
            crs_metric=c.get("crs_metric", "EPSG:32633"),
            speed_kmh=float(c["walk"]["speed_kmh"]),
            speed_kmh_older=float(c["walk"].get("speed_kmh_older", 3.0)),
            origin_method=c["origins"]["method"],
            max_snap_m=float(c["origins"]["max_snap_m"]),
            cutoff_m=float(c["distances"]["cutoff_m"]),
            thresholds_m=[int(t) for t in c["distances"]["thresholds_m"]],
            count_radius_m=float(c["distances"]["count_radius_m"]),
            targets={k: (v or {}) for k, v in c["targets"].items()},
            desert_target=fd["access_target"],
            low_access_m=float(fd["low_access_m"]),
            low_access_m_older=float(fd.get("low_access_m_older", fd["low_access_m"])),
            vulnerability_indicator=fd["vulnerability"]["indicator"],
            vulnerability_quantile=float(fd["vulnerability"]["quantile"]),
            min_population=int(fd.get("min_population", 0)),
            network_type=c["network"]["network_type"],
            network_buffer_m=float(c["network"]["buffer_m"]),
        )

    def minutes(self, metres: float, older: bool = False) -> float:
        speed = self.speed_kmh_older if older else self.speed_kmh
        return metres / (speed * 1000 / 60)


# --------------------------------------------------------------------------- #
# Graph helpers
# --------------------------------------------------------------------------- #
def simple_walk_graph(G: nx.Graph) -> nx.Graph:
    """Undirected simple graph keeping the shortest parallel edge; nodes keep x/y."""
    H = nx.Graph()
    H.add_nodes_from((n, {"x": float(d["x"]), "y": float(d["y"])}) for n, d in G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        length = float(d["length"])
        if u == v:
            continue
        if not H.has_edge(u, v) or H[u][v]["length"] > length:
            H.add_edge(u, v, length=length)
    H.graph["crs"] = G.graph.get("crs")
    return H


def nodes_gdf(G: nx.Graph, crs: str | None = None) -> gpd.GeoDataFrame:
    ids = list(G.nodes)
    xs = [G.nodes[n]["x"] for n in ids]
    ys = [G.nodes[n]["y"] for n in ids]
    return gpd.GeoDataFrame({"node": ids}, geometry=gpd.points_from_xy(xs, ys),
                            crs=crs or G.graph.get("crs"))


def snap(points: gpd.GeoSeries, nodes: gpd.GeoDataFrame) -> pd.DataFrame:
    """Nearest graph node for each point (planar, metric CRS). Returns node, snap_m."""
    tree = cKDTree(np.column_stack([nodes.geometry.x, nodes.geometry.y]))
    dist, idx = tree.query(np.column_stack([points.x, points.y]))
    return pd.DataFrame({"node": nodes["node"].to_numpy()[idx], "snap_m": dist},
                        index=points.index)


def nearest_distance(G: nx.Graph, sources: pd.DataFrame, cutoff: float) -> dict[Any, float]:
    """Network distance from every node to the nearest source (snap distance included).

    ``sources`` has columns ``node`` and ``snap_m``. Nodes farther than ``cutoff``
    are absent from the result.
    """
    if sources.empty:
        return {}
    offsets = sources.groupby("node")["snap_m"].min()
    H = G.copy()
    H.add_node(_SUPER_SOURCE)
    H.add_edges_from((_SUPER_SOURCE, n, {"length": float(o)}) for n, o in offsets.items())
    dist = nx.single_source_dijkstra_path_length(H, _SUPER_SOURCE, cutoff=cutoff, weight="length")
    dist.pop(_SUPER_SOURCE, None)
    return dist


def count_within(G: nx.Graph, sources: pd.DataFrame, radius: float) -> Counter:
    """Number of sources reachable within ``radius`` metres from every node."""
    counts: Counter = Counter()
    for node, offset in zip(sources["node"], sources["snap_m"]):
        if offset > radius:
            continue
        reach = nx.single_source_dijkstra_path_length(G, node, cutoff=radius - offset,
                                                      weight="length")
        counts.update(reach.keys())
    return counts


# --------------------------------------------------------------------------- #
# Origins
# --------------------------------------------------------------------------- #
def build_origins(sections: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame,
                  method: str = "nodes", id_col: str = "zone_id") -> pd.DataFrame:
    """One row per (section, origin node) with the section population share ``w``."""
    if method not in {"nodes", "centroid"}:
        raise ValueError(f"unknown origin method {method!r}")
    parts = []
    covered: set = set()
    if method == "nodes":
        j = gpd.sjoin(nodes, sections[[id_col, "geometry"]], predicate="intersects", how="inner")
        j = j.drop_duplicates("node")  # a node on a shared border goes to one section only
        j = j[[id_col, "node"]].assign(snap_m=0.0, origin_type="node")
        parts.append(j)
        covered = set(j[id_col])
    rest = sections[~sections[id_col].isin(covered)]
    if len(rest):
        rp = rest.geometry.representative_point()
        s = snap(rp, nodes)
        parts.append(pd.DataFrame({id_col: rest[id_col].to_numpy(), "node": s["node"].to_numpy(),
                                   "snap_m": s["snap_m"].to_numpy(), "origin_type": "centroid"}))
    origins = pd.concat(parts, ignore_index=True)
    origins["w"] = 1.0 / origins.groupby(id_col)[id_col].transform("size")
    return origins


# --------------------------------------------------------------------------- #
# Main computation
# --------------------------------------------------------------------------- #
def select_outlets(outlets: pd.DataFrame, rule: dict[str, Any]) -> pd.DataFrame:
    mask = pd.Series(True, index=outlets.index)
    for col, val in rule.items():
        vals = val if isinstance(val, list) else [val]
        mask &= outlets[col].isin(vals)
    return outlets[mask]


def compute_section_access(G: nx.Graph, sections: gpd.GeoDataFrame, outlets: gpd.GeoDataFrame,
                           cfg: AccessConfig, id_col: str = "zone_id"
                           ) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]]:
    """Section-level access indicators.

    ``sections`` (metric CRS) needs ``id_col``, ``pop_total`` and optionally
    ``pop_age_65_plus``; ``outlets`` (any CRS) needs the columns used in
    ``cfg.targets``. Returns (sections with indicators, origin-level table, qa dict).
    """
    H = simple_walk_graph(G)
    nodes = nodes_gdf(H, crs=cfg.crs_metric)
    sections = sections.to_crs(cfg.crs_metric)
    outlets = outlets.to_crs(cfg.crs_metric)
    out_snap = snap(outlets.geometry, nodes)
    outlets = outlets.join(out_snap)

    origins = build_origins(sections, nodes, cfg.origin_method, id_col)
    qa: dict[str, Any] = {
        "graph_nodes": H.number_of_nodes(),
        "graph_edges": H.number_of_edges(),
        "graph_components": nx.number_connected_components(H),
        "outlets_total": int(len(outlets)),
        "outlets_snap_gt_max": int((outlets["snap_m"] > cfg.max_snap_m).sum()),
        "outlets_snap_median_m": float(outlets["snap_m"].median()) if len(outlets) else None,
        "origins_total": int(len(origins)),
        "origins_by_type": origins["origin_type"].value_counts().to_dict(),
        "origins_snap_gt_max": int((origins["snap_m"] > cfg.max_snap_m).sum()),
    }

    for tname, rule in cfg.targets.items():
        src = select_outlets(outlets, rule)
        qa[f"outlets_{tname}"] = int(len(src))
        dist = nearest_distance(H, src[["node", "snap_m"]], cfg.cutoff_m)
        d = origins["node"].map(dist).astype(float) + origins["snap_m"]
        origins[f"censored_{tname}"] = d.isna() | (d > cfg.cutoff_m)
        origins[f"dist_{tname}"] = d.fillna(cfg.cutoff_m).clip(upper=cfg.cutoff_m)
        for t in cfg.thresholds_m:
            origins[f"within_{t}_{tname}"] = origins[f"dist_{tname}"] <= t
        cnt = count_within(H, src[["node", "snap_m"]], cfg.count_radius_m)
        # origin snap is ignored for counts: it is 0 for node origins
        origins[f"n_{int(cfg.count_radius_m)}_{tname}"] = origins["node"].map(cnt).fillna(0)

    value_cols = [c for c in origins.columns
                  if c.startswith(("dist_", "within_", "censored_", "n_"))]
    weighted = origins[value_cols].astype(float).mul(origins["w"], axis=0)
    weighted[id_col] = origins[id_col]
    agg = weighted.groupby(id_col).sum()
    agg = agg.rename(columns=lambda c: c.replace("within_", "share_within_")
                     .replace("censored_", "share_censored_"))
    agg = agg.rename(columns=lambda c: f"{c}_m" if c.startswith("dist_") else c)
    agg["n_origins"] = origins.groupby(id_col).size()

    res = sections.merge(agg, left_on=id_col, right_index=True, how="left")
    for tname in cfg.targets:
        res[f"walk_min_{tname}"] = res[f"dist_{tname}_m"].map(cfg.minutes)
        for t in cfg.thresholds_m:
            res[f"pop_within_{t}_{tname}"] = res[f"share_within_{t}_{tname}"] * res["pop_total"]
    res = classify_low_access(res, cfg)
    return res, origins, qa


def classify_low_access(sec: pd.DataFrame, cfg: AccessConfig) -> pd.DataFrame:
    """Flag low-access sections and potential food deserts.

    * ``low_access``: pop-weighted mean walking distance to the nearest
      ``cfg.desert_target`` outlet > ``cfg.low_access_m``.
    * ``low_access_older``: same, with the stricter ``low_access_m_older``.
    * ``vulnerable``: vulnerability indicator in the top
      ``1 - cfg.vulnerability_quantile`` of classified sections.
    * ``food_desert``: low_access AND vulnerable (sections with population
      below ``min_population`` are left unclassified, i.e. NA).
    """
    sec = sec.copy()
    if "pop_age_65_plus" in sec and "share_65_plus" not in sec:
        sec["share_65_plus"] = sec["pop_age_65_plus"] / sec["pop_total"].where(sec["pop_total"] > 0)
    d = sec[f"dist_{cfg.desert_target}_m"]
    ok = sec["pop_total"] >= cfg.min_population
    sec["low_access"] = (d > cfg.low_access_m).where(ok)
    sec["low_access_older"] = (d > cfg.low_access_m_older).where(ok)
    ind = cfg.vulnerability_indicator
    if ind in sec:
        cut = sec.loc[ok, ind].quantile(cfg.vulnerability_quantile)
        sec["vulnerable"] = (sec[ind] >= cut).where(ok & sec[ind].notna())
        sec["food_desert"] = (sec["low_access"].astype("boolean")
                              & sec["vulnerable"].astype("boolean"))
    else:
        sec["vulnerable"] = pd.NA
        sec["food_desert"] = pd.NA
    for c in ("low_access", "low_access_older", "vulnerable", "food_desert"):
        sec[c] = sec[c].astype("boolean")
    return sec


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def aggregate_zones(sec: pd.DataFrame, crosswalk: pd.DataFrame, cfg: AccessConfig,
                    zone_col: str = "quartiere_id", name_col: str | None = "quartiere_name",
                    id_col: str = "zone_id") -> pd.DataFrame:
    """Population-weighted indicators per zone (quartiere / circoscrizione).

    ``crosswalk`` has ``sez_id``, ``zone_col`` and optionally ``overlap_share``
    (population share of the section assigned to the zone; 1.0 if absent).
    """
    cw = crosswalk.rename(columns={"sez_id": id_col})
    if "overlap_share" not in cw:
        cw = cw.assign(overlap_share=1.0)
    keep = [id_col, zone_col, "overlap_share"] + ([name_col] if name_col and name_col in cw else [])
    df = pd.DataFrame(sec.drop(columns="geometry", errors="ignore")).merge(cw[keep], on=id_col)
    df["w_pop"] = df["pop_total"] * df["overlap_share"].fillna(1.0)
    if "pop_age_65_plus" in df:
        df["w_pop65"] = df["pop_age_65_plus"] * df["overlap_share"].fillna(1.0)

    rows = []
    for zone, g in df.groupby(zone_col):
        pop = g["w_pop"].sum()
        r: dict[str, Any] = {zone_col: zone, "n_sections": len(g), "pop_total": pop}
        if name_col and name_col in g:
            r[name_col] = g[name_col].iloc[0]
        for tname in cfg.targets:
            r[f"dist_{tname}_m"] = _wavg(g[f"dist_{tname}_m"], g["w_pop"])
            r[f"walk_min_{tname}"] = cfg.minutes(r[f"dist_{tname}_m"]) if pop else np.nan
            for t in cfg.thresholds_m:
                r[f"share_pop_within_{t}_{tname}"] = _wavg(g[f"share_within_{t}_{tname}"],
                                                           g["w_pop"])
            nc = f"n_{int(cfg.count_radius_m)}_{tname}"
            r[nc] = _wavg(g[nc], g["w_pop"])
        r["pop_low_access"] = g.loc[g["low_access"].fillna(False).astype(bool), "w_pop"].sum()
        r["share_pop_low_access"] = r["pop_low_access"] / pop if pop else np.nan
        if "w_pop65" in g:
            p65 = g["w_pop65"].sum()
            lo = g["low_access_older"].fillna(False).astype(bool)
            r["pop_65_plus"] = p65
            r["share_65_plus_low_access_older"] = (
                g.loc[lo, "w_pop65"].sum() / p65 if p65 else np.nan)
        fd = g["food_desert"].fillna(False).astype(bool)
        r["n_food_desert_sections"] = int(fd.sum())
        r["pop_food_desert"] = g.loc[fd, "w_pop"].sum()
        rows.append(r)
    return pd.DataFrame(rows)


def _wavg(x: pd.Series, w: pd.Series) -> float:
    m = x.notna() & w.notna()
    return float(np.average(x[m], weights=w[m])) if w[m].sum() > 0 else np.nan


# --------------------------------------------------------------------------- #
# Quality / sensitivity metrics
# --------------------------------------------------------------------------- #
def city_summary(sec: pd.DataFrame, cfg: AccessConfig) -> dict[str, Any]:
    """City-wide, population-weighted headline numbers + threshold sensitivity."""
    pop = sec["pop_total"].fillna(0)
    total = float(pop.sum())
    out: dict[str, Any] = {"pop_total": total, "n_sections": int(len(sec))}
    for tname in cfg.targets:
        out[f"mean_dist_{tname}_m"] = _wavg(sec[f"dist_{tname}_m"], pop)
        out[f"sensitivity_{tname}"] = {
            str(t): float((sec[f"share_within_{t}_{tname}"] * pop).sum() / total) if total else None
            for t in cfg.thresholds_m
        }
        out[f"share_pop_censored_{tname}"] = (
            float((sec[f"share_censored_{tname}"] * pop).sum() / total) if total else None)
    la = sec["low_access"].fillna(False).astype(bool)
    fd = sec["food_desert"].fillna(False).astype(bool)
    out["share_pop_low_access"] = float(pop[la].sum() / total) if total else None
    out["n_food_desert_sections"] = int(fd.sum())
    out["pop_food_desert"] = float(pop[fd].sum())
    out["n_sections_unclassified"] = int(sec["low_access"].isna().sum())
    return out


def detour_index(G: nx.Graph, origins: pd.DataFrame, outlets: gpd.GeoDataFrame,
                 cfg: AccessConfig, target: str, sample: int = 200, seed: int = 0) -> dict:
    """Ratio network / straight-line distance to the nearest outlet on a sample of origins.

    A sanity check: typical urban values are ~1.2-1.5. Values near 1 suggest a
    too-dense or wrong graph, very large values suggest disconnected pieces.
    """
    H = simple_walk_graph(G)
    nodes = nodes_gdf(H, crs=cfg.crs_metric).set_index("node")
    src = select_outlets(outlets.to_crs(cfg.crs_metric), cfg.targets[target])
    if src.empty or origins.empty:
        return {"n": 0}
    tree = cKDTree(np.column_stack([src.geometry.x, src.geometry.y]))
    o = origins[origins["origin_type"] == "node"]
    o = o.sample(min(sample, len(o)), random_state=seed) if len(o) else origins.head(0)
    xy = np.column_stack([nodes.loc[o["node"], "geometry"].x, nodes.loc[o["node"], "geometry"].y])
    if not len(xy):
        return {"n": 0}
    euclid, _ = tree.query(xy)
    net = o[f"dist_{target}"].to_numpy()
    ok = (euclid > 50) & ~o[f"censored_{target}"].to_numpy()
    ratio = net[ok] / euclid[ok]
    if not len(ratio):
        return {"n": 0}
    return {"n": int(len(ratio)), "median": float(np.median(ratio)),
            "p90": float(np.percentile(ratio, 90)), "share_below_1": float((ratio < 0.999).mean())}
