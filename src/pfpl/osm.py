"""Download food retail points of interest from OpenStreetMap via the Overpass API.

Design notes
------------
* The study area is selected by the municipal boundary relation tagged
  ``ref:ISTAT=<code>`` + ``admin_level=8``, which is more robust than matching
  on ``name`` (there are other "Palermo" features in OSM).
* Nodes are kept as points; ways/relations (e.g. a supermarket mapped as a
  building outline) are reduced to their Overpass ``center``. This avoids
  double counting and gives one point per store.
* Output is in EPSG:4326 (as served by OSM). Reproject to EPSG:32633
  (UTM 33N) before any distance computation.
* OSM data is (c) OpenStreetMap contributors, ODbL 1.0. Attribution is
  written into the metadata sidecar.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml

log = logging.getLogger(__name__)

USER_AGENT = "palermo-food-policy-lab/0.1 (open-data research project)"


@dataclass
class OsmConfig:
    istat_code: str
    admin_level: str
    endpoints: list[str]
    timeout_s: int
    categories: dict[str, dict[str, str]]
    healthy_fresh_categories: list[str] = field(default_factory=list)
    last_endpoint: str | None = None

    def with_endpoint(self, endpoint: str | None) -> "OsmConfig":
        """Put ``endpoint`` first (keeping the others as fallbacks)."""
        if endpoint:
            self.endpoints = [endpoint, *[e for e in self.endpoints if e != endpoint]]
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OsmConfig":
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        ov = cfg["overpass"]
        return cls(
            istat_code=str(cfg["study_area"]["istat_code"]),
            admin_level=str(cfg["study_area"]["osm_admin_level"]),
            endpoints=[ov["endpoint"], *ov.get("fallback_endpoints", [])],
            timeout_s=int(ov.get("timeout_s", 180)),
            categories=cfg["categories"],
            healthy_fresh_categories=cfg.get("healthy_fresh_categories", []),
        )


# --------------------------------------------------------------------------- #
# Query building
# --------------------------------------------------------------------------- #
def _area_selector(cfg: OsmConfig) -> str:
    return (
        f'area["ref:ISTAT"="{cfg.istat_code}"]'
        f'["admin_level"="{cfg.admin_level}"]["boundary"="administrative"]->.a;'
    )


def build_poi_query(cfg: OsmConfig) -> str:
    """Overpass QL returning all configured food retail features with centers."""
    clauses = []
    for key, values in cfg.categories.items():
        regex = "|".join(sorted(values))
        clauses.append(f'  nwr["{key}"~"^({regex})$"](area.a);')
    body = "\n".join(clauses)
    return (
        f"[out:json][timeout:{cfg.timeout_s}];\n"
        f"{_area_selector(cfg)}\n"
        f"(\n{body}\n);\n"
        "out center tags;"
    )


def build_boundary_query(cfg: OsmConfig) -> str:
    return (
        f"[out:json][timeout:{cfg.timeout_s}];\n"
        f'relation["ref:ISTAT"="{cfg.istat_code}"]'
        f'["admin_level"="{cfg.admin_level}"]["boundary"="administrative"];\n'
        "out geom;"
    )


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def run_overpass(query: str, cfg: OsmConfig, rounds: int = 3,
                 sleep=time.sleep) -> dict[str, Any]:
    """POST a query, moving to the next mirror as soon as one fails.

    Each round tries every endpoint once (short pause between endpoints); after a
    full failed round it waits with exponential backoff and starts again. The
    endpoint that answered is stored in ``cfg.last_endpoint`` for the metadata.
    """
    last_err: Exception | None = None
    for rnd in range(1, rounds + 1):
        for endpoint in cfg.endpoints:
            try:
                log.info("Overpass %s (round %d/%d)", endpoint, rnd, rounds)
                r = requests.post(
                    endpoint,
                    data={"data": query},
                    headers={"User-Agent": USER_AGENT},
                    timeout=cfg.timeout_s + 30,
                )
                if r.status_code in (429, 502, 503, 504):
                    raise requests.HTTPError(f"{r.status_code} server busy/unavailable")
                r.raise_for_status()
                payload = r.json()
                if "remark" in payload and "error" in payload["remark"].lower():
                    raise RuntimeError(f"Overpass remark: {payload['remark']}")
                cfg.last_endpoint = endpoint
                return payload
            except (requests.RequestException, RuntimeError, ValueError) as err:
                last_err = err
                log.warning("%s failed (%s); trying next endpoint", endpoint, err)
                sleep(3)
        if rnd < rounds:
            wait = 15 * 2 ** (rnd - 1)
            log.warning("All endpoints failed in round %d; waiting %ss", rnd, wait)
            sleep(wait)
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def classify(tags: dict[str, str], cfg: OsmConfig) -> tuple[str | None, str | None]:
    """Return (category, matched 'key=value') or (None, None)."""
    for key, mapping in cfg.categories.items():
        val = tags.get(key)
        if val in mapping:
            return mapping[val], f"{key}={val}"
    return None, None


def elements_to_records(payload: dict[str, Any], cfg: OsmConfig) -> list[dict[str, Any]]:
    records = []
    for el in payload.get("elements", []):
        if el["type"] == "node":
            lat, lon = el.get("lat"), el.get("lon")
        else:
            center = el.get("center") or {}
            lat, lon = center.get("lat"), center.get("lon")
        if lat is None or lon is None:
            continue
        tags = el.get("tags", {})
        category, osm_tag = classify(tags, cfg)
        if category is None:
            continue
        records.append(
            {
                "osm_uid": f"{el['type']}/{el['id']}",
                "osm_type": el["type"],
                "osm_id": el["id"],
                "name": tags.get("name"),
                "brand": tags.get("brand"),
                "osm_tag": osm_tag,
                "category": category,
                "healthy_fresh": category in cfg.healthy_fresh_categories,
                "opening_hours": tags.get("opening_hours"),
                "addr_street": tags.get("addr:street"),
                "addr_housenumber": tags.get("addr:housenumber"),
                "addr_postcode": tags.get("addr:postcode"),
                "check_date": tags.get("check_date"),
                "lon": lon,
                "lat": lat,
            }
        )
    return records


def boundary_polygon(payload: dict[str, Any]):
    """Assemble the municipal (multi)polygon from an ``out geom`` relation."""
    from shapely.geometry import LineString
    from shapely.ops import linemerge, polygonize, unary_union

    rels = [e for e in payload.get("elements", []) if e["type"] == "relation"]
    if len(rels) != 1:
        raise ValueError(f"Expected exactly 1 boundary relation, got {len(rels)}")
    rel = rels[0]

    def lines(role: str):
        out = []
        for m in rel.get("members", []):
            if m.get("type") == "way" and m.get("role") == role and m.get("geometry"):
                out.append(LineString([(p["lon"], p["lat"]) for p in m["geometry"]]))
        return out

    outer = unary_union(list(polygonize(linemerge(lines("outer")))))
    inner_lines = lines("inner")
    if inner_lines:
        inner = unary_union(list(polygonize(linemerge(inner_lines))))
        outer = outer.difference(inner)
    if outer.is_empty:
        raise ValueError("Boundary assembly produced an empty geometry")
    return outer, rel


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def download(cfg: OsmConfig, out_dir: str | Path, clip: bool = True) -> dict[str, Any]:
    """Download boundary + POIs, write GeoJSON/GPKG + metadata. Returns metadata."""
    import geopandas as gpd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)

    b_payload = run_overpass(build_boundary_query(cfg), cfg)
    poly, rel = boundary_polygon(b_payload)
    boundary = gpd.GeoDataFrame(
        [{"name": rel.get("tags", {}).get("name"), "istat_code": cfg.istat_code,
          "osm_relation_id": rel["id"]}],
        geometry=[poly], crs="EPSG:4326",
    )

    query = build_poi_query(cfg)
    p_payload = run_overpass(query, cfg)
    records = elements_to_records(p_payload, cfg)
    pois = gpd.GeoDataFrame(
        records,
        geometry=gpd.points_from_xy([r["lon"] for r in records], [r["lat"] for r in records]),
        crs="EPSG:4326",
    )
    n_raw = len(pois)
    pois = pois.drop_duplicates("osm_uid")
    if clip and n_raw:
        # area filter in Overpass is already spatial; centers of ways straddling the
        # border can fall outside, so clip for consistency.
        pois = pois[pois.within(poly)].copy()

    gpkg = out_dir / "palermo_food_retail_osm.gpkg"
    geojson = out_dir / "palermo_food_retail_osm.geojson"
    pois.to_file(gpkg, layer="food_retail", driver="GPKG")
    boundary.to_file(gpkg, layer="boundary", driver="GPKG")
    pois.to_file(geojson, driver="GeoJSON")
    boundary.to_file(out_dir / "palermo_boundary_osm.geojson", driver="GeoJSON")

    meta = {
        "source": "OpenStreetMap via Overpass API",
        "license": "ODbL 1.0 - (c) OpenStreetMap contributors",
        "downloaded_at_utc": stamp.isoformat(),
        "osm_base_timestamp": p_payload.get("osm3s", {}).get("timestamp_osm_base"),
        "istat_code": cfg.istat_code,
        "boundary_relation_id": rel["id"],
        "n_elements_returned": len(p_payload.get("elements", [])),
        "n_pois_classified": n_raw,
        "n_pois_final": int(len(pois)),
        "counts_by_category": pois["category"].value_counts().to_dict() if len(pois) else {},
        "share_with_name": float(pois["name"].notna().mean()) if len(pois) else None,
        "share_with_opening_hours": (
            float(pois["opening_hours"].notna().mean()) if len(pois) else None
        ),
        "overpass_endpoint": cfg.last_endpoint,
        "query": query,
    }
    (out_dir / "palermo_food_retail_osm.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta
