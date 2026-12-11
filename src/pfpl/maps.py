"""Static maps of the access indicators (matplotlib, PNG).

Colour choices: one-hue ordinal blue ramp for distance classes (darker =
farther), a single reserved red for potential food deserts, always with a
labelled legend so meaning never relies on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE_ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
NO_DATA = "#efefef"
DESERT = "#dc3c3d"
LOW_ACCESS = "#f2a600"
TEXT = "#191919"
TEXT_2 = "#666666"
ATTRIBUTION = ("Data: © OpenStreetMap contributors (ODbL); ISTAT (CC BY 4.0). "
               "Network distances on OSM walking graph.")


def _finish(ax, title: str, subtitle: str, out: Path, fig, note: str = "") -> Path:
    ax.set_axis_off()
    if note:
        subtitle = f"{subtitle} | {note}"
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=18)
    ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_2)
    fig.text(0.01, 0.01, ATTRIBUTION, fontsize=7, color=TEXT_2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def distance_classes(sec: gpd.GeoDataFrame, target: str, out: str | Path,
                     outlets: gpd.GeoDataFrame | None = None,
                     breaks: tuple[int, ...] = (500, 1000, 1500),
                     label: str = "healthy/fresh food outlet", note: str = "") -> Path:
    """Choropleth of pop-weighted walking distance to the nearest outlet, in classes."""
    col = f"dist_{target}_m"
    edges = [0, *breaks, float("inf")]
    names = [f"≤ {breaks[0]} m"] + [f"{a}–{b} m" for a, b in zip(breaks, breaks[1:])] + \
            [f"> {breaks[-1]} m"]
    cls = pd.cut(sec[col], bins=edges, labels=names, include_lowest=True)
    colors = dict(zip(names, BLUE_ORDINAL))
    fig, ax = plt.subplots(figsize=(8, 8))
    sec.plot(ax=ax, color=cls.map(colors).astype(object).fillna(NO_DATA),
             edgecolor="white", linewidth=0.2)
    handles = [Patch(color=colors[n], label=n) for n in names]
    if outlets is not None and len(outlets):
        outlets.to_crs(sec.crs).plot(ax=ax, markersize=4, color=TEXT, alpha=0.7, zorder=3)
        handles.append(plt.Line2D([], [], marker="o", ls="", color=TEXT, markersize=3,
                                  label=f"{label} (OSM)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2,
              frameon=False, fontsize=8,
              title="Walking distance", title_fontsize=8)
    return _finish(ax, f"Walking distance to the nearest {label}",
                   "Census sections, population-weighted network distance", Path(out), fig, note)


def zone_share(zones: gpd.GeoDataFrame, col: str, out: str | Path, title: str,
               label_col: str | None = None, note: str = "") -> Path:
    """Quartiere choropleth of a 0-1 share, in four classes."""
    edges = [0, 0.25, 0.5, 0.75, 1.0]
    names = ["0–25%", "25–50%", "50–75%", "75–100%"]
    cls = pd.cut(zones[col], bins=edges, labels=names, include_lowest=True)
    colors = dict(zip(names, BLUE_ORDINAL))
    fig, ax = plt.subplots(figsize=(8, 8))
    zones.plot(ax=ax, color=cls.map(colors).astype(object).fillna(NO_DATA),
               edgecolor="white", linewidth=0.8)
    if label_col:
        for _, r in zones.iterrows():
            p = r.geometry.representative_point()
            ax.annotate(str(r[label_col]), (p.x, p.y), fontsize=6, ha="center", color=TEXT,
                        path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    ax.legend(handles=[Patch(color=colors[n], label=n) for n in names], loc="upper left",
              bbox_to_anchor=(0, -0.01), ncol=4,
              frameon=False, fontsize=8)
    return _finish(ax, title, "Share of residents, by sub-municipal zone", Path(out), fig, note)


def food_deserts(sec: gpd.GeoDataFrame, out: str | Path, note: str = "") -> Path:
    """Sections flagged low access and potential food deserts."""
    la = sec["low_access"].fillna(False).astype(bool)
    fd = sec["food_desert"].fillna(False).astype(bool)
    color = pd.Series(NO_DATA, index=sec.index, dtype=object)
    color[la] = LOW_ACCESS
    color[fd] = DESERT
    fig, ax = plt.subplots(figsize=(8, 8))
    sec.plot(ax=ax, color=color, edgecolor="white", linewidth=0.2)
    ax.legend(handles=[Patch(color=DESERT, label="Potential food desert (low access + vulnerable)"),
                       Patch(color=LOW_ACCESS, label="Low access only"),
                       Patch(color=NO_DATA, label="Adequate access / not classified")],
              loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2, frameon=False, fontsize=8)
    return _finish(ax, "Potential food deserts", "Census sections; rule in config/access.yaml",
                   Path(out), fig, note)
