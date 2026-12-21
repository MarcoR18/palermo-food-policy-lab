"""State schools from the Ministry of Education open data (MIM): canteen theme.

Two indicators per quartiere, both from the same national files (so they can also be
compared across cities):
* share of primary pupils in "tempo pieno" (40-hour week, which includes the canteen);
* share of primary pupils whose school has a canteen space in at least one building.
Pupils are counted where the school is, not where they live.
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

LEVELS = {"SCUOLA PRIMARIA": "primaria", "SCUOLA INFANZIA": "infanzia"}
ABBREV = [(r"\bC\.?\s?SO\b\.?", "Corso"), (r"\bL\.?\s?GO\b\.?", "Largo"),
          (r"\bP\.?\s?ZZA\b\.?", "Piazza"), (r"\bP\.?\s?ZZETTA\b\.?", "Piazzetta"),
          (r"\bP\.?\s?LE\b\.?", "Piazzale"), (r"\bV\.?\s?LE\b\.?", "Viale"),
          (r"^V\.\s*", "Via ")]


def _read(mim: Path, code: str) -> pd.DataFrame:
    return pd.read_csv(Path(mim) / f"{code}.csv", dtype=str).fillna("")


def clean_street(text: str) -> str:
    """'L.GO MARIO MINEO4 (già via campolo 110)' -> 'Largo MARIO MINEO 4'."""
    s = re.sub(r"\(.*?\)", " ", str(text)).replace("`", "'")
    for pat, rep in ABBREV:
        s = re.sub(pat, rep, s, flags=re.I)
    s = re.sub(r"\bN\.\s*(?=\d)|\bN°\s*", " ", s, flags=re.I)
    s = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", s)          # MINEO4 -> MINEO 4
    s = re.sub(r"\s+-\s+[A-Z ]+$", " ", s)               # 'VILLAGRAZIA - LABORATORIO'
    s = re.sub(r"\bSNC\b|\bS\.N\.C\.?", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip(" ,-")


def split_number(street: str) -> tuple[str, str]:
    """Separate a trailing house number ('Via Alia 16/18' -> ('Via Alia', '16'))."""
    m = re.match(r"^(.*?)[ ,]+(\d+)\s*[A-Z]?(?:[/-]\S*)?$", street, flags=re.I)
    return (m.group(1).strip(), m.group(2)) if m else (street, "")


def school_list(mim: Path) -> pd.DataFrame:
    """Primary and pre-primary state schools of Palermo (one row per school code).

    Primary = typed "scuola primaria" in the registry or with primary pupils in the
    pupils file (some plessi are registered under their istituto comprensivo type)."""
    s = _read(mim, "SCUANAGRAFESTAT")
    t = _read(mim, "ALUTEMPOSCUOLASTA")
    prim = set(t.loc[t["ORDINESCUOLA"] == "SCUOLA PRIMARIA", "CODICESCUOLA"])
    level = s["DESCRIZIONETIPOLOGIAGRADOISTRUZIONESCUOLA"].map(LEVELS)
    level = level.where(~s["CODICESCUOLA"].isin(prim), "primaria")
    s = s.assign(level=level).dropna(subset=["level"])
    out = pd.DataFrame({"codice_scuola": s["CODICESCUOLA"], "level": s["level"],
                        "school_address": s["INDIRIZZOSCUOLA"]})
    # the registry is more recent than the pupils file: plessi renamed or merged since
    # then keep their old code, located through the building registry of the same year
    old = sorted(prim - set(out["codice_scuola"]))
    out = pd.concat([out, pd.DataFrame({"codice_scuola": old, "level": "primaria",
                                        "school_address": ""})])
    return out.drop_duplicates("codice_scuola").reset_index(drop=True)


def school_addresses(mim: Path) -> pd.DataFrame:
    """One row per school and address to geocode, with the query strings."""
    sch = school_list(mim)
    e = _read(mim, "EDIANAGRAFESTA")
    e = e[e["CODICESCUOLA"].isin(sch["codice_scuola"])]
    rows = []
    for r in e.itertuples(index=False):
        street = clean_street(f"{r.TIPOLOGIAINDIRIZZO} {r.DENOMINAZIONEINDIRIZZO}")
        num = re.match(r"\d+", r.NUMEROCIVICO.strip())
        rows.append({"codice_scuola": r.CODICESCUOLA, "codice_edificio": r.CODICEEDIFICIO,
                     "source": "building", "street": street,
                     "number": num.group(0) if num else ""})
    have = set(e["CODICESCUOLA"])
    for r in sch[~sch["codice_scuola"].isin(have)].itertuples(index=False):
        if not r.school_address or r.school_address.lower() == "non disponibile":
            continue
        street, number = split_number(clean_street(r.school_address))
        rows.append({"codice_scuola": r.codice_scuola, "codice_edificio": "",
                     "source": "school", "street": street, "number": number})
    out = pd.DataFrame(rows).drop_duplicates(["codice_scuola", "street", "number"])
    out["street_query"] = np.where(out["number"] != "", out["number"] + " " + out["street"], "")
    out["street_only"] = out["street"]
    return out.reset_index(drop=True)


def school_table(mim: Path) -> pd.DataFrame:
    """Per school: level, primary pupils, tempo pieno pupils, canteen space flag."""
    sch = school_list(mim)
    t = _read(mim, "ALUTEMPOSCUOLASTA")
    t = t[t["ORDINESCUOLA"] == "SCUOLA PRIMARIA"]
    t["n"] = pd.to_numeric(t["ALUNNIMASCHI"]) + pd.to_numeric(t["ALUNNIFEMMINE"])
    pupils = t.groupby("CODICESCUOLA")["n"].sum()
    pieno = t[t["TEMPOSCUOLA"].str.upper() == "TEMPO PIENO"].groupby("CODICESCUOLA")["n"].sum()
    a = _read(mim, "EDIAMBFUNZSTA")
    canteen = a.groupby("CODICESCUOLA")["MENSA"].apply(
        lambda x: True if (x == "SI").any() else (False if (x == "NO").any() else np.nan))
    out = sch.set_index("codice_scuola")
    out["pupils_primary"] = pupils.reindex(out.index).fillna(0).astype(int)
    out["pupils_tempo_pieno"] = pieno.reindex(out.index).fillna(0).astype(int)
    out["canteen_space"] = canteen.reindex(out.index)
    return out.reset_index()


def locate(table: pd.DataFrame, geocoded: pd.DataFrame) -> gpd.GeoDataFrame:
    """One point per school: its first geocoded address (house precision preferred)."""
    g = geocoded.dropna(subset=["lat", "lon"]).copy()
    g["rank"] = g["precision"].map({"house": 0, "street": 1}).fillna(2)
    g = g.sort_values(["codice_scuola", "rank"]).drop_duplicates("codice_scuola")
    t = table.merge(g[["codice_scuola", "lat", "lon", "precision"]], on="codice_scuola",
                    how="left")
    t["precision"] = t["precision"].fillna("none")
    return gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t["lon"], t["lat"]),
                            crs="EPSG:4326")


def assign_quartiere(points: gpd.GeoDataFrame, polys: gpd.GeoDataFrame,
                     max_snap_m: float = 0.0) -> pd.Series:
    """Quartiere id of each located school (index = ``codice_scuola``). A point outside
    every polygon but within ``max_snap_m`` of one (a street on a quartiere boundary)
    goes to the nearest; farther points, likely placed on a namesake street outside the
    city, and schools without a location get NaN."""
    ok = points["precision"].ne("none") & points.geometry.notna() & ~points.geometry.is_empty
    p = points[ok]
    out = pd.Series(np.nan, index=points["codice_scuola"], dtype=object)
    if p.empty:
        return out
    crs = p.estimate_utm_crs()
    pm, qm = p.to_crs(crs), polys[["quartiere_id", "geometry"]].to_crs(crs)
    j = gpd.sjoin(pm, qm, predicate="intersects", how="left").drop_duplicates("codice_scuola")
    out.loc[j["codice_scuola"].to_numpy()] = j["quartiere_id"].to_numpy()
    miss = pm[pm["codice_scuola"].isin(out[out.isna()].index)]
    if max_snap_m > 0 and not miss.empty:
        n = gpd.sjoin_nearest(miss, qm, how="inner", max_distance=max_snap_m)
        n = n.drop_duplicates("codice_scuola")
        out.loc[n["codice_scuola"].to_numpy()] = n["quartiere_id"].to_numpy()
    return out


def by_quartiere(points: gpd.GeoDataFrame, polys: gpd.GeoDataFrame,
                 city_id: str = "city", max_snap_m: float = 0.0) -> pd.DataFrame:
    """Canteen indicators per quartiere plus a city row. Schools without a location, or
    located farther than ``max_snap_m`` outside every quartiere, count only in the city
    row (see ``assign_quartiere``)."""
    j = pd.DataFrame(points.drop(columns="geometry"))
    j["quartiere_id"] = j["codice_scuola"].map(assign_quartiere(points, polys, max_snap_m))

    def summarize(g: pd.DataFrame) -> dict:
        pr = g[g["level"] == "primaria"]
        inf = g[g["level"] == "infanzia"]
        pupils = pr["pupils_primary"].sum()
        known = pr[pr["canteen_space"].notna()]
        inf_known = inf[inf["canteen_space"].notna()]
        return {
            "n_primary_schools": int(len(pr)), "pupils_primary": int(pupils),
            "share_tempo_pieno": pr["pupils_tempo_pieno"].sum() / pupils if pupils else np.nan,
            "share_pupils_canteen_space": (
                known.loc[known["canteen_space"].astype(bool), "pupils_primary"].sum()
                / known["pupils_primary"].sum() if known["pupils_primary"].sum() else np.nan),
            "pupils_primary_canteen_unknown": int(pr.loc[pr["canteen_space"].isna(),
                                                         "pupils_primary"].sum()),
            "n_infanzia_schools": int(len(inf)),
            "share_infanzia_canteen_space": (inf_known["canteen_space"].astype(bool).mean()
                                             if len(inf_known) else np.nan),
        }

    rows = [{"quartiere_id": q, **summarize(g)}
            for q, g in j.dropna(subset=["quartiere_id"]).groupby("quartiere_id")]
    rows.append({"quartiere_id": city_id, **summarize(j)})
    return pd.DataFrame(rows)
