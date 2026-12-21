import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from pfpl import schools


def _write(d, name, text):
    (d / f"{name}.csv").write_text(text, encoding="utf-8")


@pytest.fixture
def mim(tmp_path):
    _write(tmp_path, "SCUANAGRAFESTAT",
           "CODICESCUOLA,DESCRIZIONETIPOLOGIAGRADOISTRUZIONESCUOLA,INDIRIZZOSCUOLA\n"
           "P1,SCUOLA PRIMARIA,VIA ROMA 1\n"
           "P2,ISTITUTO COMPRENSIVO,L.GO MARIO MINEO4\n"
           "I1,SCUOLA INFANZIA,Non Disponibile\n"
           "S1,LICEO CLASSICO,VIA LIBERTA 2\n")
    _write(tmp_path, "EDIANAGRAFESTA",
           "CODICESCUOLA,CODICEEDIFICIO,TIPOLOGIAINDIRIZZO,DENOMINAZIONEINDIRIZZO,NUMEROCIVICO\n"
           "P1,E1,Via,Roma,1\nI1,E3,Piazza,Zisa,snc\nP3,E4,Corso,Dei Mille,5\n")
    _write(tmp_path, "EDIAMBFUNZSTA",
           "CODICESCUOLA,CODICEEDIFICIO,MENSA\nP1,E1,SI\nI1,E3,NO\n")
    _write(tmp_path, "ALUTEMPOSCUOLASTA",
           "CODICESCUOLA,ORDINESCUOLA,TEMPOSCUOLA,ALUNNIMASCHI,ALUNNIFEMMINE\n"
           "P1,SCUOLA PRIMARIA,TEMPO PIENO,10,10\nP1,SCUOLA PRIMARIA,TEMPO NORMALE,30,30\n"
           "P2,SCUOLA PRIMARIA,TEMPO NORMALE,50,50\nP3,SCUOLA PRIMARIA,TEMPO NORMALE,5,5\n"
           "S9,SCUOLA SECONDARIA I GRADO,INDIRIZZO ORDINARIO,9,9\n")
    return tmp_path


@pytest.mark.parametrize("raw,expected", [
    ("L.GO MARIO MINEO4 (già via campolo 110)", "Largo MARIO MINEO 4"),
    ("C.SO CALATAFIMI 241/A", "Corso CALATAFIMI 241/A"),
    ("LARGO DEL DRAGONE N.1", "LARGO DEL DRAGONE 1"),
    ("Via VILLAGRAZIA - LABORATORIO", "Via VILLAGRAZIA"),
    ("Via dell`arsenale", "Via dell'arsenale"),
])
def test_clean_street(raw, expected):
    assert schools.clean_street(raw) == expected


def test_split_number():
    assert schools.split_number("Via Alia 16/18") == ("Via Alia", "16")
    assert schools.split_number("Via Papa Sergio I") == ("Via Papa Sergio I", "")


def test_school_table_and_addresses(mim):
    t = schools.school_table(mim).set_index("codice_scuola")
    assert set(t.index) == {"P1", "P2", "P3", "I1"}       # liceo out, old code P3 in
    assert t.loc["P2", "level"] == "primaria"             # typed IC, has primary pupils
    assert t.loc["P1", "pupils_primary"] == 80 and t.loc["P1", "pupils_tempo_pieno"] == 20
    assert t.loc["P1", "canteen_space"] and pd.isna(t.loc["P2", "canteen_space"])
    a = schools.school_addresses(mim).set_index("codice_scuola")
    assert a.loc["P1", "street_query"] == "1 Via Roma"
    assert a.loc["P2", "street_query"] == "4 Largo MARIO MINEO"      # from school address
    assert a.loc["I1", "street_query"] == "" and a.loc["I1", "street_only"] == "Piazza Zisa"


def test_by_quartiere(mim):
    t = schools.school_table(mim)
    geo = pd.DataFrame({"codice_scuola": ["P1", "P2", "I1"], "lat": [0.5, 1.5, 0.5],
                        "lon": [0.5, 0.5, 0.5], "precision": ["house", "street", "street"]})
    pts = schools.locate(t, geo)
    polys = gpd.GeoDataFrame({"quartiere_id": ["A", "B"]},
                             geometry=[box(0, 0, 1, 1), box(0, 1, 1, 2)], crs="EPSG:4326")
    q = schools.by_quartiere(pts, polys).set_index("quartiere_id")
    assert q.loc["A", "share_tempo_pieno"] == pytest.approx(20 / 80)
    assert q.loc["A", "share_pupils_canteen_space"] == 1.0
    assert q.loc["B", "share_tempo_pieno"] == 0
    assert pd.isna(q.loc["B", "share_pupils_canteen_space"])      # canteen data unknown
    city = q.loc["city"]                                          # P3 has no location
    assert city.pupils_primary == 190 and city.n_primary_schools == 3
    assert city.share_tempo_pieno == pytest.approx(20 / 190)
    assert city.share_infanzia_canteen_space == 0


def test_assign_quartiere_snaps_near_boundary_only(mim):
    t = schools.school_table(mim)
    # P1 just outside A (about 55 m), P2 far outside (about 55 km), I1 without location
    geo = pd.DataFrame({"codice_scuola": ["P1", "P2"], "lat": [0.5, 0.5],
                        "lon": [1.0005, 1.5], "precision": ["street", "street"]})
    pts = schools.locate(t, geo)
    polys = gpd.GeoDataFrame({"quartiere_id": ["A"]}, geometry=[box(0, 0, 1, 1)],
                             crs="EPSG:4326")
    q = schools.assign_quartiere(pts, polys, max_snap_m=100)
    assert q["P1"] == "A" and pd.isna(q["P2"]) and pd.isna(q["I1"])
    assert schools.assign_quartiere(pts, polys).isna().all()
    city = schools.by_quartiere(pts, polys, max_snap_m=100).set_index("quartiere_id")
    assert city.loc["city", "n_primary_schools"] == 3


def test_geocode_script_uses_cache_and_street_fallback(mim, tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("gs", root / "scripts" / "geocode_schools.py")
    gs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gs)
    calls = []

    class Resp:
        def __init__(self, hits):
            self.hits = hits

        def raise_for_status(self):
            pass

        def json(self):
            return self.hits

    def fake_get(url, params=None, **kw):
        calls.append(params.get("street") or params["q"])
        if "q" in params:                                         # name-only fallback
            return Resp([])
        if params["street"] == "1 Via Roma":
            return Resp([{"lat": "38.1", "lon": "13.3", "type": "house",
                          "address": {"house_number": "1"}}])
        if params["street"] == "Largo MARIO MINEO":
            return Resp([{"lat": "38.2", "lon": "13.3", "type": "road", "address": {}}])
        return Resp([])

    monkeypatch.setattr(gs.requests, "get", fake_get)
    out = tmp_path / "g.csv"
    monkeypatch.setattr("sys.argv", ["x", "--mim", str(mim), "--out", str(out), "--pause", "0"])
    assert gs.main() == 0
    g = pd.read_csv(out).set_index("codice_scuola")
    assert g.loc["P1", "precision"] == "house"
    assert g.loc["P2", "precision"] == "street"
    assert g.loc["I1", "precision"] == "none"
    n = len(calls)
    assert gs.main() == 0 and len(calls) == n                    # all answers cached
    assert json.loads((mim / "geocode_cache.json").read_text(encoding="utf-8"))
