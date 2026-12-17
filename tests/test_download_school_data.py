import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dsd", ROOT / "scripts" / "download_school_data.py")
dsd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dsd)

FILES = {
    "SCUANAGRAFESTAT": "CODICESCUOLA,DESCRIZIONECOMUNE\nPAEE1,PALERMO\nMIEE1,MILANO\n",
    "EDIANAGRAFESTA": "CODICESCUOLA;CODICEEDIFICIO;CODICECOMUNE\nPAEE1;E1;G273\nMIEE1;E9;F205\n",
    "EDIAMBFUNZSTA": "CODICESCUOLA,CODICEEDIFICIO,MENSA\nPAEE1,E1,SI\n\nMIEE1,E9,NO\n",
    "ALUCORSOINDCLASTA": "CODICESCUOLA,ALUNNI\nPAEE1,20\nMIEE1,30\n",
}


class Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(x.encode() for x in self.text.splitlines())


def fake_get(url, params=None, **kw):
    if params:  # catalogue page
        return Resp(" ".join(f"{c}2024252025083{i}.csv" for i, c in enumerate(FILES)))
    code = url.rsplit("/", 1)[1].rstrip(".csv").rstrip("0123456789")
    return Resp(FILES[code])


def test_keeps_only_palermo_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(dsd.requests, "get", fake_get)
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path)])
    assert dsd.main() == 0
    for code in FILES:
        text = (tmp_path / f"{code}.csv").read_text(encoding="utf-8")
        assert "PAEE1" in text and "MIEE1" not in text, code
    meta = json.loads((tmp_path / "download_meta.json").read_text(encoding="utf-8"))
    assert meta["files"]["ALUTEMPOSCUOLASTA"] == {"error": "not in catalogue"}
