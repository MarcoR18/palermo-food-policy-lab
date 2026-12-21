#!/usr/bin/env python
"""MUFPP measure extraction: OCR of scanned acts, automatic checks, review sheet, scores.

    python scripts/mufpp_extraction.py ocr MI_003          # needs the tesseract CLI (+ ita)
    python scripts/mufpp_extraction.py check eval/mufpp/review/extraction_v0.2.csv
    python scripts/mufpp_extraction.py score eval/mufpp/review/extraction_v0.2_review.xlsx

`check` reads the extraction CSV (one row per measure: city, MUFPP indicator, measure, status,
doc_id, PDF page, exact quote), checks every quote against the cited page and writes
`<name>_checked.csv` and `<name>_review.xlsx` next to it. The review sheet has an empty yellow
`verdict` column (corretta / da correggere / da eliminare) for the human reviewer.
Rows with confidence `low` stay in the checked CSV but are left out of the sheet (decision 40).

`score` reads the filled sheet and prints the correction rate per city and overall: the
reliability figure reported for the matrix.

Page numbers are 1-based PDF pages (not the printed page numbers). Scanned PDFs (MI_001,
MI_003) have no text layer: run `ocr` first; the text goes to data/interim/ocr/<doc_id>/.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfpl.rag.mufpp_extract import (  # noqa: E402
    VERDICTS,
    check_rows,
    correction_rates,
    load_page_texts,
)

MANIFEST = ROOT / "data" / "raw" / "docs" / "corpus_manifest.csv"
OCR_DIR = ROOT / "data" / "interim" / "ocr"
INDICATORS = ROOT / "config" / "mufpp_indicators.yaml"


def manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST, dtype=str).fillna("")


def cmd_ocr(doc_id: str, lang: str = "ita", dpi: int = 300) -> None:
    if not shutil.which("tesseract"):
        sys.exit("tesseract not found: install it (with the Italian language pack) and retry.")
    import pypdfium2 as pdfium

    row = manifest().set_index("doc_id").loc[doc_id]
    pdf = pdfium.PdfDocument(str(ROOT / row.local_path))
    out = OCR_DIR / doc_id
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(len(pdf)):
            png = Path(tmp) / f"p-{i + 1:02d}.png"
            pdf[i].render(scale=dpi / 72).to_pil().save(png)
            subprocess.run(
                ["tesseract", str(png), str(out / png.stem), "-l", lang],
                check=True,
                capture_output=True,
            )
            print(f"{doc_id} page {i + 1}/{len(pdf)}", end="\r")
    print(f"\nOCR text in {out}")


def cmd_check(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path, dtype={"page": int, "indicator_id": int}).fillna("")
    man = manifest()
    paths = dict(zip(man.doc_id, man.local_path))
    texts = {}
    for d in sorted(rows.doc_id.unique()):
        pdf = ROOT / paths.get(d, "")
        if d in paths and pdf.exists():
            texts[d] = load_page_texts(pdf, OCR_DIR / d)
        else:
            print(f"warning: {d} not on disk, its rows will fail the quote check")
    ind = yaml.safe_load(open(INDICATORS, encoding="utf-8"))["indicators"]
    checked = check_rows(rows, texts, man, {int(i["id"]) for i in ind})
    out_csv = path.with_name(path.stem + "_checked.csv")
    checked.to_csv(out_csv, index=False, encoding="utf-8")
    titles = {int(i["id"]): f"{i['category']}: {i['title']}" for i in ind}
    out_xlsx = path.with_name(path.stem + "_review.xlsx")
    # decision 40: low-confidence rows never reach the reviewer (Milano pilot: 0/6 correct)
    low = checked.confidence.str.strip().str.lower().eq("low")
    write_review_sheet(checked[~low], titles, out_xlsx)
    n, ok = len(checked), int(checked.checks_passed.sum())
    print(f"{n} rows, {ok} pass all checks, {n - ok} flagged")
    print(f"{int(low.sum())} low-confidence rows discarded, {int((~low).sum())} in review sheet")
    for r in checked[~checked.checks_passed].itertuples():
        print(f"  {r.row_id} {r.doc_id} p.{r.page}: {r.issues}")
    print(f"-> {out_csv.relative_to(ROOT)}\n-> {out_xlsx.relative_to(ROOT)}")
    return checked


def write_review_sheet(df: pd.DataFrame, titles: dict[int, str], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    yellow, red = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="F4CCCC")
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Istruzioni"
    for line in [
        "Revisione dell'estrazione MUFPP: una riga = una misura della città, "
        "con citazione e pagina.",
        "Non serve aprire il PDF: il codice ha già verificato che la citazione sia nella pagina.",
        "Per ogni riga leggi misura (E) e citazione (I) e rispondi a due domande:",
        "1) È un'azione o un impegno del Comune, e la misura dice la stessa cosa della citazione?",
        "2) La misura serve all'indicatore MUFPP indicato (titolo in D)?",
        "verdict: corretta = sì a entrambe le domande.",
        "verdict: da correggere = la misura c'è ma qualcosa è sbagliato "
        "(scrivi cosa in nota_marco).",
        "verdict: da eliminare = non è una misura della città o non riguarda l'indicatore.",
        "status (non da controllare): committed = in un documento adottato dal Comune; "
        "draft = bozza/percorso partecipativo; context = altro ente o livello.",
        "Colonna 'controlli': rosso = il controllo automatico ha trovato un problema "
        "(citazione non trovata alla pagina, numero non presente nella citazione).",
    ]:
        ws0.append([line])
    ws0.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Misure")
    cols = ["row_id", "city", "indicator_id", "indicator", "measure", "status", "doc_id", "page",
            "quote", "confidence", "note", "controlli", "verdict", "nota_marco"]  # fmt: skip
    ws.append(cols)
    for r in df.itertuples():
        ws.append([
            r.row_id, r.city, int(r.indicator_id), titles.get(int(r.indicator_id), ""),
            r.measure, r.status, r.doc_id, int(r.page), r.quote, r.confidence, r.note,
            r.issues or "ok", "", "",
        ])  # fmt: skip
    widths = {"A": 8, "B": 9, "C": 6, "D": 40, "E": 45, "F": 10, "G": 9, "H": 6, "I": 60,
              "J": 9, "K": 30, "L": 22, "M": 15, "N": 35}  # fmt: skip
    for c, w in widths.items():
        ws.column_dimensions[c].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap
        row[12].fill = yellow
        row[13].fill = yellow
        if row[11].value != "ok":
            row[11].fill = red
    dv = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"M2:M{ws.max_row}")
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def cmd_score(path: Path) -> None:
    df = pd.read_excel(path, sheet_name="Misure", dtype=str).fillna("")
    done = df.verdict.str.strip().str.lower().isin(VERDICTS).sum()
    print(f"{done}/{len(df)} rows reviewed")
    print(correction_rates(df, by="city").to_string(index=False))
    print(correction_rates(df, by="doc_id").to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ocr")
    p.add_argument("doc_id")
    p.add_argument("--lang", default="ita")
    sub.add_parser("check").add_argument("csv", type=Path)
    sub.add_parser("score").add_argument("xlsx", type=Path)
    a = ap.parse_args()
    if a.cmd == "ocr":
        cmd_ocr(a.doc_id, a.lang)
    elif a.cmd == "check":
        cmd_check(a.csv.resolve())
    else:
        cmd_score(a.xlsx.resolve())


if __name__ == "__main__":
    main()
