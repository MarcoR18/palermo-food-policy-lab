#!/usr/bin/env python
"""Download the public food-policy documents listed in the corpus manifest.

    python scripts/download_policy_docs.py                 # all missing documents
    python scripts/download_policy_docs.py --only RM_001   # one document
    python scripts/download_policy_docs.py --force         # download again
    python scripts/download_policy_docs.py --check         # only check files already on disk

For every document the script stores the file at `local_path`, then writes back to the
manifest: sha256, bytes, pages (PDF), retrieved_at and status
(ok / failed: <reason> / not_pdf / missing). Files are git-ignored; the manifest is versioned,
so anybody can re-download the same corpus and compare hashes.

Only public documents are listed. If a site blocks the download, open `landing_page` in the
browser, save the file by hand at `local_path`, then run with --check.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "raw" / "docs" / "corpus_manifest.csv"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 pfpl-research-download",
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
    "Accept-Language": "it-IT,it;q=0.9,en;q=0.8",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pdf_pages(path: Path) -> int | None:
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def expected_kind(local_path: str) -> str:
    return "pdf" if local_path.lower().endswith(".pdf") else "html"


def fetch(url: str, dest: Path, kind: str, retries: int = 4, timeout: int = 60) -> str:
    """Download url to dest. Returns 'ok' or a failure reason."""
    last = ""
    for attempt in range(retries):
        try:
            with requests.get(
                url, headers=HEADERS, timeout=timeout, stream=True, allow_redirects=True
            ) as r:
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}"
                    if r.status_code in (403, 404, 410):
                        return f"failed: {last}"
                else:
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as f:
                        for block in r.iter_content(1 << 16):
                            f.write(block)
                    head = tmp.read_bytes()[:5]
                    if kind == "pdf" and head != b"%PDF-":
                        tmp.unlink()
                        return "not_pdf: server returned HTML or another format"
                    tmp.replace(dest)
                    return "ok"
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(2**attempt)
    return f"failed: {last}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--only", nargs="*", help="doc_id(s) to process")
    ap.add_argument("--force", action="store_true", help="download even if the file exists")
    ap.add_argument("--check", action="store_true", help="no download, only hash files on disk")
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between downloads (s)")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest, dtype=str).fillna("")
    todo = df.index if not a.only else df.index[df.doc_id.isin(a.only)]
    for i in todo:
        row = df.loc[i]
        dest = ROOT / row.local_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        kind = expected_kind(row.local_path)
        if a.check or (dest.exists() and not a.force):
            status = "ok" if dest.exists() else "missing"
        else:
            status = fetch(row.url, dest, kind)
            df.loc[i, "retrieved_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            time.sleep(a.sleep)
        if dest.exists() and status == "ok":
            df.loc[i, "sha256"] = sha256(dest)
            df.loc[i, "bytes"] = str(dest.stat().st_size)
            if kind == "pdf":
                n = pdf_pages(dest)
                df.loc[i, "pages"] = str(n) if n else ""
                if n is None:
                    status = "ok_unreadable_pdf"
            else:
                df.loc[i, "pages"] = "1"
        df.loc[i, "status"] = status
        print(
            f"{row.doc_id:<10} {status:<45} {df.loc[i, 'pages'] or '-':>4} pages  {row.title[:60]}"
        )

    df.to_csv(a.manifest, index=False)
    bad = df.loc[todo][~df.loc[todo, "status"].str.startswith("ok")]
    print(f"\n{len(todo) - len(bad)}/{len(todo)} documents ok. Manifest updated: {a.manifest}")
    if len(bad):
        print(
            "Not downloaded (open landing_page in a browser and save the file at local_path,"
            " then run again with --check):"
        )
        for _, r in bad.iterrows():
            print(f"  {r.doc_id}: {r.status}\n    {r.landing_page}\n    -> {r.local_path}")
    return 0 if bad.empty else 1


if __name__ == "__main__":
    sys.exit(main())
