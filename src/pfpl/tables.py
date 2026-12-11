"""CSV reading that survives Excel round-trips (Italian Excel saves `;`-separated, cp1252)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_csv_any(path: str | Path, **kw) -> pd.DataFrame:
    """Read a CSV with `,` or `;` separator, UTF-8 (with or without BOM) or Windows-1252."""
    last: Exception | None = None
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc, **kw)
        except UnicodeDecodeError as e:
            last = e
    raise last  # type: ignore[misc]
