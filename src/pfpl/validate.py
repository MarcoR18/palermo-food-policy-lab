"""Lightweight validators for the eval set and the ISTAT population table.

Two modes for the eval set:
* ``template`` - structure only (TODO placeholders allowed).
* ``strict``   - every answerable item must have answer, doc id, page and a
                 verbatim passage; every item must be reviewed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

MUFPP_CATEGORIES = {
    "Governance",
    "Sustainable diets and nutrition",
    "Social and economic equity",
    "Food production",
    "Food supply and distribution",
    "Food waste",
}
CORPUS_CITIES = {"Milano", "Torino", "Bari", "Roma"}
QUESTION_TYPES = {"factual", "list", "numeric", "comparison", "multi_hop",
                  "indicator_mapping", "unanswerable"}
UNANSWERABLE_REASONS = {"out_of_corpus_city", "out_of_time", "false_premise", "too_specific"}


def validate_eval_set(path: str | Path, strict: bool = False) -> list[str]:
    df = pd.read_csv(path, dtype=str).fillna("")
    errors: list[str] = []

    n = len(df)
    if not 30 <= n <= 50:
        errors.append(f"size {n} outside 30-50")
    if df["qid"].duplicated().any():
        errors.append(f"duplicate qid: {df.loc[df.qid.duplicated(), 'qid'].tolist()}")

    ans = df["answerable"].str.lower()
    if not ans.isin(["true", "false"]).all():
        errors.append("answerable must be true/false")
    n_un = int((ans == "false").sum())
    if not 5 <= n_un <= 10:
        errors.append(f"{n_un} unanswerable items, expected 5-10")

    bad_cat = set(df["mufpp_category"]) - MUFPP_CATEGORIES
    if bad_cat:
        errors.append(f"unknown MUFPP categories: {bad_cat}")
    bad_type = set(df["question_type"]) - QUESTION_TYPES
    if bad_type:
        errors.append(f"unknown question types: {bad_type}")

    covered = {c.strip() for cell in df.loc[ans == "true", "city"] for c in cell.split(";")}
    missing_cities = CORPUS_CITIES - covered
    if missing_cities:
        errors.append(f"no answerable question for: {missing_cities}")
    missing_cat = MUFPP_CATEGORIES - set(df.loc[ans == "true", "mufpp_category"])
    if missing_cat:
        errors.append(f"no answerable question for MUFPP categories: {missing_cat}")

    un = df[ans == "false"]
    if (un["expected_answer"] != "NOT_IN_CORPUS").any():
        errors.append("unanswerable items must have expected_answer=NOT_IN_CORPUS")
    if (~un["unanswerable_reason"].isin(UNANSWERABLE_REASONS)).any():
        errors.append("unanswerable items need a valid unanswerable_reason")

    if strict:
        a = df[ans == "true"]
        for col in ("expected_answer", "source_doc_id", "source_page", "source_passage"):
            bad = a.loc[(a[col] == "") | a[col].str.startswith("TODO"), "qid"].tolist()
            if bad:
                errors.append(f"{col} missing for {len(bad)} items, e.g. {bad[:5]}")
        long_q = a.loc[a["source_passage"].str.split().str.len() > 60, "qid"].tolist()
        if long_q:
            errors.append(f"source_passage > 60 words: {long_q}")
        if (df["reviewed"].str.lower() != "true").any():
            errors.append("not all items reviewed")
    return errors


def validate_population(csv_path: str | Path, schema_path: str | Path) -> list[str]:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path, dtype={"zone_id": str, "pro_com_t": str})
    errors: list[str] = []

    expected = [f["name"] for f in schema["fields"]]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]

    for f in schema["fields"]:
        c = f.get("constraints", {})
        col = df[f["name"]]
        if c.get("required") and col.isna().any():
            errors.append(f"{f['name']}: {int(col.isna().sum())} null values")
        if "enum" in c:
            bad = set(col.dropna()) - set(c["enum"])
            if bad:
                errors.append(f"{f['name']}: invalid values {bad}")
        if "minimum" in c and pd.api.types.is_numeric_dtype(col):
            if (col.dropna() < c["minimum"]).any():
                errors.append(f"{f['name']}: values below {c['minimum']}")

    if df.duplicated(schema["primaryKey"]).any():
        errors.append("duplicate primary key rows")

    d = df.dropna(subset=["pop_total"])

    def check(mask, msg):
        if mask.any():
            errors.append(f"{msg}: {int(mask.sum())} rows")

    check(d[["pop_male", "pop_female"]].notna().all(axis=1)
          & (d.pop_male + d.pop_female != d.pop_total), "male+female != total")
    age = ["pop_age_0_14", "pop_age_15_64", "pop_age_65_plus"]
    check(d[age].notna().all(axis=1) & (d[age].sum(axis=1) != d.pop_total), "age bands != total")
    check(d.pop_age_75_plus > d.pop_age_65_plus, "75+ > 65+")
    return errors
