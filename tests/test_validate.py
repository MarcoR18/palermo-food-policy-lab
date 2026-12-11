from pathlib import Path

import pandas as pd

from pfpl.validate import validate_eval_set, validate_population

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "schemas" / "istat_population_by_zone.schema.json"


def test_eval_template_structure_ok():
    assert validate_eval_set(ROOT / "eval" / "rag_eval_set.template.csv") == []


def test_eval_template_not_strict_ready():
    errs = validate_eval_set(ROOT / "eval" / "rag_eval_set.template.csv", strict=True)
    assert any("source_passage missing" in e for e in errs)


def test_population_rules(tmp_path):
    tpl = pd.read_csv(ROOT / "schemas" / "istat_population_by_zone.template.csv",
                      dtype={"zone_id": str, "pro_com_t": str})
    tpl.loc[:, "pop_total"] = [100, 100]
    tpl.loc[:, ["pop_male", "pop_female"]] = [[50, 50], [40, 50]]   # 2nd row inconsistent
    p = tmp_path / "pop.csv"
    tpl.to_csv(p, index=False)
    errs = validate_population(p, SCHEMA)
    assert errs == ["male+female != total: 1 rows"]
