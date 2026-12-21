# MUFPP extraction files

Method: [`docs/mufpp_extraction.md`](../../docs/mufpp_extraction.md). The dashboard reads only
the final file of each city, listed in [`config/matrix_reviewed.csv`](../../config/matrix_reviewed.csv).

| city | extracted | checked in code | review sheet (blank) | author's verdicts | **final** |
|---|---|---|---|---|---|
| Milano | `extraction_v0.2.csv` | `extraction_v0.2_checked.csv` | `extraction_v0.2_review.xlsx` | `extraction_v0.2_reviewed.csv` | `extraction_v0.3.csv` |
| Torino | `extraction_torino_v0.1.csv` | `extraction_torino_v0.1_checked.csv` | `extraction_torino_v0.1_review.xlsx` | `extraction_torino_v0.1_reviewed.csv` | `extraction_torino_v0.2.csv` |
| Roma | `extraction_roma_v0.1.csv` | `extraction_roma_v0.1_checked.csv` | `extraction_roma_v0.1_review.xlsx` | `extraction_roma_v0.1_reviewed.csv` | `extraction_roma_v0.2.csv` |
| Bari | `extraction_bari_v0.1.csv` | `extraction_bari_v0.1_checked.csv` | `extraction_bari_v0.1_review.xlsx` | `extraction_bari_v0.1_reviewed.csv` | `extraction_bari_v0.2.csv` |

- *extracted*: rows written by Claude, one measure per row with quote and PDF page.
- *checked in code*: same rows plus the automatic checks (`scripts/mufpp_extraction.py check`).
- *review sheet*: the sheet the author filled; the copy here is the blank one.
- *author's verdicts*: `verdict` (corretta / da correggere / da eliminare) and `nota_marco`
  for every reviewed row. The 94% accuracy (129 of 137) is computed from these four files, `high` and `medium`
  confidence rows only (Milano's 6 `low` rows were reviewed before decision 40 dropped them).
- *final*: verdicts applied (rows corrected or removed); `*_checked.csv` next to it re-runs the
  checks on the final rows.

Milano's first version (v0.1, with the `adopted`/`planned` split) is only in the git history.
