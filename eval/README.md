# RAG evaluation set

`rag_eval_set.template.csv` – 44 questions (36 answerable, 8 unanswerable) covering
Milano, Torino, Bari, Roma and the MUFPP framework across all 6 MUFPP categories.
Questions are drafted; **answers, pages and passages must be filled from the corpus**,
never from memory. Copy to `rag_eval_set.csv` and fill it in.

## Columns

| column | meaning |
|---|---|
| `qid` | stable id `Q001…` – never renumber |
| `city` | `Milano`, `Torino`, `Bari`, `Roma`, `MUFPP`; `;`-separated for comparisons |
| `mufpp_category` | one of the 6 MUFPP categories |
| `question_type` | `factual`, `list`, `numeric`, `comparison`, `multi_hop`, `indicator_mapping`, `unanswerable` |
| `expected_answer` | short gold answer written **only** from `source_passage`; `NOT_IN_CORPUS` for unanswerable |
| `answerable` | `true` / `false` |
| `unanswerable_reason` | `out_of_corpus_city`, `out_of_time`, `false_premise`, `too_specific` |
| `source_doc_id` | `doc_id` from `data/raw/docs/corpus_manifest.csv` |
| `source_page` | 1-based PDF page (use `;` for several) |
| `source_passage` | verbatim quote, ≤ 60 words |
| `alt_sources` | other `doc_id:page` that also support the answer (avoid penalising valid citations) |
| `difficulty` | `easy` / `medium` / `hard` |
| `reviewed` | `true` once a second pass checked answer ↔ passage |

## Workflow
1. Download the corpus (`scripts/download_policy_docs.py`) and build the index
   (`scripts/build_rag_index.py`). `doc_id`s are in `data/raw/docs/corpus_manifest.csv`.
   `scripts/find_evidence.py` lists candidate pages per question (BM25 + `--grep` regex);
   open the PDF page and copy the passage yourself.
2. Fill answerable rows; for each unanswerable row search the corpus (keyword + semantic) to confirm absence – if found, move it to answerable.
3. `python scripts/validate.py eval eval/rag_eval_set.csv --strict` and
   `python scripts/validate.py manifest data/raw/docs/corpus_manifest.csv --eval-set eval/rag_eval_set.csv` must pass.
   Saving from Excel with `;` separators is fine: the scripts read both.
4. Freeze: tag the commit; do not tune the RAG on this set (keep ~30% as a held-out split if you iterate prompts).

## Metrics (`scripts/eval_rag.py`, details in `docs/rag_method.md`)
| aspect | metric |
|---|---|
| retrieval | Recall@k and MRR on `source_doc_id`+`source_page` (page-level match, ±1 page tolerance) |
| answer | correctness judged against `expected_answer` (exact/numeric match where possible, LLM-judge + 20% human spot-check otherwise) |
| citations | citation precision (cited passage supports the claim) and citation recall (gold source cited) |
| abstention | on unanswerable items: abstention rate (target ≥ 0.8); on answerable: false-abstention rate |
| report | all metrics by city, MUFPP category and question type, with n per cell |

**Limits:** 44 items give wide confidence intervals (±~15 pp on a proportion); report
bootstrap 95% CIs and avoid conclusions on per-city cells with n < 8.
