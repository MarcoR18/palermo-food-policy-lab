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

## Baseline results (extractive backend, hybrid retrieval, 44 items)

`rag_eval_set.csv` was drafted with Claude from the corpus and reviewed item by item by the
author. No threshold or parameter was tuned on it.

| metric | value | 95% CI |
|---|---|---|
| Recall@5 (right page in the top 5) | 26/36 (0.72) | 0.58–0.86 |
| Recall@10 | 30/36 (0.83) | 0.69–0.94 |
| Right page cited at least once | 25/36 (0.69) | 0.53–0.83 |
| All gold numbers present in the answer | 4/22 (0.18) | 0.05–0.36 |
| Abstains on unanswerable questions | 2/8 (0.25) | 0.00–0.63 |

Both abstentions come from the out-of-scope city rule, so the system does not yet recognise
on its own when the corpus lacks an answer. The extractive backend copies sentences rather
than composing answers, which explains the low number match.

## Local LLM comparison (Ollama, CPU only)

Same 44 items and the same hybrid retrieval; only the answer writer changes. Run on a laptop
with an Intel i5-1135G7, 16 GB RAM and no dedicated GPU. Abstentions on answerable items count
as misses (`scripts/compare_runs.py`).

| | extractive | qwen2.5 7B, prompt v1 | qwen2.5 3B, prompt v1 | qwen2.5 3B, prompt v2 |
|---|---|---|---|---|
| Right page cited | 25/36 | 24/36 | 18/36 | 4/36 |
| Citation precision (answered) | 0.42 | 0.65 | 0.59 | 0.67 |
| All gold numbers in the answer | 4/22 | 5/22 | 2/22 | 2/22 |
| Token F1 (answered) | 0.12 | 0.28 | 0.18 | 0.28 |
| Wrong abstention on answerable | 0/36 | 3/36 | 14/36 | 30/36 |
| Abstains on unanswerable (by the model, scope rule excluded) | 0/6 | 6/6 | 6/6 | 6/6 |
| Seconds per question (median) | <1 | 106 | 45 | 58 |

Reading:

* The 7B model keeps the retriever's citation recall, cites more precisely and is the only
  setup that both answers almost everything answerable and refuses all six unanswerable
  questions that reach it. It is the best backend here, at about 75 minutes for 44 questions.
* The 3B model is too small: with the original prompt many "answers" are only lists of
  citations; with the strict prompt (v2) it refuses almost everything.
* A first reading of the 7B answers (not yet graded item by item by the author) finds about a
  third with a real error: wrong indicator number (Q034), wrong deliberation (Q009), "yes" where
  the city only started the process (Q016), seven categories instead of six (Q035). Fluent
  answers are not necessarily correct, so `human_correct` must be graded before any claim of
  answer accuracy.
* Prompt v1 is the original one; v2 was written before the runs and checked only on
  `dev_questions.txt`. After the first v2 run, a worked example the 3B model was copying into
  its answers was removed from v2; v2 was not rerun. No prompt was tuned on eval results.
* Some 7B answers end with a stray `NOT_IN_CORPUS` after a real answer; they are scored as
  answers.
* With 6 unanswerable items, "6/6" has a wide uncertainty; more unanswerable items are needed.

### Human grading of the 7B answers

The author graded every 7B answer (prompt v1) as correct / partially correct / wrong; grades
and notes are in `results/qwen2.5-7b_v1_human_grades.csv`. Q034 is not graded yet.

| answerable items (n = 35 graded) | count | share (bootstrap 95% CI) |
|---|---|---|
| correct | 14 | 0.40 (0.26–0.57) |
| partially correct | 13 | 0.37 |
| wrong | 8 | 0.23 (0.09–0.37) |
| correct or partially correct | 27 | 0.77 (0.63–0.91) |

All 8 unanswerable items were handled correctly ("not in the documents").

What the grading shows:

* The usual partial answer is incomplete rather than false: it covers one city of two (Q028,
  Q032) or leaves out an element (Q004 TARI, Q013 TOCC, Q024 seasonality).
* Q005: the figures 16,987,305 meals and 84% are not invented. They are on MI_008 p.81, the
  third passage given to the model, which answered without citing it (a missing citation).
  It is the only answer with no citation at all.
* Q019: the refusal is a retrieval failure, not a model failure. The gold page (BA_001 p.8, or
  BA_003 p.26) is not among the top 10 passages, so the model correctly saw no answer.
* Q014: the cited page (TO_004 p.124) is a valid different source; with it, the 7B cites a
  right page for 25 of 36 items, like the extractive baseline.
* 11 answers end with a stray `NOT_IN_CORPUS` after real content; Q019 is a refusal written
  as "Non_in_corpus" that the parser did not catch. Both are parsing issues to fix.

Gold-set updates proposed by the author for a later version (this run is not re-scored):
Q011 (widen the expected answer), Q014 (add `TO_004:124` to `alt_sources`), Q036 (the pact was
signed on 15 and 16 October).
