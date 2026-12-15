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
  answers (the parser is fixed for future runs, see "Parser fix" below).
* With 6 unanswerable items, "6/6" has a wide uncertainty; more unanswerable items are needed.

### Human grading of the 7B answers

The author graded every 7B answer (prompt v1) as correct / partially correct / wrong; grades
and notes are in `results/qwen2.5-7b_v1_human_grades.csv`.

| answerable items (n = 36) | count | share (bootstrap 95% CI) |
|---|---|---|
| correct | 14 | 0.39 (0.25–0.56) |
| partially correct | 13 | 0.36 |
| wrong | 9 | 0.25 (0.11–0.39) |
| correct or partially correct | 27 | 0.75 (0.61–0.89) |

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
  as "Non_in_corpus" that the parser did not catch. Both are parsing issues, fixed for future
  runs (see below).

Gold-set updates proposed by the author for a later version (this run is not re-scored):
Q011 (widen the expected answer), Q014 (add `TO_004:124` to `alt_sources`), Q036 (the pact was
signed on 15 and 16 October).

### Parser fix for the abstention marker (2026-12-14, applies to future runs)

`clean_model_output` in `src/pfpl/rag/generate.py` now reads the model output as follows:

* abstention only when the marker comes first, or after a short preamble with no citation
  ("Non lo so (NOT_IN_CORPUS)"); case and separators are ignored ("Non_in_corpus");
* when a real answer comes before the marker, the answer is kept and the marker plus anything
  after it (often a note on an unused passage, with its citation) is removed; the eval output
  gets a `stray_marker` column so this stays visible.

Checked offline on the 44 saved 7B answers (no model rerun): 11 answers lose a stray marker
(10 bare trailing markers plus Q015, where the marker is followed by a note citing TO_004
p.101) and 12 outputs are read as abstentions (the 8 unanswerable items, Q030, Q031, Q033 and
now Q019). On a rerun, wrong abstentions for the 7B with prompt v1 would therefore read 4/36
instead of 3/36, and citation precision may change slightly because citations written after
the marker are no longer counted. The numbers above are left as they were measured.
The prompt was not changed: prompt v1 asks the model to say what is missing, which is the
likely cause of the trailing marker.

## Gold-set changes

The tables above were scored on gold set **v1.0** and are not re-scored. Changes since then
are logged here and in the `notes` column of `rag_eval_set.csv`.

| version | date | qid | change | reason |
|---|---|---|---|---|
| v1.1 | 2026-12-14 | Q011 | expected answer widened with the RePoPP project at Porta Palazzo (same facts as the Q012 gold); `TO_004:151;TO_004:152` added to `alt_sources` | author's grading of the 7B run ("allargare la risposta attesa") |
| v1.1 | 2026-12-14 | Q014 | `TO_004:124` added to `alt_sources` | the 7B cited it; the author judged it a valid different source (17 local organisations with the City and Torino Solidale) |
| v1.1 | 2026-12-14 | Q036 | expected answer now "15 e 16 ottobre 2015"; `RM_001:4` (page with both days) added to `alt_sources` | author's note: the pact was signed on 15 and 16 October |

Effect on metrics: Q014's new alt source makes the 7B "right page cited" count 25/36 instead
of 24/36 when re-scored, and Q036's new alt source RM_001:4 (also cited by the 7B) may add
one more; Q011's alt sources can add retrieval and citation hits on TO_004.
Items edited after seeing model outputs are a mild source of bias in favour of later runs;
report v1.0 and v1.1 numbers separately.

## Retrieval comparison with rerankers (2026-12-15, gold set v1.1)

`python scripts/eval_rag.py --retrieval-only` on the author's laptop (CPU only). Retrieval
only, 36 answerable items; page-level match with ±1 page tolerance.

| configuration | right page in top 5 | top 10 | first rank | MRR@10 | s/question |
|---|---|---|---|---|---|
| BM25 | 23 (0.64) | 28 (0.78) | 14 | 0.50 | <0.01 |
| dense (e5-small) | 27 (0.75) | 31 (0.86) | 18 | 0.63 | 0.02 |
| hybrid, no city routing | 28 (0.78) | 30 (0.83) | 20 | 0.66 | 0.02 |
| hybrid (previous default) | 28 (0.78) | 31 (0.86) | 21 | 0.68 | 0.02 |
| hybrid + `mmarco-mMiniLMv2-L12-H384-v1` | **31 (0.86)** | **33 (0.92)** | **25** | **0.78** | 2.7 |
| hybrid + `bge-reranker-v2-m3` | 31 (0.86) | 33 (0.92) | 21 | 0.71 | 49.6 |

* The small reranker finds the gold page in the top 5 for Q002, Q003 and Q031 where the
  hybrid did not, and loses none (exact sign test p = 0.25: consistent, not conclusive with
  n = 36). Q034 moves to first rank. In the top 10 it gains Q003, Q019, Q031 and loses Q030.
* The large reranker reaches the same top-5/top-10 coverage but puts the gold page first less
  often, loses Q013 and is 18 times slower.
* Q019 (Bari) now enters the top 10 at rank 7, but the LLM reads only 6 passages. Q032 and
  Q035 are missed by every configuration.
* The author chose the small reranker, now on by default (`config/rag.yaml`). Both models and
  their settings were fixed before this run; the choice itself was made on these items, so
  its numbers are slightly optimistic.
* The hybrid numbers here (gold v1.1) differ from the v1.0 baseline above (Recall@5 0.72) only
  because of the gold-set changes listed in "Gold-set changes".


## 7B with prompt v3, answer checks and reranker (2026-12-15, gold set v1.1)

Run: `qwen2.5:7b-instruct`, prompt v3 (one fact per line, each with a citation), answer checks
on (lines without a valid citation, or with numbers not in the cited passage, are dropped),
reranker `mmarco-mMiniLMv2-L12`, 6 passages to the model, CPU only (median 98 s per question).

The first scoring of this run was wrong because of a bug in the checks: the model wrote
citations as `(2)`, `([1], [3])` or `(passaggio 3)`, which were not recognised, so 28 of 36
answers were emptied. The checks were fixed (PR 23) and re-applied to the saved model output
with `scripts/recheck_answers.py`; the model was not run again.

Automatic metrics after the re-check (36 answerable, 8 unanswerable):

| metric | 7B v1 (14 Dec, gold v1.0) | 7B v3 + checks + reranker |
|---|---|---|
| right page cited | 24/36 | 26/36 |
| citation precision | 0.65 | 0.63 |
| all numbers right | 5/19 | 6/20 |
| false abstentions | 3/36 | 3/36 (4/36 before PR 26) |
| unanswerable refused | 8/8 | 8/8 |

Human grading by the author, same rubric as for v1
(`results/qwen2.5-7b_v3_checked_rerank_human_grades.csv`):

| answerable items (n = 36) | 7B v1 | 7B v3 + checks |
|---|---|---|
| correct | 14 | 13 |
| partially correct | 13 | 14 |
| wrong | 9 | 9 |

Grades after the second checks fix (PR 26, re-checked the same day): Q009 partially correct, Q019
still wrong (now an off-topic answer instead of a refusal). Item by item, 9 answers got better
and 9 got worse, so overall there is no measurable gain.
Better: Q003, Q005, Q017, Q024, Q025, Q026 (to correct), Q018, Q031, Q034 (to partial). Worse:
Q001, Q015 (to wrong), Q009, Q010, Q013, Q014, Q023, Q027, Q029. Of the 5 wrong refusals or
emptied answers in the first re-check:

* Q009: bug in the checks. The sentence splitter broke the line at the abbreviation "mecc."
  and dropped the first half. The original line would have been partially correct.
* Q019: the model wrote citations as a bare trailing number (`... food security) 3`), which
  the checks do not accept.
* Q001: the model cited the wrong passage for the date (passage [3] instead of [1]); the check
  dropped the line as designed.
* Q015: the model gave a list without any citation; the check dropped it as designed.
* Q033: the model itself answered NOT_IN_CORPUS.

Wrong answers the checks cannot catch remain: Q016 says "Sì, Bari ha..." citing the
metropolitan-level act, Q035 mixes documents. Some answers are hard to read (bare repeated
dates in Q036). The comparison with v1 is indicative: v1 was graded against gold set v1.0.

### Where the 23 non-correct 7B v3 answers go wrong

Each of the 23 answers graded partially correct or wrong (before the PR 26 re-check; Q009 now
counts under generation) was traced back to the passages the model saw
(the first 6 of the ranked list) and to the gold pages (±1 page, as in the metrics). Details per
item are in `results/qwen2.5-7b_v3_error_diagnosis.csv`.

| stage | items | what happened |
|---|---|---|
| answer generation | 13 | the deciding passage was given to the model, which ignored it, misread it or answered only part (Q001, Q009, Q010, Q011, Q013, Q014, Q015, Q016, Q018, Q023, Q033, Q034, Q036) |
| retrieval | 9 | the needed passage, or the one for one city or one part, was not among the 6 given (Q004, Q006, Q019, Q027, Q028, Q029, Q031, Q032, Q035) |
| gold set | 1 | Q030: the answer "35%" is a real figure on MI_004 p.63 (organic share of menu items), not the 51% of purchases in the gold set |

What follows from it:

* The largest group is the model, not the search: in 13 of 23 cases the right text was in front
  of it. Typical patterns are generic lines instead of the named project (Q013 TOCC, Q014 Banco
  Alimentare), preferring one document over another given one (Q018, Q023), all-or-nothing
  refusals when only half the answer is available (Q033), and the Comune / Città Metropolitana
  confusion (Q016). These are the cases a stronger model should fix; the Claude run will show it.
* Retrieval misses fall into three kinds: a cut-off just below 6 (Q019 at rank 7, the TARI part
  of Q004 at ranks 8-9), comparison or mapping questions where one city gets no passage (Q027,
  Q028, Q029, Q031), and pages never retrieved (Q006, Q032, Q035).
* Candidate changes, not yet tested: give the model 8 passages instead of 6 (Q019, Q004; cost:
  longer prompts, slower on CPU); for comparison questions, reserve passages per named city and,
  when no city is named, per city of the corpus (Q028; the "all cities" rule was mixed in the
  BM25-only test); review Q030 in the gold set.
* Limits: the trace is at page level (the model sees chunks, and a page may have several);
  ranks are those saved with the run (top 10 after reranking).
