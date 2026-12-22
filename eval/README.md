# RAG evaluation

`rag_eval_set.csv`: 44 questions on Milano, Torino, Bari, Roma and the MUFPP framework, all six
MUFPP areas. 36 have an answer in the corpus, 8 do not (other city, other year, false premise,
too specific). Questions and gold answers were drafted with Claude from the corpus and reviewed
item by item by the author; every gold answer is written from a quoted passage, never from
memory. Current version: gold set v1.1 (changes below). Method: [`docs/rag_method.md`](../docs/rag_method.md).

## Results with the current default

Default (`config/rag.yaml`): hybrid retrieval (BM25 + `multilingual-e5-small`, RRF, city
routing), the `mmarco-mMiniLMv2-L12-H384-v1` reranker and, since 2026-12-22, one passage per
MUFPP indicator and 8 passages (not 6) to the answer generator; extractive answers, a local LLM
optional. All runs on the author's laptop (Intel i5-1135G7, 16 GB RAM, no GPU).

**Retrieval** (`python scripts/eval_rag.py --retrieval-only`, 36 answerable items, gold v1.1,
page-level match ±1 page, 2026-12-15):

| configuration | right page in top 5 | top 10 | first rank | MRR@10 | s/question |
|---|---|---|---|---|---|
| BM25 | 23 (0.64) | 28 (0.78) | 14 | 0.50 | <0.01 |
| dense (e5-small) | 27 (0.75) | 31 (0.86) | 18 | 0.63 | 0.02 |
| hybrid, no city routing | 28 (0.78) | 30 (0.83) | 20 | 0.66 | 0.02 |
| hybrid | 28 (0.78) | 31 (0.86) | 21 | 0.68 | 0.02 |
| **hybrid + mmarco reranker (chosen)** | **31 (0.86)** | **33 (0.92)** | **25** | **0.78** | 2.7 |
| hybrid + `bge-reranker-v2-m3` | 31 (0.86) | 33 (0.92) | 21 | 0.71 | 49.6 |

The small reranker gains Q002, Q003 and Q031 in the top 5 and loses none (sign test p = 0.25:
consistent, not conclusive with n = 36). The large one reaches the same coverage, ranks the
gold page first less often, loses Q013 and is 18 times slower. The small one is the default.
With the exact page only (no ±1 tolerance) the default still finds the gold page in the top 5
for 31 of 36 (recomputed from the saved run on 2026-12-21).
Both models were fixed before the run, but the choice was made on these items, so its numbers
are slightly optimistic.

**Indicator cards and 8 passages** (2026-12-22, same 36 items and match rule, reranker on).
The baseline was recomputed because document BA_007 joined the index on 2026-12-16, after the
table above; with it Q019 dropped out of the top 10 (it was at rank 7).

| index | first rank | top 5 | in the 6 passages given before | in the 8 given now | MRR@10 | indicator page in the top 5 (4 indicator questions) |
|---|---|---|---|---|---|---|
| without cards | 25 | 31 | 31 | 32 | 0.78 | 2 of 4 |
| **with cards (default)** | **26** | **32** | **32** | **33** | **0.81** | **4 of 4** |

The cards bring in the page of indicators 44 (Q032) and 36 (Q033), absent from the top 10
before; no question loses its first right page. The city figures that Q031 and Q032 also ask
for are still not retrieved, and in Q034 a secondary Milano source leaves the top 10. The gain
in the top 5 is one question, on items used to find the problem: a fix of a known defect, not
proof of a general improvement. Not adopted: routing "which cities..." questions to every city
(`all_cities_patterns_proposed`), which changed three questions, recovered no missing page and
moved one right page down (rank 1 to 5; measured without the cards). Ranks:
[`results/retrieval_indicator_cards.csv`](results/retrieval_indicator_cards.csv).

The 7B answered only the 4 indicator questions again (2026-12-22, compared with the gold
answers, not graded by the author): Q033 now answers instead of refusing (it leaves out the
number 36), Q034 also names the FIES scale, Q032 is unchanged, and Q031 adds a false line (that
the corpus does not list the cities). In Q031 6 of the 8 passages come from one framework page:
a limit of passages per page is still to be tested.

**Keyword search in the dashboard** (`python scripts/build_search_index.py --eval`,
same 36 items and match rule, 2026-12-21): the tab "Search the policy documents" runs BM25 in
the visitor's browser, with a light stem (final vowel dropped), common question words removed
from the query and the same city routing, but no embedding model and no reranker. Right page in
the top 5 for 25 of 36 (top 1: 17, top 3: 22, top 10: 29), against 28 for the hybrid and 31 with
the reranker (before the indicator cards). Snowball Italian stemming scored one more item in the top 5 (26), within noise,
but it merged words such as "ristorazione" and "ristoranti", and the author found its first
results off topic, so it was replaced. A test checks that the page's JavaScript returns the
same passages as the Python code that was scored. BM25 settings are the textbook ones (k1 1.2, b 0.75), not tuned
on these items. Per item: [`results/browser_search_retrieval.csv`](results/browser_search_retrieval.csv).

**Answers by a local LLM** (`qwen2.5:7b-instruct` via Ollama), graded by hand by the author:
correct = everything expected, any extra true; partial = a part missing or an unsourced
extra; wrong = false, off-topic, wrong number or a refusal where an answer exists.

| 36 answerable items | prompt v1, hybrid (gold v1.0) | prompt v3 + answer checks + reranker (gold v1.1) |
|---|---|---|
| correct | 14 | 13 |
| partially correct | 13 | 14 |
| wrong | 9 | 9 |
| right page cited (automatic) | 24 | 26 |
| refusals on answerable items | 3 | 3 |
| **8 unanswerable items refused** | **8/8** | **8/8** |
| of which by the model (the other 2 by the out-of-scope city rule) | 6/6 | 6/6 |
| median seconds per question | 106 | 98 |

Grades: [`results/qwen2.5-7b_v1_human_grades.csv`](results/qwen2.5-7b_v1_human_grades.csv),
[`results/qwen2.5-7b_v3_checked_rerank_human_grades.csv`](results/qwen2.5-7b_v3_checked_rerank_human_grades.csv).
Prompt v3 asks for one fact per line with a citation; the checks drop lines without a valid
citation or with numbers absent from the cited passage. Item by item 9 answers got better and 9
worse, so there is no measurable gain. About 1 answer in 4 is wrong, which is why the default
stays extractive (it quotes passages, it does not write).

## Where the wrong and partial answers come from

The 23 non-correct v3 answers, traced to the 6 passages the model saw and to the gold pages
([`results/qwen2.5-7b_v3_error_diagnosis.csv`](results/qwen2.5-7b_v3_error_diagnosis.csv)):

| stage | items | what happened |
|---|---|---|
| answer generation | 13 | the deciding passage was given to the model, which ignored it, misread it or answered only part (Q001, Q009, Q010, Q011, Q013, Q014, Q015, Q016, Q018, Q023, Q033, Q034, Q036) |
| retrieval | 9 | the passage needed, or the one for one city or part, was not among the 6 (Q004, Q006, Q019, Q027, Q028, Q029, Q031, Q032, Q035) |
| gold set | 1 | Q030: "35%" is a real figure on MI_004 p.63 (organic share of menu items), not the gold 51% of purchases |

- Model errors: generic lines instead of the named project (Q013 TOCC, Q014 Banco Alimentare),
  one document preferred over another it was given (Q018, Q023), refusing when only half the
  answer is there (Q033), Comune and Città Metropolitana confused (Q016: "Sì, Bari ha..." citing
  the metropolitan act). The checks cannot catch these.
- Retrieval misses: a cut-off just below 6 (Q019 at rank 7, the TARI part of Q004 at 8-9);
  comparison questions where one city gets no passage (Q027, Q028, Q029, Q031); pages never
  retrieved (Q006, Q032, Q035).
- Tested since (2026-12-22, retrieval only): 8 passages instead of 6, and indicator cards (above).
  The 7B answers have not been graded again. Not tested: passages reserved per city for
  comparison questions.

## Gold-set changes

| version | date | qid | change | reason |
|---|---|---|---|---|
| v1.1 | 2026-12-14 | Q011 | expected answer widened with the RePoPP project at Porta Palazzo; `TO_004:151;TO_004:152` added to `alt_sources` | author's grading of the 7B v1 run |
| v1.1 | 2026-12-14 | Q014 | `TO_004:124` added to `alt_sources` | the 7B cited it; the author judged it a valid source |
| v1.1 | 2026-12-14 | Q036 | expected answer "15 e 16 ottobre 2015"; `RM_001:4` added to `alt_sources` | the pact was signed over two days |

Items edited after seeing model outputs slightly favour later runs, so v1.0 and v1.1 results
are kept apart. Q030 (above) is still to be reviewed.

## Earlier runs, kept for the record

- **Extractive baseline, hybrid without reranker, gold v1.0**: right page in the top 5 26/36
  (95% CI 0.58–0.86), top 10 30/36, right page cited 25/36, all gold numbers in the answer 4/22,
  unanswerable refused 2/8 (both by the out-of-scope city rule, none by the system itself).
- **qwen2.5 3B**: right page cited 18/36 and 14 refusals on answerable items with prompt v1;
  with a stricter prompt (v2) it refused 30 of 36. Too small for this task.
- **Parser fix (PR 12)**: the 7B often wrote a stray `NOT_IN_CORPUS` after a real answer (11
  answers). An answer now counts as a refusal only when the marker comes first. **PR 23/26**
  fixed citation formats the checks did not read (`(2)`, `([1], [3])`, `(passaggio 3)`) and a
  sentence split at "mecc." (Q009); the saved outputs were re-checked with
  `scripts/recheck_answers.py`, without rerunning the model.

## Columns of `rag_eval_set.csv`

| column | meaning |
|---|---|
| `qid` | stable id `Q001…`, never renumbered |
| `city` | `Milano`, `Torino`, `Bari`, `Roma`, `MUFPP`; `;`-separated for comparisons |
| `mufpp_category` | one of the 6 MUFPP areas |
| `question_type` | `factual`, `list`, `numeric`, `comparison`, `multi_hop`, `indicator_mapping`, `unanswerable` |
| `expected_answer` | gold answer written only from `source_passage`; `NOT_IN_CORPUS` if unanswerable |
| `answerable`, `unanswerable_reason` | `true`/`false`; `out_of_corpus_city`, `out_of_time`, `false_premise`, `too_specific` |
| `source_doc_id`, `source_page` | `doc_id` from the corpus manifest, 1-based PDF page (`;` for several) |
| `source_passage` | verbatim quote, ≤ 60 words |
| `alt_sources` | other `doc_id:page` that also support the answer |
| `difficulty`, `reviewed`, `notes` | `easy`/`medium`/`hard`; `true` once checked; changes per item |

New items: `scripts/find_evidence.py` lists candidate pages (BM25 + `--grep`); copy the passage
from the PDF page; then `python scripts/validate.py eval eval/rag_eval_set.csv --strict`.
`dev_questions.txt` holds a few questions used only to word prompts, never scored.

## Limits

- 44 items: 95% intervals are about ±15 points; per-city cells with fewer than 8 items are
  anecdotes. Only 8 unanswerable items.
- No held-out split: the reranker was chosen on these items, and three gold items were changed
  after seeing model answers.
- One grader (the author); the v1 and v3 grades use the same rubric but different gold versions.
- The diagnosis is at page level, while the model reads chunks.
