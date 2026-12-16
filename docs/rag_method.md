# Food-policy RAG and MUFPP matrix – method, metrics, limits

## Corpus

`data/raw/docs/corpus_manifest.csv` lists 30 public documents (official sites first):

| city | n | main documents |
|---|---|---|
| Milano | 10 | Delibera CC 25/2015, *Linee di indirizzo della Food Policy 2015-2020*, DGC 1041/2016 (operational tools), food system report, food-aid hub guidelines, Milano Ristorazione, circular economy/food waste reports, 2025 overview (EN) |
| Torino | 4 | *Guida per una Politica del cibo* (Giunta, Dec 2023), 2016 Statute amendment on the right to food, Food Metrics Report 2023, Atlante del Cibo IV report |
| Bari | 6 | *Bozza piano programmatico* for the Comune's food policy (2025 participatory process, **draft**), assembly report, baseline "scenario zero", Città Metropolitana food policy (2023, metropolitan level), Giunta press release (Jan 2025), Municipio 2 act on "Qui pane pagato" (2016) |
| Roma | 6 | Deliberazioni Assemblea Capitolina 38/2021 and 68/2023, *Una Food Policy per Roma*, Consiglio del Cibo 2024 proposals and food-poverty note, the Consiglio del cibo web page |
| MUFPP | 4 | Pact + Framework for Action (EN, IT), FAO MUFPP Monitoring Framework (2019) and handbook (2021) |

The corpus is **unbalanced** (Milano 10 docs, Torino 4) and documents differ in kind (adopted
acts, drafts, research reports, slides). Answers and the matrix reflect *what the documents
say*, not what each city actually does. `doc_type` and `notes` in the manifest flag drafts,
metropolitan-level documents and non-municipal issuers; keep this in mind when comparing cities.

`scripts/download_policy_docs.py` stores files under `data/raw/docs/<city>/`, and writes
sha256, size, page count, retrieval time and status back to the manifest (reproducibility:
anyone can re-download and compare hashes). Web pages change: `retrieved_at` matters.

## Pipeline

1. **Extraction** – `pypdf` page by page (1-based PDF page = citation page); HTML main content
   via the standard library parser. `corpus_qa.csv` reports words and empty pages per document:
   a high `empty_share` means scanned/image pages that are **not indexed** (no OCR in v1).
2. **Chunking** – 180 words, 40 overlap, never across pages, so `[doc_id p.N]` always points
   to one physical page. Each passage is prefixed with `[city | title]` before indexing.
3. **Retrieval** – hybrid: BM25 (accent-free tokens, Italian/English stopwords, light
   stemming) + dense `intfloat/multilingual-e5-small` (local, CPU, IT+EN), fused with
   Reciprocal Rank Fusion (k = 60).
   *City routing*: cities named in the question restrict the search; with several cities,
   results are interleaved city by city so each one is represented. MUFPP documents are added
   when the question mentions the Pact.
   *Reranking (optional, `retrieval.reranker`)*: a multilingual cross-encoder re-scores the
   best 30 fused candidates (per city for comparisons) and keeps the best `top_k`. Two models
   are compared before one is switched on: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
   (118M parameters, ~0.5 GB, fast on CPU) and `BAAI/bge-reranker-v2-m3` (568M, ~2.3 GB,
   slower). A reranker only reorders what BM25 or the embeddings already found: it cannot fix
   a gold page that is missing from the 30 candidates.
4. **Generation** – backends:
   * `extractive` (default, no LLM): top sentences of the best passages, each cited. Cannot
     hallucinate, but does not synthesise; abstains under a dense-similarity threshold.
   * `ollama`: local LLM (default `qwen2.5:7b-instruct`) with numbered passages; every sentence
     must cite `[n]`, mapped back to `doc_id p.N`; citations to non-existent passages are
     dropped and counted; `NOT_IN_CORPUS` when the passages are insufficient. The output counts
     as an abstention only when the marker comes first; a marker appended after a real answer
     is removed with what follows it and flagged (`stray_marker`).
   * `anthropic` (optional): a Claude model through the Anthropic API (default
     `claude-opus-5-5`, effort `medium`). Same prompts and checks; credentials only from the
     environment; the id of the model that answered is stored per item.
   * `openai_compat` (optional): any OpenAI-compatible endpoint (Mistral, Groq, Together,
     OpenAI, Hugging Face, or a local server) set by base URL, model and the name of the
     environment variable with the key.

   *Checked answers (`generation.constrained`, prompt `v3`)*: the LLM writes one fact per
   line, each ending with its passage number. Code then drops every line that has no valid
   citation, or that contains a number absent from the cited passages (and from the
   question); dropped lines are kept in `items.csv` (`dropped`). For comparison questions, a
   named city that no kept line covers gets an explicit line saying the retrieved passages do
   not contain the information. If no line survives, the answer is an abstention
   (`no_supported_claim`). The check cannot see a wrong fact without numbers, nor a right
   number attached to the wrong thing (e.g. indicator 17 vs 18 when both are on the page).

   *Cost cap (API backends)*: before each request the worst case (exact prompt tokens plus
   `api_max_output_tokens`, thinking included) is added to what has been spent; if it would
   pass `generation.max_cost_usd`, the request is not sent and the run stops, marked as
   incomplete in the report. `eval_rag.py --estimate-cost` previews the cost without sending
   anything.
5. **Scope guard** – questions naming a place outside the corpus (e.g. Palermo, Napoli) and no
   corpus city are refused before retrieval. It is a rule, so its abstentions are reported
   separately from the model's.

## Evaluation (`scripts/eval_rag.py`)

Gold answers come **only from corpus passages** (decision 8). `scripts/find_evidence.py`
helps by listing candidate pages with BM25 only plus regex search: a different method from
the hybrid retriever, to limit the bias of building the gold set with the system under test.
Reviewers should still read around the candidates, not just accept them.

| aspect | metric | notes |
|---|---|---|
| retrieval | Recall@1/3/5/10, MRR@10, doc-level Recall@5 | page match with ±1 tolerance; `alt_sources` accepted |
| retrieval ablation | the same for bm25 / dense / hybrid × city routing / each reranker | `--ablation`, or `--retrieval-only` (no answers, adds per-item ranks and an exact sign test for each reranker vs hybrid) |
| citations | precision (share of citations on a gold page), recall (gold page cited) | precision is a lower bound: a valid non-gold page counts as wrong |
| answers | token F1 and number match vs the gold answer (proxies) + `human_correct` column for manual grading | LLM-judge not used in v1 |
| answer checks | lines dropped by the checks, comparison items with a missing city | LLM backends with `constrained: true` |
| reproducibility | model id that answered (API), Ollama model digest, sha256 of the eval file, API cost | in `meta.json` and `report.md` |
| abstention | abstention rate on unanswerable items (target ≥ 0.8), false-abstention on answerable ones | by `unanswerable_reason`, scope guard shown apart |
| uncertainty | bootstrap 95% CI for every mean; breakdowns by city, MUFPP category, question type with n | |

`--calibrate` suggests the extractive abstention threshold that maximises balanced accuracy
between answerable and unanswerable items. It is tuned on the evaluation set itself, so it is
optimistic: freeze ~30% of the items as held-out before tuning anything.

## MUFPP indicator matrix (`scripts/build_mufpp_matrix.py`)

Screening only. The published matrix comes from measure extraction: see
[`mufpp_extraction.md`](mufpp_extraction.md).

`config/mufpp_indicators.yaml` holds the 44 indicators of the MUFPP Monitoring Framework,
with verbatim titles from the official MUFPP site and the recommended actions they belong to.
The `search_it` field adds Italian search terms written for this project (not official text).

For each city × indicator the script retrieves the 3 best passages *from that city's documents
only* and labels the cell `evidence` / `weak` / `none` from the best dense similarity
(provisional thresholds in `config/rag.yaml`). Every cell keeps citations and a snippet.

This is a **screening** tool:
* similarity measures topical closeness, not whether a policy exists, is adopted or funded;
  a passage *discussing* food deserts is not *a measure* of food deserts;
* quantitative indicators (e.g. % food-insecure households) are rarely in policy documents:
  `none` often means "not in these documents", not "the city does not do it";
* a richer corpus (Milano) gets more `evidence` cells mechanically.

Validation: fill `status_human` (yes / partial / no) for a sample by reading the cited page,
then `--score-human` reports accuracy, Cohen's kappa, precision/recall of `evidence`, and a
suggested threshold. Publish only reviewed cells; report the agreement figures with them.
With `--no-dense` (BM25 only) labels are lexical and only `weak`/`none`: not meaningful.

## Known limits and risks

* **Scanned PDFs** are not OCR-ed: check `corpus_qa.csv` (`empty_share`). MI_001 and MI_003
  (Milan's two resolutions) are scans, so the index misses them; `scripts/mufpp_extraction.py ocr`
  produces their text for the MUFPP extraction.
* **Drafts vs adopted acts**: Bari's municipal document is a 2025 draft; the Città Metropolitana
  food policy is a different administrative level. Answers must say so (the doc title is in
  every citation).
* **Stale URLs**: municipal portals move documents (Milano's old food-policy pages now 404).
  The manifest keeps `landing_page` to find them again; hashes detect silent changes.
* **API backends** send the question and the retrieved passages (public documents only) to
  an external provider; they take no fixed seed, so two runs can differ. Results always name
  the exact model and date.
* **Small eval set** (44 items): ±15 pp CIs; per-city cells with n < 8 are anecdotal.
* **Language**: corpus mostly Italian, MUFPP texts English; e5 is multilingual but
  cross-lingual matches are weaker than same-language ones.
* **Licences**: municipal acts are public; FAO documents are CC BY-NC-SA 3.0 IGO. The PDFs are
  not redistributed in the repository, only their URLs and hashes.
* **Domain warning**: `foodpolicymilano.org` (seen in search results) no longer belongs to the
  Comune di Milano and serves unrelated content: do not use it as a source.
