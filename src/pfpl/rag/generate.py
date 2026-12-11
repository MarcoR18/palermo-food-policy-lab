"""Answer generation with page-level citations and explicit abstention.

Backends
--------
* ``extractive`` (default, no LLM): picks the sentences of the retrieved passages that best
  match the question and cites each one. Answers are verbatim, so they cannot hallucinate,
  but they are not synthesised. Abstains when the best dense similarity is below a threshold.
* ``ollama``: a local LLM (e.g. ``qwen2.5:7b-instruct``) served by Ollama on the user's
  machine. The prompt forces numbered citations [1], [2]... that are mapped back to
  ``doc_id p.N``; the model must answer ``NOT_IN_CORPUS`` when the passages do not contain
  the answer. Citations to passage numbers that were not provided are dropped and counted.

Every answer also goes through the scope guard (questions about places outside the corpus).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import requests

from pfpl.rag.retrieval import Hit, QueryInfo
from pfpl.rag.text import tokenize

NOT_IN_CORPUS = "NOT_IN_CORPUS"


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)  # "doc_id p.N"
    abstained: bool = False
    abstain_reason: str = ""  # scope_guard / low_score / model
    hits: list[Hit] = field(default_factory=list)
    invalid_citations: int = 0
    backend: str = ""

    def render(self) -> str:
        lines = [self.answer]
        if self.citations:
            lines.append("\nFonti: " + "; ".join(dict.fromkeys(self.citations)))
        return "\n".join(lines)


NO_BREAK = re.compile(
    r"(?:^|[\s(])(?:nn?|artt?|co|lett|pagg?|pp?|ss|prot|reg|dott|avv|ing|sig|cfr|d\.?\s?lgs|"
    r"[A-Z]|\d{1,2})\.$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.;:!?])\s+(?=[A-ZÀ-Ú0-9«\"(])|\n+", text)
    parts: list[str] = []
    for p in raw:  # do not break after "n.", "art.", "D.Lgs." or a list number such as "1."
        if parts and NO_BREAK.search(parts[-1]):
            parts[-1] += " " + p
        else:
            parts.append(p)
    return [p.strip() for p in parts if len(p.split()) >= 5]


def extractive_answer(
    question: str, hits: list[Hit], max_sentences: int = 3, abstain_min_dense: float = 0.80
) -> Answer:
    best_dense = max((h.dense for h in hits if not math.isnan(h.dense)), default=float("nan"))
    if not hits or (not math.isnan(best_dense) and best_dense < abstain_min_dense):
        return Answer(
            question,
            NOT_IN_CORPUS,
            abstained=True,
            abstain_reason="low_score",
            hits=hits,
            backend="extractive",
        )
    q = set(tokenize(question))
    scored = []
    for rank, h in enumerate(hits[:5]):
        for s in split_sentences(h.chunk.text):
            overlap = len(q & set(tokenize(s)))
            if overlap:
                scored.append((overlap / (1 + 0.15 * rank), rank, s, h))
    if not scored:
        return Answer(
            question,
            NOT_IN_CORPUS,
            abstained=True,
            abstain_reason="low_score",
            hits=hits,
            backend="extractive",
        )
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = scored[:max_sentences]
    text = " ".join(f"{s} [{h.cite}]" for _, _, s, h in chosen)
    return Answer(question, text, [h.cite for *_, h in chosen], hits=hits, backend="extractive")


PROMPT = """Sei un assistente che analizza documenti pubblici di food policy urbane.
Rispondi alla DOMANDA usando SOLO i PASSAGGI numerati qui sotto.
Regole:
- Ogni frase della risposta deve terminare con la citazione del passaggio usato, nel formato [n].
- Non usare conoscenze esterne. Non inventare numeri, date, nomi o delibere.
- Se i passaggi non contengono la risposta, rispondi esattamente: NOT_IN_CORPUS
- Se la risposta è solo parziale, rispondi con ciò che è supportato e indica cosa manca.
- Rispondi in italiano, in modo conciso (massimo 120 parole).

PASSAGGI:
{context}

DOMANDA: {question}
RISPOSTA:"""


def build_context(hits: list[Hit], n: int) -> str:
    return "\n\n".join(
        f"[{i + 1}] ({h.chunk.city} | {h.chunk.title} | {h.cite})\n{h.chunk.text}"
        for i, h in enumerate(hits[:n])
    )


def parse_citations(text: str, hits: list[Hit], n_ctx: int) -> tuple[list[str], int]:
    cites, invalid = [], 0
    for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for num in m.group(1).split(","):
            k = int(num)
            if 1 <= k <= min(n_ctx, len(hits)):
                cites.append(hits[k - 1].cite)
            else:
                invalid += 1
    return cites, invalid


def ollama_answer(
    question: str,
    hits: list[Hit],
    url: str,
    model: str,
    temperature: float = 0.0,
    n_ctx: int = 6,
    timeout: int = 300,
) -> Answer:
    if not hits:
        return Answer(
            question, NOT_IN_CORPUS, abstained=True, abstain_reason="no_hits", backend="ollama"
        )
    prompt = PROMPT.format(context=build_context(hits, n_ctx), question=question)
    r = requests.post(
        f"{url.rstrip('/')}/api/generate",
        timeout=timeout,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192},
        },
    )
    r.raise_for_status()
    text = r.json().get("response", "").strip()
    if NOT_IN_CORPUS in text[:40]:
        return Answer(
            question,
            NOT_IN_CORPUS,
            abstained=True,
            abstain_reason="model",
            hits=hits,
            backend="ollama",
        )
    cites, invalid = parse_citations(text, hits, n_ctx)

    # replace [n] with the human-readable citation
    def sub(m):
        nums = [int(x) for x in m.group(1).split(",")]
        return (
            "[" + "; ".join(hits[k - 1].cite for k in nums if 1 <= k <= min(n_ctx, len(hits))) + "]"
        )

    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", sub, text)
    return Answer(question, text, cites, hits=hits, invalid_citations=invalid, backend="ollama")


def answer_question(
    question: str, index, cfg: dict, info: QueryInfo, backend: str | None = None
) -> Answer:
    backend = backend or cfg["generation"]["backend"]
    if info.out_of_scope and not info.cities:
        return Answer(
            question, NOT_IN_CORPUS, abstained=True, abstain_reason="scope_guard", backend=backend
        )
    r = cfg["retrieval"]
    hits = index.search_routed(
        question,
        info,
        top_k=r["top_k"],
        city_filter=r["city_filter"],
        per_city_quota=r["per_city_quota"],
        k_bm25=r["k_bm25"],
        k_dense=r["k_dense"],
        rrf_k=r["rrf_k"],
    )
    g = cfg["generation"]
    if backend == "ollama":
        a = ollama_answer(
            question,
            hits,
            g["ollama_url"],
            g["ollama_model"],
            g["temperature"],
            g["max_context_passages"],
        )
    else:
        a = extractive_answer(question, hits, abstain_min_dense=g["abstain_min_dense"])
    a.hits = hits
    return a
