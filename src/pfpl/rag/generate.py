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
* ``anthropic`` (optional): a Claude model through the Anthropic API. Same prompts and
  checks as ``ollama``; needs the ``anthropic`` package and credentials in the environment
  (``ANTHROPIC_API_KEY``), never in the repository. The exact model that answered is logged.

Constrained mode (``generation.constrained``, LLM backends): the model writes one fact per
line, each with a passage number; every line is then checked in code and dropped when it
has no valid citation or contains a number that is not in the cited passages (nor in the
question). For comparison questions, a city that no kept line covers gets an explicit
"not found in the retrieved passages" line, so a partial answer is visibly partial.

Every answer also goes through the scope guard (questions about places outside the corpus).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import requests

from pfpl.rag.pipeline import search_kwargs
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
    stray_marker: bool = False  # the model appended NOT_IN_CORPUS after a real answer
    model_id: str = ""  # model that actually answered (as reported by Ollama / the API)
    raw_output: str = ""  # model output before any post-processing
    dropped: list[str] = field(default_factory=list)  # "reason: claim" removed by the checks
    missing_cities: list[str] = field(default_factory=list)  # compared cities with no claim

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


PROMPT_V1 = """Sei un assistente che analizza documenti pubblici di food policy urbane.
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

# v2: strict abstention, written before any run on the eval set and adjusted only on
# development questions that are not in it (eval/dev_questions.txt): the question comes first
# and again at the end, the check on the specific detail asked is explicit, partial answers are
# no longer encouraged and only the passages actually used may be cited. A first version had a
# worked example ("istituito nel 2021 [3]") that the 3B model copied into answers: removed.
PROMPT_V2 = """Rispondi a una DOMANDA su documenti di food policy usando SOLO i PASSAGGI numerati.

DOMANDA: {question}

PASSAGGI:
{context}

Istruzioni:
- Se nessun passaggio dice in modo esplicito proprio ciò che la DOMANDA chiede (stessa città,
  stesso periodo, stesso dato), oppure se la DOMANDA dà per vero un fatto che i passaggi non
  confermano, scrivi soltanto: NOT_IN_CORPUS
- Altrimenti scrivi una o due frasi brevi in italiano. Riporta numeri, date e nomi esattamente
  come nei passaggi. Chiudi ogni frase con il numero tra parentesi quadre del solo passaggio
  da cui l'hai presa, nel formato [n].
- Non elencare passaggi che non hai usato e non usare conoscenze esterne.

DOMANDA: {question}
RISPOSTA:"""

# v3: constrained output, one fact per line with its passage number, checked in code
# (`constrain_output`). Written after the human grading of the 7B v1 run, whose typical
# defects were missing citations, unsourced extra sentences, restating the question and
# covering one city out of two. It was not tuned on eval items.
PROMPT_V3 = """Rispondi alla DOMANDA usando SOLO i PASSAGGI numerati, tratti da documenti \
pubblici di food policy.

DOMANDA: {question}

PASSAGGI:
{context}

Come scrivere la risposta:
- Scrivi da 1 a 5 righe. Ogni riga inizia con "- " e contiene un solo fatto preso dai passaggi.
- Ogni riga finisce con il numero del passaggio da cui hai preso il fatto, tra parentesi
  quadre. Una riga senza numero viene cancellata.
- Copia numeri, date, nomi e sigle esattamente come nel passaggio citato. Una riga con un
  numero che non compare nel passaggio citato viene cancellata.
- Rispondi a tutte le parti della domanda.{city_rule}
- Non ripetere la domanda, non scrivere introduzioni o conclusioni, non usare conoscenze
  esterne.
- Se nessun passaggio contiene la risposta, scrivi soltanto: NOT_IN_CORPUS

DOMANDA: {question}
RISPOSTA:"""

PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2, "v3": PROMPT_V3}


def city_rule(cities: list[str]) -> str:
    if len(cities) < 2:
        return ""
    names = ", ".join(cities[:-1]) + " e " + cities[-1]
    return (
        f"\n- La domanda riguarda {names}: scrivi almeno una riga per ciascuna città. Se per "
        'una città i passaggi non dicono nulla, scrivi la riga "- <città>: NOT_IN_CORPUS".'
    )


def build_prompt(
    question: str, hits: list[Hit], n_ctx: int, version: str, cities: list[str] | None = None
) -> str:
    return PROMPTS[version].format(
        context=build_context(hits, n_ctx), question=question, city_rule=city_rule(cities or [])
    )


CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
LIST_MARK = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)])\s+")


def split_claims(text: str) -> list[str]:
    """Lines and sentences of a model answer; a citation after the full stop is moved
    before it ("fatto. [2]" -> "fatto [2].") so it stays with its sentence."""
    text = re.sub(r"([.;!?])[ \t]*((?:\[\d+(?:\s*,\s*\d+)*\][ \t]*)+)", r" \2\1 ", text)
    claims: list[str] = []
    for line in text.splitlines():
        line = LIST_MARK.sub("", line).strip()
        if not line:
            continue
        parts: list[str] = []
        for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ú0-9«\"(])", line):
            if parts and NO_BREAK.search(parts[-1]):
                parts[-1] += " " + p
            else:
                parts.append(p)
        claims += [p.strip() for p in parts if p.strip()]
    return claims


_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[.\u202f\u00a0 ]\d{3})+(?![\d])")


def numbers_in(text: str) -> set[str]:
    """Numbers written in `text`, normalised: thousands separators removed, decimal comma
    turned into a point, trailing zeros of decimals dropped ("16.987.305" -> "16987305")."""
    text = CITE.sub(" ", text)
    text = _THOUSANDS.sub(lambda m: re.sub(r"\D", "", m.group(0)), text)
    out = set()
    for n in re.findall(r"\d+(?:[.,]\d+)?", text):
        n = n.replace(",", ".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n.lstrip("0") or "0")
    return out


def token_support(claim: str, passages: list[str]) -> float:
    """Share of the claim's content words (stemmed) that occur in the cited passages."""
    c = set(tokenize(CITE.sub(" ", claim)))
    if not c:
        return 1.0
    p = set()
    for t in passages:
        p |= set(tokenize(t))
    return len(c & p) / len(c)


def constrain_output(
    text: str,
    hits: list[Hit],
    n_ctx: int,
    question: str = "",
    cities: list[str] | None = None,
    min_token_support: float = 0.0,
) -> dict:
    """Keep only the claims that pass the checks; see the module docstring.

    Returns a dict with ``answer`` (rendered, citations as ``doc_id p.N``), ``citations``,
    ``invalid`` (citation numbers out of range), ``dropped`` ("reason: claim"),
    ``missing_cities``, ``abstained`` and ``abstain_reason``.
    """
    n = min(n_ctx, len(hits))
    q_numbers = numbers_in(question)
    kept: list[tuple[str, list[int]]] = []
    dropped: list[str] = []
    declared_missing: set[str] = set()
    invalid = 0
    n_claims = 0
    for claim in split_claims(text):
        if ABSTAIN_MARKER.search(claim):  # "- Bari: NOT_IN_CORPUS" or a bare marker
            declared_missing |= {c for c in cities or [] if c.lower() in claim.lower()}
            continue
        n_claims += 1
        nums: list[int] = []
        for m in CITE.finditer(claim):
            for k in (int(x) for x in m.group(1).split(",")):
                if 1 <= k <= n:
                    nums.append(k)
                else:
                    invalid += 1
        nums = list(dict.fromkeys(nums))
        if not nums:
            dropped.append(f"no_citation: {claim}")
            continue
        sources = [f"{hits[k - 1].chunk.title} {hits[k - 1].chunk.text}" for k in nums]
        src_numbers = set().union(*(numbers_in(t) for t in sources)) | q_numbers
        extra = numbers_in(claim) - src_numbers
        if extra:
            dropped.append(f"number_not_in_source ({', '.join(sorted(extra))}): {claim}")
            continue
        if min_token_support > 0 and token_support(claim, sources) < min_token_support:
            dropped.append(f"low_token_support: {claim}")
            continue
        kept.append((claim, nums))

    def render(claim: str) -> str:
        def sub(m):
            ks = [int(x) for x in m.group(1).split(",")]
            return "[" + "; ".join(hits[k - 1].cite for k in ks if 1 <= k <= n) + "]"

        return re.sub(r"\[\]", "", CITE.sub(sub, claim)).strip()

    lines = [render(c) for c, _ in kept]
    covered = {hits[k - 1].chunk.city for _, ks in kept for k in ks}
    missing = [c for c in cities or [] if c not in covered] if len(cities or []) >= 2 else []
    if not kept:
        reason = "model" if n_claims == 0 else "no_supported_claim"
        return {
            "answer": NOT_IN_CORPUS,
            "citations": [],
            "invalid": invalid,
            "dropped": dropped,
            "missing_cities": [],
            "abstained": True,
            "abstain_reason": reason,
        }
    lines += [f"{c}: i passaggi recuperati non contengono questa informazione." for c in missing]
    return {
        "answer": "\n".join(f"- {line}" for line in lines),
        "citations": [hits[k - 1].cite for _, ks in kept for k in ks],
        "invalid": invalid,
        "dropped": dropped,
        "missing_cities": missing,
        "abstained": False,
        "abstain_reason": "",
    }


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


# NOT_IN_CORPUS as models actually write it: "NOT_IN_CORPUS", "Non_in_corpus", "not in corpus"
ABSTAIN_MARKER = re.compile(r"\bNO[NT][\s_-]*IN[\s_-]*CORPUS\b", re.IGNORECASE)
BRACKETS = re.compile(r"\[[^\]]*\]")
MAX_ABSTAIN_PREFIX_WORDS = 5


def clean_model_output(text: str) -> tuple[str, bool, bool]:
    """Separate a real answer from the abstention marker.

    Returns ``(text, abstained, stray_marker)``.

    * The output is an abstention only when the marker comes first (citation brackets aside),
      or after a short preamble with no citation (e.g. ``"Non lo so (NOT_IN_CORPUS)"``).
      Anything written after it, such as a note on why a passage is not relevant, is dropped.
    * When a real answer comes before the marker, the answer is kept and the marker and
      everything after it (often a note on an unused passage) are removed; ``stray_marker``
      records that this happened. Prompt v1 asks the model to say what is missing, which is
      the likely cause of the trailing marker.
    """
    text = text.strip()
    m = ABSTAIN_MARKER.search(text)
    if not m:
        return text, False, False
    before = text[: m.start()]
    words = re.findall(r"\w+", BRACKETS.sub(" ", before))
    if not words or (not BRACKETS.search(before) and len(words) <= MAX_ABSTAIN_PREFIX_WORDS):
        return NOT_IN_CORPUS, True, False
    return before.rstrip(" \t\n([{—–-:;,"), False, True


def ollama_complete(
    prompt: str, url: str, model: str, temperature: float = 0.0, timeout: int = 1800
) -> tuple[str, str]:
    """Return (output text, model name reported by Ollama)."""
    r = requests.post(
        f"{url.rstrip('/')}/api/generate",
        timeout=timeout,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": 400, "seed": 0},
        },
    )
    r.raise_for_status()
    j = r.json()
    return j.get("response", ""), j.get("model", model)


class ModelRefusal(RuntimeError):
    pass


def anthropic_complete(
    prompt: str, model: str, effort: str = "medium", max_tokens: int = 16000, client=None
) -> tuple[str, str]:
    """Return (output text, model id that answered) from the Anthropic Messages API.

    Credentials come from the environment (ANTHROPIC_API_KEY, or an `ant auth login`
    profile); nothing is stored in the repository. Sampling parameters are not sent: recent
    models do not accept them, so runs are not bit-for-bit repeatable (logged in the report).
    Server-side fallbacks are enabled: if the model declines on safety grounds, the API
    retries on a fallback model and `response.model` names the model that answered.
    """
    if client is None:
        try:
            import anthropic
        except ImportError as e:  # optional dependency
            raise SystemExit("The anthropic backend needs: pip install anthropic") from e
        client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        raise ModelRefusal(f"{resp.model} declined the request")
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, resp.model


def finish_llm_answer(
    question: str,
    raw: str,
    hits: list[Hit],
    n_ctx: int,
    backend: str,
    model_id: str,
    constrained: bool = False,
    cities: list[str] | None = None,
    min_token_support: float = 0.0,
) -> Answer:
    """Turn raw model output into an Answer (abstention, citations, optional checks)."""
    base = {"hits": hits, "backend": backend, "model_id": model_id, "raw_output": raw}
    if constrained:
        c = constrain_output(raw, hits, n_ctx, question, cities, min_token_support)
        return Answer(
            question,
            c["answer"],
            c["citations"],
            abstained=c["abstained"],
            abstain_reason=c["abstain_reason"],
            invalid_citations=c["invalid"],
            dropped=c["dropped"],
            missing_cities=c["missing_cities"],
            **base,
        )
    text, abstained, stray = clean_model_output(raw)
    if abstained:
        return Answer(question, NOT_IN_CORPUS, abstained=True, abstain_reason="model", **base)
    cites, invalid = parse_citations(text, hits, n_ctx)

    # replace [n] with the human-readable citation
    def sub(m):
        nums = [int(x) for x in m.group(1).split(",")]
        return (
            "[" + "; ".join(hits[k - 1].cite for k in nums if 1 <= k <= min(n_ctx, len(hits))) + "]"
        )

    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", sub, text)
    return Answer(question, text, cites, invalid_citations=invalid, stray_marker=stray, **base)


def ollama_answer(
    question: str,
    hits: list[Hit],
    url: str,
    model: str,
    temperature: float = 0.0,
    n_ctx: int = 6,
    timeout: int = 1800,
    prompt_version: str = "v1",
    constrained: bool = False,
    cities: list[str] | None = None,
    min_token_support: float = 0.0,
) -> Answer:
    if not hits:
        return Answer(
            question, NOT_IN_CORPUS, abstained=True, abstain_reason="no_hits", backend="ollama"
        )
    prompt = build_prompt(question, hits, n_ctx, prompt_version, cities)
    raw, model_id = ollama_complete(prompt, url, model, temperature, timeout)
    return finish_llm_answer(
        question, raw, hits, n_ctx, "ollama", model_id, constrained, cities, min_token_support
    )


def anthropic_answer(
    question: str,
    hits: list[Hit],
    model: str,
    n_ctx: int = 6,
    prompt_version: str = "v3",
    effort: str = "medium",
    constrained: bool = True,
    cities: list[str] | None = None,
    min_token_support: float = 0.0,
    client=None,
) -> Answer:
    if not hits:
        return Answer(
            question, NOT_IN_CORPUS, abstained=True, abstain_reason="no_hits", backend="anthropic"
        )
    prompt = build_prompt(question, hits, n_ctx, prompt_version, cities)
    try:
        raw, model_id = anthropic_complete(prompt, model, effort, client=client)
    except ModelRefusal as e:
        return Answer(
            question,
            NOT_IN_CORPUS,
            abstained=True,
            abstain_reason="refusal",
            hits=hits,
            backend="anthropic",
            model_id=str(e),
        )
    return finish_llm_answer(
        question, raw, hits, n_ctx, "anthropic", model_id, constrained, cities, min_token_support
    )


def answer_question(
    question: str,
    index,
    cfg: dict,
    info: QueryInfo,
    backend: str | None = None,
    rerank: bool | None = None,
) -> Answer:
    backend = backend or cfg["generation"]["backend"]
    if info.out_of_scope and not info.cities:
        return Answer(
            question, NOT_IN_CORPUS, abstained=True, abstain_reason="scope_guard", backend=backend
        )
    hits = index.search_routed(
        question, info, top_k=cfg["retrieval"]["top_k"], **search_kwargs(cfg, rerank)
    )
    g = cfg["generation"]
    llm = {
        "n_ctx": g["max_context_passages"],
        "prompt_version": g.get("prompt_version", "v1"),
        "constrained": bool(g.get("constrained", False)),
        "cities": info.cities,
        "min_token_support": float(g.get("min_token_support", 0.0)),
    }
    if backend == "ollama":
        a = ollama_answer(
            question, hits, g["ollama_url"], g["ollama_model"], g["temperature"], **llm
        )
    elif backend == "anthropic":
        a = anthropic_answer(
            question, hits, g["anthropic_model"], effort=g.get("anthropic_effort", "medium"), **llm
        )
    else:
        a = extractive_answer(question, hits, abstain_min_dense=g["abstain_min_dense"])
    a.hits = hits
    return a
