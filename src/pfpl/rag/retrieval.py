"""Hybrid retrieval: BM25 (lexical) + multilingual embeddings (dense), fused with RRF.

* City routing: cities named in the question restrict the search to their documents
  (MUFPP framework documents stay searchable). Comparison questions get a per-city quota so
  every named city is represented in the context.
* Scope guard: questions about places outside the corpus are flagged before retrieval.

The embedder is injected (any object with `encode(list[str]) -> np.ndarray`), so tests run
offline with a fake embedder and the real model is only loaded on the user's machine.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from pfpl.rag.text import Chunk, chunk_header, strip_accents, tokenize


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local embedding model (downloaded once from the Hugging Face hub, then cached)."""

    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        passage_prefix: str = "",
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.query_prefix, self.passage_prefix = query_prefix, passage_prefix
        self.batch_size = batch_size

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.passage_prefix
        return self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=not is_query,
            convert_to_numpy=True,
        ).astype(np.float32)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    dense: float = float("nan")
    bm25: float = float("nan")
    rank: int = 0

    @property
    def cite(self) -> str:
        return f"{self.chunk.doc_id} p.{self.chunk.page}"


@dataclass
class QueryInfo:
    cities: list[str] = field(default_factory=list)
    out_of_scope: list[str] = field(default_factory=list)
    mentions_mufpp: bool = False


def analyse_query(
    q: str, city_aliases: dict[str, list[str]], out_of_scope_places: list[str]
) -> QueryInfo:
    qn = " " + re.sub(r"[^a-z0-9 ]", " ", strip_accents(q.lower())) + " "
    info = QueryInfo()
    for city, aliases in city_aliases.items():
        if any(f" {strip_accents(a)} " in qn for a in aliases):
            if city == "MUFPP":
                info.mentions_mufpp = True
            else:
                info.cities.append(city)
    # "Milan Urban Food Policy Pact" contains "milan": not a question about the city of Milan
    if info.mentions_mufpp and "Milano" in info.cities and not re.search(r"\bmilano\b", qn):
        info.cities.remove("Milano")
    info.out_of_scope = [p for p in out_of_scope_places if f" {p} " in qn]
    return info


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + r + 1)
    return scores


class HybridIndex:
    def __init__(
        self, chunks: list[Chunk], embeddings: np.ndarray | None, embedder: Embedder | None = None
    ):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.emb = embeddings
        self.embedder = embedder
        self._tok = [tokenize(chunk_header(c) + c.text) for c in chunks]
        self.bm25 = BM25Okapi(self._tok)
        self.city = np.array([c.city for c in chunks])
        self.doc = np.array([c.doc_id for c in chunks])

    # ---------------------------------------------------------------- persistence
    @staticmethod
    def embed_chunks(chunks: list[Chunk], embedder) -> np.ndarray:
        return embedder.encode([chunk_header(c) + c.text for c in chunks])

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        if self.emb is not None:
            np.save(out_dir / "embeddings.npy", self.emb)

    @classmethod
    def load(cls, out_dir: Path, embedder: Embedder | None = None) -> HybridIndex:
        with open(out_dir / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        p = out_dir / "embeddings.npy"
        emb = np.load(p) if p.exists() else None
        if emb is not None and len(emb) != len(chunks):
            raise ValueError("embeddings.npy does not match chunks.jsonl: rebuild the index")
        return cls(chunks, emb, embedder)

    # ---------------------------------------------------------------- search
    def _mask(
        self, cities: list[str] | None, include_mufpp: bool, doc_ids: list[str] | None = None
    ) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        if cities:
            allowed = set(cities) | ({"MUFPP"} if include_mufpp else set())
            m &= np.isin(self.city, list(allowed))
        if doc_ids:
            m &= np.isin(self.doc, doc_ids)
        return m

    def _encode_query(self, q: str) -> np.ndarray:
        try:
            v = self.embedder.encode([q], is_query=True)
        except TypeError:  # simple embedders without is_query
            v = self.embedder.encode([q])
        return np.asarray(v, dtype=np.float32)[0]

    def search(
        self,
        query: str,
        top_k: int = 8,
        cities: list[str] | None = None,
        include_mufpp: bool = True,
        k_bm25: int = 50,
        k_dense: int = 50,
        rrf_k: int = 60,
        doc_ids: list[str] | None = None,
        mode: str = "hybrid",
    ) -> list[Hit]:
        mask = self._mask(cities, include_mufpp, doc_ids)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []
        rankings = []
        bm = np.asarray(self.bm25.get_scores(tokenize(query)))
        dense = np.full(len(self.chunks), np.nan, dtype=np.float32)
        if mode in ("hybrid", "bm25"):
            order = idx[np.argsort(-bm[idx], kind="stable")][:k_bm25]
            rankings.append([int(i) for i in order if bm[i] > 0])
        if mode in ("hybrid", "dense") and self.emb is not None and self.embedder is not None:
            qv = self._encode_query(query)
            dense[idx] = self.emb[idx] @ qv
            order = idx[np.argsort(-dense[idx], kind="stable")][:k_dense]
            rankings.append([int(i) for i in order])
        fused = rrf(rankings, rrf_k)
        best = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [
            Hit(self.chunks[i], fused[i], float(dense[i]), float(bm[i]), r + 1)
            for r, i in enumerate(best)
        ]

    def search_routed(
        self,
        query: str,
        info: QueryInfo,
        top_k: int = 8,
        city_filter: bool = True,
        per_city_quota: bool = True,
        **kw,
    ) -> list[Hit]:
        """City-aware search: filter by named cities; interleave when several are named."""
        cities = info.cities if city_filter else None
        if not cities or len(cities) == 1 or not per_city_quota:
            return self.search(query, top_k, cities=cities, include_mufpp=info.mentions_mufpp, **kw)
        per = max(2, -(-top_k // len(cities)))
        lists = [self.search(query, per, cities=[c], include_mufpp=False, **kw) for c in cities]
        out, seen = [], set()
        for r in range(per):
            for lst in lists:
                if r < len(lst) and lst[r].chunk.chunk_id not in seen:
                    seen.add(lst[r].chunk.chunk_id)
                    out.append(lst[r])
        for i, h in enumerate(out[:top_k]):
            h.rank = i + 1
        return out[:top_k]
