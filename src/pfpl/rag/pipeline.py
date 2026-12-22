"""Glue code: config, corpus loading, index building and loading."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from pfpl.rag.cards import indicator_cards
from pfpl.rag.retrieval import CrossEncoderReranker, HybridIndex, SentenceTransformerEmbedder
from pfpl.rag.text import Chunk, Page, chunk_pages, load_document_pages

ROOT = Path(__file__).resolve().parents[3]


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "config" / "rag.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(cfg: dict) -> Path:
    return ROOT / cfg["paths"]["out_dir"]


def load_manifest(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(ROOT / cfg["paths"]["manifest"], dtype=str).fillna("")


def load_corpus(cfg: dict, manifest: pd.DataFrame | None = None) -> tuple[list[Page], pd.DataFrame]:
    """Extract all documents on disk. Returns pages and a per-document QA table."""
    manifest = load_manifest(cfg) if manifest is None else manifest
    pages: list[Page] = []
    qa = []
    for r in manifest.itertuples():
        path = ROOT / r.local_path
        if not path.exists():
            qa.append({"doc_id": r.doc_id, "city": r.city, "status": "missing"})
            continue
        try:
            doc_pages = load_document_pages(r.doc_id, r.city, r.title, path)
        except Exception as e:  # corrupt file: report, keep going
            qa.append({"doc_id": r.doc_id, "city": r.city, "status": f"error: {e}"})
            continue
        words = [len(p.text.split()) for p in doc_pages]
        qa.append(
            {
                "doc_id": r.doc_id,
                "city": r.city,
                "status": "ok",
                "pages": len(doc_pages),
                "words": sum(words),
                "empty_pages": sum(w < 10 for w in words),
                "empty_share": round(sum(w < 10 for w in words) / max(1, len(words)), 3),
            }
        )
        pages += doc_pages
    return pages, pd.DataFrame(qa)


def make_chunks(cfg: dict, pages: list[Page]) -> list[Chunk]:
    """Passages of every page, then one card per MUFPP indicator if configured."""
    c = cfg["chunking"]
    chunks = chunk_pages(pages, c["max_words"], c["overlap_words"], c["min_words"])
    ic = cfg.get("indicator_cards") or {}
    if ic.get("enabled"):
        with open(ROOT / ic["indicators"], encoding="utf-8") as f:
            indicators = yaml.safe_load(f)["indicators"]
        chunks += indicator_cards(pages, indicators, ic["doc_id"])
    return chunks


def build_index(cfg: dict, with_embeddings: bool = True) -> tuple[HybridIndex, pd.DataFrame]:
    pages, qa = load_corpus(cfg)
    if not pages:
        raise SystemExit("No documents found on disk: run scripts/download_policy_docs.py first")
    chunks = make_chunks(cfg, pages)
    emb, embedder = None, None
    if with_embeddings:
        embedder = make_embedder(cfg)
        emb = HybridIndex.embed_chunks(chunks, embedder)
    index = HybridIndex(chunks, emb, embedder)
    od = out_dir(cfg)
    index.save(od)
    with open(od / "pages.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p.__dict__, ensure_ascii=False) + "\n")
    n_chunks = pd.Series([ch.doc_id for ch in chunks]).value_counts()
    qa["chunks"] = qa.doc_id.map(n_chunks).fillna(0).astype(int)
    qa.to_csv(od / "corpus_qa.csv", index=False)
    (od / "index_meta.json").write_text(
        json.dumps(
            {
                "embedding_model": cfg["retrieval"]["embedding_model"] if with_embeddings else None,
                "chunking": cfg["chunking"],
                "n_chunks": len(chunks),
                "n_indicator_cards": sum(bool(ch.aid) for ch in chunks),
                "n_pages": len(pages),
                "n_docs": int((qa.status == "ok").sum()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return index, qa


def make_embedder(cfg: dict) -> SentenceTransformerEmbedder:
    r = cfg["retrieval"]
    return SentenceTransformerEmbedder(
        r["embedding_model"], r["query_prefix"], r["passage_prefix"], r["batch_size"]
    )


def reranker_cfg(cfg: dict) -> dict:
    """Reranker settings with defaults (the block is optional in config/rag.yaml)."""
    d = {
        "enabled": False,
        "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "pool": 30,
        "max_length": 512,
        "batch_size": 16,
    }
    d.update(cfg["retrieval"].get("reranker") or {})
    return d


def make_reranker(cfg: dict) -> CrossEncoderReranker:
    r = reranker_cfg(cfg)
    return CrossEncoderReranker(r["model"], r["max_length"], r["batch_size"])


def search_kwargs(cfg: dict, rerank: bool | None = None) -> dict:
    """Keyword arguments for HybridIndex.search_routed taken from config/rag.yaml.

    ``rerank=None`` follows the config; True/False forces it (the index still needs a
    reranker attached, see `open_index`).
    """
    r = cfg["retrieval"]
    rc = reranker_cfg(cfg)
    use = rc["enabled"] if rerank is None else rerank
    return {
        "city_filter": r["city_filter"],
        "per_city_quota": r["per_city_quota"],
        "k_bm25": r["k_bm25"],
        "k_dense": r["k_dense"],
        "rrf_k": r["rrf_k"],
        "rerank_pool": int(rc["pool"]) if use else 0,
    }


def open_index(cfg: dict, dense: bool = True, rerank: bool | None = None) -> HybridIndex:
    """Load the saved index. ``rerank=None`` loads the reranker only if enabled in config."""
    od = out_dir(cfg)
    if not (od / "chunks.jsonl").exists():
        raise SystemExit("Index not found: run scripts/build_rag_index.py first")
    has_emb = (od / "embeddings.npy").exists()
    embedder = make_embedder(cfg) if dense and has_emb else None
    use_rr = reranker_cfg(cfg)["enabled"] if rerank is None else rerank
    reranker = make_reranker(cfg) if use_rr else None
    return HybridIndex.load(od, embedder, reranker)
