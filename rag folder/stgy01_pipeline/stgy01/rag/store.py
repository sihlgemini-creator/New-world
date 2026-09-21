"""Chroma-backed vector store for STGY-01 strategy rules.

Uses chromadb's DefaultEmbeddingFunction (local ONNX model, no API key).
``ensure_seeded()`` ingests the curated sections when the collection is empty,
so tests never depend on the docx file or a prior ingest run.
"""

from __future__ import annotations

import logging
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from .sections import CURATED_SECTIONS

logger = logging.getLogger(__name__)

COLLECTION_NAME = "stgy01_rules"

_client = None
_retriever = None


def get_client(chroma_dir: str = "./chroma_db"):
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=chroma_dir)
    return _client


def get_collection(chroma_dir: str = "./chroma_db"):
    return get_client(chroma_dir).get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def _seed_collection(collection) -> int:
    ids, docs, metas = [], [], []
    for section_id, sec in CURATED_SECTIONS.items():
        ids.append(f"{section_id}:0")
        docs.append(sec["text"])
        metas.append({"section": section_id, "title": sec["title"], "source": "curated"})
    collection.add(ids=ids, documents=docs, metadatas=metas)
    return len(ids)


def ensure_seeded(chroma_dir: str = "./chroma_db") -> int:
    """Ingest curated sections if the collection is empty. Returns chunk count."""
    collection = get_collection(chroma_dir)
    if collection.count() == 0:
        n = _seed_collection(collection)
        logger.info("Seeded %d curated rule chunks into '%s'", n, COLLECTION_NAME)
        return n
    return collection.count()


def recreate_collection(chroma_dir: str = "./chroma_db") -> int:
    """Drop and rebuild the collection from curated sections. Returns chunk count."""
    client = get_client(chroma_dir)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )
    return _seed_collection(collection)


class RuleRetriever:
    """Similarity + metadata retrieval over the strategy-rules collection."""

    def __init__(self, chroma_dir: str = "./chroma_db"):
        self.chroma_dir = chroma_dir
        self.collection = get_collection(chroma_dir)

    def retrieve_rules(self, query: str, k: int = 3) -> list:
        res = self.collection.query(query_texts=[query], n_results=k)
        return res.get("documents", [[]])[0]

    def get_section(self, section_id: str) -> list:
        res = self.collection.get(where={"section": section_id})
        return res.get("documents", [])

    def similarity_map(self, queries: dict, k: int = 2) -> dict:
        """Run several named queries and merge into {section_or_query: [texts]}."""
        out = {}
        for name, query in queries.items():
            out[name] = self.retrieve_rules(query, k=k)
        return out


def get_retriever(chroma_dir: str = "./chroma_db") -> RuleRetriever:
    global _retriever
    if _retriever is None:
        ensure_seeded(chroma_dir)
        _retriever = RuleRetriever(chroma_dir)
    return _retriever


def reset_store() -> None:
    global _client, _retriever
    _client = None
    _retriever = None
