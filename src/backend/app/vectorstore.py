"""ChromaDB (Apache-2.0, embedded) vector store for the clinical document repository."""
import re
from dataclasses import dataclass

import chromadb

from .config import get_settings
from .embeddings import embed_query

_client = None


@dataclass
class Passage:
    text: str
    source: str
    title: str
    score: float
    url: str = ""
    direct: bool = False     # retrieved by exact entity lookup (e.g. the FDA label of the drug that was named)


def collection():
    global _client
    s = get_settings()
    if _client is None:
        _client = chromadb.PersistentClient(path=str(s.chroma_dir))
    return _client.get_or_create_collection(s.chroma_collection, metadata={"hnsw:space": "cosine"})


def count() -> int:
    try:
        return collection().count()
    except Exception:
        return 0


_vocab: set[str] | None = None


def vocabulary() -> set[str]:
    """Word stems (first 5 letters) present anywhere in the knowledge base; cached until restart/re-index."""
    global _vocab
    if _vocab is None:
        got = collection().get(include=["documents", "metadatas"])
        _vocab = {w[:5] for d, m in zip(got["documents"], got["metadatas"])
                  for w in re.findall(r"[a-z][a-z0-9]{3,}", (m.get("title", "") + " " + d).lower())}
    return _vocab


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def search(query: str, k: int | None = None) -> list[Passage]:
    """Vector search then a light lexical re-rank (hybrid) to favour passages sharing exact clinical terms."""
    s = get_settings()
    k = k or s.rag_top_k
    col = collection()
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=[embed_query(query)], n_results=max(k * 3, 10),
                    include=["documents", "metadatas", "distances"])
    qk = _keywords(query)
    out: list[Passage] = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        sim = 1.0 - dist
        overlap = len(qk & _keywords(meta.get("title", "") + " " + doc)) / max(len(qk), 1)
        out.append(Passage(text=doc, source=meta.get("source", "kb"), title=meta.get("title", ""),
                           score=round(sim + 0.15 * overlap, 4), url=meta.get("url", "")))
    out.sort(key=lambda p: p.score, reverse=True)
    return out[:k]
