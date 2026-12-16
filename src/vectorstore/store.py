"""FAISS-backed vector store for semantic chunk indexing and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Sequence

import numpy as np

from src.parsers.base import DocumentChunk
from src.vectorstore.embeddings import BaseEmbedder, LocalTfidfEmbedder, l2_normalize

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except ImportError:  # pragma: no cover
    faiss = None
    _HAS_FAISS = False


@dataclass
class RetrievedChunk:
    """Search result pairing a DocumentChunk with its similarity score."""

    chunk: DocumentChunk
    score: float
    rank: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "text": self.chunk.text,
            "source": self.chunk.source,
            "file_type": self.chunk.file_type,
            "location": self.chunk.location,
            "chunk_index": self.chunk.chunk_index,
            "score": round(float(self.score), 4),
            "rank": self.rank,
            "metadata": self.chunk.metadata,
        }


class FAISSVectorStore:
    """Vector store using FAISS IndexFlatIP (cosine similarity on normalized vectors)."""

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        self._lock = RLock()
        self.embedder: BaseEmbedder = embedder or LocalTfidfEmbedder()
        self._chunks: list[DocumentChunk] = []
        self._chunk_ids: set[str] = set()
        self._vectors: np.ndarray | None = None
        self._index = None
        self.backend_name: str = "faiss" if _HAS_FAISS else "numpy-cosine"

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._chunks)

    @property
    def sources(self) -> list[str]:
        with self._lock:
            seen: dict[str, None] = {}
            for chunk in self._chunks:
                seen[chunk.source] = None
            return list(seen.keys())

    def get_source_stats(self) -> dict[str, int]:
        """Return number of indexed chunks per source filename."""
        with self._lock:
            counts: dict[str, int] = {}
            for chunk in self._chunks:
                counts[chunk.source] = counts.get(chunk.source, 0) + 1
            return counts

    def _build_index(self, vectors: np.ndarray) -> None:
        normalized = l2_normalize(vectors)
        self._vectors = normalized
        if _HAS_FAISS:
            dim = normalized.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(normalized)
            self._index = index
        else:
            self._index = None

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed and index new DocumentChunks, skipping duplicates by chunk_id."""
        with self._lock:
            new_chunks = [c for c in chunks if c.chunk_id not in self._chunk_ids]
            if not new_chunks:
                return 0

            for chunk in new_chunks:
                self._chunks.append(chunk)
                self._chunk_ids.add(chunk.chunk_id)

            if self.embedder.requires_refit or self._vectors is None:
                all_texts = [c.text for c in self._chunks]
                vectors = self.embedder.embed_documents(all_texts)
                self._build_index(vectors)
            else:
                new_vectors = self.embedder.embed_documents([c.text for c in new_chunks])
                new_vectors = l2_normalize(new_vectors)
                self._vectors = np.vstack([self._vectors, new_vectors])
                if _HAS_FAISS and self._index is not None:
                    self._index.add(new_vectors)
                else:
                    self._build_index(self._vectors)

            return len(new_chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k semantically similar chunks for the given query."""
        with self._lock:
            if not self._chunks or self._vectors is None:
                return []
            if not query.strip():
                return []

            query_vec = l2_normalize(self.embedder.embed_query(query))
            allowed_sources = set(source_filter) if source_filter else None

            if _HAS_FAISS and self._index is not None and not allowed_sources:
                k = min(top_k, len(self._chunks))
                scores, indices = self._index.search(query_vec, k)
                results: list[RetrievedChunk] = []
                for rank, (idx, score) in enumerate(
                    zip(indices[0], scores[0]), start=1
                ):
                    if idx < 0 or idx >= len(self._chunks):
                        continue
                    results.append(
                        RetrievedChunk(
                            chunk=self._chunks[idx],
                            score=float(score),
                            rank=rank,
                        )
                    )
                return results

            # Fallback / filtered cosine search
            sims = np.dot(self._vectors, query_vec[0])
            scored_indices = [
                (i, float(sims[i]))
                for i in range(len(self._chunks))
                if not allowed_sources or self._chunks[i].source in allowed_sources
            ]
            scored_indices.sort(key=lambda pair: pair[1], reverse=True)
            return [
                RetrievedChunk(chunk=self._chunks[idx], score=score, rank=rank)
                for rank, (idx, score) in enumerate(scored_indices[:top_k], start=1)
            ]

    def set_embedder(self, embedder: BaseEmbedder) -> None:
        """Switch embedder and re-index any existing chunks."""
        with self._lock:
            self.embedder = embedder
            if self._chunks:
                vectors = self.embedder.embed_documents([c.text for c in self._chunks])
                self._build_index(vectors)

    def remove_source(self, source: str) -> int:
        """Remove all chunks belonging to a source document and rebuild index."""
        with self._lock:
            remaining = [c for c in self._chunks if c.source != source]
            removed = len(self._chunks) - len(remaining)
            if removed == 0:
                return 0
            self._chunks = remaining
            self._chunk_ids = {c.chunk_id for c in remaining}
            if remaining:
                vectors = self.embedder.embed_documents([c.text for c in remaining])
                self._build_index(vectors)
            else:
                self._vectors = None
                self._index = None
            return removed

    def clear(self) -> None:
        """Remove all indexed chunks."""
        with self._lock:
            self._chunks.clear()
            self._chunk_ids.clear()
            self._vectors = None
            self._index = None
