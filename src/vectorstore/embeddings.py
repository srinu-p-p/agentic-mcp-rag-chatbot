"""Pluggable embedding providers with HuggingFace, Gemini, OpenAI, and offline TF-IDF support."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array for cosine similarity via inner product."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class BaseEmbedder(ABC):
    """Abstract base class for text embedding providers."""

    name: str = "base"
    requires_refit: bool = False

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of document texts into a 2D float32 numpy array."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into a 1D float32 numpy array."""


class LocalTfidfEmbedder(BaseEmbedder):
    """Offline dense TF-IDF embedder using scikit-learn (zero external API/download needed)."""

    name = "local-tfidf"
    requires_refit = True

    def __init__(self, max_features: int = 2048) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.max_features = max_features
        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._fitted = False

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        matrix = self._vectorizer.fit_transform(list(texts))
        self._fitted = True
        dense = matrix.toarray().astype(np.float32)
        return l2_normalize(dense)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LocalTfidfEmbedder must embed documents before embedding a query.")
        matrix = self._vectorizer.transform([query])
        dense = matrix.toarray().astype(np.float32)
        return l2_normalize(dense)[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    """Semantic embeddings powered by HuggingFace sentence-transformers."""

    name = "huggingface-minilm"
    requires_refit = False

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.name = f"huggingface:{model_name}"
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors = self._model.encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vector = self._model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        return np.asarray(vector[0], dtype=np.float32)


class GeminiEmbedder(BaseEmbedder):
    """Embeddings via Google Gemini API (`models/text-embedding-004`)."""

    name = "gemini-embedding"
    requires_refit = False

    def __init__(
        self, api_key: str, model_name: str = "models/text-embedding-004"
    ) -> None:
        import google.generativeai as genai

        if not api_key:
            raise ValueError("Gemini API key is required for GeminiEmbedder.")
        genai.configure(api_key=api_key)
        self._genai = genai
        self.model_name = model_name

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        vectors = []
        for text in texts:
            res = self._genai.embed_content(
                model=self.model_name, content=text, task_type="retrieval_document"
            )
            vectors.append(res["embedding"])
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        res = self._genai.embed_content(
            model=self.model_name, content=query, task_type="retrieval_query"
        )
        return l2_normalize(np.asarray(res["embedding"], dtype=np.float32))[0]


class OpenAIEmbedder(BaseEmbedder):
    """Embeddings via OpenAI-compatible `/embeddings` REST endpoint."""

    name = "openai-embedding"
    requires_refit = False

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        if not api_key:
            raise ValueError("API key is required for OpenAIEmbedder.")
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def _request_embeddings(self, inputs: list[str]) -> np.ndarray:
        import httpx

        response = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model_name, "input": inputs},
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()["data"]
        data.sort(key=lambda item: item["index"])
        vectors = [item["embedding"] for item in data]
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1536), dtype=np.float32)
        return self._request_embeddings(list(texts))

    def embed_query(self, query: str) -> np.ndarray:
        return self._request_embeddings([query])[0]


def create_embedder(
    provider: str = "auto",
    api_key: str | None = None,
    model_name: str | None = None,
) -> BaseEmbedder:
    """Factory to create an embedding provider with graceful offline fallback."""
    choice = provider.lower().strip()
    if choice == "local-tfidf":
        return LocalTfidfEmbedder()
    if choice == "huggingface":
        return SentenceTransformerEmbedder(model_name or "all-MiniLM-L6-v2")
    if choice == "gemini":
        return GeminiEmbedder(
            api_key=api_key or "",
            model_name=model_name or "models/text-embedding-004",
        )
    if choice == "openai":
        return OpenAIEmbedder(
            api_key=api_key or "",
            model_name=model_name or "text-embedding-3-small",
        )
    if choice == "auto":
        try:
            return SentenceTransformerEmbedder(model_name or "all-MiniLM-L6-v2")
        except Exception:
            return LocalTfidfEmbedder()
    raise ValueError(f"Unknown embedding provider: {provider}")
