from __future__ import annotations

import hashlib
import warnings
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from .config import BGE_DEVICE, BGE_MODEL_NAME, BGE_QUERY_PREFIX, MILVUS_DIM


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        raise NotImplementedError


class LocalHashEmbedding(EmbeddingProvider):
    def __init__(self, dim: int = 768):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in text.lower().replace("\n", " ").split(" ") if t]

    def _hash_token(self, token: str) -> int:
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.dim

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            prefix = "query:" if is_query else "doc:"
            tokens = self._tokenize(prefix + text)
            if not tokens:
                continue
            for token in tokens:
                idx = self._hash_token(token)
                mat[i, idx] += 1.0
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat


class BGEEmbedding(EmbeddingProvider):
    """Semantic embedding based on BGE through sentence-transformers.

    In restricted/offline environments, it automatically falls back to the local
    hash embedding so the demo can still run end-to-end.
    """

    _shared_model = None
    _load_failed = False
    _load_error: Exception | None = None

    def __init__(self, model_name: str = BGE_MODEL_NAME, device: str = BGE_DEVICE):
        self.model_name = model_name
        self.device = device
        self._fallback = LocalHashEmbedding(dim=MILVUS_DIM)
        self._model = None
        if not self.__class__._load_failed and self.__class__._shared_model is None:
            try:
                self.__class__._shared_model = self._load_model(model_name, device)
            except Exception as exc:  # pragma: no cover - runtime fallback path
                self.__class__._load_failed = True
                self.__class__._load_error = exc
                warnings.warn(
                    f"BGE embedding unavailable, fallback to LocalHashEmbedding: {exc}",
                    RuntimeWarning,
                )
        self._model = self.__class__._shared_model

    @staticmethod
    @lru_cache(maxsize=4)
    def _load_model(model_name: str, device: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "BGE embedding requires sentence-transformers. Install with: pip install -r requirements.txt"
            ) from exc
        return SentenceTransformer(model_name, device=device)

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        if self._model is None:
            return self._fallback.embed(texts, is_query=is_query)

        payload = texts
        if is_query:
            payload = [BGE_QUERY_PREFIX + t for t in texts]

        try:
            vectors = self._model.encode(
                payload,
                normalize_embeddings=True,
                batch_size=min(32, len(payload)),
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:  # pragma: no cover - runtime fallback path
            self.__class__._load_failed = True
            self.__class__._load_error = exc
            warnings.warn(
                f"BGE embedding failed at runtime, fallback to LocalHashEmbedding: {exc}",
                RuntimeWarning,
            )
            self._model = None
            return self._fallback.embed(texts, is_query=is_query)


def build_embedding_provider(name: str) -> EmbeddingProvider:
    if name == "local":
        return LocalHashEmbedding(dim=MILVUS_DIM)
    if name == "bge":
        return BGEEmbedding()
    raise ValueError(f"unsupported embedding provider: {name}")
