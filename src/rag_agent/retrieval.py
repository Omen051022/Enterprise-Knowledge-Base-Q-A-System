from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import warnings

import numpy as np
from rank_bm25 import BM25Okapi

from .config import RERANKER_DEVICE, RERANKER_ENABLED, RERANKER_MODEL_NAME, VECTOR_BACKEND
from .embeddings import EmbeddingProvider
from .milvus_store import search_vector
from .models import IndexedChunk, RetrievalHit


class LocalCrossEncoderReranker:
    def _tokenize(self, text: str) -> set[str]:
        return {t for t in text.lower().replace("\n", " ").split(" ") if t}

    def predict(self, pairs, batch_size: int = 16, show_progress_bar: bool = False, convert_to_numpy: bool = True):
        scores = []
        for query, chunk in pairs:
            q = self._tokenize(query)
            c = self._tokenize(chunk)
            if not q:
                scores.append(0.0)
            else:
                scores.append(len(q.intersection(c)) / len(q))
        return np.asarray(scores, dtype=np.float32) if convert_to_numpy else scores


_RERANKER_CACHE = None


@dataclass
class Retriever:
    items: list[IndexedChunk]
    embedding: EmbeddingProvider
    vector_backend: str = VECTOR_BACKEND
    rerank_enabled: bool = RERANKER_ENABLED

    def __post_init__(self) -> None:
        self.doc_vectors = np.array([x.vector for x in self.items], dtype=np.float32)
        self.bm25_corpus = [self._tokenize(x.chunk.text) for x in self.items]
        self.bm25 = BM25Okapi(self.bm25_corpus) if self.items else None

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in text.lower().replace("\n", " ").split(" ") if t]

    def _vector_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if len(self.items) == 0:
            return []
        qv = self.embedding.embed([query], is_query=True)[0]
        if self.vector_backend == "milvus":
            return search_vector(qv.tolist(), top_k=top_k)

        sims = self.doc_vectors @ qv
        idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in idx]

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(self._tokenize(query))
        idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    def _rrf(self, a: list[tuple[int, float]], b: list[tuple[int, float]], k: int = 60) -> list[int]:
        ranks: dict[int, float] = {}
        for rank, (doc_id, _) in enumerate(a, start=1):
            ranks[doc_id] = ranks.get(doc_id, 0.0) + 1.0 / (k + rank)
        for rank, (doc_id, _) in enumerate(b, start=1):
            ranks[doc_id] = ranks.get(doc_id, 0.0) + 1.0 / (k + rank)
        return [x[0] for x in sorted(ranks.items(), key=lambda z: z[1], reverse=True)]

    @staticmethod
    def _load_reranker(model_name: str, device: str):
        global _RERANKER_CACHE
        if _RERANKER_CACHE is not None:
            return _RERANKER_CACHE
        if not RERANKER_ENABLED:
            _RERANKER_CACHE = LocalCrossEncoderReranker()
            return _RERANKER_CACHE
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            warnings.warn(
                "CrossEncoder unavailable, fallback to LocalCrossEncoderReranker.",
                RuntimeWarning,
            )
            _RERANKER_CACHE = LocalCrossEncoderReranker()
            return _RERANKER_CACHE
        try:
            _RERANKER_CACHE = CrossEncoder(model_name, device=device)
            return _RERANKER_CACHE
        except Exception as exc:
            warnings.warn(
                f"BGE reranker unavailable, fallback to LocalCrossEncoderReranker: {exc}",
                RuntimeWarning,
            )
            _RERANKER_CACHE = LocalCrossEncoderReranker()
            return _RERANKER_CACHE

    def _rerank(self, query: str, candidate_ids: list[int]) -> list[tuple[int, float]]:
        if not candidate_ids:
            return []
        reranker = self._load_reranker(RERANKER_MODEL_NAME, RERANKER_DEVICE)
        pairs = [(query, self.items[idx].chunk.text) for idx in candidate_ids]
        scores = reranker.predict(
            pairs,
            batch_size=min(16, len(pairs)),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [(idx, float(score)) for idx, score in zip(candidate_ids, scores)]

    def search(self, query: str, top_k: int = 8, final_k: int = 3) -> list[RetrievalHit]:
        vec_hits = self._vector_search(query, top_k=top_k)
        kw_hits = self._bm25_search(query, top_k=top_k)
        merged_ids = self._rrf(vec_hits, kw_hits)[: top_k * 2]

        if self.rerank_enabled:
            reranked = self._rerank(query, merged_ids)
            reranked.sort(key=lambda x: x[1], reverse=True)
        else:
            reranked = [(idx, 1.0 / (rank + 1)) for rank, idx in enumerate(merged_ids)]

        output: list[RetrievalHit] = []
        for idx, score in reranked[:final_k]:
            output.append(
                RetrievalHit(
                    chunk=self.items[idx].chunk,
                    score=score,
                    metadata={"stage": "hybrid+cross-encoder-rerank" if self.rerank_enabled else "hybrid+rrf-only"},
                )
            )
        return output
