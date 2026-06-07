from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RawDoc(BaseModel):
    doc_id: str
    title: str
    source: str
    created_at: str
    content: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    created_at: str
    page: int = 1
    text: str


class IndexedChunk(BaseModel):
    chunk: Chunk
    vector: list[float]


class RetrievalHit(BaseModel):
    chunk: Chunk
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
