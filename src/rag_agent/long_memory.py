﻿from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "long_memory.db"


@dataclass
class MemoryRecord:
    id: int
    session_id: str
    role: str
    content: str
    summary: str
    created_at: str


def _conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _conn() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_mem_session_time ON memories(session_id, id DESC)")


def _summary(text: str) -> str:
    return " ".join(text.strip().split())


def add_memory(session_id: str, role: str, content: str) -> None:
    init_db()
    now = datetime.utcnow().isoformat(timespec="seconds")
    s = _summary(content)
    with _conn() as c:
        c.execute(
            "INSERT INTO memories(session_id, role, content, summary, created_at) VALUES (?,?,?,?,?)",
            (session_id, role, content, s, now),
        )


def list_memories(session_id: str, limit: int = 30) -> list[MemoryRecord]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT id, session_id, role, content, summary, created_at FROM memories WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [MemoryRecord(**dict(r)) for r in rows]


def retrieve_relevant(session_id: str, query: str, top_k: int = 3) -> list[MemoryRecord]:
    recs = list_memories(session_id, limit=80)#先检索出最近的80条记忆记录，然后基于BM25算法对这些记录进行相关性排序，返回最相关的top_k条记录
    if not recs:
        return []
    # 提取记忆记录的摘要，用于BM25排序
    docs = [r.summary for r in recs]
    corpus = [[w for w in d.lower().split() if w] for d in docs]
    q = [w for w in query.lower().split() if w]#如果查询文本为空，则直接返回最近的top_k条记忆记录，否则使用BM25算法计算查询与每条记忆记录摘要的相关性得分，并返回得分最高的top_k条记录
    if not q:
        return recs[:top_k]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(q)
    idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [recs[i] for i in idx]


def format_relevant_context(session_id: str, query: str, top_k: int = 3) -> str:
    recs = retrieve_relevant(session_id, query, top_k=top_k)
    if not recs:
        return ""
    lines = []
    for r in recs:
        lines.append(f"{r.role}: {r.summary}")
    return "\n".join(lines)
