from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime


@dataclass
class MemoryTurn:
    role: str
    content: str
    ts: str


class SessionMemoryStore:
    def __init__(self, max_turns: int = 12) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, deque[MemoryTurn]] = defaultdict(lambda: deque(maxlen=self.max_turns))

    def add(self, session_id: str, role: str, content: str) -> None:
        self._sessions[session_id].append(
            MemoryTurn(role=role, content=content, ts=datetime.utcnow().isoformat(timespec="seconds"))
        )

    def get(self, session_id: str) -> list[MemoryTurn]:
        return list(self._sessions[session_id])

    def summary_text(self, session_id: str, limit: int = 6) -> str:
        turns = self.get(session_id)[-limit:]
        if not turns:
            return ""
        lines = [f"{t.role}: {t.content}" for t in turns]
        return "\n".join(lines)


GLOBAL_MEMORY = SessionMemoryStore(max_turns=16)
