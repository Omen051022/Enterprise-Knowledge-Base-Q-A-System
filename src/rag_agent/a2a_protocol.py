from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

A2AStatus = Literal["ok", "need_more", "error"]


@dataclass
class A2AMessage:
    message_id: str
    session_id: str
    sender: str
    receiver: str
    intent: str
    payload: dict[str, Any]
    context_refs: list[str] = field(default_factory=list)
    status: A2AStatus = "ok"
    ts: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))


@dataclass
class A2ATrace:
    hop: int
    sender: str
    receiver: str
    intent: str
    status: A2AStatus
    summary: str


def new_message(
    session_id: str,
    sender: str,
    receiver: str,
    intent: str,
    payload: dict[str, Any],
    context_refs: list[str] | None = None,
) -> A2AMessage:
    return A2AMessage(
        message_id=str(uuid4()),
        session_id=session_id,
        sender=sender,
        receiver=receiver,
        intent=intent,
        payload=payload,
        context_refs=context_refs or [],
    )
