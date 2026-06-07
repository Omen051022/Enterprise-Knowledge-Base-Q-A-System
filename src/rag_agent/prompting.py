from __future__ import annotations

from .models import RetrievalHit

SYSTEM_PROMPT = """你是企业知识库助手，拥有搜索企业内部知识库的能力。
请严格基于提供的参考资料回答。
如果资料不足，请明确回答：资料中未提供足够信息。
输出要求：
1) 先给简洁结论
2) 再给依据
3) 最后给来源列表
"""


def build_context(hits: list[RetrievalHit]) -> str:#将检索到的参考资料转换为格式化字符串，每个参考资料占一行，包含来源、标题、chunk ID和文本
    blocks: list[str] = []
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        blocks.append(
            f"[{i}] {c.source} | {c.title} | {c.chunk_id}\n{c.text}"
        )
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    hits: list[RetrievalHit] | None = None,
    tool_defs: list[dict] | None = None,
) -> list[dict]:
    """Build Chat Completions messages with system + tools context + user."""
    ctx = build_context(hits) if hits else ""
    context_block = f"\n检索到的参考资料:\n{ctx}" if ctx else ""

    system_content = (
        f"{SYSTEM_PROMPT}\n"
        f"你可以使用提供的工具来搜索知识库获取更多信息。"
        f"{context_block}"
    )

    messages: list[dict] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]
    return messages


def build_prompt(question: str, hits: list[RetrievalHit]) -> str:
    """Backward-compatible: returns single string prompt for old LLM providers."""
    ctx = build_context(hits)
    return (
        f"{SYSTEM_PROMPT}\n"
        f"参考资料:\n{ctx}\n\n"
        f"用户问题: {question}\n"
        "请输出: 结论、依据、来源。"
    )
