from __future__ import annotations

import json
import time
from typing import Any, Iterator

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_PROVIDER,
    FINAL_K,
    INDEX_PATH,
    LLM_PROVIDER,
    RAW_DOCS_PATH,
    RERANKER_ENABLED,
    TOP_K,
    VECTOR_BACKEND,
)
from .embeddings import build_embedding_provider
from .index_store import load_index, save_index
from .llm import build_llm_provider
from .milvus_store import rebuild_collection
from .models import IndexedChunk, RawDoc
from .preprocessing import build_chunks
from .prompting import build_messages, build_prompt
from .retrieval import Retriever

_INDEX_CACHE: list[IndexedChunk] | None = None
_RETRIEVER_CACHE: Retriever | None = None
_EMBEDDING_CACHE = None
_LLM_CACHE = None
DEMO_STREAM_PAUSE_SEC = 0.03


def load_raw_docs() -> list[RawDoc]:
    docs: list[RawDoc] = []
    with RAW_DOCS_PATH.open("r", encoding="utf-8-sig") as f:
        for line in f:
            docs.append(RawDoc.model_validate(json.loads(line)))
    return docs


def _demo_pause(seconds: float = DEMO_STREAM_PAUSE_SEC) -> None:
    """Small pause for human-visible streaming in demo paths."""
    time.sleep(seconds)


def build_index(embedding_provider_name: str | None = None, persist_to_milvus: bool | None = None, force_rebuild: bool = False) -> list[IndexedChunk]:
    global _INDEX_CACHE, _RETRIEVER_CACHE
    embedding_provider_name = embedding_provider_name or EMBEDDING_PROVIDER
    if persist_to_milvus is None:
        persist_to_milvus = VECTOR_BACKEND == "milvus"
    
    if not force_rebuild:
        existing_items = load_index(INDEX_PATH)
        if existing_items:
            _INDEX_CACHE = existing_items
            _RETRIEVER_CACHE = None
            return existing_items
    
    emb = build_embedding_provider(embedding_provider_name)
    docs = load_raw_docs()
    chunks = []
    for d in docs:
        chunks.extend(build_chunks(d, CHUNK_SIZE, CHUNK_OVERLAP))
    vectors = emb.embed([c.text for c in chunks], is_query=False)
    indexed = [IndexedChunk(chunk=c, vector=vectors[i].tolist()) for i, c in enumerate(chunks)]
    save_index(INDEX_PATH, indexed)
    if persist_to_milvus:
        rebuild_collection([x.vector for x in indexed])
    _INDEX_CACHE = indexed
    _RETRIEVER_CACHE = None
    return indexed


def _get_embedding_provider():
    global _EMBEDDING_CACHE
    if _EMBEDDING_CACHE is None:
        _EMBEDDING_CACHE = build_embedding_provider(EMBEDDING_PROVIDER)
    return _EMBEDDING_CACHE


def _get_llm_provider():
    global _LLM_CACHE
    if _LLM_CACHE is None:
        _LLM_CACHE = build_llm_provider(LLM_PROVIDER)
    return _LLM_CACHE


def _get_index_items() -> list[IndexedChunk]:
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        items = load_index(INDEX_PATH)
        if not items:
            items = build_index()
        _INDEX_CACHE = items
    return _INDEX_CACHE


def _get_retriever() -> Retriever:
    global _RETRIEVER_CACHE
    if _RETRIEVER_CACHE is None:
        items = _get_index_items()
        _RETRIEVER_CACHE = Retriever(items=items, embedding=_get_embedding_provider(), vector_backend=VECTOR_BACKEND, rerank_enabled=RERANKER_ENABLED)
    return _RETRIEVER_CACHE


_LOCAL_TEST_RETRIEVER_CACHE: Retriever | None = None


def _get_local_test_retriever() -> Retriever:
    global _LOCAL_TEST_RETRIEVER_CACHE
    if _LOCAL_TEST_RETRIEVER_CACHE is None:
        items = build_index(embedding_provider_name="local", persist_to_milvus=False)
        _LOCAL_TEST_RETRIEVER_CACHE = Retriever(items=items, embedding=build_embedding_provider("local"), vector_backend="local", rerank_enabled=False)
    return _LOCAL_TEST_RETRIEVER_CACHE


def _prepare(question: str):
    llm = _get_llm_provider()
    retriever = _get_retriever()
    hits = retriever.search(question, top_k=TOP_K, final_k=FINAL_K)
    prompt = build_prompt(question, hits)
    return llm, hits, prompt


def rag_retrieve(question: str) -> dict:
    retriever = _get_retriever()
    hits = retriever.search(question, top_k=TOP_K, final_k=FINAL_K)
    return {
        "question": question,
        "hits": [h.model_dump() for h in hits],
    }


def warmup_runtime() -> dict[str, Any]:
    """Warm up embedding, reranker, and retrieval caches for lower first-request latency."""
    emb = _get_embedding_provider()
    llm = _get_llm_provider()
    retriever = _get_retriever()
    probe_hits = retriever.search("系统预热", top_k=1, final_k=1)
    return {
        "embedding": emb.__class__.__name__,
        "llm": llm.__class__.__name__,
        "items": len(_get_index_items()),
        "probe_hits": len(probe_hits),
    }


def warmup_runtime_local() -> dict[str, Any]:
    """Warm up the HF-free local test path."""
    llm = build_llm_provider("local")
    retriever = _get_local_test_retriever()
    probe_hits = retriever.search("系统预热", top_k=1, final_k=1)
    return {
        "embedding": "LocalHashEmbedding",
        "llm": llm.__class__.__name__,
        "items": len(retriever.items),
        "probe_hits": len(probe_hits),
    }


def local_tool_test_runtime(question: str, max_rounds: int = 3) -> Iterator[dict[str, Any]]:
    """Local-only tool streaming test path without HF/BGE/CrossEncoder dependencies."""
    yield {
        "type": "status",
        "stage": "preparing",
        "message": "本地测试模式：正在构建本地索引和工具链（不依赖 HF/BGE/CrossEncoder）...",
    }
    _demo_pause()
    llm = build_llm_provider("local")
    retriever = _get_local_test_retriever()
    hits = retriever.search(question, top_k=TOP_K, final_k=FINAL_K)
    prompt = build_prompt(question, hits)
    mcp_tools = _get_mcp_tool_defs()
    messages = build_messages(question=question, hits=hits)
    hits_dump = [h.model_dump() for h in hits]
    prompt_preview = prompt[:1200]

    yield {
        "type": "meta",
        "stage": "prepared",
        "mode": "local_test",
        "question": question,
        "hits": hits_dump,
        "prompt_preview": prompt_preview,
        "mcp_tools": mcp_tools,
    }
    _demo_pause()

    all_tool_calls: list[dict[str, Any]] = []
    final_answer_parts: list[str] = []

    for round_num in range(max_rounds):
        yield {
            "type": "status",
            "stage": "llm_round",
            "round": round_num + 1,
            "message": f"本地测试第 {round_num + 1} 轮：判断是否需要工具调用...",
        }
        _demo_pause()
        round_text_parts: list[str] = []
        round_tool_calls: list[dict[str, Any]] = []

        for event in llm.answer_with_tools_stream_events(messages=messages, tools=mcp_tools):
            et = event.get("type")
            if et == "text_delta":
                text = event.get("text", "")
                if text:
                    round_text_parts.append(text)
                    yield {"type": "text_delta", "round": round_num + 1, "text": text}
                    _demo_pause(0.012)
            elif et == "tool_call_delta":
                yield {
                    "type": "tool_call_delta",
                    "round": round_num + 1,
                    "index": event.get("index", 0),
                    "id": event.get("id", ""),
                    "name": event.get("name", ""),
                    "arguments_delta": event.get("arguments_delta", ""),
                }
                _demo_pause()
            elif et == "tool_calls_ready":
                round_tool_calls = list(event.get("tool_calls", []))

        if not round_tool_calls:
            final_answer_parts.extend(round_text_parts)
            final_answer = "".join(final_answer_parts).strip()
            yield {
                "type": "final",
                "round": round_num + 1,
                "text": final_answer,
                "hits": hits_dump,
                "prompt_preview": prompt_preview,
                "tool_calls": all_tool_calls,
                "mode": "local_test",
            }
            _demo_pause()
            break

        yield {
            "type": "tool_calls_ready",
            "round": round_num + 1,
            "tool_calls": round_tool_calls,
        }
        _demo_pause()

        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in round_tool_calls
                ],
            }
        )

        for tc in round_tool_calls:
            tool_name = tc.get("name", "")
            yield {
                "type": "status",
                "stage": "tool_executing",
                "round": round_num + 1,
                "name": tool_name,
                "message": f"本地测试正在执行工具：{tool_name}",
            }
            _demo_pause()
            try:
                arguments = json.loads(tc.get("arguments", "{}") or "{}")
            except json.JSONDecodeError:
                arguments = {}

            if tool_name == "search_kb":
                tool_query = arguments.get("query", question)
                local_hits = retriever.search(tool_query, top_k=TOP_K, final_k=FINAL_K)
                tool_output = "\n".join(
                    [
                        "检索结果:",
                        *(
                            f"{i}. {h.chunk.title} | {h.chunk.chunk_id} | score={h.score:.3f}"
                            for i, h in enumerate(local_hits, start=1)
                        ),
                    ]
                )
            elif tool_name == "answer_with_rag":
                tool_output = llm.answer(
                    question=arguments.get("query", question),
                    prompt=prompt,
                    hits=hits,
                )
            else:
                tool_output = f"未知工具: {tool_name}"
            all_tool_calls.append(
                {
                    "round": round_num + 1,
                    "name": tool_name,
                    "arguments": arguments,
                    "output": tool_output[:800],
                }
            )
            yield {
                "type": "tool_result",
                "round": round_num + 1,
                "name": tool_name,
                "arguments": arguments,
                "output": tool_output[:800],
                "mode": "local_test",
            }
            _demo_pause()
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": tool_output,
                }
            )

        final_answer_parts.extend(round_text_parts)
    else:
        final_answer = "".join(final_answer_parts).strip() or "Agent did not produce a final answer within max rounds."
        yield {
            "type": "final",
            "round": max_rounds,
            "text": final_answer,
            "hits": hits_dump,
            "prompt_preview": prompt_preview,
            "tool_calls": all_tool_calls,
            "note": "max_rounds_reached",
            "mode": "local_test",
        }
        _demo_pause()

    yield {"type": "done", "mode": "local_test"}


def agent_answer(question: str, max_rounds: int = 3) -> dict:
    """RAG answer with MCP tool calling loop.

    Flow:
      1. _prepare runs hybrid retrieval -> (llm, hits, prompt)
      2. build_messages combines system + RAG context + user question
      3. MCP tool definitions injected -> LLM can call tools
      4. Tool calling loop: LLM returns tool_call -> execute via MCP -> feed result back -> repeat
      5. Return final answer with full trace
    """
    llm, hits, prompt = _prepare(question)

    # Build MCP tool definitions (OpenAI function-calling format)
    mcp_tools = _get_mcp_tool_defs()
    mcp_registry = _get_mcp_registry()

    # Build initial Chat Completions messages
    messages = build_messages(question=question, hits=hits)

    all_tool_calls = []  # trace of all tool calls made
    final_answer = ""

    for round_num in range(max_rounds):
        result = llm.answer_with_tools(messages=messages, tools=mcp_tools)

        tool_calls = result.get("tool_calls", [])
        content = result.get("content", "")

        # If no tool calls, LLM is done -> this is the final answer
        if not tool_calls:
            final_answer = content
            break

        # LLM wants to call tools -> execute each and feed results back
        messages.append({
            "role": "assistant",
            "content": content or None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    },
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            tool_name = tc["name"]
            try:
                arguments = json.loads(tc["arguments"])
            except json.JSONDecodeError:
                arguments = {}

            # Execute via MCP registry
            tool_result = mcp_registry.call_tool(tool_name, arguments)
            tool_output = tool_result.get("content", [{}])[0].get("text", "")

            all_tool_calls.append({
                "round": round_num + 1,
                "name": tool_name,
                "arguments": arguments,
                "output": tool_output[:500],
            })

            # Feed tool result back to LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_output,
            })
    else:
        # Max rounds reached without final answer
        final_answer = content or "Agent did not produce a final answer within max rounds."

    return {
        "question": question,
        "answer": final_answer,
        "hits": [h.model_dump() for h in hits],
        "prompt_preview": prompt[:1200],
        "messages": messages,
        "mcp_tools": mcp_tools,
        "tool_calls": all_tool_calls,
    }


_cached_agent = None


def _get_agent():
    global _cached_agent
    if _cached_agent is None:
        from .agent import CoordinatorAgent
        _cached_agent = CoordinatorAgent()
    return _cached_agent


def _get_mcp_tool_defs() -> list[dict]:
    """Convert MCP tool definitions to OpenAI function-calling format."""
    agent = _get_agent()
    mcp_list = agent.mcp.list_tools()
    openai_tools = []
    for t in mcp_list:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        })
    return openai_tools


def _get_mcp_registry():
    """Get the MCP registry for executing tool calls."""
    return _get_agent().mcp


def agent_answer_stream(question: str) -> Iterator[str]:
    llm, hits, prompt = _prepare(question)
    for delta in llm.answer_stream(question=question, prompt=prompt, hits=hits):
        yield delta


def agent_answer_tool_stream(question: str, max_rounds: int = 3) -> Iterator[dict[str, Any]]:
    """Streaming agent run with explicit tool call events."""
    yield {
        "type": "status",
        "stage": "preparing",
        "message": "正在加载检索上下文和工具链，请稍候...",
    }
    _demo_pause()
    llm, hits, prompt = _prepare(question)
    mcp_tools = _get_mcp_tool_defs()
    mcp_registry = _get_mcp_registry()
    messages = build_messages(question=question, hits=hits)
    hits_dump = [h.model_dump() for h in hits]
    prompt_preview = prompt[:1200]

    yield {
        "type": "meta",
        "stage": "prepared",
        "question": question,
        "hits": hits_dump,
        "prompt_preview": prompt_preview,
        "mcp_tools": mcp_tools,
    }
    _demo_pause()

    all_tool_calls: list[dict[str, Any]] = []
    final_answer_parts: list[str] = []

    for round_num in range(max_rounds):
        yield {
            "type": "status",
            "stage": "llm_round",
            "round": round_num + 1,
            "message": f"第 {round_num + 1} 轮正在判断是否需要调用工具...",
        }
        _demo_pause()
        round_text_parts: list[str] = []
        round_tool_calls: list[dict[str, Any]] = []

        for event in llm.answer_with_tools_stream_events(messages=messages, tools=mcp_tools):
            et = event.get("type")
            if et == "text_delta":
                text = event.get("text", "")
                if text:
                    round_text_parts.append(text)
                    yield {"type": "text_delta", "round": round_num + 1, "text": text}
                    _demo_pause(0.012)
            elif et == "tool_call_delta":
                yield {
                    "type": "tool_call_delta",
                    "round": round_num + 1,
                    "index": event.get("index", 0),
                    "id": event.get("id", ""),
                    "name": event.get("name", ""),
                    "arguments_delta": event.get("arguments_delta", ""),
                }
                _demo_pause()
            elif et == "tool_calls_ready":
                round_tool_calls = list(event.get("tool_calls", []))

        if not round_tool_calls:
            final_answer_parts.extend(round_text_parts)
            final_answer = "".join(final_answer_parts).strip()
            yield {
                "type": "final",
                "round": round_num + 1,
                "text": final_answer,
                "hits": hits_dump,
                "prompt_preview": prompt_preview,
                "tool_calls": all_tool_calls,
            }
            _demo_pause()
            break

        yield {
            "type": "tool_calls_ready",
            "round": round_num + 1,
            "tool_calls": round_tool_calls,
        }
        _demo_pause()

        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in round_tool_calls
                ],
            }
        )

        for tc in round_tool_calls:
            tool_name = tc.get("name", "")
            yield {
                "type": "status",
                "stage": "tool_executing",
                "round": round_num + 1,
                "name": tool_name,
                "message": f"正在执行工具：{tool_name}",
            }
            _demo_pause()
            try:
                arguments = json.loads(tc.get("arguments", "{}") or "{}")
            except json.JSONDecodeError:
                arguments = {}

            tool_result = mcp_registry.call_tool(tool_name, arguments)
            tool_output = tool_result.get("content", [{}])[0].get("text", "")
            all_tool_calls.append(
                {
                    "round": round_num + 1,
                    "name": tool_name,
                    "arguments": arguments,
                    "output": tool_output[:800],
                }
            )
            yield {
                "type": "tool_result",
                "round": round_num + 1,
                "name": tool_name,
                "arguments": arguments,
                "output": tool_output[:800],
            }
            _demo_pause()
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": tool_output,
                }
            )

        final_answer_parts.extend(round_text_parts)
    else:
        final_answer = "".join(final_answer_parts).strip() or "Agent did not produce a final answer within max rounds."
        yield {
            "type": "final",
            "round": max_rounds,
            "text": final_answer,
            "hits": hits_dump,
            "prompt_preview": prompt_preview,
            "tool_calls": all_tool_calls,
            "note": "max_rounds_reached",
        }
        _demo_pause()

    yield {"type": "done"}


# keep compatibility with old name used by /api/rag/ask/stream
# the new tool-aware agent stream is exposed via agent_answer_tool_stream()
