from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Iterator

from .config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
from .models import RetrievalHit


class LLMProvider(ABC):
    @abstractmethod
    def answer(self, question: str, prompt: str, hits: list[RetrievalHit]) -> str:
        raise NotImplementedError

    def answer_stream(self, question: str, prompt: str, hits: list[RetrievalHit]) -> Iterator[str]:
        yield self.answer(question, prompt, hits)

    def answer_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> dict:
        raise NotImplementedError

    def answer_with_tools_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> Iterator[str]:
        for event in self.answer_with_tools_stream_events(messages, tools):
            if event.get("type") == "text_delta":
                yield event.get("text", "")

    def answer_with_tools_stream_events(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> Iterator[dict[str, Any]]:
        result = self.answer_with_tools(messages, tools)
        for tc in result.get("tool_calls", []):
            yield {
                "type": "tool_call_ready",
                "tool_calls": [tc],
            }
        content = result.get("content", "")
        if content:
            yield {"type": "text_delta", "text": content}


class LocalRuleLLM(LLMProvider):
    def _tool_names(self, tools: list[dict] | None) -> set[str]:
        names = set()
        for t in tools or []:
            fn = t.get("function", {})
            if fn.get("name"):
                names.add(fn["name"])
        return names

    def _last_tool_name(self, messages: list[dict]) -> str | None:
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                tc = m["tool_calls"][0]
                fn = tc.get("function", {})
                return fn.get("name")
        return None

    def _last_tool_content(self, messages: list[dict]) -> str:
        for m in reversed(messages):
            if m.get("role") == "tool":
                return str(m.get("content", ""))
        return ""

    def _chunk_text(self, text: str, size: int = 18) -> Iterator[str]:
        for i in range(0, len(text), size):
            yield text[i : i + size]

    def answer(self, question: str, prompt: str, hits: list[RetrievalHit]) -> str:
        if not hits:
            return "结论：资料中未提供足够信息。\n依据：未检索到有效片段。\n来源：无"
        top = hits[0]
        sources = [f"- {h.chunk.title}({h.chunk.chunk_id})" for h in hits]
        return (
            f"结论：根据检索结果，最相关内容来自《{top.chunk.title}》，可直接回答该问题。\n"
            f"依据：命中片段得分最高（score={top.score:.3f}），并且包含与问题高度重合的关键词。\n"
            f"来源：\n" + "\n".join(sources)
        )

    def answer_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> dict:
        user_content = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        tool_names = self._tool_names(tools)
        last_tool_name = self._last_tool_name(messages)
        last_tool_content = self._last_tool_content(messages)

        if not tool_names:
            return {"content": f"[LocalLLM] Question: {user_content}"}

        # First turn: call search_kb.
        if last_tool_name is None and "search_kb" in tool_names:
            return {
                "tool_calls": [
                    {
                        "id": "local-call-1",
                        "name": "search_kb",
                        "arguments": json.dumps({"query": user_content}, ensure_ascii=False),
                    }
                ],
                "content": "",
            }

        # Second turn: after search, call answer_with_rag.
        if last_tool_name == "search_kb" and "answer_with_rag" in tool_names:
            return {
                "tool_calls": [
                    {
                        "id": "local-call-2",
                        "name": "answer_with_rag",
                        "arguments": json.dumps({"query": user_content}, ensure_ascii=False),
                    }
                ],
                "content": "",
            }

        # Final turn: synthesize answer from tool output.
        if last_tool_name == "answer_with_rag" and last_tool_content:
            try:
                tool_data = json.loads(last_tool_content) if last_tool_content.startswith("{") else {"text": last_tool_content}
            except:
                tool_data = {"text": last_tool_content}
            
            hits = tool_data.get("hits", [])
            if hits and isinstance(hits, list):
                top_hit = hits[0] if isinstance(hits[0], dict) else {}
                chunk = top_hit.get("chunk", {})
                text_content = chunk.get("text", "")
                title = chunk.get("title", "未知文档")
                score = top_hit.get("score", 0)
                
                answer = f"根据《{title}》制度规定：\n\n{text_content}\n\n"
                if len(hits) > 1:
                    answer += f"\n补充信息：\n"
                    for i, h in enumerate(hits[1:3], 2):
                        if isinstance(h, dict):
                            c = h.get("chunk", {})
                            answer += f"{i}. 《{c.get('title', '未知')}》：{c.get('text', '')[:100]}...\n"
                
                answer += f"\n来源：《{title}》（相关度：{score:.2%}）"
                return {"content": answer}
            
            return {
                "content": (
                    f"根据检索结果：\n\n{last_tool_content[:800]}\n\n"
                    f"来源：知识库检索"
                )
            }

        if last_tool_content:
            return {
                "content": (
                    "结论：根据工具结果，问题可回答。\n"
                    f"依据：\n{last_tool_content[:1200]}\n"
                    "来源：工具结果。"
                )
            }

        return {"content": f"[LocalLLM] Received messages with {len(tools or [])} tools. Question: {user_content}"}

    def answer_with_tools_stream_events(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> Iterator[dict[str, Any]]:
        result = self.answer_with_tools(messages, tools)
        if result.get("tool_calls"):
            for tc in result["tool_calls"]:
                yield {
                    "type": "tool_call_delta",
                    "index": 0,
                    "id": tc["id"],
                    "name": tc["name"],
                    "arguments_delta": tc["arguments"],
                }
            yield {"type": "tool_calls_ready", "tool_calls": result["tool_calls"]}
            return

        content = result.get("content", "")
        for chunk in self._chunk_text(content):
            yield {"type": "text_delta", "text": chunk}


class OpenAIResponsesLLM(LLMProvider):
    def __init__(self) -> None:
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("openai package not installed") from e

        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is empty")

        kwargs = {"api_key": OPENAI_API_KEY}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        self.client = OpenAI(**kwargs)

    def answer(self, question: str, prompt: str, hits: list[RetrievalHit]) -> str:
        resp = self.client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=0.2,
        )
        text = getattr(resp, "output_text", None)
        if text:
            return text
        return str(resp)

    def answer_stream(self, question: str, prompt: str, hits: list[RetrievalHit]) -> Iterator[str]:
        with self.client.responses.stream(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=0.2,
        ) as stream:
            for event in stream:
                et = getattr(event, "type", "")
                if et == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        yield delta

    def answer_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> dict:
        """Chat Completions with MCP tool definitions + messages."""
        kwargs: dict[str, Any] = {
            "model": OPENAI_MODEL,
            "messages": messages,
            "temperature": 0.2,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        if msg.tool_calls:
            return {
                "tool_calls": [
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                    for tc in msg.tool_calls
                ],
                "content": msg.content or "",
            }
        return {"content": msg.content or ""}

    def answer_with_tools_stream_events(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> Iterator[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "model": OPENAI_MODEL,
            "messages": messages,
            "temperature": 0.2,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        tool_calls_acc: dict[int, dict[str, str]] = defaultdict(lambda: {"id": "", "name": "", "arguments": ""})
        saw_tool_calls = False
        for chunk in self.client.chat.completions.create(**kwargs):
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta is None:
                continue

            if getattr(delta, "content", None):
                yield {"type": "text_delta", "text": delta.content}

            if getattr(delta, "tool_calls", None):
                saw_tool_calls = True
                for tc in delta.tool_calls:
                    idx = getattr(tc, "index", 0) or 0
                    entry = tool_calls_acc[idx]
                    if getattr(tc, "id", None):
                        entry["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            entry["arguments"] += fn.arguments
                    yield {
                        "type": "tool_call_delta",
                        "index": idx,
                        "id": entry["id"],
                        "name": entry["name"],
                        "arguments_delta": getattr(getattr(tc, "function", None), "arguments", "") or "",
                    }

        if saw_tool_calls and tool_calls_acc:
            ordered = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
            yield {"type": "tool_calls_ready", "tool_calls": ordered}

    def answer_with_tools_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> Iterator[str]:
        for event in self.answer_with_tools_stream_events(messages, tools):
            if event.get("type") == "text_delta":
                yield event.get("text", "")


def build_llm_provider(name: str) -> LLMProvider:
    if name == "local":
        return LocalRuleLLM()
    if name == "openai":
        return OpenAIResponsesLLM()
    raise ValueError(f"unsupported llm provider: {name}")
