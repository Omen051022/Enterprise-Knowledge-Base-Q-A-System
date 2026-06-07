from __future__ import annotations

from dataclasses import dataclass

from .long_memory import add_memory, format_relevant_context
from .memory import GLOBAL_MEMORY
from .pipeline import agent_answer, rag_retrieve
from .mcp import MCPToolParam, MCPRegistry
from .tools import ToolResult, ToolSpec


@dataclass
class Plan:
    route: str
    rewritten_query: str
    reason: str


class PlannerAgent:
    """Decision layer: choose route and optionally rewrite query with memory."""

    def plan(self, user_input: str, memory_text: str) -> Plan:
        text = user_input.lower().strip()

        # Memory-aware follow-up detection
        follow_up_markers = ["继续", "刚才", "上一个", "这个", "那个", "它", "再详细", "展开", "continue", "detail"]
        is_follow = any(x in user_input for x in follow_up_markers)

        if is_follow and memory_text:
            rewritten = f"基于历史对话补全问题：\n历史:\n{memory_text}\n\n当前问题:{user_input}"
            return Plan(route="retrieve_then_answer", rewritten_query=rewritten, reason="follow_up_with_memory")

        if "先查" in user_input or "先搜索" in user_input or "search" in text:
            return Plan(route="retrieve_then_answer", rewritten_query=user_input, reason="explicit_search")

        return Plan(route="answer_direct", rewritten_query=user_input, reason="default")


class RetrieverAgent:
    def run(self, query: str) -> ToolResult:
        data = rag_retrieve(query)
        hits = data.get("hits", [])
        lines = ["检索结果:"]
        if not hits:
            lines.append("未命中知识片段")
        else:
            for i, h in enumerate(hits, start=1):
                lines.append(f"{i}. {h['chunk']['title']} | {h['chunk']['chunk_id']} | score={h['score']:.3f}")
        return ToolResult(tool="search_kb", ok=True, output="\n".join(lines), meta={"hits": hits})


class ResponderAgent:
    def run(self, query: str) -> ToolResult:
        data = agent_answer(query)
        return ToolResult(
            tool="answer_with_rag",
            ok=True,
            output=data.get("answer", ""),
            meta={"hits": data.get("hits", []), "prompt_preview": data.get("prompt_preview", "")},
        )


class CoordinatorAgent:
    """Multi-agent coordinator with tool abstraction + memory."""

    def __init__(self) -> None:
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent()
        self.responder = ResponderAgent()
        self.tools = {
            "search_kb": ToolSpec("search_kb", "retrieve top chunks from KB", self.retriever.run),
            "answer_with_rag": ToolSpec("answer_with_rag", "generate grounded answer", self.responder.run),
        }
        # Register MCP tools
        self.mcp = MCPRegistry()
        self.mcp.register(
            name="search_kb",
            description="search knowledge base for relevant document chunks",
            fn=lambda query: self.retriever.run(query).output,
            params=[MCPToolParam(name="query", type="string", description="search query string", required=True)],
        )
        self.mcp.register(
            name="answer_with_rag",
            description="generate a grounded answer using RAG pipeline",
            fn=lambda query: self.responder.run(query).output,
            params=[MCPToolParam(name="query", type="string", description="user question", required=True)],
        )

    def run(self, user_input: str, session_id: str = "default") -> dict:
        short_memory = GLOBAL_MEMORY.summary_text(session_id=session_id, limit=6)
        long_memory = format_relevant_context(session_id=session_id, query=user_input, top_k=3)
        memory_text = (short_memory + ("\n" + long_memory if long_memory else "")).strip()
        plan = self.planner.plan(user_input=user_input, memory_text=memory_text)

        trace: list[dict] = [{"stage": "plan", "route": plan.route, "reason": plan.reason}]
        outputs: list[str] = []

        if plan.route == "retrieve_then_answer":
            r1 = self.tools["search_kb"].fn(plan.rewritten_query)
            trace.append({"stage": "tool", "tool": r1.tool, "ok": r1.ok})
            outputs.append(f"[Tool:{r1.tool}]\n{r1.output}")

            r2 = self.tools["answer_with_rag"].fn(plan.rewritten_query)
            trace.append({"stage": "tool", "tool": r2.tool, "ok": r2.ok})
            outputs.append(f"[Tool:{r2.tool}]\n{r2.output}")
            final_answer = r2.output
            hits = r2.meta.get("hits", [])
        else:
            r = self.tools["answer_with_rag"].fn(plan.rewritten_query)
            trace.append({"stage": "tool", "tool": r.tool, "ok": r.ok})
            outputs.append(f"[Tool:{r.tool}]\n{r.output}")
            final_answer = r.output
            hits = r.meta.get("hits", [])

        GLOBAL_MEMORY.add(session_id, "user", user_input)
        GLOBAL_MEMORY.add(session_id, "assistant", final_answer[:1200])
        add_memory(session_id, "user", user_input)
        add_memory(session_id, "assistant", final_answer[:1200])

        return {
            "session_id": session_id,
            "question": user_input,
            "plan": {"route": plan.route, "reason": plan.reason},
            "trace": trace,
            "output": "\n\n".join(outputs),
            "final_answer": final_answer,
            "hits": hits,
            "memory_preview": GLOBAL_MEMORY.summary_text(session_id=session_id, limit=6),
            "long_memory_preview": format_relevant_context(session_id=session_id, query=user_input, top_k=3),
        }


# Backward-compatible alias for existing endpoint
DemoAgent = CoordinatorAgent
