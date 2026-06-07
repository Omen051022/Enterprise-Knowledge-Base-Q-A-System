from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .a2a_protocol import A2AMessage, A2ATrace, new_message
from .long_memory import add_memory, format_relevant_context
from .memory import GLOBAL_MEMORY
from .pipeline import agent_answer, rag_retrieve


@dataclass
class MultiAgentResult:
    session_id: str
    final_answer: str
    traces: list[A2ATrace]
    artifacts: dict[str, Any]


class RetrieverSubagent:
    name = "retriever"

    def handle(self, msg: A2AMessage) -> A2AMessage:
        query = msg.payload.get("query", "")
        data = rag_retrieve(query)
        hits = data.get("hits", [])
        refs = [h["chunk"]["chunk_id"] for h in hits]
        return new_message(
            session_id=msg.session_id,
            sender=self.name,
            receiver="orchestrator",
            intent="retrieval_result",
            payload={"query": query, "hits": hits},
            context_refs=refs,
        )


class ReasonerSubagent:
    name = "reasoner"

    def handle(self, msg: A2AMessage) -> A2AMessage:
        query = msg.payload.get("query", "")
        data = agent_answer(query)
        return new_message(
            session_id=msg.session_id,
            sender=self.name,
            receiver="orchestrator",
            intent="draft_answer",
            payload={
                "answer": data.get("answer", ""),
                "prompt_preview": data.get("prompt_preview", ""),
                "hits": data.get("hits", []),
            },
            context_refs=[h["chunk"]["chunk_id"] for h in data.get("hits", [])],
        )


class VerifierSubagent:
    name = "verifier"

    def handle(self, msg: A2AMessage) -> A2AMessage:
        answer = msg.payload.get("answer", "")
        hits = msg.payload.get("hits", [])
        has_sources = len(hits) > 0
        verdict = "ok" if has_sources and "来源" in answer else "need_more"
        note = "引用完整" if verdict == "ok" else "缺少来源约束或未命中片段"
        out = new_message(
            session_id=msg.session_id,
            sender=self.name,
            receiver="orchestrator",
            intent="verification_result",
            payload={"verdict": verdict, "note": note},
            context_refs=[h["chunk"]["chunk_id"] for h in hits],
        )
        out.status = verdict if verdict in ("ok", "need_more") else "error"
        return out


class OrchestratorAgent:
    name = "orchestrator"

    def __init__(self) -> None:
        self.retriever = RetrieverSubagent()
        self.reasoner = ReasonerSubagent()
        self.verifier = VerifierSubagent()

    def _trace(self, hop: int, msg: A2AMessage, summary: str) -> A2ATrace:
        return A2ATrace(
            hop=hop,
            sender=msg.sender,
            receiver=msg.receiver,
            intent=msg.intent,
            status=msg.status,
            summary=summary,
        )

    def _rewrite_with_memory(self, session_id: str, user_input: str) -> str:
        short_mem = GLOBAL_MEMORY.summary_text(session_id=session_id, limit=6)
        long_mem = format_relevant_context(session_id=session_id, query=user_input, top_k=3)
        mem = (short_mem + ("\n" + long_mem if long_mem else "")).strip()
        follow_markers = ["continue", "detail", "继续", "展开", "再详细", "刚才", "上一个"]
        if mem and any(x in user_input.lower() for x in follow_markers):
            return f"基于历史对话补全问题：\n历史:\n{mem}\n\n当前问题:{user_input}"
        return user_input

    def run(self, user_input: str, session_id: str = "default") -> MultiAgentResult:
        traces: list[A2ATrace] = []  # 用来记录整个多智能体链路中每一跳的通信轨迹，方便调试和面试展示。

        query = self._rewrite_with_memory(session_id, user_input)  # 先把用户问题做一次记忆补全改写，追问时能带上上下文。

        # Hop1：Orchestrator 把“检索任务”发给 Retriever 子 Agent。
        m1 = new_message(session_id, self.name, self.retriever.name, "retrieve", {"query": query})
        traces.append(self._trace(1, m1, "dispatch retrieval"))  # 记录第 1 跳：调度检索任务。
        m2 = self.retriever.handle(m1)  # Retriever 真正执行检索，返回命中的知识片段。
        traces.append(self._trace(2, m2, f"retrieved {len(m2.payload.get('hits', []))} hits"))  # 记录第 2 跳：检索结果返回。

        # Hop2：Orchestrator 把“基于检索结果生成答案”的任务发给 Reasoner 子 Agent。
        m3 = new_message(session_id, self.name, self.reasoner.name, "reason", {"query": query}, m2.context_refs)
        traces.append(self._trace(3, m3, "dispatch reasoning"))  # 记录第 3 跳：调度推理任务。
        m4 = self.reasoner.handle(m3)  # Reasoner 读取检索上下文并生成草稿答案。
        traces.append(self._trace(4, m4, "draft answer generated"))  # 记录第 4 跳：草稿答案生成完成。

        # Hop3：Orchestrator 把“答案校验”任务发给 Verifier 子 Agent。
        m5 = new_message(
            session_id,  # 继续沿用同一个会话，确保记忆和轨迹都能串起来。
            self.name,  # 当前发起方是编排器本身。
            self.verifier.name,  # 接收方是负责校验的 Verifier。
            "verify",  # 这一步的意图是做答案和引用完整性校验。
            {"answer": m4.payload.get("answer", ""), "hits": m4.payload.get("hits", [])},  # 把草稿答案和命中的片段一起给校验器。
            m4.context_refs,  # 把 Reasoner 依赖的上下文引用也传过去，方便校验链路完整性。
        )
        traces.append(self._trace(5, m5, "dispatch verification"))  # 记录第 5 跳：调度校验任务。
        m6 = self.verifier.handle(m5)  # Verifier 根据答案和引用情况做最终判定。
        traces.append(self._trace(6, m6, m6.payload.get("note", "verification done")))  # 记录第 6 跳：校验结果返回。

        final_answer = m4.payload.get("answer", "")  # 默认把 Reasoner 的草稿答案作为最终答案。
        if m6.payload.get("verdict") != "ok":  # 如果校验器觉得来源不完整或需要补充，就追加提醒。
            final_answer += "\n\n[Verifier] 请补充或核对来源信息。"

        GLOBAL_MEMORY.add(session_id, "user", user_input)  # 写入短期记忆：用户这轮输入。
        GLOBAL_MEMORY.add(session_id, "assistant", final_answer[:1200])  # 写入短期记忆：助手这轮输出，做长度截断避免太长。
        add_memory(session_id, "user", user_input)  # 写入长期记忆：把用户输入持久化到 SQLite。
        add_memory(session_id, "assistant", final_answer[:1200])  # 写入长期记忆：把最终答案持久化，供后续语义检索。

        return MultiAgentResult(  # 返回统一结构，便于 API 层和前端直接消费。
            session_id=session_id,  # 本次会话 ID，前端可以按会话切换任务。
            final_answer=final_answer,  # 多智能体协作后的最终答案。
            traces=traces,  # 详细轨迹，面试时重点展示“怎么走的”。
            artifacts={  # 附带中间产物，方便调试和解释整个链路。
                "query_used": query,  # 最终真正送去检索/推理的问题文本，包含记忆补全结果。
                "hits": m4.payload.get("hits", []),  # Reasoner 看到的命中文档片段。
                "prompt_preview": m4.payload.get("prompt_preview", ""),  # Reasoner 使用的 prompt 预览，方便检查上下文拼接。
                "verification": m6.payload,  # 校验器的判定结果，例如 ok / need_more。
                "memory_preview": GLOBAL_MEMORY.summary_text(session_id=session_id, limit=6),  # 短期记忆预览，展示最近几轮对话。
                "long_memory_preview": format_relevant_context(session_id=session_id, query=user_input, top_k=3),  # 长期记忆召回结果，展示持久化记忆是否生效。
            },
        )
