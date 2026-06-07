# 企业内部制度问答系统（Multi-Agent + RAG）

一个可运行的小型项目，面向企业内部制度咨询场景：
- RAG 全链路（文档清洗、切片、向量化、索引、检索、BGE reranker、Prompt）
- Multi-Agent 编排（Orchestrator + Subagents，A2A 协议消息）
- 会话记忆（session 级多轮追问）
- FastAPI + SSE + OpenAI 兼容 API 接入

## 1. 环境准备

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 配置环境变量

本地演示模式：
```bash
set LLM_PROVIDER=local
set VECTOR_BACKEND=milvus
```

OpenAI 模式：
```bash
set LLM_PROVIDER=openai
set OPENAI_API_KEY=你的key
set OPENAI_MODEL=gpt-5-mini
```

## 3. 构建索引与CLI验证

```bash
python scripts/build_index.py
python scripts/ask.py "差旅报销上限是多少？"
python scripts/agent_chat.py "search reimbursement policy"
```

## 4. 启动服务

```bash
python scripts/run_api.py
```

页面与接口：
- 可视化页面：`GET /demo`
- 健康检查：`GET /health`
- 制度问答：`POST /api/rag/ask`
- 流式问答：`POST /api/rag/ask/stream`
- Agent工具流式：`POST /api/agent/run_stream`
- 本地测试流式：`POST /api/agent/run_stream_test`（不依赖 HF / BGE / CrossEncoder）
- 单Agent：`POST /api/agent/run`
- 多Agent：`POST /api/agent/run_multi`
- 会话记忆：`GET /api/agent/memory/{session_id}`

## 5. 技术要点

- 检索架构：Milvus 向量召回 + BM25 关键词召回 + RRF 融合 + BGE reranker（Cross-Encoder）。
- Prompt 约束：仅基于制度资料回答，资料不足时明确兜底，并输出来源。
- Agent 工具调用：支持 MCP 工具定义、tool_calls 解析与流式事件展示。
- Multi-Agent：Orchestrator 调度 Retriever/Reasoner/Verifier，通过 A2A 消息协作。
- 可观测性：返回 plan/trace/hits/prompt_preview，便于定位检索侧或生成侧问题。
