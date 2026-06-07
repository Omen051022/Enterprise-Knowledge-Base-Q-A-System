# 企业内部制度问答系统：架构说明

## 1. 架构总览

```mermaid
flowchart TD
    U[用户/员工] --> WEB[/demo 前端页面]
    WEB --> API[FastAPI 接口层]

    API --> RAGQ[/api/rag/ask\n/api/rag/ask/stream]
    API --> AG1[/api/agent/run]
    API --> AGM[/api/agent/run_multi]

    subgraph RAG["RAG 能力层"]
      RAGQ --> P1[Query 预处理]
      P1 --> E1[Embedding]
      E1 --> VEC[Milvus 向量检索]
      P1 --> KW[BM25 关键词检索]
      VEC --> FUSION[RRF 融合]
      KW --> FUSION
      FUSION --> RR[BGE Reranker\nCross-Encoder]
      RR --> PROMPT[Prompt 组装]
      PROMPT --> LLM[LLM 生成]
    end

    subgraph AGENT1["单 Agent 编排层"]
      AG1 --> PLANNER[PlannerAgent]
      PLANNER --> RETR1[Retriever Tool]
      PLANNER --> RESP1[Responder Tool]
      RESP1 --> OUT1[答案 + trace]
    end

    subgraph AGENTM["多 Agent 编排层（Orchestrator-Subagent）"]
      AGM --> ORCH[OrchestratorAgent]
      ORCH --> MSG1[A2A: retrieve]
      MSG1 --> RETR[RetrieverSubagent]
      RETR --> MSG2[A2A: retrieval_result]
      MSG2 --> REASON[ReasonerSubagent]
      REASON --> MSG3[A2A: draft_answer]
      MSG3 --> VERIFY[VerifierSubagent]
      VERIFY --> MSG4[A2A: verification_result]
      MSG4 --> OUT2[最终答案 + traces]
    end

    subgraph MEMORY["记忆层"]
      SM[短期记忆\nIn-Memory deque] 
      LM[长期记忆\nSQLite: data/long_memory.db]
    end

    PLANNER --> SM
    ORCH --> SM
    ORCH --> LM
    PLANNER --> LM

    subgraph DATA["数据层"]
      DOCS[(kb_docs.jsonl)]
      IDX[(rag_index.jsonl)]
      MIL[(Milvus Collection)]
    end

    DOCS --> IDX
    IDX --> MIL
    VEC --> MIL
```

---

## 2. 组件清单（位置 + 作用）

### 2.1 接口与页面
- `src/rag_agent/api.py`
- 作用：
  - 提供 HTTP API（问答、流式问答、单 Agent、多 Agent、记忆查询）
  - 内嵌前端页面 `/demo`
  - 挂载静态资源（背景图）

### 2.2 RAG 主流程
- `src/rag_agent/pipeline.py`
- 作用：
  - `build_index()`：构建索引（本地索引 + Milvus 向量集合）
  - `rag_answer()`：非流式问答
  - `rag_answer_stream()`：流式问答
  - `rag_retrieve()`：仅检索能力（供 Agent 工具调用）

### 2.3 文本处理
- `src/rag_agent/preprocessing.py`
- 作用：
  - 文本清洗
  - Chunk 切分（含 overlap）

### 2.4 Embedding
- `src/rag_agent/embeddings.py`
- 作用：
  - Embedding Provider 抽象
  - 当前默认 BGE 语义 embedding（`BAAI/bge-small-zh-v1.5`）

### 2.5 检索与融合
- `src/rag_agent/retrieval.py`
- 作用：
  - 向量检索（Milvus）
  - BM25 检索
  - RRF 融合
  - BGE reranker（Cross-Encoder 精排）

### 2.6 向量数据库适配
- `src/rag_agent/milvus_store.py`
- 作用：
  - 连接 Milvus（本地 Milvus Lite）
  - 创建 collection/index（HNSW + IP）
  - 向量写入与 ANN 搜索

### 2.7 Prompt 工程
- `src/rag_agent/prompting.py`
- 作用：
  - 系统提示词与上下文格式化
  - 来源引用约束

### 2.8 模型调用层
- `src/rag_agent/llm.py`
- 作用：
  - LLM Provider 抽象
  - 支持本地规则模型与 OpenAI 兼容 API
  - 支持流式输出

### 2.9 单 Agent 编排
- `src/rag_agent/agent.py`
- 作用：
  - Planner 路由（关键词/追问判断）
  - 工具调用（检索 -> 回答）
  - 输出 trace

### 2.10 多 Agent 编排（A2A）
- `src/rag_agent/a2a_protocol.py`
- 作用：
  - 定义 A2A 消息结构（message_id, sender, receiver, intent, payload, status）

- `src/rag_agent/multi_agent.py`
- 作用：
  - Orchestrator 调度子 Agent
  - Retriever/Reasoner/Verifier 协作
  - A2A traces 汇总

### 2.11 记忆系统
- `src/rag_agent/memory.py`
- 作用：短期记忆（进程内，session 维度）

- `src/rag_agent/long_memory.py`
- 作用：长期记忆（SQLite 持久化 + 相关历史检索）

### 2.12 配置中心
- `src/rag_agent/config.py`
- 作用：
  - 模型、向量后端、Milvus 参数
  - 路径与检索参数（top_k/final_k/chunk 等）

---

## 3. 关键数据与存储

- `data/kb_docs.jsonl`：原始制度文档
- `data/rag_index.jsonl`：离线索引与元数据快照
- `data/long_memory.db`：长期记忆数据库（SQLite）
- Milvus Collection：向量索引与 ANN 检索数据

---

## 4. 用到的核心技术

- **FastAPI**：接口层
- **SSE**：流式输出
- **Milvus / Milvus Lite**：向量数据库
- **BM25 (rank-bm25)**：关键词检索
- **RRF**：检索融合
- **Rerank（BGE Cross-Encoder）**：对候选集做精排，提升最终上下文相关性
- **OpenAI 兼容 API**：生成模型接入
- **SQLite**：长期记忆持久化
- **Multi-Agent + A2A 协议**：多智能体编排与协作通信

---

## 5. 项目形态判断

该系统整体形态为：
- **Agentic Workflows**（以流程可控为主）
- 内含 **Multi-Agent Orchestration**（orchestrator-subagent）
- 非完全自治型纯 Agent（仍有工程编排边界与治理约束）
