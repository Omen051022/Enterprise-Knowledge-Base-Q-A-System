# 企业内部制度问答系统 · 面试手册（应用开发岗）

## 1. 30 秒项目介绍
我做了一个面向企业内部制度咨询场景的问答系统，主要解决“制度分散、口径不一致、回复不可追溯”的问题。系统底层是 RAG（清洗、切片、向量化、混合检索、BGE reranker、Prompt 约束），上层是 Multi-Agent 编排（Orchestrator + Retriever/Reasoner/Verifier）、MCP 工具调用和会话记忆，支持同步问答、SSE 流式问答与多轮追问。

---

## 2. 面试官高频问题与参考答案

### Q1：这个项目要解决什么实际问题？
A：主要解决企业内部制度答疑效率低和口径不一致的问题。员工问报销、采购、SLA 时，不用反复找人，系统可给出带来源引用的统一答案。

### Q2：为什么不是纯 LLM 问答？
A：纯 LLM 容易幻觉且不可追溯。这个系统用检索增强和引用约束，让答案有证据、有边界，适合制度类场景。

### Q3：检索是怎么做的？
A：Milvus 向量召回 + BM25 关键词召回，两路用 RRF 融合，再用 BGE reranker 做 Cross-Encoder 精排，最后仅把高相关片段送入 LLM。

### Q4：Agent 在你项目里起什么作用？
A：Agent 是编排层，不是简单函数调用。Orchestrator 负责拆解与调度，Subagent 分别负责检索、生成和校验，结果以 A2A 消息回传并记录 trace。

### Q5：你这个项目是纯 agent 还是 workflow？
A：最准确是 Agentic Workflows。既有流程边界（可控），又有决策与协作（agent 特征）。

### Q6：历史记忆怎么做？
A：按 session_id 存储短期对话历史，追问场景下由 Planner 做 memory-aware 改写，提高多轮问答连贯性。

### Q7：如何定位“答不准”？
A：先看 hits 是否含正确片段。若没有，是检索问题；若有但答错，是生成问题。再结合 trace 和分数分布细化定位。

---

## 3. 你可以主动强调的亮点
1. 从“能答”升级为“可追溯、可观测、可维护”的制度问答系统。
2. Multi-Agent 架构清晰：Orchestrator / Retriever / Reasoner / Verifier。
3. 引入 A2A 协议消息，避免模块强耦合，便于后续扩展新子 Agent。
4. 支持多轮记忆与流式输出，兼顾问答质量与用户体验。
5. 真实排障经验：BOM 编码问题、Milvus 本地锁冲突、运行时依赖问题。

---

## 4. 现场演示流程（企业制度场景）

### 4.1 启动与准备
```bash
cd /d "C:\Users\asus\OneDrive\Desktop\ai project"
set VECTOR_BACKEND=milvus
set LLM_PROVIDER=local
C:\Users\asus\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe scripts\build_index.py
C:\Users\asus\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe scripts\run_api.py
```

打开：
- `http://127.0.0.1:8000/demo`
- `http://127.0.0.1:8000/docs`

### 4.2 演示步骤（3 分钟）
1. 制度问答：输入“差旅报销上限是多少？”点击“制度问答”，展示引用来源。
2. 流式问答：输入“SLA里P1响应时限是多少？”点击“流式回复”，展示实时输出。
3. 多Agent：点击“多Agent协作”，展示 trace 与 verifier 结果。
4. Agent工具流式：点击“Agent工具流式”，展示 text delta / tool_call / tool_result / final 事件。
5. 本地测试流式：如果当前环境没有 `HF_TOKEN`，点击“本地测试流式”，展示不依赖 BGE/CrossEncoder 的完整工具流式链路。
5. 多轮记忆（在 /docs）：
   - `POST /api/agent/run_multi`（session_id=demo1，问题1）
   - `POST /api/agent/run_multi`（同 session_id，追问）
   - `GET /api/agent/memory/demo1` 查看历史。

### 4.3 面试口播重点
- “这个回答不是直接编的，后面有命中片段和来源。”
- “多Agent是可观测执行，不是黑盒。”
- “同一会话追问会触发历史改写，提高连贯性。”

---

## 5. 备用排障话术
1. 页面无输出：先看 `/health` 是否 200。
2. Agent 不走记忆：确认两轮请求 `session_id` 一致。
3. Milvus 异常：先重新 `build_index`，确认 `VECTOR_BACKEND=milvus`。
4. 流式体验差：先用 `LLM_PROVIDER=local` 确认链路，再切 openai。

---

## 6. Agent 学习路径（从 0 到面试可用）

### 阶段 A（3-5 天）：基础
- 学：LLM API、SSE、Prompt 基础、Function Calling 概念。
- 做：实现一个最小同步+流式 chat 接口。
- 验收：能清楚解释 token 流式输出和 tool calling 流程。

### 阶段 B（1 周）：单 Agent 工程化
- 学：工具 schema、参数校验、失败兜底、重试。
- 做：2-3 个工具（检索/计算/外部查询）并记录 trace。
- 验收：可展示一次失败恢复路径。

### 阶段 C（1 周）：RAG 融合
- 学：Chunking、Embedding 一致性、Recall@K、RRF、Cross-Encoder Rerank。
- 做：让 Agent 调用 RAG 工具，而非直接回答。
- 验收：能区分检索问题和生成问题。

### 阶段 D（1 周）：多轮记忆与路由
- 学：session 记忆、follow-up 改写、规则/LLM路由。
- 做：同 session 两轮追问触发记忆改写。
- 验收：返回 reason/trace/memory 并可解释。

### 阶段 E（1 周）：多 Agent 协作
- 学：Orchestrator-Subagent、A2A 协议、角色边界。
- 做：至少 3 个子 Agent（Retriever/Reasoner/Verifier）。
- 验收：能展示完整 hop trace 与结果汇总。

### 阶段 F（持续）：生产化
- 学：监控、日志、限流、熔断、权限、安全防注入。
- 做：加入评估集和回归测试。
- 验收：能回答“如何上线、监控、回滚、扩展”。

---

## 7. 一句话收尾
这是一个面向企业内部制度答疑的 Agentic Workflows 系统：不仅能回答，还能给出处、可解释执行过程，并支持多轮连续咨询。
