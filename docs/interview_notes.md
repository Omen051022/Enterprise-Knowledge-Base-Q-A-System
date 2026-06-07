# Interview Notes (RAG + Agent)

## 项目一句话
一个面向企业知识库问答的轻量 Agent：离线构建索引，在线做 Hybrid Retrieval + Rerank，最终用受约束 Prompt 生成带引用回答。

## 你可以这样讲
1. 先讲链路：加载/清洗/切片/embedding/索引 -> query处理 -> 混合检索 -> rerank -> prompt -> 生成。
2. 再讲关键决策：
   - 离线在线 embedding 一致
   - top_k=8, final_k=3，降低上下文噪声
   - RRF 融合向量与关键词，兼顾语义和精确术语
3. 最后讲可观测性：
   - 能打印 hits 与分数
   - 可构建 Recall@K 评估集

## Agent 设计
- Tool1: search_kb（只检索）
- Tool2: answer_with_rag（检索+生成）
- 先计划再执行，展示“可控工具调用”能力

## 可回答的面试追问
- Embedding vs Rerank：粗筛 vs 精排
- 为什么不是 top-20：噪声升高，注意力稀释
- 为什么要结构化输出：降低概率漂移，便于下游消费
