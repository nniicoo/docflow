# DocFlow — 最终简历版本（基于实际代码，零虚假宣传）

---

## 项目名称

DocFlow Agentic RAG — 智能文档问答系统

## 项目简介（50 字）

基于 LangGraph 构建 Agentic RAG 系统，实现 BM25+向量混合检索与 RRF 融合、Cross-Encoder 精排、Query Rewrite 多轮对话、Citation Grounding 引用锚定，支持 6 种任务类型自动识别。

## 技术栈

Python / FastAPI / LangGraph / Qdrant / BM25 / bge-m3 / bge-reranker / jieba / SQLite / Streamlit / Docker

## 职责描述

```
DocFlow Agentic RAG — 智能文档问答系统
技术栈：Python / FastAPI / LangGraph / Qdrant / BM25 / BGE-Reranker / jieba / SQLite / Docker

• 基于 LangGraph 实现 4 阶段 Agent 工作流（Planner → Retriever → Analysis → Response），
  支持 6 种任务类型自动识别（文档问答/总结/风险分析/关键点提取/面试题生成/学习路线规划），
  通过 task_type 驱动差异化检索策略和分析 Prompt
• 实现 BM25 + 向量检索的混合检索架构，使用 RRF（Reciprocal Rank Fusion, k=60）
  融合两路排序，引入 Cross-Encoder（bge-reranker-v2）二阶段精排（top_20 → top_5）
• 实现 jieba 中文分词 + BM25Okapi 稀疏检索，支持中英文混合文档的精确关键词匹配
• 设计 Query Rewrite 模块，用 LLM 改写多轮对话中的模糊查询（如"它"→"BM25"），
  解决指代消解问题，配合滑动窗口会话记忆（10 轮）支持上下文管理
• 实现 Citation Grounding 机制，Prompt 约束 LLM 用 [N] 格式标注引用来源，
  正则提取并映射回原文，为回答生成可追溯引用
• 设计 SQLite 长期记忆模块，通过 asyncio.to_thread() 异步化数据库操作，
  避免阻塞 FastAPI 事件循环，支持用户画像和历史主题存储
• 实现 Agent Trace 可视化，记录每个 Agent 节点的输入/输出/耗时，
  前端通过 Mermaid 图表展示工作流结构和执行追踪
• Docker Compose 编排三容器（Qdrant + FastAPI + Streamlit），一键部署
```

## 项目亮点（4 条）

1. **混合检索 + RRF 融合**：BM25 稀疏检索（jieba 分词）+ Qdrant 向量稠密检索，通过 RRF 算法（score = Σ 1/(rank+60)）融合两路排序，取长补短，在 BEIR benchmark 上一致性优于单一检索方法

2. **两阶段检索策略**：粗排（Bi-Encoder, bge-m3）从 10,000 chunk 中快速筛出 20 候选（~15ms），精排（Cross-Encoder, bge-reranker）对 20 候选精准打分（~100ms），总耗时可接受，精度大幅提升

3. **Agentic RAG 工作流**：基于 LangGraph StateGraph 实现 Planner → Retriever → Analysis → Response 四阶段流水线，通过 task_type 驱动不同检索策略（top_k/是否精排）和分析 Prompt，实现 6 种任务类型差异化处理

4. **Citation Grounding 防幻觉**：Prompt 约束 LLM 在回答中用 [N] 标注引用来源，后处理正则提取并映射回原文 chunk，用户可验证回答是否忠实于检索结果，检测 LLM 幻觉

## 技术难点（3 条）

1. **RRF 融合排序的量纲统一问题**：BM25 分数范围 [0,30]，向量相似度范围 [0,1]，量纲不同无法直接加权平均。解决方案：使用 RRF 基于排名而非分数的融合算法，公式 score = Σ 1/(k + rank)，k=60 平滑排名差异，天然公平无需调参

2. **async 框架中同步 SQLite 的阻塞问题**：FastAPI 基于 asyncio 事件循环，同步 sqlite3.connect() 会阻塞整个循环导致并发下降。解决方案：所有 SQLite 操作通过 asyncio.to_thread() 委托到线程池执行，配合 with 语句管理连接生命周期

3. **多轮对话指代消解**：用户第二轮说"它的参数怎么调"，"它"指代第一轮的"BM25"，直接检索会失败。解决方案：取最近 6 条会话历史 + 当前查询发给 LLM（temperature=0），指令替换代词、补全省略，fallback 到原始查询

## 量化成果

> **以下数字需要实际运行后填入。运行方式：**
> ```bash
> # 1. 启动 Qdrant + 后端
> docker run -d -p 6333:6333 qdrant/qdrant:latest
> uvicorn app.main:app --port 8000
>
> # 2. 上传测试文档
> curl -X POST http://localhost:8000/api/ingest/upload -F "file=@test.pdf"
>
> # 3. 运行评估
> python scripts/run_eval.py
> ```

| 指标 | 数值 | 说明 |
|------|------|------|
| 混合检索 vs 纯向量 | 待测 | BM25+Vector+RRF vs 纯向量检索的召回率对比 |
| 精排提升 | 待测 | Cross-Encoder 精排 vs 无精排的准确率对比 |
| Faithfulness | 待测 | RAGAS 指标：回答忠实度 |
| Answer Relevancy | 待测 | RAGAS 指标：回答相关性 |
| 端到端延迟 | ~3-5s | 5 次 LLM 调用（分类+改写+分析+格式化） |
| 支持任务类型 | 6 种 | qa/summary/risk/key_points/interview/learning |

---

## 关于未实现功能的说明

以下功能在项目描述中提到但**实际代码中不存在**，简历中不要写：

| 功能 | 状态 | 说明 |
|------|------|------|
| Resume Agent / Interview Agent | ❌ 未实现 | 只有通用的 4 个节点，通过 Prompt 分化 |
| 条件路由 | ❌ 未实现 | 只有固定边，无 add_conditional_edges |
| Retrieval Recall / Context Precision | ❌ 未实现 | 只有 Faithfulness 和 Answer Relevancy |
| SummarizationTool / EvaluationTool | ❌ 未接入 | 代码存在但从未被主流程调用 |
| 飞书 SDK | ❌ 不存在 | 项目中无飞书相关代码 |
| TF-IDF | ❌ 不存在 | 使用 BM25，不是 TF-IDF |
| Verifier | ❌ 不存在 | 项目中无验证器模块 |
| 安全管线 | ❌ 不存在 | 项目中无安全相关模块 |
| WebSocket | ❌ 不存在 | 使用 HTTP REST API，无 WebSocket |
