# DocFlow 最终面试问答（基于实际源码，零编造）

> 所有回答均可在 `D:\Work_Project\docflow\docflow-rag\` 源码中找到依据。
> 对于项目中不存在的技术（飞书SDK、TF-IDF、Verifier、安全管线、WebSocket），
> 在附录中说明如何回答。

---

## 一、FastAPI（Q1-Q4）

### Q1：为什么选 FastAPI 而不是 Flask/Django？

**A：** 核心原因是 async 支持。FastAPI 基于 Starlette 和 asyncio，原生支持 async/await。我的系统需要：
- 并发处理多个用户请求
- 异步调用 LLM API（OpenAI 兼容接口）
- 异步操作 Qdrant 向量数据库

Flask 是同步框架，并发需要 gunicorn 多进程。Django 太重，我的系统不需要 ORM/模板/管理后台。

源码依据：`app/main.py` 使用 `asynccontextmanager` 管理生命周期，所有路由都是 `async def`。

### Q2：FastAPI 的 lifespan 是什么？你怎么用的？

**A：** lifespan 是 FastAPI 的生命周期管理器，替代了旧的 `@app.on_event("startup")`。

源码 `app/main.py`：
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动阶段：初始化 11 个单例组件
    settings = get_settings()
    embedder = get_embedder()
    qdrant_store = QdrantStore()
    # ... 存入 app.state
    yield  # 应用运行
    # 关闭阶段：清理资源
```

好处：所有资源初始化集中在一个地方，异常会阻止应用启动（fail-fast）。

### Q3：组件怎么注入到路由中？

**A：** 通过 `app.state` 存储单例，路由通过 `request.app.state` 访问。

源码 `app/main.py`：
```python
app.state.memory_manager = memory_manager
app.state.trace_manager = trace_manager
```

源码 `app/api/routes/agent.py`：
```python
async def agent_chat(body: ChatRequest, request: Request):
    memory_manager = request.app.state.memory_manager
```

FastAPI 通过类型注解区分：`body` 是 Pydantic 模型（请求体），`request` 是 FastAPI Request 对象。

### Q4：CORS 怎么配置的？为什么允许所有来源？

**A：** 源码 `app/main.py`：
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 开发环境
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

开发环境允许所有来源。生产环境应该限制为具体域名，如 `allow_origins=["https://your-domain.com"]`。

---

## 二、SQLite + asyncio（Q5-Q8）

### Q5：SQLite 在 async 框架中有什么问题？

**A：** `sqlite3.connect()` 是同步阻塞调用。在 FastAPI 的 async 事件循环中，同步 I/O 会阻塞整个循环，导致：
- 其他请求无法被处理
- 并发能力从 async 的数千 QPS 降到同步的几十 QPS

这是一个经典的 async antipattern。

### Q6：怎么解决的？

**A：** 源码 `app/memory/long_term_memory.py`：
```python
import asyncio

def _get_user_context_sync(self, user_id):
    with sqlite3.connect(self.db_path) as conn:  # with 管理连接
        cursor = conn.cursor()
        cursor.execute(...)
        return result

async def get_user_context(self, user_id):
    return await asyncio.to_thread(self._get_user_context_sync, user_id)
```

`asyncio.to_thread()` 将同步函数委托到线程池执行，不阻塞事件循环。`with` 语句确保连接在异常时也能正确关闭。

### Q7：为什么不用 aiosqlite？

**A：** `aiosqlite` 是 SQLite 的 async 封装，但：
- 多一个依赖
- 底层其实也是用线程池实现的（SQLite 本身不支持 async I/O）
- `asyncio.to_thread()` 是 Python 内置方案，无额外依赖

对于单机部署的小项目，`asyncio.to_thread()` 足够。

### Q8：SQLite 的连接管理有什么要注意的？

**A：** 源码中使用 `with sqlite3.connect() as conn` 上下文管理器：
- 正常退出：自动 commit
- 异常退出：自动 rollback
- 无论如何：自动 close

之前的问题是每个方法手动 `connect()` + `close()`，如果中间抛异常，`close()` 不会被调用，导致连接泄漏。

---

## 三、记忆系统（Q9-Q12）

### Q9：会话记忆和长期记忆有什么区别？

**A：**
- **会话记忆**（`app/memory/session_memory.py`）：当前会话的对话历史，存在内存 `defaultdict(list)` 中，会话结束丢失。用于多轮对话上下文。
- **长期记忆**（`app/memory/long_term_memory.py`）：跨会话持久化数据，存在 SQLite 中。包括用户画像（关注话题）、历史对话主题。用于个性化。

### Q10：会话记忆的并发问题怎么解决的？

**A：** 原始实现的 `add_message` 是 read-modify-write 操作：
```python
history = await self.get_history(session_id)  # 读
history.append(...)                            # 改
self.memory_store[session_id] = history        # 写
```

并发时两个请求同时读到相同的历史，各自 append，后写的覆盖先写的，丢失消息。

解决方案：`asyncio.Lock` 保护整个操作：
```python
async with self._locks[session_id]:
    history = await self.get_history(session_id)
    history.append(...)
    self.memory_store[session_id] = history
```

### Q11：长期记忆的关键词提取怎么做的？

**A：** 源码 `app/memory/long_term_memory.py` 的 `_extract_keywords`：
1. 硬编码 30 个技术关键词匹配（Python、RAG、Docker 等）
2. 如果没匹配到，用正则提取中文 2+ 字符词和英文 3+ 字符词

这是很简陋的实现。生产环境应该用 jieba 分词 + TF-IDF 提取。

### Q12：记忆系统怎么在 Agent 流程中使用？

**A：** 源码 `app/api/routes/agent.py`：
```python
# 1. 获取记忆上下文
context = await memory_manager.get_context(session_id, user_id)
# 返回 chat_history（会话历史）+ long_term_context（长期记忆）

# 2. 传入 Agent 工作流
result = await execute_agent_workflow(
    query=query,
    chat_history=context["chat_history"],
    long_term_context=context["long_term_context"],
)

# 3. 更新记忆
await memory_manager.update_memory(session_id, user_id, query, answer)
```

Planner 使用 chat_history 做 Query Rewrite，long_term_context 帮助理解用户意图。

---

## 四、asyncio（Q13-Q15）

### Q13：asyncio.to_thread 和 asyncio.gather 有什么区别？

**A：**
- `asyncio.to_thread(func, *args)`：将同步函数放到线程池执行，返回 awaitable。用于包装同步 I/O（如 SQLite）。
- `asyncio.gather(*aws)`：并发执行多个 awaitable，等待全部完成。用于并行化多个 async 操作。

我的项目中：
- SQLite 操作用 `to_thread`（因为 sqlite3 是同步的）
- 如果要并行 BM25 + 向量检索，应该用 `gather`（当前是串行的，是技术债）

### Q14：async def 和 def 的区别？什么时候用哪个？

**A：**
- `async def`：协程函数，调用返回 coroutine 对象，需要用 `await` 执行。可以在执行过程中挂起（遇到 I/O 时让出控制权）。
- `def`：普通函数，调用立即执行并返回结果。

使用规则：
- 函数内部有 `await` 调用 → 必须 `async def`
- 函数内部是纯 CPU 计算或同步 I/O → 用 `def`，需要时用 `to_thread` 包装

### Q15：事件循环是什么？为什么 FastAPI 需要它？

**A：** 事件循环是 asyncio 的核心，负责：
1. 调度协程的执行
2. 在协程遇到 I/O 时切换到其他协程
3. 处理回调和定时器

FastAPI 基于 Starlette，使用 uvicorn 作为 ASGI 服务器，uvicorn 运行一个事件循环。当一个请求等待 LLM API 响应时，事件循环可以处理其他请求，实现高并发。

如果在事件循环中执行同步阻塞操作（如 `sqlite3.connect()`），整个循环被阻塞，其他请求都要等。

---

## 五、LangGraph（Q16-Q18）

### Q16：LangGraph 的 StateGraph 是什么？

**A：** 源码 `app/agent/graph.py`：
```python
from langgraph.graph import StateGraph, END
from app.agent.state import AgentState

workflow = StateGraph(AgentState)
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retriever_node)
workflow.add_node("analysis", analysis_node)
workflow.add_node("response", response_node)
workflow.set_entry_point("planner")
workflow.add_edge("planner", "retriever")
workflow.add_edge("retriever", "analysis")
workflow.add_edge("analysis", "response")
workflow.add_edge("response", END)
agent_graph = workflow.compile()
```

StateGraph 是一个有向图，节点是函数，边是数据流。`AgentState` 是节点间共享的状态字典，每个节点读取状态、处理、返回更新。

### Q17：AgentState 包含什么？

**A：** 源码 `app/agent/state.py`：
```python
class AgentState(TypedDict):
    query: str                          # 用户查询
    session_id: str                     # 会话 ID
    task_type: TaskType                 # 任务类型（qa/summary/risk/...）
    plan: str                           # 执行计划
    keywords: List[str]                 # 关键词
    rewritten_query: str                # 改写后的查询
    retrieved_chunks: List[RetrievedChunk]  # 检索结果
    analysis_result: str                # 分析结果
    answer: str                         # 最终回答
    citations: List[Citation]           # 引用列表
    confidence: float                   # 置信度
    trace_steps: List[TraceStep]        # 追踪步骤
    # ... 更多字段
```

### Q18：为什么用固定边而不是条件路由？

**A：** 当前用固定边（`add_edge`），因为 6 种任务类型的处理流程本质相同：
1. Planner 识别 task_type
2. Retriever 根据 task_type 选策略（top_k/是否精排）
3. Analysis 根据 task_type 选 Prompt
4. Response 格式化输出

差异化在节点内部通过 if/else 实现，不需要图层面的分支。如果未来需要真正不同的处理路径（如简历分析走专门的解析器），可以改为 `add_conditional_edges`。

---

## 六、混合检索（Q19-Q22）

### Q19：BM25 和向量检索各有什么优缺点？

**A：**
- **BM25**：基于词频统计。优点：精确关键词匹配（如"Qdrant 端口 6333"）、无需 GPU、速度快。缺点：不理解同义词（"数据库"和"DB"是不同词）。
- **向量检索**：基于语义编码。优点：理解语义（"数据库怎么连"能匹配"Qdrant 连接配置"）。缺点：可能忽略稀有关键词、需要 Embedding 模型。

### Q20：RRF 公式推导一下？

**A：** `RRF_score(d) = Σ 1/(k + rank_i(d))`

假设文档 d 在 BM25 排第 3，向量检索排第 5：
- RRF_score(d) = 1/(60+3) + 1/(60+5) = 1/63 + 1/65 ≈ 0.0159 + 0.0154 = 0.0313

k=60 的作用：排名第 1 得分 ≈ 0.0164，排名第 60 得分 ≈ 0.0083。前几名差异被压缩，避免"赢家通吃"。

### Q21：jieba 分词和逐字符切分有什么区别？

**A：** 源码 `app/retrieval/bm25_retriever.py`：
```python
# 之前：逐字符切分
"机器学习" → ["机", "器", "学", "习"]

# 现在：jieba 精确模式
"机器学习" → ["机器", "学习"]
```

逐字符切分的问题：
- 破坏词级语义，"机"匹配太多无关文档
- BM25 的 IDF 被稀释（单字太常见，IDF 低）
- 检索精度大幅下降

### Q22：两路检索结果怎么合并？

**A：** 源码 `app/retrieval/hybrid_retriever.py` 的 `_merge_results`：
1. 按 chunk_id 聚合
2. 如果一个 chunk 同时出现在两路结果中，RRF 得分相加
3. 如果只出现在一路，只有那一路的得分
4. 按总分降序取 top_k

---

## 七、Citation Grounding（Q23-Q24）

### Q23：Citation Grounding 的 Prompt 怎么写的？

**A：** 源码 `app/generation/answer_generator.py` 的 system prompt 要求 LLM：
1. 每个关键句子后标注 [N] 引用编号
2. [N] 对应检索到的第 N 个文档块
3. 如果找不到相关信息，明确说"知识库中没有相关信息"
4. 不要编造不在上下文中的信息

### Q24：引用提取的正则有什么局限？

**A：** 源码 `app/generation/answer_generator.py`：
```python
pattern = r'(?<!\()(?:\[(\d+)\])(?!\()'
```

局限：
- 会误匹配代码块中的 `[1]`（如 `print("[1] test")`）
- 会误匹配列表中的 `[10]`
- 只排除了 markdown 链接 `[text](url)` 的情况
- 不验证引用的语义相关性

---

## 八、Docker 部署（Q25-Q26）

### Q25：Dockerfile 的多阶段构建是什么？

**A：** 源码 `Dockerfile`：
```dockerfile
# 阶段 1：base - 安装基础依赖
FROM python:3.11-slim AS base
RUN pip install -r requirements.txt

# 阶段 2：models - 预下载模型（可选）
FROM base AS models
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# 阶段 3：final - 最终镜像
FROM models AS final
COPY app/ ./app/
CMD ["uvicorn", "app.main:app"]
```

好处：模型下载层被缓存，代码修改不需要重新下载模型。

### Q26：Docker Compose 三个服务怎么通信？

**A：** 源码 `docker-compose.yml`：
- qdrant：端口 6333/6334
- app：端口 8000，环境变量 `QDRANT_HOST=qdrant`（Docker 内部网络用服务名）
- frontend：端口 8500，环境变量 `BACKEND_URL=http://app:8000`

Docker 内部网络中，服务名就是主机名。前端通过 `http://app:8000` 访问后端。

---

## 九、RAGAS 评估（Q27-Q28）

### Q27：Faithfulness 和 Answer Relevancy 怎么计算？

**A：**
- **Faithfulness**：将回答拆分为多个 claim，逐个检查是否有检索上下文支持。得分 = 有依据的 claim 数 / 总 claim 数。检测幻觉。
- **Answer Relevancy**：用 LLM 从回答反推可能的问题，再计算与原始问题的语义相似度。检测答非所问。

源码 `app/api/routes/eval.py` 调用 `ragas.evaluate(dataset, metrics=[faithfulness, answer_relevancy])`。

### Q28：评估结果怎么用？

**A：** 评估结果用于：
1. 验证系统质量（Faithfulness 高 → 幻觉少）
2. 对比不同配置（有精排 vs 无精排）
3. 调试问题（某个问题 Relevancy 低 → 检查检索质量）

---

## 十、Agent Trace（Q29）

### Q29：Trace 数据怎么流转的？

**A：** 数据流：
1. 每个 Agent 节点生成 TraceStep（step_name, input, output, duration_ms）
2. TraceStep 追加到 `state["trace_steps"]` 列表
3. 工作流结束后，TraceManager 持久化整个 trace
4. 前端通过 `/api/agent/traces` 获取列表，`/api/agent/trace/{id}` 获取详情

源码 `app/agent/nodes/planner.py`：
```python
trace_step = {
    "step_name": "planner",
    "input": {"query": query},
    "output": {"task_type": task_type, "keywords": keywords},
    "duration_ms": duration_ms,
}
return {"trace_steps": state.get("trace_steps", []) + [trace_step]}
```

---

## 十一、性能优化（Q30）

### Q30：这个系统有什么性能瓶颈？怎么优化？

**A：** 当前瓶颈：
1. **5 次 LLM 调用/请求**（planner 分类 + planner 改写 + analysis + response 格式化 + ...）。优化：planner 的分类和改写可以合并为一次调用。
2. **BM25 + 向量检索串行执行**。优化：用 `asyncio.gather` 并行化。
3. **每个节点创建新 AsyncOpenAI 客户端**。优化：共享一个客户端实例。
4. **SQLite 同步阻塞**（已修复：用 `asyncio.to_thread`）。
5. **SessionMemory 竞态条件**（已修复：用 `asyncio.Lock`）。

---

## 附录：项目中不存在的技术

以下技术在项目代码中**不存在**，如果面试官问到，需要诚实说明：

| 技术 | 说明 |
|------|------|
| **飞书 SDK** | 项目中无飞书相关代码。如果需要，可以说"当前没有集成飞书，但架构上可以通过在 API 层添加飞书 webhook 适配器实现" |
| **TF-IDF** | 项目使用 BM25（BM25Okapi），不是 TF-IDF。BM25 是 TF-IDF 的改进版，增加了词频饱和机制和文档长度归一化 |
| **Verifier** | 项目中无验证器模块。如果需要，可以说"当前通过 Citation Grounding 让用户验证，生产环境可以加 LLM-based Verifier 自动检查回答与检索结果的一致性" |
| **安全管线** | 项目中无安全相关模块。如果需要，可以说"当前是开发环境，生产环境需要加输入校验、速率限制、API Key 认证等" |
| **WebSocket** | 项目使用 HTTP REST API，无 WebSocket。如果需要，可以说"当前是请求-响应模式，如果需要流式输出可以用 WebSocket 或 SSE" |
