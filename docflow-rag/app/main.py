"""
DocFlow Agentic RAG 应用入口。

负责：
1. 创建 FastAPI 实例
2. 注册路由（ingest / query / eval / agent）
3. 添加 CORS 中间件
4. 初始化所有服务组件（单例模式，存入 app.state）
5. 添加启动/关闭日志

启动命令：
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI

from app.core.config import get_settings
from app.ingestion.vector_store import get_embedder, QdrantStore
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import BGEReranker
from app.generation.query_rewriter import QueryRewriter
from app.generation.answer_generator import AnswerGenerator
from app.generation.session_manager import SessionManager
from app.api.routes import ingest, query, eval
from app.api.routes import agent as agent_routes
from app.memory.memory_manager import MemoryManager
from app.trace.trace_manager import TraceManager
from app.agent.graph import agent_graph
from app.agent.dependencies import initialize_agent_dependencies

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
# 基础日志格式：时间 | 级别 | 消息
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 应用生命周期管理（lifespan）
# ---------------------------------------------------------------------------
# FastAPI 的 lifespan 机制替代了旧的 @app.on_event("startup") / ("shutdown")
# 在应用启动时初始化所有单例组件，在关闭时清理资源

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器。

    启动阶段（yield 之前）：
    - 初始化 EmbeddingService（加载 bge-m3 模型，耗时较长）
    - 初始化 QdrantStore（连接 Qdrant 实例）
    - 初始化 BM25Retriever（尝试从磁盘加载已有索引）
    - 初始化 HybridRetriever（组合 BM25 + Qdrant）
    - 初始化 BGEReranker（加载 bge-reranker 模型，耗时较长）
    - 初始化 QueryRewriter / AnswerGenerator / SessionManager

    关闭阶段（yield 之后）：
    - 清理资源（当前无需特殊清理）
    """
    settings = get_settings()

    # -----------------------------------------------------------------
    # 共享 LLM 客户端
    # -----------------------------------------------------------------
    llm_client = AsyncOpenAI(
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
    )

    # -----------------------------------------------------------------
    # 启动日志
    # -----------------------------------------------------------------
    embed_desc = f"{settings.EMBED_MODE} ({settings.ZHIPU_EMBED_MODEL})" if settings.EMBED_MODE == "remote" else f"local ({settings.EMBED_MODEL})"
    reranker_desc = settings.RERANKER_MODEL if settings.ENABLE_RERANKER else "disabled"
    logger.info("=" * 60)
    logger.info("DocFlow RAG 应用启动中...")
    logger.info(f"  LLM 模型:     {settings.OPENAI_MODEL_NAME}")
    logger.info(f"  Embedding:    {embed_desc}")
    logger.info(f"  Reranker:     {reranker_desc}")
    logger.info(f"  Qdrant:       {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
    logger.info(f"  Collection:   {settings.COLLECTION_NAME}")
    logger.info("=" * 60)

    # -----------------------------------------------------------------
    # 1. EmbeddingService（本地或远程）
    # -----------------------------------------------------------------
    logger.info("正在初始化 EmbeddingService...")
    embedder = get_embedder()
    logger.info("EmbeddingService 初始化完成")

    # -----------------------------------------------------------------
    # 2. QdrantStore（连接 Qdrant）
    # -----------------------------------------------------------------
    logger.info("正在初始化 QdrantStore...")
    qdrant_store = QdrantStore()
    qdrant_store.init_collection()
    logger.info("QdrantStore 初始化完成")

    # -----------------------------------------------------------------
    # 3. BM25Retriever（尝试加载已有索引）
    # -----------------------------------------------------------------
    logger.info("正在初始化 BM25Retriever...")
    bm25_index_path = os.path.join("data", "bm25_index.pkl")
    if os.path.exists(bm25_index_path):
        bm25_retriever = BM25Retriever.load_index(bm25_index_path)
        logger.info(f"BM25 索引已从磁盘加载: {bm25_index_path}")
    else:
        bm25_retriever = BM25Retriever()
        logger.info("BM25 索引不存在，将在首次 ingest 时创建")

    # -----------------------------------------------------------------
    # 4. 全局 chunk 列表（用于 BM25 全量重建）
    # -----------------------------------------------------------------
    # 注意：这是一个简化方案，生产环境应从 Qdrant 或数据库读取
    all_chunks: list = []

    # -----------------------------------------------------------------
    # 5. HybridRetriever（组合 BM25 + Qdrant）
    # -----------------------------------------------------------------
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever,
        qdrant_store=qdrant_store,
        embedder=embedder,
    )
    logger.info("HybridRetriever 初始化完成")

    # -----------------------------------------------------------------
    # 6. BGEReranker（可选，需 ENABLE_RERANKER=true）
    # -----------------------------------------------------------------
    if settings.ENABLE_RERANKER:
        logger.info("正在加载 Reranker 模型（首次可能需要下载）...")
        reranker = BGEReranker()
        logger.info("Reranker 初始化完成")
    else:
        reranker = None
        logger.info("Reranker 已跳过（ENABLE_RERANKER=false）")

    # -----------------------------------------------------------------
    # 7. 生成模块组件
    # -----------------------------------------------------------------
    query_rewriter = QueryRewriter()
    answer_generator = AnswerGenerator()
    session_manager = SessionManager()
    logger.info("生成模块初始化完成")

    # -----------------------------------------------------------------
    # 8. 记忆模块（Agentic RAG）
    # -----------------------------------------------------------------
    logger.info("正在初始化记忆模块...")
    memory_manager = MemoryManager(db_path="data/memory.db")
    logger.info("记忆模块初始化完成")

    # -----------------------------------------------------------------
    # 9. 追踪模块（Agentic RAG）
    # -----------------------------------------------------------------
    logger.info("正在初始化追踪模块...")
    trace_manager = TraceManager(enable_custom=True, enable_langsmith=False)
    logger.info("追踪模块初始化完成")

    # -----------------------------------------------------------------
    # 10. Agent 工作流（Agentic RAG）
    # -----------------------------------------------------------------
    logger.info("正在初始化 Agent 工作流...")
    # agent_graph 已在模块级别创建
    logger.info("Agent 工作流初始化完成")

    # -----------------------------------------------------------------
    # 11. Agent 依赖注入（Agentic RAG）
    # -----------------------------------------------------------------
    logger.info("正在初始化 Agent 依赖...")
    initialize_agent_dependencies(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        llm=llm_client,
        db_path="data/memory.db",
    )
    logger.info("Agent 依赖初始化完成")

    # -----------------------------------------------------------------
    # 将所有单例存入 app.state，供路由层通过 request.app.state 访问
    # -----------------------------------------------------------------
    app.state.settings = settings
    app.state.llm_client = llm_client
    app.state.embedder = embedder
    app.state.qdrant_store = qdrant_store
    app.state.bm25_retriever = bm25_retriever
    app.state.all_chunks = all_chunks
    app.state.hybrid_retriever = hybrid_retriever
    app.state.reranker = reranker
    app.state.query_rewriter = query_rewriter
    app.state.answer_generator = answer_generator
    app.state.session_manager = session_manager
    app.state.memory_manager = memory_manager
    app.state.trace_manager = trace_manager
    app.state.agent_graph = agent_graph

    logger.info("=" * 60)
    logger.info("DocFlow Agentic RAG 应用启动完成！")
    logger.info("  API 文档: http://localhost:8000/docs")
    logger.info("  Agent 工作流: http://localhost:8000/api/agent/workflow")
    logger.info("=" * 60)

    yield  # ← 应用运行阶段（处理请求）

    # -----------------------------------------------------------------
    # 关闭阶段：清理资源
    # -----------------------------------------------------------------
    logger.info("DocFlow RAG 应用正在关闭...")


# ---------------------------------------------------------------------------
# 创建 FastAPI 实例
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DocFlow Agentic RAG",
    description="基于 Agentic RAG 的智能文档分析平台",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# CORS 中间件
# ---------------------------------------------------------------------------
# 允许前端（如 React/Vue 开发服务器）跨域访问 API
# 开发环境允许所有来源，生产环境应限制为具体域名
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # 允许所有来源（开发环境）
    allow_credentials=True,       # 允许携带 Cookie
    allow_methods=["*"],          # 允许所有 HTTP 方法
    allow_headers=["*"],          # 允许所有请求头
)


# ---------------------------------------------------------------------------
# 注册路由
# ---------------------------------------------------------------------------

# ingest:  文档上传与索引
# query:   查询与对话
# eval:    RAG 评估
# agent:   Agentic RAG 工作流
app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(eval.router)
app.include_router(agent_routes.router)


# ---------------------------------------------------------------------------
# 健康检查接口
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    """
    健康检查接口。

    用于负载均衡器、Docker HEALTHCHECK、Kubernetes liveness probe 等。
    返回应用状态和各组件初始化情况。
    """
    return {
        "status": "healthy",
        "components": {
            "qdrant": hasattr(app.state, "qdrant_store"),
            "bm25": hasattr(app.state, "bm25_retriever"),
            "reranker": hasattr(app.state, "reranker"),
            "llm": hasattr(app.state, "answer_generator"),
            "memory_manager": hasattr(app.state, "memory_manager"),
            "trace_manager": hasattr(app.state, "trace_manager"),
            "agent_graph": hasattr(app.state, "agent_graph"),
        },
    }
