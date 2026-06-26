"""
查询与对话接口。

POST /api/query/chat          - 执行完整 RAG 流程并返回回答
GET  /api/query/sessions/{id} - 获取会话历史
"""

import logging
from typing import Dict, List

from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/query", tags=["query"])


# ---------------------------------------------------------------------------
# 请求 / 响应 模型
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """聊天请求体。"""
    query: str          # 用户的最新问题
    session_id: str     # 会话 ID（用于维护多轮对话历史）


class ChatResponse(BaseModel):
    """聊天响应体。"""
    answer: str                 # LLM 生成的回答（含引用标注）
    citations: List[Dict]       # 引用来源列表
    rewritten_query: str        # 改写后的查询（便于调试）
    session_id: str             # 会话 ID


# ---------------------------------------------------------------------------
# 接口实现
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    """
    执行完整的 RAG 流程。

    Pipeline：
    1. SessionManager 获取对话历史
    2. QueryRewriter 改写查询（消歧 + 补全上下文）
    3. HybridRetriever 混合检索（BM25 + 向量，RRF 融合）
    4. BGEReranker 精排（cross-encoder）
    5. AnswerGenerator 生成带引用的回答
    6. SessionManager 记录本轮对话

    Args:
        request: FastAPI Request 对象（用于访问 app.state 中的单例）
        body: ChatRequest，包含 query 和 session_id

    Returns:
        ChatResponse，包含 answer、citations、rewritten_query、session_id
    """
    try:
        # 从 app.state 获取所有单例组件
        session_mgr = request.app.state.session_manager
        rewriter = request.app.state.query_rewriter
        hybrid = request.app.state.hybrid_retriever
        reranker = request.app.state.reranker
        generator = request.app.state.answer_generator

        # -----------------------------------------------------------------
        # 第一步：获取对话历史
        # -----------------------------------------------------------------
        chat_history = session_mgr.get_history(body.session_id)
        logger.info(
            f"[session={body.session_id}] 收到查询: '{body.query}'，"
            f"历史消息数: {len(chat_history)}"
        )

        # -----------------------------------------------------------------
        # 第二步：Query Rewrite（消歧 + 补全）
        # -----------------------------------------------------------------
        rewritten_query = rewriter.rewrite(body.query, chat_history)
        logger.info(f"[session={body.session_id}] 改写后查询: '{rewritten_query}'")

        # -----------------------------------------------------------------
        # 第三步：Hybrid Retrieval（BM25 + 向量，RRF 融合）
        # -----------------------------------------------------------------
        settings = request.app.state.settings
        candidates = hybrid.retrieve(rewritten_query, top_k=settings.TOP_K_RETRIEVAL)
        logger.info(f"[session={body.session_id}] 混合检索返回 {len(candidates)} 个候选")

        # -----------------------------------------------------------------
        # 第四步：Rerank（cross-encoder 精排，可选）
        # -----------------------------------------------------------------
        if reranker is not None:
            reranked = reranker.rerank(
                rewritten_query, candidates, top_k=settings.TOP_K_RERANK
            )
            logger.info(f"[session={body.session_id}] 精排后保留 {len(reranked)} 个结果")
        else:
            # 无 reranker 时，直接取混合检索结果的前 TOP_K_RERANK 条
            reranked = candidates[:settings.TOP_K_RERANK]
            logger.info(f"[session={body.session_id}] 跳过精排，保留 {len(reranked)} 个候选")

        # -----------------------------------------------------------------
        # 第五步：Answer Generation（带引用标注的回答）
        # -----------------------------------------------------------------
        result = generator.generate(
            query=rewritten_query,
            retrieved_chunks=reranked,
            chat_history=chat_history,
        )
        logger.info(
            f"[session={body.session_id}] 回答生成完成，"
            f"引用数: {len(result['citations'])}"
        )

        # -----------------------------------------------------------------
        # 第六步：记录本轮对话到 SessionManager
        # -----------------------------------------------------------------
        # 先记录用户问题，再记录助手回答
        session_mgr.add_message(body.session_id, "user", body.query)
        session_mgr.add_message(body.session_id, "assistant", result["answer"])

        return ChatResponse(
            answer=result["answer"],
            citations=result["citations"],
            rewritten_query=rewritten_query,
            session_id=body.session_id,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[session={body.session_id}] RAG 流程异常")
        raise HTTPException(
            status_code=500,
            detail=f"查询处理失败: {str(e)}",
        )


@router.get("/sessions/{session_id}/history")
async def get_session_history(
    request: Request,
    session_id: str,
) -> Dict:
    """
    获取指定会话的对话历史。

    Args:
        session_id: 会话唯一标识

    Returns:
        {"session_id": str, "history": List[Dict]}
    """
    session_mgr = request.app.state.session_manager
    history = session_mgr.get_history(session_id)

    return {
        "session_id": session_id,
        "history": history,
    }
