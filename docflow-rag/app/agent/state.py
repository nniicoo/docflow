"""
Agent 状态定义 - LangGraph 工作流状态模型

定义了 Agentic RAG 系统中所有 Agent 共享的状态结构。
"""

from typing import TypedDict, List, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime


class RetrievedChunk(BaseModel):
    """检索到的文档块"""
    chunk_id: str = Field(..., description="文档块唯一标识")
    text: str = Field(..., description="文档块文本内容")
    source: str = Field(default="unknown", description="文档来源")
    page: Optional[int] = Field(default=None, description="页码")
    rrf_score: float = Field(default=0.0, description="RRF 融合分数")
    bm25_score: float = Field(default=0.0, description="BM25 检索分数")
    vector_score: float = Field(default=0.0, description="向量检索分数")
    rerank_score: Optional[float] = Field(default=None, description="重排序分数")


class Citation(BaseModel):
    """引用信息"""
    chunk_id: str = Field(..., description="文档块唯一标识")
    source: str = Field(..., description="文档来源")
    text_snippet: str = Field(..., description="文本片段（前100字符）")
    page: Optional[int] = Field(default=None, description="页码")


class TraceStep(BaseModel):
    """追踪步骤"""
    step_name: str = Field(..., description="步骤名称")
    input: dict = Field(default_factory=dict, description="输入数据")
    output: dict = Field(default_factory=dict, description="输出数据")
    duration_ms: float = Field(default=0.0, description="耗时（毫秒）")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="时间戳")


# 任务类型定义
TaskType = Literal[
    "qa",           # 文档问答
    "summary",      # 文档总结
    "risk",         # 风险分析
    "key_points",   # 关键点提取
    "interview",    # 面试题生成
    "learning",     # 学习路线生成
]


class AgentState(TypedDict):
    """
    LangGraph 状态定义

    所有 Agent 节点共享的状态结构，用于在节点之间传递数据。
    """

    # ==================== 输入信息 ====================
    query: str                          # 用户原始查询
    session_id: str                     # 会话 ID
    user_id: str                        # 用户 ID

    # ==================== Planner Agent 输出 ====================
    task_type: TaskType                 # 任务类型
    plan: str                           # 执行计划
    keywords: List[str]                 # 关键词列表
    rewritten_query: str                # 改写后的查询
    intent_analysis: str                # 意图分析结果

    # ==================== Retriever Agent 输出 ====================
    retrieved_chunks: List[RetrievedChunk]  # 检索到的文档块
    retrieval_scores: dict              # 检索分数统计
    retrieval_strategy: str             # 检索策略说明

    # ==================== Analysis Agent 输出 ====================
    analysis_result: str                # 分析结果（文本）
    structured_data: Optional[dict]     # 结构化数据（可选）
    analysis_type: str                  # 分析类型

    # ==================== Response Agent 输出 ====================
    answer: str                         # 最终回答
    citations: List[Citation]           # 引用列表
    confidence: float                   # 置信度（0-1）
    trace_id: str                       # 追踪 ID

    # ==================== 记忆上下文 ====================
    chat_history: List[dict]            # 会话历史
    long_term_context: str              # 长期记忆上下文

    # ==================== 追踪信息 ====================
    trace_steps: List[TraceStep]        # 追踪步骤列表

    # ==================== 元数据 ====================
    start_time: str                     # 开始时间
    end_time: Optional[str]             # 结束时间
    total_duration_ms: Optional[float]  # 总耗时（毫秒）
    error: Optional[str]                # 错误信息（如果有）


def create_initial_state(
    query: str,
    session_id: str = "default",
    user_id: str = "default",
    chat_history: Optional[List[dict]] = None,
    long_term_context: str = "",
) -> AgentState:
    """
    创建初始状态

    Args:
        query: 用户查询
        session_id: 会话 ID
        user_id: 用户 ID
        chat_history: 会话历史
        long_term_context: 长期记忆上下文

    Returns:
        AgentState: 初始状态
    """
    return AgentState(
        # 输入信息
        query=query,
        session_id=session_id,
        user_id=user_id,

        # Planner Agent 输出（初始为空）
        task_type="qa",  # 默认值，会被 Planner Agent 覆盖
        plan="",
        keywords=[],
        rewritten_query="",
        intent_analysis="",

        # Retriever Agent 输出（初始为空）
        retrieved_chunks=[],
        retrieval_scores={},
        retrieval_strategy="",

        # Analysis Agent 输出（初始为空）
        analysis_result="",
        structured_data=None,
        analysis_type="",

        # Response Agent 输出（初始为空）
        answer="",
        citations=[],
        confidence=0.0,
        trace_id="",

        # 记忆上下文
        chat_history=chat_history or [],
        long_term_context=long_term_context,

        # 追踪信息
        trace_steps=[],

        # 元数据
        start_time=datetime.now().isoformat(),
        end_time=None,
        total_duration_ms=None,
        error=None,
    )
