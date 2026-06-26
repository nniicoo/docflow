"""
Agent 工作流路由

提供 Agentic RAG 的 API 接口，包括：
- 聊天接口（Agentic RAG）
- 追踪查询接口
- 工作流可视化接口
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

router = APIRouter(prefix="/api/agent", tags=["agent"])


# ==================== 请求/响应模型 ====================

class ChatRequest(BaseModel):
    """聊天请求"""
    query: str = Field(..., description="用户查询", min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default="default", description="会话 ID")
    user_id: Optional[str] = Field(default="default", description="用户 ID")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "这个文档的主要内容是什么？",
                "session_id": "session_123",
                "user_id": "user_456",
            }
        }


class CitationResponse(BaseModel):
    """引用响应"""
    chunk_id: str = Field(..., description="文档块 ID")
    source: str = Field(..., description="文档来源")
    text_snippet: str = Field(..., description="文本片段")
    page: Optional[int] = Field(default=None, description="页码")


class TraceStepResponse(BaseModel):
    """追踪步骤响应"""
    step_name: str = Field(..., description="步骤名称")
    input: Dict[str, Any] = Field(default_factory=dict, description="输入数据")
    output: Dict[str, Any] = Field(default_factory=dict, description="输出数据")
    duration_ms: float = Field(default=0.0, description="耗时（毫秒）")
    timestamp: str = Field(default="", description="时间戳")


class ChatResponse(BaseModel):
    """聊天响应"""
    answer: str = Field(..., description="回答内容")
    task_type: str = Field(..., description="任务类型")
    citations: List[CitationResponse] = Field(default_factory=list, description="引用列表")
    confidence: float = Field(..., description="置信度", ge=0, le=1)
    trace_id: str = Field(..., description="追踪 ID")
    trace_steps: List[TraceStepResponse] = Field(default_factory=list, description="Agent 执行步骤")
    session_id: str = Field(..., description="会话 ID")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="时间戳")

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "这个文档主要介绍了...",
                "task_type": "summary",
                "citations": [
                    {
                        "chunk_id": "chunk_1",
                        "source": "document.pdf",
                        "text_snippet": "文档内容片段...",
                        "page": 1,
                    }
                ],
                "confidence": 0.85,
                "trace_id": "trace_abc123",
                "trace_steps": [],
                "session_id": "session_123",
                "timestamp": "2024-01-01T12:00:00",
            }
        }


class TraceResponse(BaseModel):
    """追踪响应"""
    trace_id: str = Field(..., description="追踪 ID")
    status: str = Field(..., description="状态")
    start_time: str = Field(..., description="开始时间")
    end_time: Optional[str] = Field(default=None, description="结束时间")
    total_duration_ms: Optional[float] = Field(default=None, description="总耗时（毫秒）")
    steps: List[TraceStepResponse] = Field(default_factory=list, description="步骤列表")
    input: Dict[str, Any] = Field(default_factory=dict, description="输入数据")
    output: Optional[Dict[str, Any]] = Field(default=None, description="输出数据")


class WorkflowVisualizationResponse(BaseModel):
    """工作流可视化响应"""
    nodes: List[Dict[str, Any]] = Field(..., description="节点列表")
    edges: List[Dict[str, Any]] = Field(..., description="边列表")
    task_types: List[Dict[str, Any]] = Field(..., description="任务类型列表")


# ==================== API 端点 ====================

@router.post("/chat", response_model=ChatResponse)
async def agent_chat(body: ChatRequest, request: Request):
    """
    Agentic RAG 聊天接口

    执行完整的 Agentic RAG 工作流：
    1. Planner Agent: 任务规划和意图识别
    2. Retriever Agent: 智能检索
    3. Analysis Agent: 深度分析
    4. Response Agent: 最终响应生成
    """
    try:
        from app.agent.graph import execute_agent_workflow

        # 使用 app.state 中的全局记忆管理器
        memory_manager = request.app.state.memory_manager

        # 获取记忆上下文
        context = await memory_manager.get_context(
            session_id=body.session_id,
            user_id=body.user_id,
        )

        # 执行 Agent 工作流
        result = await execute_agent_workflow(
            query=body.query,
            session_id=body.session_id,
            user_id=body.user_id,
            chat_history=context["chat_history"],
            long_term_context=context["long_term_context"],
        )

        if not result["success"]:
            raise HTTPException(status_code=500, detail=result["error"])

        # 提取结果
        agent_result = result["result"]
        trace_id = agent_result.get("trace_id", "")
        trace_steps_raw = agent_result.get("trace_steps", [])

        # 持久化 trace 到 TraceManager
        trace_manager = request.app.state.trace_manager
        try:
            await trace_manager.start_trace(trace_id=trace_id, input_data={"query": body.query})
            for step in trace_steps_raw:
                step_dict = step if isinstance(step, dict) else step.__dict__
                await trace_manager.log_step(
                    trace_id=trace_id,
                    step_name=step_dict.get("step_name", ""),
                    input_data=step_dict.get("input", {}),
                    output_data=step_dict.get("output", {}),
                    duration_ms=step_dict.get("duration_ms", 0.0),
                )
            await trace_manager.end_trace(
                trace_id=trace_id,
                output_data={"answer": agent_result.get("answer", "")[:200]},
            )
        except Exception:
            pass  # trace 持久化失败不影响主流程

        # 更新记忆
        await memory_manager.update_memory(
            session_id=body.session_id,
            user_id=body.user_id,
            query=body.query,
            answer=agent_result["answer"],
        )

        # 构建 trace_steps 响应
        trace_steps_response = []
        for step in trace_steps_raw:
            step_dict = step if isinstance(step, dict) else step.__dict__
            trace_steps_response.append(
                TraceStepResponse(
                    step_name=step_dict.get("step_name", ""),
                    input=step_dict.get("input", {}),
                    output=step_dict.get("output", {}),
                    duration_ms=step_dict.get("duration_ms", 0.0),
                    timestamp=step_dict.get("timestamp", datetime.now().isoformat()),
                )
            )

        # 构建引用响应
        citations_response = []
        for c in agent_result.get("citations", []):
            if hasattr(c, "chunk_id"):
                citations_response.append(
                    CitationResponse(
                        chunk_id=c.chunk_id,
                        source=c.source,
                        text_snippet=c.text_snippet,
                        page=c.page,
                    )
                )
            elif isinstance(c, dict):
                citations_response.append(
                    CitationResponse(
                        chunk_id=c.get("chunk_id", ""),
                        source=c.get("source", ""),
                        text_snippet=c.get("text_snippet", ""),
                        page=c.get("page"),
                    )
                )

        # 构建响应
        response = ChatResponse(
            answer=agent_result["answer"],
            task_type=agent_result["task_type"],
            citations=citations_response,
            confidence=agent_result.get("confidence", 0.0),
            trace_id=trace_id,
            trace_steps=trace_steps_response,
            session_id=body.session_id,
        )

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"内部服务器错误: {str(e)}")


@router.get("/trace/{trace_id}", response_model=TraceResponse)
async def get_trace(trace_id: str, request: Request):
    """获取指定追踪 ID 的详细执行信息。"""
    try:
        trace_manager = request.app.state.trace_manager

        # 获取追踪信息
        trace = await trace_manager.get_trace(trace_id)

        if not trace:
            raise HTTPException(status_code=404, detail="追踪不存在")

        # 构建响应
        response = TraceResponse(
            trace_id=trace["trace_id"],
            status=trace["status"],
            start_time=trace["start_time"],
            end_time=trace.get("end_time"),
            total_duration_ms=trace.get("total_duration_ms"),
            steps=[
                TraceStepResponse(
                    step_name=step["step_name"],
                    input=step["input"],
                    output=step["output"],
                    duration_ms=step["duration_ms"],
                    timestamp=step["timestamp"],
                )
                for step in trace.get("steps", [])
            ],
            input=trace["input"],
            output=trace.get("output"),
        )

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取追踪失败: {str(e)}")


@router.get("/traces")
async def list_traces(request: Request, limit: int = 100, status: Optional[str] = None):
    """列出最近的追踪，支持按状态过滤。"""
    try:
        trace_manager = request.app.state.trace_manager
        traces = await trace_manager.list_traces(limit, status)

        return [
            TraceResponse(
                trace_id=trace["trace_id"],
                status=trace["status"],
                start_time=trace["start_time"],
                end_time=trace.get("end_time"),
                total_duration_ms=trace.get("total_duration_ms"),
                steps=[
                    TraceStepResponse(
                        step_name=step["step_name"],
                        input=step["input"],
                        output=step["output"],
                        duration_ms=step["duration_ms"],
                        timestamp=step["timestamp"],
                    )
                    for step in trace.get("steps", [])
                ],
                input=trace["input"],
                output=trace.get("output"),
            )
            for trace in traces
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取追踪列表失败: {str(e)}")


@router.get("/workflow", response_model=WorkflowVisualizationResponse)
async def get_workflow_visualization():
    """
    获取工作流可视化信息

    获取 Agent 工作流的结构信息，用于前端可视化展示。

    Returns:
        WorkflowVisualizationResponse: 工作流可视化响应
    """
    try:
        from app.agent.graph import get_workflow_visualization

        workflow_info = get_workflow_visualization()

        return WorkflowVisualizationResponse(
            nodes=workflow_info["nodes"],
            edges=workflow_info["edges"],
            task_types=workflow_info["task_types"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取工作流信息失败: {str(e)}")


@router.get("/workflow/mermaid")
async def get_workflow_mermaid():
    """
    获取工作流的 Mermaid 图表定义

    返回可用于 Mermaid 图表渲染的工作流定义。

    Returns:
        Dict: 包含 Mermaid 图表定义
    """
    try:
        # 构建 Mermaid 流程图定义（面向求职场景）
        mermaid_definition = """
graph TD
    A[用户输入] --> B[Planner Agent<br/>任务规划 & 意图识别]
    B --> C{任务路由}
    C -->|qa| D[Retriever Agent<br/>混合检索 BM25+Vector+RRF]
    C -->|summary| D
    C -->|risk| D
    C -->|key_points| D
    C -->|interview| D
    C -->|learning| D
    D --> D2[Reranker<br/>BGE-Reranker 精排]
    D2 --> E[Analysis Agent<br/>深度分析]
    E --> F[Response Agent<br/>引用锚定 & 格式化]
    F --> G[返回结果]

    subgraph 求职场景
        T1[文档问答]
        T2[JD 总结]
        T3[简历风险分析]
        T4[关键点提取]
        T5[面试题生成]
        T6[学习路线规划]
    end

    subgraph Agent 工作流
        B
        D
        D2
        E
        F
    end

    style A fill:#e1f5fe
    style G fill:#e8f5e8
    style B fill:#fff3e0
    style D fill:#fff3e0
    style D2 fill:#fff8e1
    style E fill:#fff3e0
    style F fill:#fff3e0
    style C fill:#f3e5f5
"""

        return {
            "mermaid": mermaid_definition.strip(),
            "description": "Agentic RAG 工作流图",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取 Mermaid 图表失败: {str(e)}")


@router.get("/task-types")
async def get_task_types():
    """
    获取支持的任务类型

    获取系统支持的所有任务类型及其描述。

    Returns:
        List[Dict]: 任务类型列表
    """
    try:
        from app.agent.router import get_all_task_types

        return get_all_task_types()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取任务类型失败: {str(e)}")


@router.get("/health")
async def agent_health_check():
    """
    Agent 模块健康检查

    检查 Agent 模块的各个组件是否正常。

    Returns:
        Dict: 健康状态
    """
    try:
        from app.agent.graph import agent_graph
        from app.memory.memory_manager import MemoryManager
        from app.trace.trace_manager import TraceManager

        # 检查各组件
        components = {
            "agent_graph": agent_graph is not None,
            "memory_manager": True,  # MemoryManager 总是可以初始化
            "trace_manager": True,   # TraceManager 总是可以初始化
        }

        all_healthy = all(components.values())

        return {
            "status": "healthy" if all_healthy else "degraded",
            "components": components,
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat(),
        }
