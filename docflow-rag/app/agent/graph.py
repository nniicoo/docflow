"""
LangGraph 工作流图定义

定义 Agentic RAG 的完整工作流，包括：
- 节点定义
- 边定义
- 条件路由
- 状态管理
"""

from typing import Dict, Any
from langgraph.graph import StateGraph, END
from app.agent.state import AgentState
from app.agent.nodes.planner import planner_node
from app.agent.nodes.retriever import retriever_node
from app.agent.nodes.analysis import analysis_node
from app.agent.nodes.response import response_node


def create_agent_graph() -> StateGraph:
    """
    创建 Agentic RAG 工作流图

    Returns:
        StateGraph: 编译后的工作流图
    """
    # 创建状态图
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("response", response_node)

    # 设置入口
    workflow.set_entry_point("planner")

    # 添加固定边（任务类型差异化在 retriever_node / analysis_node 内部处理）
    workflow.add_edge("planner", "retriever")

    # 添加固定边
    workflow.add_edge("retriever", "analysis")
    workflow.add_edge("analysis", "response")
    workflow.add_edge("response", END)

    # 编译工作流
    return workflow.compile()


# 创建全局工作流实例
agent_graph = create_agent_graph()


async def execute_agent_workflow(
    query: str,
    session_id: str = "default",
    user_id: str = "default",
    chat_history: list = None,
    long_term_context: str = "",
) -> Dict[str, Any]:
    """
    执行 Agent 工作流

    Args:
        query: 用户查询
        session_id: 会话 ID
        user_id: 用户 ID
        chat_history: 会话历史
        long_term_context: 长期记忆上下文

    Returns:
        Dict: 工作流执行结果
    """
    from app.agent.state import create_initial_state

    # 创建初始状态
    initial_state = create_initial_state(
        query=query,
        session_id=session_id,
        user_id=user_id,
        chat_history=chat_history or [],
        long_term_context=long_term_context,
    )

    try:
        # 执行工作流
        result = await agent_graph.ainvoke(initial_state)

        return {
            "success": True,
            "result": result,
            "trace_id": result.get("trace_id", ""),
        }

    except Exception as e:
        print(f"工作流执行失败: {e}")
        return {
            "success": False,
            "error": str(e),
            "trace_id": "",
        }


def get_workflow_visualization() -> Dict[str, Any]:
    """
    获取工作流可视化信息

    Returns:
        Dict: 工作流结构信息
    """
    return {
        "nodes": [
            {
                "id": "planner",
                "name": "Planner Agent",
                "description": "任务规划和意图识别",
                "type": "agent",
            },
            {
                "id": "retriever",
                "name": "Retriever Agent",
                "description": "智能检索",
                "type": "agent",
            },
            {
                "id": "analysis",
                "name": "Analysis Agent",
                "description": "深度分析",
                "type": "agent",
            },
            {
                "id": "response",
                "name": "Response Agent",
                "description": "最终响应生成",
                "type": "agent",
            },
        ],
        "edges": [
            {"from": "__start__", "to": "planner", "type": "entry"},
            {"from": "planner", "to": "retriever", "type": "fixed"},
            {"from": "retriever", "to": "analysis", "type": "fixed"},
            {"from": "analysis", "to": "response", "type": "fixed"},
            {"from": "response", "to": "__end__", "type": "exit"},
        ],
        "task_types": [
            {"id": "qa", "name": "文档问答", "description": "询问技术概念、岗位要求、行业知识"},
            {"id": "summary", "name": "文档总结", "description": "总结岗位描述（JD）、简历、项目经历"},
            {"id": "risk", "name": "风险分析", "description": "分析简历短板、求职策略问题、改进空间"},
            {"id": "key_points", "name": "关键点提取", "description": "提取岗位核心技能、简历亮点、面试重点"},
            {"id": "interview", "name": "面试题生成", "description": "基于 JD、技术文档生成面试题和参考答案"},
            {"id": "learning", "name": "学习路线生成", "description": "基于岗位要求生成学习路线和提升计划"},
        ],
    }
