"""
Retriever Agent - 智能检索

负责执行检索策略，获取相关文档内容。
"""

import time
from typing import Dict, Any, List
from app.agent.state import AgentState, RetrievedChunk


# 任务类型对应的检索策略
RETRIEVAL_STRATEGIES = {
    "qa": {
        "top_k": 5,
        "use_reranker": True,
        "description": "精确问答，使用重排序确保准确性",
    },
    "summary": {
        "top_k": 20,
        "use_reranker": False,
        "description": "文档总结，需要更多上下文",
    },
    "risk": {
        "top_k": 10,
        "use_reranker": True,
        "description": "风险分析，需要准确的文档片段",
    },
    "key_points": {
        "top_k": 10,
        "use_reranker": False,
        "description": "关键点提取，需要覆盖全面",
    },
    "interview": {
        "top_k": 15,
        "use_reranker": False,
        "description": "面试题生成，需要丰富的内容",
    },
    "learning": {
        "top_k": 15,
        "use_reranker": False,
        "description": "学习路线，需要全面的知识点",
    },
}


async def retriever_node(state: AgentState) -> Dict[str, Any]:
    """
    Retriever Agent 节点

    根据任务类型执行检索策略，获取相关文档。

    Args:
        state: Agent 状态

    Returns:
        Dict: 更新后的状态
    """
    start_time = time.time()

    query = state.get("rewritten_query", state["query"])
    keywords = state.get("keywords", [])
    task_type = state.get("task_type", "qa")

    # 获取检索策略
    strategy = RETRIEVAL_STRATEGIES.get(task_type, RETRIEVAL_STRATEGIES["qa"])

    # 执行检索
    retrieval_result = await _execute_retrieval(
        query=query,
        keywords=keywords,
        top_k=strategy["top_k"],
        use_reranker=strategy["use_reranker"],
    )

    # 计算耗时
    duration_ms = (time.time() - start_time) * 1000

    # 记录追踪步骤
    trace_step = {
        "step_name": "retriever",
        "input": {
            "query": query,
            "keywords": keywords,
            "task_type": task_type,
            "strategy": strategy["description"],
        },
        "output": {
            "total_chunks": len(retrieval_result["chunks"]),
            "scores": retrieval_result["scores"],
            "used_reranker": retrieval_result["used_reranker"],
        },
        "duration_ms": duration_ms,
    }

    return {
        "retrieved_chunks": retrieval_result["chunks"],
        "retrieval_scores": retrieval_result["scores"],
        "retrieval_strategy": strategy["description"],
        "trace_steps": state.get("trace_steps", []) + [trace_step],
    }


async def _execute_retrieval(
    query: str,
    keywords: List[str],
    top_k: int,
    use_reranker: bool,
) -> Dict[str, Any]:
    """
    执行检索

    Args:
        query: 查询文本
        keywords: 关键词列表
        top_k: 返回结果数量
        use_reranker: 是否使用重排序

    Returns:
        Dict: 检索结果
    """
    try:
        from app.agent.dependencies import get_agent_dependencies

        # 获取依赖
        deps = get_agent_dependencies()
        retrieval_tool = deps.get_retrieval_tool()

        # 执行检索
        result = await retrieval_tool.execute(
            query=query,
            top_k=top_k,
            use_reranker=use_reranker,
        )

        return result

    except Exception as e:
        print(f"检索执行失败: {e}")
        # 返回空结果
        return {
            "chunks": [],
            "scores": {
                "avg_rrf_score": 0,
                "avg_bm25_score": 0,
                "avg_vector_score": 0,
                "total_chunks": 0,
            },
            "used_reranker": False,
        }


async def _execute_multi_strategy_retrieval(
    query: str,
    keywords: List[str],
    strategies: List[Dict[str, Any]],
) -> List[RetrievedChunk]:
    """
    执行多策略检索

    Args:
        query: 查询文本
        keywords: 关键词列表
        strategies: 检索策略列表

    Returns:
        List[RetrievedChunk]: 合并后的检索结果
    """
    all_chunks = []
    seen_chunk_ids = set()

    for strategy in strategies:
        result = await _execute_retrieval(
            query=query,
            keywords=keywords,
            top_k=strategy.get("top_k", 5),
            use_reranker=strategy.get("use_reranker", False),
        )

        # 去重合并
        for chunk in result["chunks"]:
            if chunk.chunk_id not in seen_chunk_ids:
                all_chunks.append(chunk)
                seen_chunk_ids.add(chunk.chunk_id)

    # 按 RRF 分数排序
    all_chunks.sort(key=lambda x: x.rrf_score, reverse=True)

    return all_chunks


def _merge_chunks(chunks_list: List[List[RetrievedChunk]]) -> List[RetrievedChunk]:
    """
    合并多个检索结果

    Args:
        chunks_list: 多个检索结果列表

    Returns:
        List[RetrievedChunk]: 合并后的结果
    """
    merged = {}
    for chunks in chunks_list:
        for chunk in chunks:
            if chunk.chunk_id not in merged:
                merged[chunk.chunk_id] = chunk
            else:
                # 如果已存在，保留分数更高的
                existing = merged[chunk.chunk_id]
                if chunk.rrf_score > existing.rrf_score:
                    merged[chunk.chunk_id] = chunk

    # 按分数排序
    result = list(merged.values())
    result.sort(key=lambda x: x.rrf_score, reverse=True)

    return result


def _filter_chunks_by_relevance(
    chunks: List[RetrievedChunk],
    min_score: float = 0.3,
) -> List[RetrievedChunk]:
    """
    根据相关性过滤文档块

    Args:
        chunks: 文档块列表
        min_score: 最低分数阈值

    Returns:
        List[RetrievedChunk]: 过滤后的结果
    """
    return [chunk for chunk in chunks if chunk.rrf_score >= min_score]
