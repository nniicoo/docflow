"""
Response Agent - 最终响应生成

负责生成最终回答，包含引用标注和置信度评估。
"""

import time
import uuid
from typing import Dict, Any, List
from app.agent.state import AgentState, Citation


# 任务类型对应的响应格式（面向求职场景）
RESPONSE_FORMATS = {
    "qa": {
        "style": "自然、专业，兼具实用性",
        "format": "段落形式，包含引用标注",
        "requirements": "确保每个关键句子都有引用标注；如果涉及求职场景，给出实际建议",
    },
    "summary": {
        "style": "结构化、清晰、重点突出",
        "format": "使用标题、列表等格式",
        "requirements": "层次分明；如果是 JD 总结，突出核心技能和岗位亮点",
    },
    "risk": {
        "style": "严谨、客观、建设性",
        "format": "问题-建议对照格式",
        "requirements": "问题描述具体，改进建议可执行；避免空泛的评价",
    },
    "key_points": {
        "style": "简洁、明了、有条理",
        "format": "要点列表，使用 emoji 标注重要程度",
        "requirements": "每个要点简洁明了；如果是 JD 分析，区分必备技能和加分项",
    },
    "interview": {
        "style": "专业、详细、贴近实战",
        "format": "面试题集格式，每题含题目/答案/考察点/难度",
        "requirements": "题目与文档内容紧密相关；参考答案有深度，不是泛泛而谈；标注难度等级",
    },
    "learning": {
        "style": "指导性、实用、可执行",
        "format": "学习路线图格式，分阶段呈现",
        "requirements": "步骤清晰，资源具体，有时间预估；标注技能差距和优先级",
    },
}


async def response_node(state: AgentState) -> Dict[str, Any]:
    """
    Response Agent 节点

    生成最终回答，包含引用标注和置信度评估。

    Args:
        state: Agent 状态

    Returns:
        Dict: 更新后的状态
    """
    start_time = time.time()

    query = state["query"]
    analysis_result = state.get("analysis_result", "")
    retrieved_chunks = state.get("retrieved_chunks", [])
    task_type = state.get("task_type", "qa")

    # 生成引用
    citations = await _generate_citations(analysis_result, retrieved_chunks)

    # 格式化最终回答
    answer = await _format_final_answer(
        query=query,
        analysis_result=analysis_result,
        citations=citations,
        task_type=task_type,
    )

    # 评估置信度
    confidence = await _evaluate_confidence(
        query=query,
        answer=answer,
        chunks=retrieved_chunks,
    )

    # 生成 trace_id
    trace_id = str(uuid.uuid4())

    # 计算耗时
    duration_ms = (time.time() - start_time) * 1000

    # 记录追踪步骤
    trace_step = {
        "step_name": "response",
        "input": {
            "query": query,
            "task_type": task_type,
            "analysis_length": len(analysis_result),
            "chunks_count": len(retrieved_chunks),
        },
        "output": {
            "answer_length": len(answer),
            "citations_count": len(citations),
            "confidence": confidence,
            "trace_id": trace_id,
        },
        "duration_ms": duration_ms,
    }

    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "trace_id": trace_id,
        "end_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_duration_ms": _calculate_total_duration(state),
        "trace_steps": state.get("trace_steps", []) + [trace_step],
    }


async def _generate_citations(
    answer: str,
    chunks: List[Any],
) -> List[Citation]:
    """
    生成引用

    Args:
        answer: 回答文本
        chunks: 检索到的文档块

    Returns:
        List[Citation]: 引用列表
    """
    try:
        from app.agent.dependencies import get_agent_dependencies

        # 获取引用工具
        deps = get_agent_dependencies()
        citation_tool = deps.get_citation_tool()

        # 使用引用工具生成引用
        citations = await citation_tool.execute(
            answer=answer,
            chunks=chunks,
        )

        return citations

    except Exception as e:
        print(f"引用生成失败: {e}")
        # 降级到简单的引用提取
        import re

        citations = []

        # 提取引用编号
        citation_pattern = r'\[(\d+)\]'
        citation_numbers = re.findall(citation_pattern, answer)

        # 去重
        unique_numbers = sorted(set(citation_numbers))

        # 构建引用列表
        for num_str in unique_numbers:
            num = int(num_str)
            if 1 <= num <= len(chunks):
                chunk = chunks[num - 1]
                citation = Citation(
                    chunk_id=chunk.chunk_id if hasattr(chunk, 'chunk_id') else f"chunk_{num}",
                    source=chunk.source if hasattr(chunk, 'source') else "unknown",
                    text_snippet=chunk.text[:100] + "..." if hasattr(chunk, 'text') and len(chunk.text) > 100 else (chunk.text if hasattr(chunk, 'text') else ""),
                    page=chunk.page if hasattr(chunk, 'page') else None,
                )
                citations.append(citation)

        return citations


async def _format_final_answer(
    query: str,
    analysis_result: str,
    citations: List[Citation],
    task_type: str,
) -> str:
    """
    格式化最终回答

    Args:
        query: 用户查询
        analysis_result: 分析结果
        citations: 引用列表
        task_type: 任务类型

    Returns:
        str: 格式化后的回答
    """
    try:
        from openai import AsyncOpenAI
        from app.core.config import get_settings

        settings = get_settings()

        client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

        # 获取响应格式
        format_config = RESPONSE_FORMATS.get(task_type, RESPONSE_FORMATS["qa"])

        # 构建系统提示
        system_prompt = f"""你是一个面向求职场景的智能知识助手。请根据以下要求格式化回答：

风格: {format_config['style']}
格式: {format_config['format']}
要求: {format_config['requirements']}

额外要求：
1. 确保回答准确反映分析结果
2. 包含适当的引用标注（使用 [编号] 格式）
3. 结构清晰，易于阅读
4. 使用 Markdown 格式
5. 如果涉及求职场景，给出实用、可操作的建议
6. 语言风格专业但不死板，适合求职者阅读"""

        # 构建引用文本
        citation_text = ""
        if citations:
            citation_text = "\n\n**引用来源：**\n"
            for i, citation in enumerate(citations, 1):
                citation_text += f"[{i}] {citation.source}"
                if citation.page:
                    citation_text += f" (第{citation.page}页)"
                citation_text += f"\n> {citation.text_snippet}\n\n"

        # 构建用户提示
        user_prompt = f"""原始查询: {query}

分析结果:
{analysis_result}

{citation_text}

请生成最终回答。"""

        # 调用 LLM
        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2000,
        )

        return response.choices[0].message.content

    except Exception as e:
        print(f"格式化回答失败: {e}")
        # 返回原始分析结果
        return analysis_result


async def _evaluate_confidence(
    query: str,
    answer: str,
    chunks: List[Any],
) -> float:
    """
    评估回答置信度

    Args:
        query: 用户查询
        answer: 回答文本
        chunks: 检索到的文档块

    Returns:
        float: 置信度分数（0-1）
    """
    # 简单的置信度评估逻辑
    # 实际项目中可以使用更复杂的评估方法

    confidence = 0.7  # 基础置信度

    # 基于检索结果数量调整
    if len(chunks) >= 3:
        confidence += 0.1
    elif len(chunks) == 0:
        confidence -= 0.3

    # 基于回答长度调整
    if len(answer) > 100:
        confidence += 0.05

    # 基于引用数量调整
    import re
    citation_count = len(re.findall(r'\[\d+\]', answer))
    if citation_count >= 2:
        confidence += 0.1
    elif citation_count == 0:
        confidence -= 0.1

    # 确保在 0-1 范围内
    return max(0.0, min(1.0, confidence))


def _calculate_total_duration(state: AgentState) -> float:
    """
    计算总耗时

    Args:
        state: Agent 状态

    Returns:
        float: 总耗时（毫秒）
    """
    trace_steps = state.get("trace_steps", [])
    if not trace_steps:
        return 0.0

    total = sum(step.get("duration_ms", 0) for step in trace_steps)
    return total
