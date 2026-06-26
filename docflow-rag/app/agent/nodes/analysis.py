"""
Analysis Agent - 深度分析

负责根据任务类型对检索到的内容进行深度分析。
"""

import time
from typing import Dict, Any, List
from app.agent.state import AgentState, RetrievedChunk


# 任务类型对应的分析提示（面向求职场景）
ANALYSIS_PROMPTS = {
    "qa": """基于检索到的文档内容，回答用户的问题。

要求：
1. 确保答案准确、完整
2. 引用文档来源（使用 [编号] 格式）
3. 如果文档中没有相关信息，明确说明
4. 使用清晰、专业的语言
5. 如果涉及求职场景（如岗位要求、技术栈），给出实际应用建议""",

    "summary": """对检索到的文档内容进行全面总结。

要求：
1. 主题概述（1-2句话概括核心内容）
2. 关键要点（3-5个要点）
3. 重要数据/事实
4. 结论/建议
5. 如果是岗位描述（JD），额外总结：核心技能要求、加分项、薪资范围
使用结构化格式呈现。""",

    "risk": """分析文档中可能存在的风险点或改进空间。

要求：
1. 识别问题项（如简历短板、岗位匹配度不足）
2. 严重程度评估（高/中/低）
3. 问题描述
4. 改进建议（具体可执行的行动项）
5. 如果是简历分析，关注：技能匹配度、项目经历描述、格式规范
使用结构化报告格式呈现。""",

    "key_points": """提取文档的关键信息点。

要求：
1. 核心观点（2-3个）
2. 关键数据/事实
3. 重要结论
4. 支撑证据
5. 如果是岗位描述（JD），重点提取：必备技能、优先技能、岗位职责、团队信息
使用要点列表格式呈现。""",

    "interview": """基于文档内容生成面试题。这是一道求职面试准备题。

要求：
1. 技术基础题（3-5道）— 考察核心概念理解
2. 项目实战题（2-3道）— 考察实际应用能力
3. 场景分析题（1-2道）— 考察问题解决思路
4. 行为面试题（1-2道）— 如果文档涉及项目经历

每道题必须包含：
- 题目（清晰、具体）
- 参考答案（详细、有深度）
- 考察要点（明确考察的能力维度）
- 难度等级（基础/进阶/高级）

请确保题目与文档内容紧密相关，不要生成通用八股文。""",

    "learning": """基于文档内容生成学习路线。这是一道求职技能提升规划题。

要求：
1. 学习目标（明确要达到的能力水平）
2. 知识点清单（按优先级排序，区分必备和加分）
3. 学习阶段（分为入门→进阶→实战三个阶段）
4. 每个阶段包含：
   - 学习内容
   - 推荐资源（书籍/课程/文档）
   - 预估时间
   - 实践项目建议
5. 如果涉及岗位要求，标注技能差距和补齐路径

使用路线图格式呈现，确保可执行。""",
}


async def analysis_node(state: AgentState) -> Dict[str, Any]:
    """
    Analysis Agent 节点

    根据任务类型对检索内容进行深度分析。

    Args:
        state: Agent 状态

    Returns:
        Dict: 更新后的状态
    """
    start_time = time.time()

    query = state["query"]
    retrieved_chunks = state.get("retrieved_chunks", [])
    task_type = state.get("task_type", "qa")
    chat_history = state.get("chat_history", [])

    # 获取分析提示
    system_prompt = ANALYSIS_PROMPTS.get(task_type, ANALYSIS_PROMPTS["qa"])

    # 构建上下文
    context = _format_chunks_for_analysis(retrieved_chunks)

    # 执行分析
    analysis_result = await _execute_analysis(
        query=query,
        context=context,
        system_prompt=system_prompt,
        chat_history=chat_history,
    )

    # 对于 summary 类型，生成结构化数据
    structured_data = None
    if task_type == "summary":
        structured_data = _extract_structured_summary(analysis_result)

    # 计算耗时
    duration_ms = (time.time() - start_time) * 1000

    # 记录追踪步骤
    trace_step = {
        "step_name": "analysis",
        "input": {
            "query": query,
            "task_type": task_type,
            "context_length": len(context),
            "chunks_count": len(retrieved_chunks),
        },
        "output": {
            "analysis_length": len(analysis_result),
            "has_structured_data": structured_data is not None,
        },
        "duration_ms": duration_ms,
    }

    return {
        "analysis_result": analysis_result,
        "structured_data": structured_data,
        "analysis_type": task_type,
        "trace_steps": state.get("trace_steps", []) + [trace_step],
    }


def _format_chunks_for_analysis(chunks: List[RetrievedChunk]) -> str:
    """
    格式化文档块用于分析

    Args:
        chunks: 文档块列表

    Returns:
        str: 格式化的上下文
    """
    if not chunks:
        return "未找到相关文档内容。"

    formatted = []
    for i, chunk in enumerate(chunks, 1):
        source_info = f"来源: {chunk.source}"
        if chunk.page:
            source_info += f" (第{chunk.page}页)"

        formatted.append(f"[{i}] {source_info}\n{chunk.text}")

    return "\n\n".join(formatted)


async def _execute_analysis(
    query: str,
    context: str,
    system_prompt: str,
    chat_history: List[dict],
) -> str:
    """
    执行分析

    Args:
        query: 用户查询
        context: 文档上下文
        system_prompt: 系统提示
        chat_history: 会话历史

    Returns:
        str: 分析结果
    """
    try:
        from openai import AsyncOpenAI
        from app.core.config import get_settings

        settings = get_settings()

        client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

        # 格式化会话历史
        history_text = _format_chat_history(chat_history[-2:])  # 最近 2 轮

        # 构建用户提示
        user_prompt = f"""用户查询: {query}

会话历史:
{history_text}

检索到的文档内容:
{context}

请进行深度分析。"""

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
        print(f"分析执行失败: {e}")
        return f"分析过程中出现错误: {str(e)}"


def _format_chat_history(history: List[dict]) -> str:
    """
    格式化会话历史

    Args:
        history: 会话历史列表

    Returns:
        str: 格式化的历史
    """
    if not history:
        return "无"

    lines = []
    for msg in history:
        role = "用户" if msg.get("role") == "user" else "助手"
        content = msg.get("content", "")[:100]
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def _extract_structured_summary(analysis_result: str) -> Dict[str, Any]:
    """
    从分析结果中提取结构化总结

    Args:
        analysis_result: 分析结果文本

    Returns:
        Dict: 结构化数据
    """
    # 简单的结构化提取
    structured = {
        "topic": "",
        "key_points": [],
        "key_facts": [],
        "conclusion": "",
    }

    lines = analysis_result.split("\n")
    current_section = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 识别章节
        if "主题" in line or "概述" in line:
            current_section = "topic"
            if ":" in line or "：" in line:
                topic = line.split(":", 1)[-1].split("：", 1)[-1].strip()
                if topic:
                    structured["topic"] = topic
        elif "要点" in line or "关键" in line:
            current_section = "key_points"
        elif "事实" in line or "数据" in line:
            current_section = "key_facts"
        elif "结论" in line or "建议" in line:
            current_section = "conclusion"
        elif line.startswith(("- ", "* ", "• ")) or (len(line) > 2 and line[0].isdigit() and line[1] in ".、"):
            content = line.lstrip("-*•0123456789.、 ")
            if current_section == "key_points":
                structured["key_points"].append(content)
            elif current_section == "key_facts":
                structured["key_facts"].append(content)
            elif current_section == "conclusion":
                structured["conclusion"] += content + " "
        elif current_section == "topic" and not structured["topic"]:
            structured["topic"] = line
        elif current_section == "conclusion":
            structured["conclusion"] += line + " "

    structured["conclusion"] = structured["conclusion"].strip()

    return structured
