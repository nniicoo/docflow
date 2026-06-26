"""
Planner Agent - 任务规划和意图识别

负责分析用户查询，识别任务类型，制定执行计划。
"""

import json
import re
from typing import Dict, Any, List
from app.agent.state import AgentState, TaskType


# 任务类型定义和描述（面向求职场景）
TASK_TYPES = {
    "qa": {
        "name": "文档问答",
        "description": "用户询问文档中的具体信息，包括技术概念、岗位要求等",
        "keywords": ["是什么", "为什么", "怎么", "如何", "哪些", "什么", "请问", "解释", "说明", "含义", "意思"],
    },
    "summary": {
        "name": "文档总结",
        "description": "总结岗位描述、简历要点、项目经历等",
        "keywords": ["总结", "概括", "概述", "摘要", "主要内容", "核心要点", "提炼", "归纳"],
    },
    "risk": {
        "name": "风险分析",
        "description": "分析简历、求职策略中的潜在问题和改进空间",
        "keywords": ["风险", "问题", "隐患", "漏洞", "不足", "弱点", "改进", "优化", "短板", "劣势"],
    },
    "key_points": {
        "name": "关键点提取",
        "description": "提取岗位核心技能、简历亮点、面试重点",
        "keywords": ["关键", "重点", "要点", "核心", "主要", "重要", "提取", "列出", "亮点", "优势"],
    },
    "interview": {
        "name": "面试题生成",
        "description": "基于 JD、技术文档、项目经历生成面试题和参考答案",
        "keywords": ["面试", "题目", "问题", "考题", "测试", "练习", "模拟", "八股", "面经"],
    },
    "learning": {
        "name": "学习路线生成",
        "description": "基于岗位要求或技能差距，生成学习路线和提升计划",
        "keywords": ["学习", "路线", "路径", "教程", "入门", "进阶", "推荐", "规划", "提升", "补齐", "差距"],
    },
}

# Planner Agent 系统提示（面向求职场景）
PLANNER_SYSTEM_PROMPT = """你是一个面向求职场景的智能知识助手的规划模块。你的任务是：

1. 分析用户的查询意图（特别关注求职相关意图）
2. 识别任务类型（从以下选项中选择）
3. 制定执行计划
4. 提取关键词用于检索

可用的任务类型：
- qa: 文档问答 — 用户询问技术概念、岗位要求、行业知识等
- summary: 文档总结 — 总结岗位描述（JD）、简历、项目经历等
- risk: 风险分析 — 分析简历短板、求职策略问题、职业规划风险
- key_points: 关键点提取 — 提取岗位核心技能、简历亮点、面试准备重点
- interview: 面试题生成 — 基于 JD、技术文档、项目经历生成面试题和参考答案
- learning: 学习路线生成 — 基于岗位要求或技能差距生成学习路线和提升计划

求职场景关键词提示：
- 简历、CV、resume、求职、投递、offer、薪资、岗位、JD、JD分析
- 面试、面经、八股、模拟面试、技术面试、行为面试
- 学习路线、技能差距、提升、补齐、进阶、转行
- 项目经历、实习、校招、社招、跳槽

请以 JSON 格式输出：
{
    "task_type": "任务类型",
    "plan": "执行计划",
    "keywords": ["关键词1", "关键词2"],
    "intent_analysis": "意图分析"
}
"""


async def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Planner Agent 节点

    分析用户查询，识别任务类型，制定执行计划。

    Args:
        state: Agent 状态

    Returns:
        Dict: 更新后的状态
    """
    import time
    start_time = time.time()

    query = state["query"]
    chat_history = state.get("chat_history", [])
    long_term_context = state.get("long_term_context", "")

    # 第一步：基于规则的快速分类
    rule_based_type = _classify_by_rules(query)

    # 第二步：使用 LLM 进行精确分类和规划
    llm_result = await _classify_with_llm(query, chat_history, long_term_context)

    # 合并结果（优先使用 LLM 结果，规则作为 fallback）
    task_type = llm_result.get("task_type", rule_based_type)
    plan = llm_result.get("plan", "")
    keywords = llm_result.get("keywords", _extract_keywords(query))
    intent_analysis = llm_result.get("intent_analysis", "")

    # Query Rewrite（可选，用于多轮对话）
    rewritten_query = await _rewrite_query(query, chat_history)

    # 计算耗时
    duration_ms = (time.time() - start_time) * 1000

    # 记录追踪步骤
    trace_step = {
        "step_name": "planner",
        "input": {
            "query": query,
            "chat_history_length": len(chat_history),
        },
        "output": {
            "task_type": task_type,
            "plan": plan,
            "keywords": keywords,
            "rewritten_query": rewritten_query,
        },
        "duration_ms": duration_ms,
    }

    return {
        "task_type": task_type,
        "plan": plan,
        "keywords": keywords,
        "rewritten_query": rewritten_query,
        "intent_analysis": intent_analysis,
        "trace_steps": state.get("trace_steps", []) + [trace_step],
    }


def _classify_by_rules(query: str) -> TaskType:
    """
    基于规则的快速分类

    Args:
        query: 用户查询

    Returns:
        TaskType: 任务类型
    """
    query_lower = query.lower()

    # 计算每种任务类型的匹配分数
    scores = {}
    for task_type, config in TASK_TYPES.items():
        score = 0
        for keyword in config["keywords"]:
            if keyword in query_lower:
                score += 1
        scores[task_type] = score

    # 返回得分最高的任务类型
    if scores:
        best_type = max(scores, key=scores.get)
        if scores[best_type] > 0:
            return best_type

    # 默认返回 qa
    return "qa"


async def _classify_with_llm(
    query: str,
    chat_history: List[dict],
    long_term_context: str,
) -> Dict[str, Any]:
    """
    使用 LLM 进行精确分类和规划

    Args:
        query: 用户查询
        chat_history: 会话历史
        long_term_context: 长期记忆上下文

    Returns:
        Dict: LLM 分析结果
    """
    try:
        from openai import AsyncOpenAI
        from app.core.config import get_settings

        settings = get_settings()

        # 创建客户端
        client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

        # 格式化会话历史
        history_text = _format_chat_history(chat_history[-3:])  # 最近 3 轮

        # 构建用户提示
        user_prompt = f"""用户查询: {query}

会话历史:
{history_text}

长期记忆上下文:
{long_term_context}

请分析用户意图并制定执行计划。"""

        # 调用 LLM
        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL_NAME,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=500,
        )

        # 解析响应
        content = response.choices[0].message.content
        return _parse_json_response(content)

    except Exception as e:
        print(f"LLM 分类失败: {e}")
        return {}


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
        content = msg.get("content", "")[:100]  # 限制长度
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def _extract_keywords(query: str) -> List[str]:
    """
    提取关键词

    Args:
        query: 查询文本

    Returns:
        List[str]: 关键词列表
    """
    import re

    # 提取中文词汇（2-4个字）
    chinese_words = re.findall(r'[一-龥]{2,4}', query)

    # 提取英文单词（3个字符以上）
    english_words = re.findall(r'[a-zA-Z]{3,}', query)

    # 合并并去重
    keywords = list(set(chinese_words + english_words))

    # 过滤常见停用词
    stop_words = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这"}
    keywords = [kw for kw in keywords if kw not in stop_words]

    return keywords[:5]  # 最多返回 5 个关键词


def _parse_json_response(content: str) -> Dict[str, Any]:
    """
    解析 JSON 响应

    Args:
        content: LLM 响应内容

    Returns:
        Dict: 解析后的 JSON
    """
    # 尝试提取 JSON
    json_match = re.search(r'\{[\s\S]*\}', content)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    # 如果无法解析，返回空字典
    return {}


async def _rewrite_query(query: str, chat_history: List[dict]) -> str:
    """
    改写查询（用于多轮对话）

    Args:
        query: 原始查询
        chat_history: 会话历史

    Returns:
        str: 改写后的查询
    """
    # 如果没有会话历史，直接返回原始查询
    if not chat_history:
        return query

    try:
        from openai import AsyncOpenAI
        from app.core.config import get_settings

        settings = get_settings()

        client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

        # 构建改写提示
        system_prompt = """你是一个查询改写助手。请根据会话历史，将用户的查询改写为完整、独立的查询。

改写规则：
1. 如果查询中有代词（如"它"、"这个"），请根据上下文替换为具体对象
2. 如果查询是省略形式，请补全完整内容
3. 如果查询已经清晰完整，直接返回原查询
4. 只输出改写后的查询，不要输出解释"""

        # 格式化历史
        history_text = _format_chat_history(chat_history[-2:])  # 最近 2 轮

        user_prompt = f"""会话历史:
{history_text}

当前查询: {query}

请改写查询。"""

        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=200,
        )

        rewritten = response.choices[0].message.content.strip()

        # 验证改写结果
        if len(rewritten) > 200 or len(rewritten) < 2:
            return query

        return rewritten

    except Exception as e:
        print(f"查询改写失败: {e}")
        return query
