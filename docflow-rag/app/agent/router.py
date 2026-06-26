"""
任务路由模块

定义面向求职场景的任务类型和路由逻辑。
支持 6 种任务类型：文档问答、文档总结、风险分析、关键点提取、面试题生成、学习路线生成。
其中面试题生成和学习路线生成是求职场景的核心功能。
"""


# 任务类型定义
TASK_TYPE_DEFINITIONS = {
    "qa": {
        "name": "文档问答",
        "description": "用户询问文档中的具体信息，包括技术概念、实现原理、岗位要求等",
        "keywords": ["是什么", "为什么", "怎么", "如何", "哪些", "什么", "请问", "解释", "说明", "含义", "意思"],
        "examples": [
            "这个函数的作用是什么？",
            "为什么这里要使用异步？",
            "岗位要求中的微服务架构是什么意思？",
            "JD 里提到的 CI/CD 是什么？",
        ],
    },
    "summary": {
        "name": "文档总结",
        "description": "用户希望总结文档内容，如岗位描述概要、简历要点、项目经历提炼",
        "keywords": ["总结", "概括", "概述", "摘要", "主要内容", "核心要点", "提炼", "归纳"],
        "examples": [
            "总结一下这个岗位的核心要求",
            "概括这份 JD 的关键信息",
            "提炼这段项目经历的亮点",
        ],
    },
    "risk": {
        "name": "风险分析",
        "description": "分析简历、求职策略或职业规划中的潜在问题和改进空间",
        "keywords": ["风险", "问题", "隐患", "漏洞", "不足", "弱点", "改进", "优化", "短板", "劣势"],
        "examples": [
            "我的简历有什么需要改进的地方？",
            "分析一下这份简历的问题",
            "我的求职策略有什么风险？",
        ],
    },
    "key_points": {
        "name": "关键点提取",
        "description": "提取文档中的关键信息，如岗位核心技能、简历亮点、面试重点",
        "keywords": ["关键", "重点", "要点", "核心", "主要", "重要", "提取", "列出", "亮点", "优势"],
        "examples": [
            "这个岗位的核心技能要求是什么？",
            "提取这份 JD 的关键信息",
            "列出面试准备的重点",
        ],
    },
    "interview": {
        "name": "面试题生成",
        "description": "基于文档内容（JD、技术文档、项目经历）生成面试题和参考答案",
        "keywords": ["面试", "题目", "问题", "考题", "测试", "练习", "模拟", "八股", "面经"],
        "examples": [
            "基于这个 JD 生成面试题",
            "给我出几道关于这个技术栈的面试题",
            "模拟一下这个岗位的面试问题",
            "这个知识点的面试题有哪些？",
        ],
    },
    "learning": {
        "name": "学习路线生成",
        "description": "基于岗位要求或技能差距，生成针对性的学习路线和提升计划",
        "keywords": ["学习", "路线", "路径", "教程", "入门", "进阶", "推荐", "规划", "提升", "补齐", "差距"],
        "examples": [
            "根据这个岗位要求，我需要学什么？",
            "给我一个后端开发的学习路线",
            "如何补齐技能差距？",
            "如何入门这个领域？",
        ],
    },
}


def get_task_type_info(task_type: str) -> dict:
    """
    获取任务类型信息

    Args:
        task_type: 任务类型

    Returns:
        dict: 任务类型信息
    """
    return TASK_TYPE_DEFINITIONS.get(task_type, {
        "name": "未知任务",
        "description": "未知的任务类型",
        "keywords": [],
        "examples": [],
    })


def get_all_task_types() -> list:
    """
    获取所有任务类型

    Returns:
        list: 任务类型列表
    """
    return [
        {
            "id": task_type,
            "name": info["name"],
            "description": info["description"],
        }
        for task_type, info in TASK_TYPE_DEFINITIONS.items()
    ]


def classify_query_intent(query: str) -> dict:
    """
    分类查询意图（基于规则）

    Args:
        query: 用户查询

    Returns:
        dict: 分类结果
    """
    query_lower = query.lower()

    # 计算每种任务类型的匹配分数
    scores = {}
    for task_type, info in TASK_TYPE_DEFINITIONS.items():
        score = 0
        matched_keywords = []
        for keyword in info["keywords"]:
            if keyword in query_lower:
                score += 1
                matched_keywords.append(keyword)
        scores[task_type] = {
            "score": score,
            "matched_keywords": matched_keywords,
        }

    # 找到得分最高的任务类型
    best_type = max(scores.items(), key=lambda x: x[1]["score"])

    # 如果没有匹配，返回默认
    if best_type[1]["score"] == 0:
        return {
            "task_type": "qa",
            "confidence": 0.5,
            "matched_keywords": [],
            "all_scores": scores,
        }

    # 计算置信度
    total_score = sum(s["score"] for s in scores.values())
    confidence = best_type[1]["score"] / total_score if total_score > 0 else 0.5

    return {
        "task_type": best_type[0],
        "confidence": confidence,
        "matched_keywords": best_type[1]["matched_keywords"],
        "all_scores": scores,
    }
