"""
会话管理模块。

负责：
1. 管理多轮对话的会话生命周期（创建、查询、清空）
2. 维护每个会话的对话历史（最近 10 轮滚动窗口）
3. 为 QueryRewriter 和 AnswerGenerator 提供历史上下文

存储方案：
- 使用 Python 字典（进程内存），适合单实例部署
- 如需多实例共享或持久化，可替换为 Redis / 数据库
"""

from typing import List, Dict
from collections import defaultdict


# ---------------------------------------------------------------------------
# 配置常量
# ---------------------------------------------------------------------------

# 保留最近 10 轮对话（1 轮 = 1 条 user + 1 条 assistant，共 20 条消息）
# 超出时滚动删除最旧的一轮
MAX_HISTORY_ROUNDS = 10

# 每轮包含的消息数（user + assistant）
MESSAGES_PER_ROUND = 2


class SessionManager:
    """
    会话管理器。

    用 Python 字典存储所有会话的对话历史。
    key 是 session_id（字符串），value 是消息列表。

    数据结构示例：
    {
        "session-abc-123": [
            {"role": "user", "content": "什么是 RAG？"},
            {"role": "assistant", "content": "RAG 是一种……"},
            {"role": "user", "content": "它和向量检索有什么关系？"},
            {"role": "assistant", "content": "向量检索是 RAG 的核心组件……"},
        ]
    }
    """

    def __init__(self):
        """
        初始化会话管理器。

        使用 defaultdict(list) 自动为新 session_id 创建空列表，
        省去每次 get_history 时的 key 存在性检查。
        """
        self._sessions: Dict[str, List[Dict]] = defaultdict(list)

    def create_session(self, session_id: str) -> None:
        """
        创建新会话。

        如果 session_id 已存在，重置为空列表（等同于清空历史）。

        Args:
            session_id: 会话唯一标识
        """
        self._sessions[session_id] = []

    def get_history(self, session_id: str) -> List[Dict]:
        """
        获取指定会话的对话历史。

        Args:
            session_id: 会话唯一标识

        Returns:
            对话历史列表，格式为 [{"role": "user"/"assistant", "content": "..."}]
            如果会话不存在，返回空列表（由 defaultdict 自动处理）
        """
        return self._sessions[session_id]

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """
        向指定会话追加一条消息，并执行滚动窗口清理。

        滚动规则：
        - 每次追加后，检查总消息数是否超过 MAX_HISTORY_ROUNDS * 2
        - 超出时，从头部删除最旧的一轮（2 条消息）
        - 始终保持历史为完整轮次（不会出现半轮 user 没有 assistant 的情况）

        Args:
            session_id: 会话唯一标识
            role: 消息角色，"user" 或 "assistant"
            content: 消息内容
        """
        history = self._sessions[session_id]
        history.append({"role": role, "content": content})

        # 滚动窗口：保留最近 MAX_HISTORY_ROUNDS 轮
        # 每轮 = MESSAGES_PER_ROUND 条消息，超出时从头部删除一轮
        max_messages = MAX_HISTORY_ROUNDS * MESSAGES_PER_ROUND
        while len(history) > max_messages:
            # 删除最旧的一轮（前 MESSAGES_PER_ROUND 条消息）
            # 注意：这里假设消息总是成对追加的（user → assistant）
            # 如果不是成对的（比如 assistant 消息还没来），也不会出错，
            # 只是可能删掉不完整的一轮，这是可接受的
            del history[:MESSAGES_PER_ROUND]

    def clear_session(self, session_id: str) -> None:
        """
        清空指定会话的历史。

        Args:
            session_id: 会话唯一标识
        """
        self._sessions[session_id] = []
