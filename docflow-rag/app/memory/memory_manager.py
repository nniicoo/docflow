"""
记忆管理器 - 统一管理会话记忆和长期记忆

提供统一的记忆访问接口，协调会话记忆和长期记忆的读写操作。
"""

from typing import Optional, Dict, Any
from app.memory.session_memory import SessionMemory
from app.memory.long_term_memory import LongTermMemory


class MemoryManager:
    """
    记忆管理器

    统一管理会话记忆和长期记忆，提供：
    - 获取完整上下文
    - 更新记忆
    - 记忆统计
    """

    def __init__(
        self,
        session_memory: Optional[SessionMemory] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        db_path: str = "data/memory.db",
    ):
        """
        初始化记忆管理器

        Args:
            session_memory: 会话记忆实例（可选）
            long_term_memory: 长期记忆实例（可选）
            db_path: SQLite 数据库路径（用于创建长期记忆实例）
        """
        self.session_memory = session_memory or SessionMemory()
        self.long_term_memory = long_term_memory or LongTermMemory(db_path=db_path)

    async def get_context(self, session_id: str, user_id: str = "default") -> Dict[str, Any]:
        """
        获取完整上下文

        Args:
            session_id: 会话 ID
            user_id: 用户 ID

        Returns:
            Dict: 包含会话历史和长期记忆上下文
        """
        # 获取会话历史
        chat_history = await self.session_memory.get_history(session_id)

        # 获取最近 3 轮对话上下文（用于 Query Rewrite）
        recent_context = await self.session_memory.get_recent_context(session_id, num_rounds=3)

        # 获取长期记忆上下文
        long_term_context = await self.long_term_memory.get_user_context(user_id)

        return {
            "chat_history": chat_history,
            "recent_context": recent_context,
            "long_term_context": long_term_context,
        }

    async def update_memory(
        self,
        session_id: str,
        user_id: str,
        query: str,
        answer: str,
        update_long_term: bool = True,
    ):
        """
        更新记忆

        Args:
            session_id: 会话 ID
            user_id: 用户 ID
            query: 用户查询
            answer: 助手回答
            update_long_term: 是否更新长期记忆（默认 True）
        """
        # 更新会话历史
        await self.session_memory.add_round(session_id, query, answer)

        # 更新长期记忆（异步，不阻塞响应）
        if update_long_term:
            try:
                await self.long_term_memory.update_user_profile(user_id, query, answer)
            except Exception as e:
                # 长期记忆更新失败不影响主流程
                print(f"更新长期记忆失败: {e}")

    async def clear_session(self, session_id: str):
        """
        清空会话

        Args:
            session_id: 会话 ID
        """
        await self.session_memory.clear_session(session_id)

    async def get_session_history(self, session_id: str) -> list:
        """
        获取会话历史

        Args:
            session_id: 会话 ID

        Returns:
            list: 会话历史
        """
        return await self.session_memory.get_history(session_id)

    async def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """
        获取用户统计信息

        Args:
            user_id: 用户 ID

        Returns:
            Dict: 统计信息
        """
        return await self.long_term_memory.get_user_stats(user_id)

    async def save_knowledge(self, user_id: str, topic: str, content: str, source: str = ""):
        """
        保存知识

        Args:
            user_id: 用户 ID
            topic: 主题
            content: 内容
            source: 来源
        """
        await self.long_term_memory.save_knowledge(user_id, topic, content, source)

    async def search_knowledge(self, user_id: str, query: str, limit: int = 5):
        """
        搜索知识

        Args:
            user_id: 用户 ID
            query: 查询
            limit: 返回数量限制

        Returns:
            list: 知识列表
        """
        return await self.long_term_memory.search_knowledge(user_id, query, limit)

    async def session_exists(self, session_id: str) -> bool:
        """
        检查会话是否存在

        Args:
            session_id: 会话 ID

        Returns:
            bool: 会话是否存在
        """
        return await self.session_memory.session_exists(session_id)

    async def get_active_sessions(self) -> int:
        """
        获取活跃会话数量

        Returns:
            int: 会话数量
        """
        return await self.session_memory.get_session_count()
