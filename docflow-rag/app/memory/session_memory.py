"""
会话记忆模块 - 基于内存的会话历史管理

支持多轮对话上下文管理，使用内存存储（可选 Redis）。
使用 asyncio.Lock 保护并发写入，防止竞态条件丢失消息。
"""

import asyncio
import json
import logging
from typing import List, Optional, Dict
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)


class SessionMemory:
    """
    会话记忆管理器

    管理用户的对话历史，支持：
    - 获取会话历史
    - 添加消息（并发安全）
    - 清空会话
    - 限制历史长度（滑动窗口）
    """

    def __init__(self, max_history: int = 10, redis_client=None):
        """
        Args:
            max_history: 最大历史轮数（每轮包含 user + assistant）
            redis_client: Redis 客户端（可选，默认使用内存存储）
        """
        self.max_history = max_history
        self.redis_client = redis_client
        self.memory_store: Dict[str, List[dict]] = defaultdict(list)
        self._locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def get_history(self, session_id: str) -> List[dict]:
        """
        获取会话历史

        Args:
            session_id: 会话 ID

        Returns:
            List[dict]: 会话历史列表
        """
        if self.redis_client:
            try:
                # 从 Redis 获取
                history_json = await self.redis_client.get(f"session:{session_id}")
                if history_json:
                    return json.loads(history_json)
            except Exception as e:
                print(f"Redis 读取失败，回退到内存存储: {e}")

        # 从内存获取
        return self.memory_store.get(session_id, [])

    async def add_message(self, session_id: str, role: str, content: str):
        """
        添加消息到会话历史（并发安全，使用 Lock 保护读-改-写）

        Args:
            session_id: 会话 ID
            role: 消息角色（"user" 或 "assistant"）
            content: 消息内容
        """
        async with self._locks[session_id]:
            history = await self.get_history(session_id)

            history.append({
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat(),
            })

            # 滑动窗口：每轮 user + assistant，保留最近 max_history 轮
            max_messages = self.max_history * 2
            if len(history) > max_messages:
                history = history[-max_messages:]

            if self.redis_client:
                try:
                    await self.redis_client.set(
                        f"session:{session_id}",
                        json.dumps(history, ensure_ascii=False),
                        ex=3600,
                    )
                except Exception as e:
                    logger.warning(f"Redis 写入失败，回退到内存: {e}")
                    self.memory_store[session_id] = history
            else:
                self.memory_store[session_id] = history

    async def add_round(self, session_id: str, user_message: str, assistant_message: str):
        """
        添加一轮对话（便捷方法）

        Args:
            session_id: 会话 ID
            user_message: 用户消息
            assistant_message: 助手回复
        """
        await self.add_message(session_id, "user", user_message)
        await self.add_message(session_id, "assistant", assistant_message)

    async def clear_session(self, session_id: str):
        """
        清空会话历史

        Args:
            session_id: 会话 ID
        """
        if self.redis_client:
            try:
                await self.redis_client.delete(f"session:{session_id}")
            except Exception as e:
                print(f"Redis 删除失败: {e}")

        # 清空内存存储
        self.memory_store.pop(session_id, None)

    async def get_recent_context(self, session_id: str, num_rounds: int = 3) -> str:
        """
        获取最近 N 轮对话的上下文（用于 Query Rewrite）

        Args:
            session_id: 会话 ID
            num_rounds: 轮数

        Returns:
            str: 格式化的上下文字符串
        """
        history = await self.get_history(session_id)

        # 获取最近 N 轮（每轮 2 条消息）
        recent_messages = history[-(num_rounds * 2):] if len(history) >= num_rounds * 2 else history

        # 格式化为上下文字符串
        context_parts = []
        for msg in recent_messages:
            role = "用户" if msg["role"] == "user" else "助手"
            context_parts.append(f"{role}: {msg['content']}")

        return "\n".join(context_parts)

    async def session_exists(self, session_id: str) -> bool:
        """
        检查会话是否存在

        Args:
            session_id: 会话 ID

        Returns:
            bool: 会话是否存在
        """
        history = await self.get_history(session_id)
        return len(history) > 0

    async def get_session_count(self) -> int:
        """
        获取活跃会话数量

        Returns:
            int: 会话数量
        """
        if self.redis_client:
            try:
                # Redis 模式下，需要扫描 key（简化处理）
                return len(self.memory_store)
            except Exception:
                pass

        return len(self.memory_store)
