"""
长期记忆模块 - 基于 SQLite 的长期记忆存储

支持用户画像、知识图谱、历史主题等长期信息的存储和检索。

注意：SQLite 操作通过 asyncio.to_thread() 在线程池中执行，
避免阻塞 FastAPI 的 async 事件循环。
"""

import asyncio
import sqlite3
import json
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    长期记忆管理器

    使用 SQLite 存储用户的长期信息，包括：
    - 用户画像（偏好、关注主题）
    - 知识图谱（实体关系）
    - 历史主题（讨论过的话题）
    """

    def __init__(self, db_path: str = "data/memory.db"):
        """
        初始化长期记忆管理器

        Args:
            db_path: SQLite 数据库文件路径
        """
        self.db_path = db_path

        # 确保目录存在
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # 初始化数据库
        self._init_db()

    def _init_db(self):
        """初始化数据库表结构"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 创建用户画像表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                preferences TEXT DEFAULT '[]',
                topics TEXT DEFAULT '[]',
                created_at TEXT,
                updated_at TEXT
            )
        """)

        # 创建知识库表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                topic TEXT,
                content TEXT,
                source TEXT,
                created_at TEXT,
                FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
            )
        """)

        # 创建对话主题表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                session_id TEXT,
                topic TEXT,
                query TEXT,
                answer_summary TEXT,
                created_at TEXT,
                FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
            )
        """)

        # 创建索引
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_knowledge_user_topic
            ON knowledge_base(user_id, topic)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_topics_user
            ON conversation_topics(user_id)
        """)

        conn.commit()
        conn.close()

    def _get_user_context_sync(self, user_id: str) -> str:
        """同步获取用户上下文（在线程池中执行）"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute(
                "SELECT preferences, topics FROM user_profiles WHERE user_id = ?",
                (user_id,)
            )
            profile_result = cursor.fetchone()

            cursor.execute("""
                SELECT topic, COUNT(*) as count
                FROM conversation_topics
                WHERE user_id = ?
                GROUP BY topic
                ORDER BY count DESC
                LIMIT 5
            """, (user_id,))
            recent_topics = cursor.fetchall()

        context_parts = []
        if profile_result:
            preferences, topics = profile_result
            try:
                prefs = json.loads(preferences)
                tops = json.loads(topics)
                if prefs:
                    context_parts.append(f"用户偏好: {', '.join(prefs)}")
                if tops:
                    context_parts.append(f"关注主题: {', '.join(tops)}")
            except json.JSONDecodeError:
                pass

        if recent_topics:
            topic_list = [f"{topic}({count}次)" for topic, count in recent_topics]
            context_parts.append(f"历史主题: {', '.join(topic_list)}")

        return "; ".join(context_parts) if context_parts else ""

    async def get_user_context(self, user_id: str) -> str:
        """获取用户上下文（异步，不阻塞事件循环）"""
        return await asyncio.to_thread(self._get_user_context_sync, user_id)

    def _update_user_profile_sync(self, user_id: str, query: str, answer: str):
        """同步更新用户画像（在线程池中执行）"""
        keywords = self._extract_keywords(query)
        now = datetime.now().isoformat()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute(
                "SELECT preferences, topics FROM user_profiles WHERE user_id = ?",
                (user_id,)
            )
            result = cursor.fetchone()

            if result:
                existing_prefs, existing_topics = result
                try:
                    prefs = json.loads(existing_prefs)
                    topics = json.loads(existing_topics)
                except json.JSONDecodeError:
                    prefs = []
                    topics = []
                topics = list(set(topics + keywords))[-20:]
                cursor.execute("""
                    UPDATE user_profiles SET topics = ?, updated_at = ? WHERE user_id = ?
                """, (json.dumps(topics, ensure_ascii=False), now, user_id))
            else:
                cursor.execute("""
                    INSERT INTO user_profiles (user_id, preferences, topics, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (user_id, "[]", json.dumps(keywords, ensure_ascii=False), now, now))

            if keywords:
                cursor.execute("""
                    INSERT INTO conversation_topics (user_id, topic, query, answer_summary, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (user_id, keywords[0], query[:200], answer[:200], now))

            conn.commit()

    async def update_user_profile(self, user_id: str, query: str, answer: str):
        """更新用户画像（异步，不阻塞事件循环）"""
        try:
            await asyncio.to_thread(self._update_user_profile_sync, user_id, query, answer)
        except Exception as e:
            logger.warning(f"更新长期记忆失败: {e}")

    def _extract_keywords(self, text: str) -> List[str]:
        """
        简单的关键词提取（基于中文分词）

        Args:
            text: 输入文本

        Returns:
            List[str]: 关键词列表
        """
        # 简单的关键词提取逻辑
        # 实际项目中可以使用 jieba 等分词库
        keywords = []

        # 常见技术关键词
        tech_keywords = [
            "Python", "Java", "JavaScript", "React", "Vue", "Angular",
            "机器学习", "深度学习", "人工智能", "数据分析",
            "FastAPI", "Flask", "Django", "Spring",
            "数据库", "SQL", "NoSQL", "Redis", "MongoDB",
            "Docker", "Kubernetes", "云原生",
            "算法", "数据结构", "设计模式",
            "RAG", "LLM", "大语言模型", "向量数据库",
        ]

        # 检查文本中是否包含技术关键词
        text_lower = text.lower()
        for keyword in tech_keywords:
            if keyword.lower() in text_lower:
                keywords.append(keyword)

        # 如果没有匹配到技术关键词，提取可能的名词
        if not keywords:
            # 简单的名词提取（基于标点分割）
            import re
            # 提取中文词汇
            chinese_words = re.findall(r'[一-鿿]{2,}', text)
            # 提取英文单词
            english_words = re.findall(r'[a-zA-Z]{3,}', text)

            keywords = chinese_words[:3] + english_words[:3]

        return keywords[:5]  # 最多返回 5 个关键词

    def _save_knowledge_sync(self, user_id: str, topic: str, content: str, source: str):
        """同步保存知识"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO knowledge_base (user_id, topic, content, source, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (user_id, topic, content, source, datetime.now().isoformat()))
            conn.commit()

    async def save_knowledge(self, user_id: str, topic: str, content: str, source: str = ""):
        """保存知识到知识库（异步）"""
        await asyncio.to_thread(self._save_knowledge_sync, user_id, topic, content, source)

    def _search_knowledge_sync(self, user_id: str, query: str, limit: int) -> List[Dict[str, Any]]:
        """同步搜索知识库"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT topic, content, source, created_at
                FROM knowledge_base
                WHERE user_id = ? AND (topic LIKE ? OR content LIKE ?)
                ORDER BY created_at DESC LIMIT ?
            """, (user_id, f"%{query}%", f"%{query}%", limit))
            results = cursor.fetchall()

        return [
            {"topic": r[0], "content": r[1], "source": r[2], "created_at": r[3]}
            for r in results
        ]

    async def search_knowledge(self, user_id: str, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """搜索知识库（异步）"""
        return await asyncio.to_thread(self._search_knowledge_sync, user_id, query, limit)

    def _get_user_stats_sync(self, user_id: str) -> Dict[str, Any]:
        """同步获取用户统计"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT topic, COUNT(*) as count FROM conversation_topics
                WHERE user_id = ? GROUP BY topic ORDER BY count DESC LIMIT 10
            """, (user_id,))
            topic_stats = cursor.fetchall()
            cursor.execute("SELECT COUNT(*) FROM knowledge_base WHERE user_id = ?", (user_id,))
            knowledge_count = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM conversation_topics WHERE user_id = ?", (user_id,))
            conversation_count = cursor.fetchone()[0]

        return {
            "topic_stats": {topic: count for topic, count in topic_stats},
            "knowledge_count": knowledge_count,
            "conversation_count": conversation_count,
        }

    async def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """获取用户统计信息（异步）"""
        return await asyncio.to_thread(self._get_user_stats_sync, user_id)
