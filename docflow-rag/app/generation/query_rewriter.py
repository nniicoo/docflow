"""
Query 改写模块。

负责：
1. 将用户可能模糊、省略的多轮对话问题，改写为包含完整上下文的独立问题
2. 确保下游检索（BM25 + 向量）能拿到足够的语义信息

============================================================================
【面试高频】为什么要做 Query Rewrite？（举例说明）
============================================================================

多轮对话中，用户的每一轮提问都隐含了上文信息。如果不改写直接检索，
会因为缺少上下文而导致检索失败或不精准。

具体例子：
─────────

对话历史：
  用户：什么是 RAG？
  助手：RAG（Retrieval-Augmented Generation）是一种将检索与生成结合的技术……

用户新问题："它和传统搜索引擎有什么区别？"

❌ 不改写，直接检索 "它和传统搜索引擎有什么区别？"
   → "它"指的是什么？BM25 检索不到任何包含 "它" 的有意义文档
   → 向量检索可能匹配到"搜索引擎"相关的泛泛内容，而非 RAG vs 搜索的对比
   → 结果：答非所问

✅ Query Rewrite → "RAG 和传统搜索引擎有什么区别？"
   → BM25 能匹配到包含 "RAG" 和 "搜索引擎" 的文档
   → 向量检索能语义匹配到 RAG 对比类内容
   → 结果：精准命中

其他典型场景：
  - "这个参数怎么调？" → "Qdrant 的 top_k 参数怎么调？"
  - "还有其他的吗？" → "除了 bge-m3 之外，还有哪些 embedding 模型？"
  - "为什么报错？" → "调用 Qdrant upsert 时为什么报 connection refused？"

总结：Query Rewrite 的本质是**消歧**和**补全**，
让独立的检索引擎能理解对话中的省略和指代。
============================================================================
"""

import logging
from typing import List, Dict

from openai import OpenAI

from app.core.config import get_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Query 改写专用 System Prompt
# ---------------------------------------------------------------------------
# 这个 prompt 的设计要点：
# 1. 明确角色：你是"查询改写助手"，不是回答者
# 2. 明确任务：改写而非回答，输出只有一个改写后的问题
# 3. 明确规则：什么情况改写，什么情况不改写
# 4. 给出示例：让模型理解改写的边界

REWRITE_SYSTEM_PROMPT = """你是一个查询改写助手。你的任务是将用户的最新问题改写为一个独立的、完整的检索查询。

## 改写规则

1. **多轮对话中的省略/指代问题**：如果用户的最新问题中包含代词（如"它"、"这个"、"那个"、"上面的"）或省略了关键信息，需要结合对话历史将缺失的上下文补全。
2. **模糊问题**：如果问题过于笼统（如"怎么用"、"为什么"），结合历史补充具体的对象和场景。
3. **已经是独立问题**：如果最新问题本身已经足够清晰完整，不需要改写，直接原样返回。
4. **输出格式**：只输出改写后的查询文本，不要输出任何解释、前缀或额外内容。

## 示例

对话历史：
用户：Qdrant 的端口是多少？
助手：Qdrant 默认端口是 6333（HTTP）和 6334（gRPC）。

最新问题：怎么改？
改写结果：Qdrant 的端口怎么修改？

---

对话历史：
用户：介绍一下 BM25 算法。
助手：BM25 是一种基于词频的经典检索算法……

最新问题：它和向量检索比哪个好？
改写结果：BM25 和向量检索相比，哪个效果更好？

---

对话历史：
用户：你好。
助手：你好，有什么可以帮你的？

最新问题：什么是 RAG？
改写结果：什么是 RAG？"""


class QueryRewriter:
    """
    查询改写器。

    使用 LLM（默认 GLM-4-Flash）将多轮对话中的模糊/省略问题
    改写为包含完整上下文的独立检索查询。

    工作流程：
    1. 组装 system prompt + 对话历史 + 最新用户问题
    2. 调用 LLM 生成改写结果
    3. 返回改写后的查询文本（如果无需改写则原样返回）
    """

    def __init__(self):
        """初始化 OpenAI 客户端，连接到 GLM-4-Flash 兼容接口。"""
        settings = get_settings()
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )
        self.model = settings.OPENAI_MODEL_NAME

    def rewrite(self, query: str, chat_history: List[Dict]) -> str:
        """
        改写用户查询。

        Args:
            query: 用户的最新问题
            chat_history: 对话历史，格式为 [{"role": "user"/"assistant", "content": "..."}]

        Returns:
            改写后的查询文本。如果问题已经清晰完整，返回原始 query。
        """
        # -----------------------------------------------------------------
        # 如果没有对话历史，无需改写，直接返回
        # -----------------------------------------------------------------
        if not chat_history:
            return query

        # -----------------------------------------------------------------
        # 组装 LLM 输入：system prompt + 对话历史 + 最新问题
        # -----------------------------------------------------------------
        # 对话历史只取最近几轮，避免 token 浪费在远古对话上
        # 改写只需要最近 2~3 轮的上下文就足够了
        recent_history = chat_history[-6:]  # 最近 3 轮（user+assistant 各一条）

        messages = [
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        ]
        # 将对话历史追加到 messages 中
        for msg in recent_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })
        # 最后追加当前用户的最新问题（作为待改写的输入）
        # 注意：这里不直接把 query 放进历史，而是作为最后一条用户消息
        # 原因是 chat_history 中可能已经包含了这条 query，也可能没有
        # 我们检查一下最后一条是否就是当前 query
        if not chat_history or chat_history[-1].get("content") != query:
            messages.append({"role": "user", "content": query})

        # -----------------------------------------------------------------
        # 调用 LLM 执行改写
        # -----------------------------------------------------------------
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=200,
            )
            rewritten = response.choices[0].message.content.strip()
        except Exception as e:
            # LLM 调用失败（网络错误、超时、限流），降级到原始查询
            logger.warning(f"Query Rewrite LLM 调用失败，使用原始查询: {e}")
            return query

        # 防御性处理：空结果或异常长度，降级为原始 query
        if not rewritten or len(rewritten) > 200:
            return query

        return rewritten
