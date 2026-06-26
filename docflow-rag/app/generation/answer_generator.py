"""
回答生成模块。

负责：
1. 基于检索结果和对话历史，调用 LLM 生成带引用标注的回答
2. 提取引用来源信息，构建 citations 列表

============================================================================
【面试高频】Citation Grounding 解决了什么问题？
============================================================================

Citation Grounding（引用锚定）是 RAG 系统中防止 LLM 幻觉的关键机制。

LLM 的核心问题 —— 幻觉（Hallucination）
────────────────────────────────────────
LLM 的本质是"概率语言模型"，它生成的是"统计上最可能的下一个 token"，
而不是"经过验证的事实"。这导致：

1. 无中生有：LLM 可能生成看似合理但完全虚构的内容
   例：检索到"Qdrant 端口是 6333"，LLM 却回答"Qdrant 默认端口是 8080"

2. 过度泛化：LLM 可能将检索到的特定信息过度泛化
   例：检索到"bge-m3 输出 1024 维"，LLM 却说"所有 BGE 模型都是 1024 维"

3. 混淆来源：LLM 可能把 A 文档的内容错误归因到 B 文档

Citation Grounding 怎么解决？
────────────────────────────
1. 强制引用：Prompt 要求 LLM 的每个关键句子必须标注 [1][2] 等引用编号
2. 来源追溯：每个引用编号对应一条具体的检索结果（chunk_id + 来源文件）
3. 可验证性：用户可以点击引用查看原文，验证 LLM 是否忠于检索结果
4. 可控生成：当检索结果不足以回答时，LLM 被要求明确说"知识库中没有相关信息"
   而非编造答案

对 RAG 系统的意义：
──────────────────
- 没有 Citation Grounding：用户无法判断回答是否可信 → 不敢用
- 有了 Citation Grounding：每句话都有出处 → 可追溯、可验证、可信赖

这也是为什么企业级 RAG 产品（如 Perplexity、You.com）都强调引用功能。
============================================================================
"""

from typing import List, Dict
import re

from openai import OpenAI

from app.core.config import get_settings


# ---------------------------------------------------------------------------
# 回答生成专用 System Prompt
# ---------------------------------------------------------------------------
# 设计要点：
# 1. 严格约束：只基于检索结果回答，不得使用模型自身知识
# 2. 引用格式：每个关键句子用 [1][2] 标注来源编号
# 3. 拒绝回答：检索结果不足时明确说明，而非编造
# 4. 引用列表：在回答末尾附上完整的引用来源列表

GENERATION_SYSTEM_PROMPT = """你是一个基于知识库的问答助手。你的任务是根据提供的检索结果，准确回答用户的问题。

## 核心规则

1. **只基于检索结果回答**：你的回答必须完全基于下面提供的检索结果，不要使用你自己的知识。
2. **引用标注**：回答中的每个关键句子，必须用 [编号] 标注其来源。例如：
   - "BM25 是基于词频的检索算法 [1]，其核心公式包含 IDF 和 TF 两项 [2]。"
3. **诚实回答**：如果检索结果中没有足够的信息来回答问题，你必须明确说：
   "根据知识库中的信息，暂时无法回答这个问题。"
   不要编造答案或猜测。
4. **引用格式**：在回答的末尾，附上引用来源列表，格式为：
   [1] 来源文件名 - 页码
   [2] 来源文件名 - 页码
5. **回答风格**：准确、简洁、专业。使用中文回答。
6. **多文档整合**：如果多条检索结果都相关，综合它们的信息给出完整回答，并分别标注引用。"""


class AnswerGenerator:
    """
    回答生成器。

    基于检索结果和对话历史，调用 LLM 生成带引用标注的回答。
    支持 GLM-4-Flash（通过 OpenAI 兼容接口）。
    """

    def __init__(self):
        """初始化 OpenAI 客户端。"""
        settings = get_settings()
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )
        self.model = settings.OPENAI_MODEL_NAME

    def generate(
        self,
        query: str,
        retrieved_chunks: List[Dict],
        chat_history: List[Dict],
    ) -> Dict:
        """
        生成带引用标注的回答。

        Args:
            query: 用户的查询（已经过 Query Rewrite）
            retrieved_chunks: 检索结果列表，每个元素包含:
                - chunk_id: 块唯一标识
                - text: 文本内容
                - source: 来源文件名（可选）
                - page: 页码（可选）
                - 其他元数据
            chat_history: 对话历史，格式为 [{"role": "user"/"assistant", "content": "..."}]

        Returns:
            字典，包含:
            - answer: str，LLM 生成的回答文本（含引用标注）
            - citations: List[Dict]，引用来源列表，每个元素包含:
                - chunk_id: str，被引用块的唯一标识
                - source: str，来源文件名
                - text_snippet: str，被引用文本的片段（前 100 字符）
        """
        # -----------------------------------------------------------------
        # 第一步：组装检索结果为带编号的文本块
        # -----------------------------------------------------------------
        # 将检索结果格式化为 LLM 可理解的文本，每条带编号 [1][2][3]...
        # 编号与 Prompt 中要求的引用标注 [1][2] 对应
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk.get("source", "未知来源")
            page = chunk.get("page", "")
            page_info = f" - 第{page}页" if page else ""
            context_parts.append(
                f"[{i}] 来源：{source}{page_info}\n{chunk['text']}"
            )

        context_text = "\n\n".join(context_parts)

        # -----------------------------------------------------------------
        # 第二步：组装 LLM 输入
        # -----------------------------------------------------------------
        # 对话历史只取最近几轮，避免超出上下文窗口
        recent_history = chat_history[-6:]  # 最近 3 轮

        messages = [
            {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
        ]
        # 追加对话历史
        for msg in recent_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        # 追加当前查询 + 检索结果
        user_message = f"## 用户问题\n{query}\n\n## 检索结果\n{context_text}"
        messages.append({"role": "user", "content": user_message})

        # -----------------------------------------------------------------
        # 第三步：调用 LLM 生成回答
        # -----------------------------------------------------------------
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,   # 略高于 0，保持回答流畅但不过度发散
            max_tokens=1024,   # 回答通常较长，给足空间
        )

        answer = response.choices[0].message.content.strip()

        # -----------------------------------------------------------------
        # 第四步：从回答中提取引用信息，构建 citations 列表
        # -----------------------------------------------------------------
        # 用正则匹配回答中出现的引用编号，如 [1] [2] [3]
        # 只提取数字编号，排除 markdown 链接 [text](url) 中的编号
        cited_indices = set()
        # 匹配 [数字] 模式，但排除 markdown 链接格式
        for match in re.finditer(r"(?<!\()(?:\[(\d+)\])(?!\()", answer):
            idx = int(match.group(1))
            # 引用编号必须在检索结果范围内
            if 1 <= idx <= len(retrieved_chunks):
                cited_indices.add(idx)

        # 构建 citations 列表
        citations = []
        for idx in sorted(cited_indices):
            chunk = retrieved_chunks[idx - 1]  # 编号从 1 开始，索引从 0 开始
            citations.append({
                "chunk_id": chunk.get("chunk_id", ""),
                "source": chunk.get("source", "未知来源"),
                "text_snippet": chunk["text"][:100],  # 取前 100 字符作为片段
            })

        return {
            "answer": answer,
            "citations": citations,
        }
