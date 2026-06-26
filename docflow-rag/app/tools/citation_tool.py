"""
引用工具 - 生成和管理引用

提供引用生成功能，支持：
- 从回答中提取引用编号
- 生成引用列表
- 引用验证
- 引用格式化
"""

import re
from typing import List, Optional, Dict, Any
from app.agent.state import RetrievedChunk, Citation


class CitationTool:
    """
    引用工具

    从回答中提取引用，生成引用列表，支持：
    - 引用编号提取
    - 引用信息关联
    - 引用验证
    - 引用格式化
    """

    def __init__(self):
        """初始化引用工具"""
        # 引用编号匹配模式
        self.citation_pattern = r'\[(\d+)\]'

    async def execute(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
        validate: bool = True,
    ) -> List[Citation]:
        """
        从回答中提取引用

        Args:
            answer: 回答文本
            chunks: 检索到的文档块列表
            validate: 是否验证引用有效性

        Returns:
            List[Citation]: 引用列表
        """
        # 提取引用编号
        citation_numbers = self._extract_citation_numbers(answer)

        # 去重并排序
        unique_numbers = sorted(set(citation_numbers))

        # 构建引用列表
        citations = []
        for num in unique_numbers:
            # 验证引用范围
            if validate and (num < 1 or num > len(chunks)):
                continue

            # 获取对应的文档块
            chunk = chunks[num - 1]

            # 创建引用
            citation = Citation(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                text_snippet=self._create_snippet(chunk.text),
                page=chunk.page,
            )
            citations.append(citation)

        return citations

    def _extract_citation_numbers(self, text: str) -> List[int]:
        """
        从文本中提取引用编号

        Args:
            text: 输入文本

        Returns:
            List[int]: 引用编号列表
        """
        matches = re.findall(self.citation_pattern, text)
        return [int(match) for match in matches]

    def _create_snippet(self, text: str, max_length: int = 100) -> str:
        """
        创建文本片段

        Args:
            text: 原始文本
            max_length: 最大长度

        Returns:
            str: 文本片段
        """
        if len(text) <= max_length:
            return text

        # 截断并添加省略号
        return text[:max_length] + "..."

    async def generate_citation_text(
        self,
        citations: List[Citation],
        format: str = "markdown",
    ) -> str:
        """
        生成引用文本

        Args:
            citations: 引用列表
            format: 输出格式（"markdown" 或 "plain"）

        Returns:
            str: 格式化的引用文本
        """
        if not citations:
            return ""

        lines = []
        for i, citation in enumerate(citations, 1):
            if format == "markdown":
                line = f"[{i}] **{citation.source}**"
                if citation.page:
                    line += f" (第{citation.page}页)"
                line += f"\n> {citation.text_snippet}"
            else:
                line = f"[{i}] {citation.source}"
                if citation.page:
                    line += f" (第{citation.page}页)"
                line += f"\n   {citation.text_snippet}"

            lines.append(line)

        return "\n\n".join(lines)

    async def validate_citations(
        self,
        answer: str,
        citations: List[Citation],
    ) -> Dict[str, Any]:
        """
        验证引用的有效性

        Args:
            answer: 回答文本
            citations: 引用列表

        Returns:
            Dict: 验证结果
        """
        # 提取回答中的引用编号
        mentioned_numbers = set(self._extract_citation_numbers(answer))

        # 获取引用列表中的编号
        cited_numbers = set(range(1, len(citations) + 1))

        # 计算差异
        missing_citations = mentioned_numbers - cited_numbers  # 回答中提到但没有引用信息
        unused_citations = cited_numbers - mentioned_numbers  # 有引用信息但回答中没提到

        return {
            "is_valid": len(missing_citations) == 0,
            "total_citations": len(citations),
            "mentioned_in_answer": len(mentioned_numbers),
            "missing_citations": sorted(missing_citations),
            "unused_citations": sorted(unused_citations),
            "coverage": len(mentioned_numbers & cited_numbers) / len(mentioned_numbers) if mentioned_numbers else 0,
        }

    async def enhance_answer_with_citations(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
    ) -> str:
        """
        增强回答，添加引用标注

        Args:
            answer: 原始回答
            chunks: 检索到的文档块

        Returns:
            str: 增强后的回答
        """
        # 如果回答中没有引用，尝试添加
        if not re.search(self.citation_pattern, answer):
            # 简单的引用添加逻辑
            # 实际项目中可以使用更复杂的 NLP 技术
            sentences = answer.split("。")
            enhanced_sentences = []

            for i, sentence in enumerate(sentences):
                if sentence.strip():
                    # 为每个句子添加引用（简化逻辑）
                    chunk_index = i % len(chunks)
                    enhanced_sentences.append(f"{sentence} [{chunk_index + 1}]")

            return "。".join(enhanced_sentences)

        return answer

    async def get_citation_statistics(
        self,
        citations: List[Citation],
    ) -> Dict[str, Any]:
        """
        获取引用统计信息

        Args:
            citations: 引用列表

        Returns:
            Dict: 统计信息
        """
        if not citations:
            return {
                "total_citations": 0,
                "unique_sources": 0,
                "sources": [],
            }

        # 统计来源
        sources = {}
        for citation in citations:
            source = citation.source
            if source not in sources:
                sources[source] = 0
            sources[source] += 1

        return {
            "total_citations": len(citations),
            "unique_sources": len(sources),
            "sources": sources,
            "most_cited": max(sources.items(), key=lambda x: x[1])[0] if sources else None,
        }

    def format_citations_for_display(
        self,
        citations: List[Citation],
    ) -> List[Dict[str, Any]]:
        """
        格式化引用用于前端显示

        Args:
            citations: 引用列表

        Returns:
            List[Dict]: 格式化后的引用列表
        """
        formatted = []
        for i, citation in enumerate(citations, 1):
            formatted.append({
                "index": i,
                "chunk_id": citation.chunk_id,
                "source": citation.source,
                "text_snippet": citation.text_snippet,
                "page": citation.page,
            })

        return formatted
