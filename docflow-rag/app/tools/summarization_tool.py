"""
总结工具 - 文档内容总结

提供文档内容的结构化总结功能，支持：
- 主题概述
- 关键要点提取
- 重要数据/事实提取
- 结论/建议生成
"""

from typing import List, Optional, Dict, Any
from app.agent.state import RetrievedChunk


class SummarizationTool:
    """
    总结工具

    对文档内容进行结构化总结，生成：
    - 主题概述
    - 关键要点
    - 重要数据/事实
    - 结论/建议
    """

    def __init__(self, llm=None):
        """
        初始化总结工具

        Args:
            llm: LLM 实例（可选，用于后续初始化）
        """
        self.llm = llm

    def initialize(self, llm):
        """
        初始化 LLM（延迟初始化）

        Args:
            llm: LLM 实例
        """
        self.llm = llm

    async def execute(
        self,
        chunks: List[RetrievedChunk],
        max_length: int = 4000,
    ) -> Dict[str, Any]:
        """
        执行文档总结

        Args:
            chunks: 文档块列表
            max_length: 最大输入长度（字符）

        Returns:
            Dict: 总结结果
        """
        if not self.llm:
            raise RuntimeError("总结工具未初始化，请先调用 initialize()")

        # 合并文档内容
        full_text = self._merge_chunks(chunks, max_length)

        # 调用 LLM 进行总结
        summary = await self._generate_summary(full_text)

        # 提取结构化信息
        structured_summary = self._extract_structured_info(summary)

        return {
            "summary": summary,
            "structured": structured_summary,
            "source_count": len(chunks),
            "total_length": len(full_text),
        }

    def _merge_chunks(self, chunks: List[RetrievedChunk], max_length: int) -> str:
        """
        合并文档块

        Args:
            chunks: 文档块列表
            max_length: 最大长度

        Returns:
            str: 合并后的文本
        """
        texts = []
        current_length = 0

        for chunk in chunks:
            text = chunk.text
            if current_length + len(text) > max_length:
                # 截断到最大长度
                remaining = max_length - current_length
                texts.append(text[:remaining])
                break
            texts.append(text)
            current_length += len(text)

        return "\n\n".join(texts)

    async def _generate_summary(self, text: str) -> str:
        """
        生成总结

        Args:
            text: 输入文本

        Returns:
            str: 总结文本
        """
        # 构建提示
        system_prompt = """你是一个专业的文档总结助手。请对文档内容进行结构化总结，包括：

1. 主题概述（1-2句话概括文档核心内容）
2. 关键要点（3-5个要点，每个要点一句话）
3. 重要数据/事实（列出文档中的关键数据或事实）
4. 结论/建议（基于内容得出的结论或建议）

请以清晰、简洁的方式呈现，使用 Markdown 格式。"""

        user_prompt = f"""请总结以下文档内容：

{text}

请按照上述要求进行结构化总结。"""

        # 调用 LLM
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        return response.content

    def _extract_structured_info(self, summary: str) -> Dict[str, Any]:
        """
        从总结中提取结构化信息

        Args:
            summary: 总结文本

        Returns:
            Dict: 结构化信息
        """
        # 简单的结构化提取
        # 实际项目中可以使用更复杂的解析逻辑
        structured = {
            "topic": "",
            "key_points": [],
            "key_facts": [],
            "conclusion": "",
        }

        lines = summary.split("\n")
        current_section = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 识别章节
            if "主题" in line or "概述" in line or "Topic" in line:
                current_section = "topic"
                # 提取主题内容
                if ":" in line or "：" in line:
                    topic = line.split(":", 1)[-1].split("：", 1)[-1].strip()
                    if topic:
                        structured["topic"] = topic
            elif "要点" in line or "Key Points" in line:
                current_section = "key_points"
            elif "事实" in line or "数据" in line or "Facts" in line:
                current_section = "key_facts"
            elif "结论" in line or "建议" in line or "Conclusion" in line:
                current_section = "conclusion"
            elif line.startswith(("- ", "* ", "• ")) or (len(line) > 2 and line[0].isdigit() and line[1] in ".、"):
                # 列表项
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

        # 清理结论
        structured["conclusion"] = structured["conclusion"].strip()

        return structured

    async def summarize_single_chunk(self, chunk: RetrievedChunk) -> str:
        """
        总结单个文档块

        Args:
            chunk: 文档块

        Returns:
            str: 总结文本
        """
        if not self.llm:
            raise RuntimeError("总结工具未初始化")

        system_prompt = """请用1-2句话概括以下文档内容的核心要点。"""

        user_prompt = f"""文档内容：
{chunk.text}

请简要概括。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        return response.content

    async def compare_documents(
        self,
        chunks1: List[RetrievedChunk],
        chunks2: List[RetrievedChunk],
    ) -> Dict[str, Any]:
        """
        比较两个文档集合

        Args:
            chunks1: 第一个文档集合
            chunks2: 第二个文档集合

        Returns:
            Dict: 比较结果
        """
        if not self.llm:
            raise RuntimeError("总结工具未初始化")

        # 合并两个文档集合
        text1 = self._merge_chunks(chunks1, 2000)
        text2 = self._merge_chunks(chunks2, 2000)

        system_prompt = """请比较以下两个文档内容，分析它们的：
1. 相同点
2. 不同点
3. 互补性

请以结构化的方式呈现比较结果。"""

        user_prompt = f"""文档集合 1：
{text1}

文档集合 2：
{text2}

请进行比较分析。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)

        return {
            "comparison": response.content,
            "doc1_count": len(chunks1),
            "doc2_count": len(chunks2),
        }
