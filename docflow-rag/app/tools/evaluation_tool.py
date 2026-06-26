"""
评估工具 - 回答质量评估

提供回答质量评估功能，支持：
- 相关性评估
- 忠实度评估
- 完整性评估
- 综合评分
"""

from typing import List, Optional, Dict, Any
from app.agent.state import RetrievedChunk


class EvaluationTool:
    """
    评估工具

    对回答质量进行多维度评估，包括：
    - 相关性（Relevancy）：回答与问题的相关程度
    - 忠实度（Faithfulness）：回答与上下文的一致性
    - 完整性（Completeness）：回答的完整程度
    """

    def __init__(self, llm=None):
        """
        初始化评估工具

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
        query: str,
        answer: str,
        contexts: List[str],
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        执行回答质量评估

        Args:
            query: 用户查询
            answer: 助手回答
            contexts: 上下文列表（检索到的文档内容）
            metrics: 要评估的指标列表（默认全部）

        Returns:
            Dict: 评估结果
        """
        if not self.llm:
            raise RuntimeError("评估工具未初始化，请先调用 initialize()")

        # 默认评估所有指标
        if metrics is None:
            metrics = ["relevancy", "faithfulness", "completeness"]

        # 执行评估
        results = {}

        if "relevancy" in metrics:
            results["relevancy"] = await self._evaluate_relevancy(query, answer)

        if "faithfulness" in metrics:
            results["faithfulness"] = await self._evaluate_faithfulness(answer, contexts)

        if "completeness" in metrics:
            results["completeness"] = await self._evaluate_completeness(query, answer)

        # 计算综合分数
        scores = [v["score"] for v in results.values()]
        results["overall"] = {
            "score": sum(scores) / len(scores) if scores else 0,
            "metrics_evaluated": list(results.keys()),
        }

        return results

    async def _evaluate_relevancy(self, query: str, answer: str) -> Dict[str, Any]:
        """
        评估回答与问题的相关性

        Args:
            query: 用户查询
            answer: 助手回答

        Returns:
            Dict: 相关性评估结果
        """
        system_prompt = """你是一个回答质量评估专家。请评估以下回答与问题的相关性。

评估标准：
- 回答是否直接回应了问题
- 回答是否包含了问题所需的信息
- 回答是否偏离了主题

请给出 0-10 的分数（10 为最高），并简要说明理由。

输出 JSON 格式：
{
    "score": 8,
    "reason": "评估理由"
}"""

        user_prompt = f"""问题：{query}

回答：{answer}

请评估回答与问题的相关性。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        result = self._parse_json_response(response.content)

        # 归一化分数到 0-1
        score = result.get("score", 5) / 10

        return {
            "score": score,
            "reason": result.get("reason", ""),
            "raw_score": result.get("score", 5),
        }

    async def _evaluate_faithfulness(self, answer: str, contexts: List[str]) -> Dict[str, Any]:
        """
        评估回答与上下文的一致性

        Args:
            answer: 助手回答
            contexts: 上下文列表

        Returns:
            Dict: 忠实度评估结果
        """
        system_prompt = """你是一个回答质量评估专家。请评估以下回答与提供的上下文是否一致。

评估标准：
- 回答中的信息是否都能在上下文中找到依据
- 回答是否包含上下文中没有的信息（幻觉）
- 回答是否歪曲了上下文的含义

请给出 0-10 的分数（10 为最高），并简要说明理由。

输出 JSON 格式：
{
    "score": 9,
    "reason": "评估理由",
    "hallucinations": ["幻觉1", "幻觉2"]
}"""

        # 合并上下文
        context_text = "\n\n".join(contexts[:5])  # 最多使用 5 个上下文

        user_prompt = f"""上下文：
{context_text}

回答：{answer}

请评估回答与上下文的一致性。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        result = self._parse_json_response(response.content)

        # 归一化分数到 0-1
        score = result.get("score", 5) / 10

        return {
            "score": score,
            "reason": result.get("reason", ""),
            "raw_score": result.get("score", 5),
            "hallucinations": result.get("hallucinations", []),
        }

    async def _evaluate_completeness(self, query: str, answer: str) -> Dict[str, Any]:
        """
        评估回答的完整性

        Args:
            query: 用户查询
            answer: 助手回答

        Returns:
            Dict: 完整性评估结果
        """
        system_prompt = """你是一个回答质量评估专家。请评估以下回答的完整性。

评估标准：
- 回答是否涵盖了问题的所有方面
- 回答是否提供了足够的细节
- 回答是否有遗漏的重要信息

请给出 0-10 的分数（10 为最高），并简要说明理由。

输出 JSON 格式：
{
    "score": 7,
    "reason": "评估理由",
    "missing_aspects": ["遗漏1", "遗漏2"]
}"""

        user_prompt = f"""问题：{query}

回答：{answer}

请评估回答的完整性。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        result = self._parse_json_response(response.content)

        # 归一化分数到 0-1
        score = result.get("score", 5) / 10

        return {
            "score": score,
            "reason": result.get("reason", ""),
            "raw_score": result.get("score", 5),
            "missing_aspects": result.get("missing_aspects", []),
        }

    def _parse_json_response(self, content: str) -> dict:
        """
        解析 JSON 响应

        Args:
            content: LLM 响应内容

        Returns:
            dict: 解析后的 JSON
        """
        import json
        import re

        # 尝试提取 JSON
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # 如果无法解析，返回默认值
        return {"score": 5, "reason": "无法解析评估结果"}

    async def evaluate_retrieval_quality(
        self,
        query: str,
        retrieved_chunks: List[RetrievedChunk],
    ) -> Dict[str, Any]:
        """
        评估检索质量

        Args:
            query: 用户查询
            retrieved_chunks: 检索到的文档块

        Returns:
            Dict: 检索质量评估结果
        """
        if not self.llm:
            raise RuntimeError("评估工具未初始化")

        system_prompt = """你是一个检索质量评估专家。请评估以下检索结果与查询的相关性。

评估标准：
- 检索到的文档是否与查询相关
- 检索结果的排序是否合理
- 检索结果是否覆盖了查询的各个方面

请给出 0-10 的分数（10 为最高），并简要说明理由。

输出 JSON 格式：
{
    "score": 8,
    "reason": "评估理由",
    "relevant_chunks": [1, 3, 5],
    "irrelevant_chunks": [2, 4]
}"""

        # 构建检索结果描述
        chunks_desc = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            chunks_desc.append(f"[{i}] {chunk.text[:200]}...")

        chunks_text = "\n\n".join(chunks_desc)

        user_prompt = f"""查询：{query}

检索结果：
{chunks_text}

请评估检索结果的质量。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        result = self._parse_json_response(response.content)

        # 归一化分数到 0-1
        score = result.get("score", 5) / 10

        return {
            "score": score,
            "reason": result.get("reason", ""),
            "raw_score": result.get("score", 5),
            "relevant_chunks": result.get("relevant_chunks", []),
            "irrelevant_chunks": result.get("irrelevant_chunks", []),
        }

    async def compare_answers(
        self,
        query: str,
        answer1: str,
        answer2: str,
    ) -> Dict[str, Any]:
        """
        比较两个回答的质量

        Args:
            query: 用户查询
            answer1: 第一个回答
            answer2: 第二个回答

        Returns:
            Dict: 比较结果
        """
        if not self.llm:
            raise RuntimeError("评估工具未初始化")

        system_prompt = """你是一个回答质量评估专家。请比较以下两个回答的质量。

评估维度：
1. 相关性：哪个回答更相关
2. 准确性：哪个回答更准确
3. 完整性：哪个回答更完整
4. 清晰度：哪个回答更清晰

请给出比较结果。

输出 JSON 格式：
{
    "winner": "answer1" 或 "answer2" 或 "tie",
    "overall_score1": 8,
    "overall_score2": 7,
    "comparison": {
        "relevancy": {"winner": "answer1", "reason": "..."},
        "accuracy": {"winner": "answer2", "reason": "..."},
        "completeness": {"winner": "tie", "reason": "..."},
        "clarity": {"winner": "answer1", "reason": "..."}
    }
}"""

        user_prompt = f"""问题：{query}

回答 1：
{answer1}

回答 2：
{answer2}

请比较这两个回答的质量。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.ainvoke(messages)
        return self._parse_json_response(response.content)
