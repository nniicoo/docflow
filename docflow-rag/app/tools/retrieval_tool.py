"""
检索工具 - 封装混合检索和重排序

提供统一的检索接口，支持：
- 混合检索（BM25 + 向量检索）
- RRF 融合
- 重排序（可选）
"""

from typing import List, Optional, Dict, Any
from app.agent.state import RetrievedChunk


class RetrievalTool:
    """
    检索工具

    封装现有的混合检索和重排序功能，提供统一的工具接口。
    """

    def __init__(self, hybrid_retriever=None, reranker=None):
        """
        初始化检索工具

        Args:
            hybrid_retriever: 混合检索器实例（app.retrieval.hybrid_retriever.HybridRetriever）
            reranker: 重排序器实例（app.retrieval.reranker.BGEReranker）
        """
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def initialize(self, hybrid_retriever, reranker=None):
        """
        初始化检索工具（延迟初始化）

        Args:
            hybrid_retriever: 混合检索器实例
            reranker: 重排序器实例（可选）
        """
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    async def execute(
        self,
        query: str,
        top_k: int = 10,
        use_reranker: bool = False,
        reranker_top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        执行检索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            use_reranker: 是否使用重排序
            reranker_top_k: 重排序后返回的结果数量

        Returns:
            Dict: 包含检索结果和分数统计
        """
        if not self.hybrid_retriever:
            raise RuntimeError("检索工具未初始化，请先调用 initialize()")

        # 计算初始检索数量（如果需要重排序，需要检索更多）
        initial_top_k = top_k * 2 if use_reranker else top_k

        # 执行混合检索（调用现有的 HybridRetriever）
        raw_results = self.hybrid_retriever.retrieve(
            query=query,
            top_k=initial_top_k,
        )

        # 重排序（可选，调用现有的 BGEReranker）
        if use_reranker and self.reranker:
            reranked_results = self.reranker.rerank(
                query=query,
                candidates=raw_results,
                top_k=reranker_top_k,
            )
            final_results = reranked_results
        else:
            final_results = raw_results[:top_k]

        # 转换为 RetrievedChunk 格式
        chunks = []
        for result in final_results:
            chunk = RetrievedChunk(
                chunk_id=result.get("chunk_id", ""),
                text=result.get("text", ""),
                source=result.get("source", "unknown"),
                page=result.get("page"),
                rrf_score=result.get("rrf_score", 0.0),
                bm25_score=result.get("bm25_score", 0.0),
                vector_score=result.get("vector_score", 0.0),
                rerank_score=result.get("rerank_score"),
            )
            chunks.append(chunk)

        # 计算分数统计
        scores = self._calculate_scores(chunks)

        return {
            "chunks": chunks,
            "scores": scores,
            "total_results": len(chunks),
            "used_reranker": use_reranker and self.reranker is not None,
        }

    def _calculate_scores(self, chunks: List[RetrievedChunk]) -> Dict[str, Any]:
        """
        计算检索分数统计

        Args:
            chunks: 检索结果列表

        Returns:
            Dict: 分数统计
        """
        if not chunks:
            return {
                "avg_rrf_score": 0.0,
                "avg_bm25_score": 0.0,
                "avg_vector_score": 0.0,
                "avg_rerank_score": 0.0,
                "max_rrf_score": 0.0,
                "min_rrf_score": 0.0,
            }

        rrf_scores = [c.rrf_score for c in chunks]
        bm25_scores = [c.bm25_score for c in chunks]
        vector_scores = [c.vector_score for c in chunks]
        rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]

        return {
            "avg_rrf_score": sum(rrf_scores) / len(rrf_scores),
            "avg_bm25_score": sum(bm25_scores) / len(bm25_scores),
            "avg_vector_score": sum(vector_scores) / len(vector_scores),
            "avg_rerank_score": sum(rerank_scores) / len(rerank_scores) if rerank_scores else 0.0,
            "max_rrf_score": max(rrf_scores),
            "min_rrf_score": min(rrf_scores),
            "total_chunks": len(chunks),
        }

    async def search_by_keywords(
        self,
        keywords: List[str],
        top_k: int = 10,
    ) -> List[RetrievedChunk]:
        """
        根据关键词检索（用于补充检索）

        Args:
            keywords: 关键词列表
            top_k: 返回结果数量

        Returns:
            List[RetrievedChunk]: 检索结果
        """
        if not self.hybrid_retriever:
            raise RuntimeError("检索工具未初始化")

        # 合并关键词为查询
        query = " ".join(keywords)

        # 执行检索
        result = await self.execute(query=query, top_k=top_k)

        return result["chunks"]
