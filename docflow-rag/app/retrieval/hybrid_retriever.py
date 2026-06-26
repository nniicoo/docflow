"""
混合检索模块：融合 BM25 稀疏检索与向量稠密检索。

负责：
1. 同时调用 BM25 和 Qdrant 向量检索
2. 使用 Reciprocal Rank Fusion (RRF) 融合两路排序
3. 返回去重后的 top_k 候选结果，供下游 Reranker 精排

============================================================================
【面试高频】RRF 是什么？为什么不直接加权平均分数？
============================================================================

RRF（Reciprocal Rank Fusion）是一种基于**排名**而非**分数**的融合算法。

公式：RRF_score(d) = Σ  1 / (k + rank_i(d))

其中：
- rank_i(d) 是文档 d 在第 i 路检索结果中的排名（从 1 开始）
- k 是常数（通常取 60），用于平滑排名差异

为什么不直接加权平均分数？
──────────────────────────
1. 分数不可比：BM25 的分数范围可能是 [0, 30]，向量检索的余弦相似度
   范围是 [0, 1]，两者量纲和分布完全不同，直接加权没有意义。
   即使做 min-max 归一化，也依赖当前批次的极值，不稳定。

2. 对异常值敏感：如果某条 BM25 结果恰好关键词全命中，分数飙到 100，
   归一化后会把其他所有结果压到接近 0，完全主导融合结果。

3. RRF 只看排名：无论分数差 0.01 还是 100，只要排第 1 就是第 1。
   这让两路结果的"投票权"天然相等，不会被某一路的极端分数带偏。

4. 实验证明：RRF 在无需调参的情况下，表现通常不亚于精心调优的加权
   方案（Cormack et al., 2009）。简单、鲁棒、好用。

k=60 的含义：
- 让排名第 1 的文档得分 ≈ 0.0164，排名第 60 的文档得分 ≈ 0.0083
- 前几名的得分差异被压缩，避免"赢家通吃"
- 让更多候选有机会进入最终结果，有利于下游 Reranker 精排
============================================================================
"""

from typing import List, Dict, Set

from app.retrieval.bm25_retriever import BM25Retriever
from app.ingestion.vector_store import QdrantStore, EmbeddingService
from app.core.config import get_settings


# ---------------------------------------------------------------------------
# RRF 常数 k
# ---------------------------------------------------------------------------
# 论文原作者推荐 k=60，后续实验也表明 30~100 都是合理范围。
# 这里取 60 作为默认值，与论文保持一致。
RRF_K = 60


def rrf_score(rank: int, k: int = RRF_K) -> float:
    """
    计算单个文档在单路检索中的 RRF 得分。

    公式：1 / (k + rank)，rank 从 1 开始。

    Args:
        rank: 文档在该路结果中的排名（1-based）
        k: 平滑常数，默认 60

    Returns:
        RRF 得分（浮点数）
    """
    return 1.0 / (k + rank)


class HybridRetriever:
    """
    混合检索器：融合 BM25 稀疏检索与 Qdrant 向量检索。

    使用 RRF（Reciprocal Rank Fusion）合并两路结果的排名，
    返回去重后的 top_k 候选，供 Reranker 精排。

    【为什么 top_k 默认设为 20？】
    ─────────────────────────────
    这是为 Reranker 服务的工程决策：

    1. Reranker 是 cross-encoder，对每条 (query, document) 做完整的
       前向推理，计算成本远高于检索阶段。候选越多，延迟越高。

    2. 召回率 vs 成本的平衡点：
       - top_k=5：Reranker 快，但可能漏掉好文档（召回率不足）
       - top_k=100：召回率高，但 Reranker 太慢（延迟不可接受）
       - top_k=20：经验上的甜点，召回率和延迟的平衡

    3. 实验数据：在多数 RAG 场景中，top_k=20 的召回率已接近全量检索
       的 90%+，而 Reranker 处理 20 条只需 ~100ms（GPU），完全可接受。

    4. 与 Lost in the Middle 的关系：即使 Reranker 召回了更多结果，
       LLM 的上下文窗口有限，塞太多反而降低生成质量。top_k=20 →
       Rerank → top_5，最终只给 LLM 5 条高质量上下文，是最优策略。
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        qdrant_store: QdrantStore,
        embedder: EmbeddingService,
    ):
        """
        初始化混合检索器。

        Args:
            bm25_retriever: 已构建好索引的 BM25 检索器实例
            qdrant_store: 已初始化的 Qdrant 向量存储实例
            embedder: Embedding 服务实例（用于将 query 编码为向量）
        """
        self.bm25 = bm25_retriever
        self.qdrant = qdrant_store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 20) -> List[Dict]:
        """
        执行混合检索：BM25 + 向量检索，RRF 融合排序。

        流程：
        1. 并行调用 BM25 检索和 Qdrant 向量检索（各自取 top_k）
        2. 对两路结果分别计算 RRF 得分
        3. 按 chunk_id 聚合：同一文档在两路都出现时，RRF 得分相加
        4. 按总分降序排列，取 top_k 返回

        Args:
            query: 查询文本
            top_k: 返回结果数量，默认 20

        Returns:
            融合后的检索结果列表，每个元素包含:
            - chunk_id: 块唯一标识
            - text: 原始文本
            - rrf_score: RRF 融合得分（越高越相关）
            - bm25_score: BM25 原始分数（可选，便于调试）
            - vector_score: 向量相似度分数（可选，便于调试）
            - 其他元数据字段
        """
        # -----------------------------------------------------------------
        # 第一步：两路检索，各自取 top_k（给 RRF 足够的候选池）
        # -----------------------------------------------------------------

        # BM25 稀疏检索
        bm25_results = self.bm25.search(query, top_k=top_k)

        # 向量稠密检索：先编码 query，再查 Qdrant
        # is_query=True 会给 bge-m3 加 "query: " 前缀
        query_vector = self.embedder.encode([query], is_query=True)[0]
        vector_results = self.qdrant.vector_search(query_vector, top_k=top_k)

        # -----------------------------------------------------------------
        # 第二步：计算 RRF 得分并聚合
        # -----------------------------------------------------------------
        # 用 dict 聚合：key=chunk_id, value=结果字典（含累计 rrf_score）
        merged: Dict[str, Dict] = {}

        # 处理 BM25 结果
        for rank, result in enumerate(bm25_results, start=1):
            cid = result["chunk_id"]
            merged[cid] = {
                "chunk_id": cid,
                "text": result["text"],
                "rrf_score": rrf_score(rank),
                "bm25_score": result.get("bm25_score", 0),
                "vector_score": 0.0,
                # 传播元数据（source, page 等），排除已有的顶层字段
                **{
                    k: v
                    for k, v in result.items()
                    if k not in ("chunk_id", "text", "bm25_score")
                },
            }

        # 处理向量检索结果
        for rank, result in enumerate(vector_results, start=1):
            cid = result["chunk_id"]
            if cid in merged:
                # 文档已存在于 BM25 结果中 → 累加 RRF 得分
                # 这就是 RRF 的核心：在两路都排前面的文档，得分叠加
                merged[cid]["rrf_score"] += rrf_score(rank)
                merged[cid]["vector_score"] = result.get("score", 0)
            else:
                # 仅出现在向量检索结果中 → 新增
                merged[cid] = {
                    "chunk_id": cid,
                    "text": result["text"],
                    "rrf_score": rrf_score(rank),
                    "bm25_score": 0.0,
                    "vector_score": result.get("score", 0),
                    **{
                        k: v
                        for k, v in result.items()
                        if k not in ("chunk_id", "text", "score")
                    },
                }

        # -----------------------------------------------------------------
        # 第三步：按 RRF 总分降序排列，取 top_k
        # -----------------------------------------------------------------
        results = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        return results[:top_k]
