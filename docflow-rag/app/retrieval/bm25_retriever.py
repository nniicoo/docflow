"""
BM25 稀疏检索模块。

负责：
1. 对文档块构建 BM25 倒排索引
2. 基于关键词匹配执行检索
3. 支持索引的持久化与加载

============================================================================
【面试高频】BM25 检索 vs 向量检索 的区别
============================================================================

┌──────────┬──────────────────────────┬──────────────────────────┐
│          │ BM25（稀疏检索）          │ 向量检索（稠密检索）        │
├──────────┼──────────────────────────┼──────────────────────────┤
│ 核心原理  │ 词频统计 + 倒排索引       │ 语义编码 + 近似最近邻      │
│ 匹配方式  │ 精确的词级匹配            │ 语义级模糊匹配             │
│ 优势     │ 关键词命中精准、速度快      │ 理解同义词/ paraphrase     │
│ 劣势     │ 无法处理同义词/语义相似     │ 可能忽略稀有关键词          │
│ 典型场景  │ 包含专有名词、编号的查询     │ 自然语言问答              │
│ 索引大小  │ 稀疏矩阵，存储小           │ 稠密向量，存储大            │
│ 可解释性  │ 高（可以看到哪些词匹配了）   │ 低（向量空间不可直观理解）   │
└──────────┴──────────────────────────┴──────────────────────────┘

一句话总结：BM25 像"精确搜索"，向量检索像"语义理解"。
============================================================================

【面试高频】为什么 Hybrid Search（混合检索）比单一检索更好？
============================================================================

1. 互补性：BM25 擅长精确关键词匹配（如"Qdrant 6333端口"），
   向量检索擅长语义理解（如"数据库怎么连"→ 语义匹配到连接配置）。
   两者互补，覆盖面更广。

2. 鲁棒性：当用户的查询恰好缺少关键词时，BM25 召回为零，
   但向量检索仍能通过语义找到相关内容；反之，当查询过于笼统时，
   向量检索可能返回不相关结果，BM25 能通过关键词精准过滤。

3. 工程实践验证：混合检索在 MS MARCO、BEIR 等主流 benchmark 上
   一致性地优于单一检索方法，是 RAG 系统的标准做法。

4. 融合方式：通常用 Reciprocal Rank Fusion (RRF) 或加权线性融合
   将两路排序合并，取长补短。
============================================================================
"""

import os
import re
import pickle
from typing import List, Dict, Optional

from rank_bm25 import BM25Okapi


# ---------------------------------------------------------------------------
# 分词器：中文使用 jieba 分词，英文按空格/标点切分
# ---------------------------------------------------------------------------

# 正则：匹配英文单词和数字
_EN_NUM_PATTERN = re.compile(r"[a-zA-Z]+|\d+")

# 尝试导入 jieba，失败则 fallback 到逐字切分
try:
    import jieba
    _HAS_JIEBA = True
except ImportError:
    _HAS_JIEBA = False
    _CJK_PATTERN = re.compile(r"[一-鿿]")


def tokenize(text: str) -> List[str]:
    """
    分词器：将文本拆分为 token 列表。

    策略：
    - 中文：使用 jieba 精确模式分词（如 "机器学习" → ["机器", "学习"]）
    - 英文：按空格/标点切分，保留完整单词
    - 数字：整体保留

    Args:
        text: 原始文本

    Returns:
        token 列表，如 ["机器", "学习", "hello", "123"]
    """
    text_lower = text.lower()

    if _HAS_JIEBA:
        # jieba 分词：中文词汇 + 英文/数字
        tokens = list(jieba.cut(text_lower))
        # 过滤空白和单字符标点
        tokens = [t.strip() for t in tokens if t.strip() and len(t.strip()) > 0]
        # 英文和数字单独处理（jieba 可能把 "hello123" 切成一个 token）
        result = []
        for token in tokens:
            en_matches = _EN_NUM_PATTERN.findall(token)
            if en_matches:
                result.extend(en_matches)
            elif re.search(r'[一-鿿]', token):
                result.append(token)
        return result
    else:
        # fallback：中文逐字 + 英文/数字
        return _EN_NUM_PATTERN.findall(text_lower) + _CJK_PATTERN.findall(text_lower)


# ---------------------------------------------------------------------------
# BM25 检索器
# ---------------------------------------------------------------------------

class BM25Retriever:
    """
    BM25 稀疏检索器。

    基于 rank_bm25 库的 BM25Okapi 实现，用于对文档块执行关键词级检索。
    通常与向量检索配合使用，构成 Hybrid Search。

    【BM25Okapi 中的 k1 和 b 参数含义】
    -----------------------------------

    BM25 的核心公式（对查询 Q 和文档 D 的相关性评分）：

        score(Q, D) = Σ IDF(qi) · [ f(qi, D) · (k1 + 1) ]
                                   / [ f(qi, D) + k1 · (1 - b + b · |D|/avgdl) ]

    其中：
    - f(qi, D)：词 qi 在文档 D 中的词频（TF）
    - |D|：文档 D 的长度（token 数）
    - avgdl：语料库中所有文档的平均长度
    - IDF(qi)：词 qi 的逆文档频率（越稀有的词权重越高）

    k1（默认 1.5）—— 词频饱和参数
    ─────────────────────────────
    - 控制词频（TF）对评分的影响力上限
    - k1 → 0：词频几乎不影响评分，出现 1 次和 100 次一样（变成纯 IDF 检索）
    - k1 → ∞：词频线性影响评分，出现越多分越高（没有饱和点）
    - k1 = 1.5（默认）：合理的平衡点，出现 3~5 次后收益递减

    b（默认 0.75）—— 文档长度归一化参数
    ─────────────────────────────────
    - 控制文档长度对评分的影响程度
    - b = 0：不做长度归一化，长文档天然有优势（更多词命中机会）
    - b = 1：完全归一化，长短文档公平竞争
    - b = 0.75（默认）：适度惩罚长文档，避免长文档因"什么词都有"而得高分

    直觉理解：
    - k1 调的是"一个词出现很多次，要不要给它加分"
    - b 调的是"文档很长，要不要扣分"
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        初始化 BM25 检索器。

        Args:
            k1: 词频饱和参数，控制 TF 的影响力上限，默认 1.5
            b: 文档长度归一化参数，默认 0.75
        """
        self.k1 = k1
        self.b = b

        # BM25Okapi 实例，build_index 时创建
        self._bm25: Optional[BM25Okapi] = None

        # 保存原始 chunk 数据，索引位置与 BM25 内部的文档 ID 一一对应
        self._chunks: List[Dict] = []

        # 分词后的文档列表，与 _chunks 等长且顺序一致
        self._tokenized_corpus: List[List[str]] = []

    # -----------------------------------------------------------------------
    # 构建索引
    # -----------------------------------------------------------------------

    def build_index(self, chunks: List[Dict]) -> None:
        """
        构建 BM25 索引。

        流程：
        1. 保存原始 chunk 数据（用于检索时返回完整信息）
        2. 对每个 chunk 的 text 字段做分词
        3. 用分词结果构建 BM25Okapi 索引

        Args:
            chunks: 文档块列表，每个元素需包含:
                - text: 文本内容（用于分词和检索）
                - chunk_id: 唯一标识（可选，没有则用索引位置）
                - metadata: 元数据字典（可选，原样保留到检索结果中）

        Raises:
            ValueError: chunks 为空时抛出
        """
        if not chunks:
            raise ValueError("chunks 列表不能为空，无法构建索引")

        # 保存原始数据
        self._chunks = chunks

        # 对每个 chunk 的文本做分词
        self._tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]

        # 构建 BM25Okapi 索引
        # BM25Okapi 会在内部计算每个文档的长度、平均文档长度、IDF 等统计量
        self._bm25 = BM25Okapi(
            self._tokenized_corpus,
            k1=self.k1,
            b=self.b,
        )

    # -----------------------------------------------------------------------
    # 检索
    # -----------------------------------------------------------------------

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        执行 BM25 检索。

        流程：
        1. 对 query 做分词（使用与构建索引时相同的 tokenizer）
        2. 调用 BM25Okapi.get_scores 计算 query 与每个文档的相关性分数
        3. 取 top_k 个最高分的文档，附加 bm25_score 后返回

        Args:
            query: 查询文本
            top_k: 返回前 K 个结果，默认 5

        Returns:
            检索结果列表，每个元素包含:
            - chunk_id: 块唯一标识
            - text: 原始文本
            - bm25_score: BM25 相关性分数（越高越相关）
            - 元数据字段（source, page, chunk_index 等，来自原始 chunk）

        Raises:
            RuntimeError: 索引尚未构建时抛出
        """
        if self._bm25 is None:
            raise RuntimeError("索引尚未构建，请先调用 build_index()")

        # 对 query 分词
        query_tokens = tokenize(query)

        # BM25Okapi.get_scores 返回一个 numpy array，
        # 长度等于语料库中文档数量，每个元素是该文档与 query 的 BM25 分数
        scores = self._bm25.get_scores(query_tokens)

        # 取 top_k 的索引（argsort 从大到小排列）
        # scores 是 numpy array，用 argsort 取 top-k 索引
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        # 组装返回结果
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            # 跳过分数为 0 的文档（与 query 完全无交集）
            if score <= 0:
                continue

            chunk = self._chunks[idx]
            results.append({
                "chunk_id": chunk.get("chunk_id", str(idx)),
                "text": chunk["text"],
                "bm25_score": score,
                # 传播其余元数据（source, page, chunk_index 等）
                **{
                    k: v
                    for k, v in chunk.get("metadata", {}).items()
                },
            })

        return results

    # -----------------------------------------------------------------------
    # 持久化：save / load
    # -----------------------------------------------------------------------

    def save_index(self, path: str) -> None:
        """
        将 BM25 索引持久化到磁盘。

        使用 pickle 序列化，保存内容包括：
        - BM25Okapi 实例（含内部统计量：IDF、文档长度等）
        - 原始 chunks 数据
        - 分词后的语料库
        - k1 / b 参数

        Args:
            path: 保存路径，如 "data/bm25_index.pkl"

        Raises:
            RuntimeError: 索引尚未构建时抛出
        """
        if self._bm25 is None:
            raise RuntimeError("索引尚未构建，请先调用 build_index()")

        # 确保目录存在
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        data = {
            "bm25": self._bm25,
            "chunks": self._chunks,
            "tokenized_corpus": self._tokenized_corpus,
            "k1": self.k1,
            "b": self.b,
        }

        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load_index(cls, path: str) -> "BM25Retriever":
        """
        从磁盘加载 BM25 索引。

        反序列化 pickle 文件，恢复完整的 BM25Retriever 实例，
        可直接调用 search() 进行检索，无需重新 build_index。

        Args:
            path: 索引文件路径

        Returns:
            恢复后的 BM25Retriever 实例

        Raises:
            FileNotFoundError: 文件不存在时抛出
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"索引文件不存在: {path}")

        with open(path, "rb") as f:
            data = pickle.load(f)

        # 创建实例并恢复状态
        retriever = cls(k1=data["k1"], b=data["b"])
        retriever._bm25 = data["bm25"]
        retriever._chunks = data["chunks"]
        retriever._tokenized_corpus = data["tokenized_corpus"]

        return retriever
