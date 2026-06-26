"""
Reranker（精排）模块。

负责：
1. 使用 BAAI/bge-reranker-v2-m3 对混合检索的候选结果做精排
2. 输出带有 rerank_score 的 top_k 结果

============================================================================
【面试高频】Reranker（Cross-Encoder）和 Embedding（Bi-Encoder）的区别
============================================================================

Bi-Encoder（双塔模型，如 bge-m3 的 embedding 模式）
──────────────────────────────────────────────────
- query 和 document 各自独立编码为向量
- 相似度 = 两个向量的余弦相似度（或内积）
- 优点：document 向量可以离线预计算，在线检索只需编码 query（快）
- 缺点：query 和 document 没有交互，无法捕捉细粒度的词级关联
- 用途：粗排 / 召回（从百万文档中快速筛出候选）

Cross-Encoder（交叉编码器，如 bge-reranker）
──────────────────────────────────────────
- 将 query 和 document 拼接为一个序列，送入 Transformer 做前向推理
- 每一层的 self-attention 都在 query 和 document 之间做交叉注意力
- 输出一个标量相关性分数
- 优点：query-document 有充分交互，精度远高于 Bi-Encoder
- 缺点：不能离线预计算（query 在线才确定），每对 (q, d) 都要推理
- 用途：精排 / Rerank（对少量候选做精准打分）

┌────────────────┬──────────────────────┬──────────────────────┐
│                │ Bi-Encoder           │ Cross-Encoder        │
├────────────────┼──────────────────────┼──────────────────────┤
│ 编码方式        │ query/doc 独立编码    │ query+doc 拼接编码    │
│ 交互时机        │ 无交互（或仅最后点积）  │ 全层交叉注意力         │
│ 速度           │ 快（文档可预计算）      │ 慢（每对都要推理）      │
│ 精度           │ 中等                  │ 高                    │
│ 适用场景        │ 粗排 / 召回           │ 精排 / Rerank         │
│ 典型模型        │ bge-m3, e5, gte      │ bge-reranker, Cohere │
└────────────────┴──────────────────────┴──────────────────────┘
============================================================================

【面试高频】为什么是两阶段检索？为什么不直接用 Reranker 检索全量文档？
============================================================================

核心矛盾：Reranker 精度高但速度慢，全量文档太大。

假设语料库有 10,000 个 chunk：
- Bi-Encoder 粗排：编码一次 query（~5ms）+ 向量检索（~10ms）= 15ms
- Cross-Encoder 精排：每对 (q, d) 推理 ~5ms × 10,000 = 50,000ms = 50秒

两阶段策略：
1. 粗排（Bi-Encoder + BM25）：15ms，从 10,000 中筛出 20 个候选
2. 精排（Cross-Encoder）：5ms × 20 = 100ms，对 20 个候选精准打分
3. 总耗时：~115ms，用户体验可接受

直接用 Reranker 全量检索：50 秒，完全不可接受。

类比理解：
- 粗排 = 图书馆的"图书分类 + 搜索引擎"，快速缩小范围
- 精排 = "翻开每本书仔细阅读"，精准但耗时
- 你不会为了找一本书而翻遍整个图书馆的每一本书
============================================================================

【面试高频】Lost in the Middle 问题是什么？
============================================================================

Lost in the Middle 是 2023 年的一篇论文（Liu et al.）发现的现象：

LLM 在处理长上下文时，对**中间位置**的信息关注度显著下降。

具体表现：
- 放在上下文**开头**的参考文档：LLM 能很好地利用
- 放在上下文**末尾**的参考文档：LLM 也能较好利用
- 放在上下文**中间**的参考文档：LLM 容易"忽略"或"遗忘"

视觉化（LLM 对不同位置信息的利用率）：
  开头 ████████████████  高
  中间 █████             低  ← "Lost in the Middle"
  末尾 ██████████████    较高

对 RAG 的影响：
──────────────
- 如果给 LLM 塞了 20 条检索结果，中间的那些很可能被"丢掉"
- 最相关的文档如果恰好排在中间位置，LLM 可能视而不见

解决方案：
1. 控制上下文数量：只给 LLM 最相关的 top_3~5 条结果
   （所以我们的 pipeline 是：粗排 top_20 → 精排 top_5 → 给 LLM）
2. 最相关的放首尾：将 rerank 后分数最高的文档放在上下文的
   开头和末尾，中间放次相关的
3. 使用支持长上下文且对此问题不敏感的模型（如部分新模型）
============================================================================
"""

from typing import List, Dict

from app.core.config import get_settings


class BGEReranker:
    """
    基于 BAAI/bge-reranker-v2-m3 的精排器。

    使用 FlagEmbedding 的 FlagReranker 加载模型，
    对粗排候选做 cross-encoder 精排，返回带有 rerank_score 的结果。

    模型说明：
    - bge-reranker-v2-m3 是多语言 reranker，支持中英文
    - 输入：(query, document) 文本对
    - 输出：一个浮点相关性分数（越大越相关）
    - 内部：Transformer encoder，query 和 document 做全层交叉注意力
    """

    def __init__(self, model_name: str = None):
        """
        初始化 Reranker，加载模型。

        模型加载是一个耗时操作（首次需要下载 ~1GB 权重），
        后续调用复用已加载的模型。

        Args:
            model_name: 模型名称或路径，默认从配置读取 RERANKER_MODEL
        """
        settings = get_settings()
        self.model_name = model_name or settings.RERANKER_MODEL

        # FlagReranker 是 FlagEmbedding 库提供的封装类
        # use_fp16=True 使用半精度推理，减少显存占用，加速推理
        # 在 GPU 上效果显著，CPU 上无影响（自动降级为 fp32）
        from FlagEmbedding import FlagReranker
        self.reranker = FlagReranker(self.model_name, use_fp16=True)

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:
        """
        对候选结果做精排。

        流程：
        1. 将 query 与每个 candidate 的 text 组成 (query, text) 对
        2. 送入 cross-encoder 计算相关性分数
        3. 按 rerank_score 降序排列，取 top_k 返回

        Args:
            query: 查询文本
            candidates: 粗排候选列表，每个元素需包含:
                - text: 文本内容
                - chunk_id: 块唯一标识（可选）
                - 其他元数据字段（原样保留）
            top_k: 精排后返回的结果数量，默认 5

        Returns:
            精排后的结果列表，每个元素包含:
            - rerank_score: cross-encoder 相关性分数（越高越相关）
            - 原有所有字段（chunk_id, text, rrf_score 等）
        """
        if not candidates:
            return []

        # -----------------------------------------------------------------
        # 第一步：构造 (query, document) 文本对
        # -----------------------------------------------------------------
        # FlagReranker 的输入格式：List[List[str]]，每个子列表是 [query, doc]
        sentence_pairs = [[query, c["text"]] for c in candidates]

        # -----------------------------------------------------------------
        # 第二步：批量推理，得到每对的相关性分数
        # -----------------------------------------------------------------
        # compute_score 返回 List[float]，每个元素是一对的分数
        # normalize=True 将分数映射到 [0, 1] 范围，方便与其他分数对比
        scores = self.reranker.compute_score(sentence_pairs, normalize=True)

        # compute_score 在单条输入时返回 float 而非 List[float]，统一处理
        if isinstance(scores, float):
            scores = [scores]

        # -----------------------------------------------------------------
        # 第三步：附加 rerank_score，排序，取 top_k
        # -----------------------------------------------------------------
        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        # 按 rerank_score 降序排列
        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

        return ranked[:top_k]
