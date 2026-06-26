"""
RAG 系统独立评估脚本。

使用方式：
    cd docflow-rag
    python scripts/run_eval.py

功能：
1. 加载 10 个测试问答对
2. 初始化 RAG pipeline 全部组件
3. 逐题跑 RAG 流程 + RAGAS 评估
4. 打印评估报告到终端
5. 保存详细结果到 eval_results.json

注意：
- 运行前需确保：
  1. 已有文档被索引到 Qdrant（否则检索结果为空）
  2. .env 文件中配置了 OPENAI_API_KEY
  3. 后端和 Qdrant 已启动
"""

import sys
import os
import json
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 测试问答对（10 个）
# ---------------------------------------------------------------------------
TEST_QA_PAIRS = [
    {
        "question": "什么是 RAG？",
        "ground_truth": "RAG（Retrieval-Augmented Generation）是一种将信息检索与大语言模型生成相结合的技术，通过检索外部知识库来增强 LLM 的回答质量。",
    },
    {
        "question": "BM25 算法的核心公式是什么？",
        "ground_truth": "BM25 的核心公式包含 IDF（逆文档频率）和 TF（词频）两项，其中 IDF 衡量词的稀有程度，TF 衡量词在文档中的出现频率，并通过 k1 和 b 参数控制词频饱和和文档长度归一化。",
    },
    {
        "question": "向量检索和 BM25 检索有什么区别？",
        "ground_truth": "BM25 是基于词频统计的稀疏检索，擅长精确关键词匹配；向量检索是基于语义编码的稠密检索，擅长理解同义词和语义相似。两者互补，混合使用效果更好。",
    },
    {
        "question": "什么是 Hybrid Search？",
        "ground_truth": "Hybrid Search（混合检索）是同时使用 BM25 稀疏检索和向量稠密检索，通过 RRF 等融合算法合并两路结果的检索策略，比单一检索方法效果更好。",
    },
    {
        "question": "RRF 融合算法的公式是什么？",
        "ground_truth": "RRF（Reciprocal Rank Fusion）的公式是 score(d) = Σ 1/(k + rank_i(d))，其中 rank 是文档在每路检索中的排名，k 是平滑常数（通常取 60），对两路得分求和后排序。",
    },
    {
        "question": "Reranker 和 Embedding 模型有什么区别？",
        "ground_truth": "Embedding（Bi-Encoder）将 query 和 document 独立编码为向量，速度快但交互有限；Reranker（Cross-Encoder）将 query 和 document 拼接后做交叉注意力，精度高但速度慢。通常先用 Embedding 粗排，再用 Reranker 精排。",
    },
    {
        "question": "什么是 Lost in the Middle 问题？",
        "ground_truth": "Lost in the Middle 是指 LLM 在处理长上下文时，对中间位置的信息关注度显著下降的现象。放在开头和末尾的信息被更好地利用，中间的信息容易被忽略。",
    },
    {
        "question": "为什么要做 Query Rewrite？",
        "ground_truth": "Query Rewrite 用于解决多轮对话中的指代消解和信息补全问题。例如用户说'它和向量检索有什么区别？'，需要结合上下文改写为'BM25 和向量检索有什么区别？'，让检索引擎能理解完整的查询意图。",
    },
    {
        "question": "Citation Grounding 解决了什么问题？",
        "ground_truth": "Citation Grounding（引用锚定）通过要求 LLM 在回答中标注引用来源编号，防止 LLM 幻觉。每句话都有出处，用户可以验证回答是否忠实于检索结果，提升 RAG 系统的可信度。",
    },
    {
        "question": "bge-m3 模型的向量维度是多少？",
        "ground_truth": "bge-m3 模型输出 1024 维的稠密向量，使用余弦相似度进行相似度计算。",
    },
]


def main():
    """主函数：初始化组件 → 跑评估 → 输出报告。"""

    logger.info("=" * 60)
    logger.info("DocFlow RAG 评估脚本启动")
    logger.info("=" * 60)

    # -----------------------------------------------------------------
    # 第一步：初始化 RAG pipeline 全部组件
    # -----------------------------------------------------------------
    logger.info("正在初始化组件...")

    from app.core.config import get_settings
    from app.ingestion.vector_store import get_embedder, QdrantStore
    from app.retrieval.bm25_retriever import BM25Retriever
    from app.retrieval.hybrid_retriever import HybridRetriever
    from app.generation.answer_generator import AnswerGenerator
    from app.evaluation.ragas_evaluator import RAGASEvaluator

    settings = get_settings()

    # Embedding（本地或远程，根据 EMBED_MODE 配置）
    logger.info(f"  Embedding 模式: {settings.EMBED_MODE}")
    embedder = get_embedder()

    # QdrantStore
    logger.info("  连接 QdrantStore...")
    qdrant_store = QdrantStore()
    qdrant_store.init_collection()

    # BM25Retriever
    bm25_index_path = os.path.join(PROJECT_ROOT, "data", "bm25_index.pkl")
    if os.path.exists(bm25_index_path):
        logger.info(f"  加载 BM25 索引: {bm25_index_path}")
        bm25_retriever = BM25Retriever.load_index(bm25_index_path)
    else:
        logger.warning(f"  BM25 索引不存在: {bm25_index_path}，BM25 检索将返回空结果")
        bm25_retriever = BM25Retriever()

    # HybridRetriever
    hybrid = HybridRetriever(
        bm25_retriever=bm25_retriever,
        qdrant_store=qdrant_store,
        embedder=embedder,
    )

    # Reranker（可选）
    reranker = None
    if settings.ENABLE_RERANKER:
        logger.info("  加载 Reranker 模型...")
        from app.retrieval.reranker import BGEReranker
        reranker = BGEReranker()
    else:
        logger.info("  Reranker 已跳过（ENABLE_RERANKER=false）")

    # AnswerGenerator
    generator = AnswerGenerator()

    logger.info("组件初始化完成！")

    # -----------------------------------------------------------------
    # 第二步：准备测试数据
    # -----------------------------------------------------------------
    questions = [pair["question"] for pair in TEST_QA_PAIRS]
    ground_truths = [pair["ground_truth"] for pair in TEST_QA_PAIRS]

    logger.info(f"共 {len(questions)} 个测试问题")

    # -----------------------------------------------------------------
    # 第三步：执行评估
    # -----------------------------------------------------------------
    evaluator = RAGASEvaluator(
        hybrid_retriever=hybrid,
        reranker=reranker,
        answer_generator=generator,
    )

    report = evaluator.evaluate(questions, ground_truths)

    # -----------------------------------------------------------------
    # 第四步：打印评估报告
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("评估报告")
    print("=" * 60)
    print(f"\n{report['summary']}\n")
    print(f"  Faithfulness（忠实度）:     {report['faithfulness']:.4f}")
    print(f"  Answer Relevancy（相关性）: {report['answer_relevancy']:.4f}")
    print()

    print("-" * 60)
    print("详细结果")
    print("-" * 60)
    for i, detail in enumerate(report["per_question_results"], 1):
        print(f"\n[{i}] 问题: {detail['question']}")
        print(f"    回答: {detail['answer'][:100]}...")
        print(f"    标准: {detail['ground_truth'][:100]}...")
        print(f"    引用数: {detail['num_citations']}")

    # -----------------------------------------------------------------
    # 第五步：保存结果到 JSON 文件
    # -----------------------------------------------------------------
    output_path = os.path.join(PROJECT_ROOT, "eval_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n详细结果已保存到: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
