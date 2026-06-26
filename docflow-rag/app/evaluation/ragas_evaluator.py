"""
RAGAS 评估模块。

负责：
1. 对 RAG 系统执行端到端自动化评估
2. 计算 Faithfulness（忠实度）和 Answer Relevancy（答案相关性）两个核心指标
3. 输出结构化评估报告

============================================================================
【面试高频】Faithfulness（忠实度）是什么？怎么计算的？
============================================================================

Faithfulness 衡量的是：LLM 的回答是否"忠实于"检索到的上下文，
即 LLM 有没有编造检索结果中不存在的信息。

计算步骤（RAGAS 内部实现）：
───────────────────────────

第一步：Claim 分解
  将 LLM 的回答拆分为多个独立的"声明"（claim）。
  例：回答 = "BM25 是基于词频的算法 [1]，常用于搜索引擎 [2]。"
  拆分为：
    claim₁ = "BM25 是基于词频的算法"
    claim₂ = "常用于搜索引擎"

第二步：逐 claim 验证
  对每个 claim，用 LLM 检查它是否能从检索上下文中找到依据。
  - claim₁ → 检索上下文中有 "BM25 基于词频统计" → ✅ 有依据
  - claim₂ → 检索上下文中没有提到"搜索引擎" → ❌ 无依据

第三步：计算得分
  Faithfulness = 有依据的 claim 数 / 总 claim 数
  上例 = 1 / 2 = 0.5

得分含义：
  - 1.0：回答完全基于检索内容，没有编造
  - 0.5：一半的内容有依据，一半是 LLM 编的
  - 0.0：回答完全是 LLM 幻觉，与检索内容无关

对 RAG 系统的意义：
  Faithfulness 是 RAG 系统可信度的直接衡量。
  企业级 RAG（如法律、医疗、金融）要求 faithfulness ≥ 0.9，
  因为任何幻觉都可能导致严重后果。
============================================================================

【面试高频】Answer Relevancy（答案相关性）是什么？
============================================================================

Answer Relevancy 衡量的是：LLM 的回答是否与用户的问题相关，
即 LLM 有没有"答非所问"。

计算步骤（RAGAS 内部实现）：
───────────────────────────

第一步：反推问题
  用 LLM 从回答中反推出"这个回答可能是在回答什么问题"。
  例：
    回答 = "BM25 是一种基于词频的经典检索算法。"
    反推问题 = "什么是 BM25？"

第二步：语义相似度
  计算"反推问题"与"原始问题"的语义相似度（用 embedding 模型）。
  - 原始问题 = "BM25 和向量检索哪个好？"
  - 反推问题 = "什么是 BM25？"
  - 相似度 = 0.6（中等，因为回答只解释了 BM25，没有做对比）

第三步：计算得分
  Answer Relevancy = 反推问题与原始问题的余弦相似度

得分含义：
  - 1.0：回答完美对应问题
  - 0.7：回答大致相关，但不够精准
  - 0.3：回答偏题严重

对 RAG 系统的意义：
  高 faithfulness 但低 relevancy = "说了真话，但答非所问"
  两个指标结合才能全面评估 RAG 质量。
============================================================================

【面试高频】为什么这两个指标比"人工看看回答对不对"更有说服力？
============================================================================

1. 可量化、可复现
   ──────────────
   人工评估：不同人对"对不对"的判断标准不同，同一人不同时间判断也不一致。
   RAGAS 指标：同一份数据跑两次，得分完全一致。有明确的计算公式，
   可以精确到小数点后四位。

2. 可规模化
   ─────────
   人工评估：100 个问题需要人工逐条检查，耗时数小时。
   RAGAS 指标：100 个问题几分钟跑完，且可以跑 1000、10000 个问题。

3. 可归因、可优化
   ──────────────
   人工评估：只能说"这个回答不好"，但不知道是检索问题还是生成问题。
   RAGAS 指标：
   - Faithfulness 低 → 检索结果没问题，但 LLM 在编造 → 优化 Prompt
   - Answer Relevancy 低 → LLM 答非所问 → 优化 Query Rewrite 或 Prompt
   - 两者都低 → 检索本身就有问题 → 优化检索策略

4. 可用于 CI/CD
   ────────────
   人工评估无法自动化，不能集成到持续集成流程。
   RAGAS 指标可以写成自动化测试：
   "每次代码变更后，自动跑评估，如果 faithfulness < 0.8 则阻止部署。"

5. 学术公认
   ────────
   RAGAS 论文被 NeurIPS 2023 接收，指标设计经过严格验证。
   在面试中引用 RAGAS 比说"我人工看了几个案例"更有说服力。

总结：
  人工评估适合"定性感知"（看看大体效果），
  RAGAS 指标适合"定量度量"（精确衡量、持续监控、归因优化）。
  两者互补，但自动化指标是工程化的基础。
============================================================================
"""

import logging
from typing import List, Dict, Optional

from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import BGEReranker
from app.generation.answer_generator import AnswerGenerator
from app.core.config import get_settings

logger = logging.getLogger(__name__)


class RAGASEvaluator:
    """
    RAGAS 评估器。

    封装完整的 RAG 评估流程：检索 → 精排 → 生成 → RAGAS 打分。
    与 API 路由层解耦，可独立使用（脚本、Jupyter、CI/CD 等）。

    用法：
        evaluator = RAGASEvaluator(hybrid, reranker, generator)
        report = evaluator.evaluate(questions, ground_truths)
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker,
        answer_generator: AnswerGenerator,
    ):
        """
        初始化评估器。

        Args:
            hybrid_retriever: 混合检索器实例
            reranker: Reranker 实例（可为 None，跳过精排）
            answer_generator: 回答生成器实例
        """
        self.hybrid = hybrid_retriever
        self.reranker = reranker
        self.generator = answer_generator
        self.settings = get_settings()

    def evaluate(
        self,
        questions: List[str],
        ground_truths: List[str],
    ) -> Dict:
        """
        执行端到端 RAG 评估。

        流程：
        1. 校验输入
        2. 逐题跑 RAG pipeline（检索 → 精排 → 生成）
        3. 收集 question / answer / contexts / ground_truth
        4. 调用 RAGAS 计算 Faithfulness 和 Answer Relevancy
        5. 组装评估报告

        Args:
            questions: 测试问题列表
            ground_truths: 对应的标准答案列表（与 questions 等长）

        Returns:
            评估报告字典：
            {
                "faithfulness": float,          # 整体忠实度（0~1）
                "answer_relevancy": float,      # 整体答案相关性（0~1）
                "per_question_results": [       # 每题详细结果
                    {
                        "question": str,
                        "answer": str,
                        "ground_truth": str,
                        "contexts": List[str],
                        "num_citations": int,
                    },
                    ...
                ],
                "summary": str,                 # 一句话总结
            }

        Raises:
            ValueError: 输入校验失败
        """
        # -----------------------------------------------------------------
        # 第一步：校验输入
        # -----------------------------------------------------------------
        if len(questions) != len(ground_truths):
            raise ValueError(
                f"questions ({len(questions)}) 和 "
                f"ground_truths ({len(ground_truths)}) 长度不一致"
            )
        if len(questions) == 0:
            raise ValueError("questions 列表不能为空")

        logger.info(f"开始评估，共 {len(questions)} 个问题")

        # -----------------------------------------------------------------
        # 第二步：逐题跑 RAG pipeline，收集评估数据
        # -----------------------------------------------------------------
        # RAGAS 要求的四元组：question, answer, contexts, ground_truth
        all_questions = []
        all_answers = []
        all_contexts = []
        all_ground_truths = []
        per_question_results = []

        for i, (question, ground_truth) in enumerate(
            zip(questions, ground_truths)
        ):
            logger.info(f"  [{i + 1}/{len(questions)}] {question[:50]}...")

            # RAG pipeline: 检索 → 精排（可选） → 生成
            candidates = self.hybrid.retrieve(
                question, top_k=self.settings.TOP_K_RETRIEVAL
            )
            if self.reranker is not None:
                reranked = self.reranker.rerank(
                    question, candidates, top_k=self.settings.TOP_K_RERANK
                )
            else:
                reranked = candidates[:self.settings.TOP_K_RERANK]
            result = self.generator.generate(
                query=question,
                retrieved_chunks=reranked,
                chat_history=[],  # 评估时不带对话历史，避免干扰
            )

            # 提取检索上下文的纯文本（RAGAS 需要 List[str]）
            contexts = [chunk["text"] for chunk in reranked]

            all_questions.append(question)
            all_answers.append(result["answer"])
            all_contexts.append(contexts)
            all_ground_truths.append(ground_truth)

            per_question_results.append({
                "question": question,
                "answer": result["answer"],
                "ground_truth": ground_truth,
                "contexts": contexts,
                "num_citations": len(result["citations"]),
            })

        # -----------------------------------------------------------------
        # 第三步：调用 RAGAS 计算评估指标
        # -----------------------------------------------------------------
        logger.info("正在计算 RAGAS 指标...")
        faithfulness_score, relevancy_score = self._compute_ragas_metrics(
            questions=all_questions,
            answers=all_answers,
            contexts=all_contexts,
            ground_truths=all_ground_truths,
        )

        # -----------------------------------------------------------------
        # 第四步：生成一句话总结
        # -----------------------------------------------------------------
        summary = self._generate_summary(
            faithfulness_score, relevancy_score, len(questions)
        )

        logger.info(f"评估完成: faithfulness={faithfulness_score:.4f}, "
                     f"answer_relevancy={relevancy_score:.4f}")

        return {
            "faithfulness": faithfulness_score,
            "answer_relevancy": relevancy_score,
            "per_question_results": per_question_results,
            "summary": summary,
        }

    # -----------------------------------------------------------------------
    # 内部方法
    # -----------------------------------------------------------------------

    def _compute_ragas_metrics(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> tuple:
        """
        调用 RAGAS 库计算 Faithfulness 和 Answer Relevancy。

        RAGAS 内部需要一个 LLM 来做 claim 分解和问题反推。
        这里配置为使用智谱 API（OpenAI 兼容接口）。

        Args:
            questions: 问题列表
            answers: 回答列表
            contexts: 检索上下文列表（每个元素是 List[str]）
            ground_truths: 标准答案列表

        Returns:
            (faithfulness_score, relevancy_score) 元组
        """
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from ragas.llms import llm_factory
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import OpenAIEmbeddings
        from openai import OpenAI

        # 配置 RAGAS 使用智谱 API 作为 LLM 和 Embedding
        settings = get_settings()

        # 创建 OpenAI 客户端（指向智谱 API）
        openai_client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

        # 创建 RAGAS LLM 实例
        evaluator_llm = llm_factory(
            model=settings.OPENAI_MODEL_NAME,
            client=openai_client,
        )

        # 创建 RAGAS Embedding 实例
        lc_embeddings = OpenAIEmbeddings(
            model=settings.ZHIPU_EMBED_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
        )
        evaluator_embeddings = LangchainEmbeddingsWrapper(lc_embeddings)

        # 构造 RAGAS 要求的 HuggingFace Dataset 格式
        eval_dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })

        # 执行评估
        result = evaluate(
            dataset=eval_dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        )

        # RAGAS 0.4.x 返回格式可能是单值或列表，兼容处理
        f = result["faithfulness"]
        r = result["answer_relevancy"]
        faithfulness_score = float(f) if not isinstance(f, list) else float(sum(f) / len(f))
        relevancy_score = float(r) if not isinstance(r, list) else float(sum(r) / len(r))
        return faithfulness_score, relevancy_score

    def _generate_summary(
        self,
        faithfulness: float,
        relevancy: float,
        num_questions: int,
    ) -> str:
        """
        根据评估得分生成一句话总结。

        Args:
            faithfulness: 忠实度得分
            relevancy: 答案相关性得分
            num_questions: 评估问题数

        Returns:
            一句话总结字符串
        """
        # 对两个指标分别评级
        def _grade(score: float) -> str:
            if score >= 0.9:
                return "优秀"
            elif score >= 0.7:
                return "良好"
            elif score >= 0.5:
                return "一般"
            else:
                return "较差"

        f_grade = _grade(faithfulness)
        r_grade = _grade(relevancy)

        # 根据两个指标的组合给出综合评价
        avg = (faithfulness + relevancy) / 2
        if avg >= 0.85:
            overall = "系统表现优秀，可投入使用"
        elif avg >= 0.7:
            overall = "系统表现良好，建议针对薄弱环节优化"
        elif avg >= 0.5:
            overall = "系统表现一般，需要重点优化检索或生成环节"
        else:
            overall = "系统表现较差，建议全面检查检索质量和 Prompt 设计"

        return (
            f"评估 {num_questions} 个问题："
            f"忠实度 {faithfulness:.2%}（{f_grade}），"
            f"答案相关性 {relevancy:.2%}（{r_grade}）。"
            f"{overall}。"
        )
