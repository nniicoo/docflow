"""
RAG 评估接口。

POST /api/eval/run
- 接收测试问题和标准答案
- 跑完整 RAG 流程
- 使用 RAGAS 评估 Faithfulness 和 Answer Relevancy
- 返回评估报告
"""

import logging
from typing import Dict, List

from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/eval", tags=["eval"])


# ---------------------------------------------------------------------------
# 请求 / 响应 模型
# ---------------------------------------------------------------------------

class EvalRequest(BaseModel):
    """评估请求体。"""
    test_questions: List[str]     # 测试问题列表
    ground_truths: List[str]      # 对应的标准答案列表（与 questions 等长）


class EvalReport(BaseModel):
    """评估报告。"""
    faithfulness: float            # 忠实度得分（0~1）
    answer_relevancy: float        # 答案相关性得分（0~1）
    num_questions: int             # 评估的问题数量
    details: List[Dict]            # 每个问题的详细评估结果


# ---------------------------------------------------------------------------
# 接口实现
# ---------------------------------------------------------------------------

@router.post("/run", response_model=EvalReport)
async def run_evaluation(request: Request, body: EvalRequest) -> EvalReport:
    """
    执行 RAG 评估。

    流程：
    1. 校验输入（questions 和 ground_truths 长度一致）
    2. 对每个测试问题跑完整 RAG 流程
    3. 收集 question / answer / contexts / ground_truth
    4. 使用 RAGAS 计算 Faithfulness 和 Answer Relevancy
    5. 返回评估报告

    RAGAS 指标说明：
    - Faithfulness（忠实度）：回答是否忠实于检索到的上下文，
      即 LLM 有没有"编造"检索结果中没有的信息。
    - Answer Relevancy（答案相关性）：回答与问题的相关程度，
      即 LLM 是否"答非所问"。

    Args:
        request: FastAPI Request 对象
        body: EvalRequest，包含 test_questions 和 ground_truths

    Returns:
        EvalReport，包含整体得分和每个问题的详细结果
    """
    # -----------------------------------------------------------------
    # 第一步：校验输入
    # -----------------------------------------------------------------
    if len(body.test_questions) != len(body.ground_truths):
        raise HTTPException(
            status_code=400,
            detail=(
                f"test_questions ({len(body.test_questions)}) 和 "
                f"ground_truths ({len(body.ground_truths)}) 长度不一致"
            ),
        )

    if len(body.test_questions) == 0:
        raise HTTPException(
            status_code=400,
            detail="test_questions 不能为空",
        )

    try:
        # 从 app.state 获取组件
        hybrid = request.app.state.hybrid_retriever
        reranker = request.app.state.reranker
        generator = request.app.state.answer_generator
        settings = request.app.state.settings

        # -----------------------------------------------------------------
        # 第二步：对每个问题跑完整 RAG 流程，收集评估数据
        # -----------------------------------------------------------------
        # RAGAS 需要的数据格式：
        # - question: 用户问题
        # - answer: LLM 生成的回答
        # - contexts: 检索到的文本块列表（List[str]）
        # - ground_truth: 标准答案

        eval_questions = []
        eval_answers = []
        eval_contexts = []
        eval_ground_truths = []
        details = []

        for i, (question, ground_truth) in enumerate(
            zip(body.test_questions, body.ground_truths)
        ):
            logger.info(f"评估进度: {i + 1}/{len(body.test_questions)}")

            # RAG 流程：检索 → 精排（可选） → 生成
            candidates = hybrid.retrieve(
                question, top_k=settings.TOP_K_RETRIEVAL
            )
            # 精排：如果启用了 reranker 则使用，否则直接取 top_k
            if reranker is not None:
                reranked = reranker.rerank(
                    question, candidates, top_k=settings.TOP_K_RERANK
                )
            else:
                reranked = candidates[:settings.TOP_K_RERANK]
            result = generator.generate(
                query=question,
                retrieved_chunks=reranked,
                chat_history=[],  # 评估时不带对话历史
            )

            # 提取检索到的文本（RAGAS 需要 List[str]）
            contexts = [chunk["text"] for chunk in reranked]

            eval_questions.append(question)
            eval_answers.append(result["answer"])
            eval_contexts.append(contexts)
            eval_ground_truths.append(ground_truth)

            details.append({
                "question": question,
                "answer": result["answer"],
                "ground_truth": ground_truth,
                "num_contexts": len(contexts),
                "num_citations": len(result["citations"]),
            })

        # -----------------------------------------------------------------
        # 第三步：使用 RAGAS 计算评估指标
        # -----------------------------------------------------------------
        faithfulness_score, relevancy_score = _run_ragas_evaluation(
            questions=eval_questions,
            answers=eval_answers,
            contexts=eval_contexts,
            ground_truths=eval_ground_truths,
        )

        logger.info(
            f"评估完成: faithfulness={faithfulness_score:.4f}, "
            f"answer_relevancy={relevancy_score:.4f}"
        )

        return EvalReport(
            faithfulness=faithfulness_score,
            answer_relevancy=relevancy_score,
            num_questions=len(body.test_questions),
            details=details,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("RAG 评估失败")
        raise HTTPException(
            status_code=500,
            detail=f"评估失败: {str(e)}",
        )


# ---------------------------------------------------------------------------
# RAGAS 评估内部函数
# ---------------------------------------------------------------------------

def _run_ragas_evaluation(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> tuple:
    """
    调用 RAGAS 计算 Faithfulness 和 Answer Relevancy。

    RAGAS（Retrieval Augmented Generation Assessment）是一个专门用于
    评估 RAG 系统的框架，核心指标包括：

    - Faithfulness：回答中有多大比例的内容能从检索上下文中找到依据。
      计算方式：将回答拆分为多个 claim，逐个检查是否有上下文支持。
      得分 = 有依据的 claim 数 / 总 claim 数

    - Answer Relevancy：回答与问题的语义相关程度。
      计算方式：用 LLM 从回答反推可能的问题，再计算与原始问题的相似度。
      如果回答答非所问，反推的问题会与原问题差异很大，得分就低。

    Args:
        questions: 问题列表
        answers: 回答列表
        contexts: 检索上下文列表（每个元素是文本列表）
        ground_truths: 标准答案列表

    Returns:
        (faithfulness_score, relevancy_score) 元组
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy

    # 构造 RAGAS 要求的 HuggingFace Dataset 格式
    # 每个字段都是一个列表，长度等于评估样本数
    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,           # List[List[str]]
        "ground_truth": ground_truths,
    })

    # 执行评估
    # metrics 指定要计算的指标
    # 这里只要求 faithfulness 和 answer_relevancy 两个核心指标
    result = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, answer_relevancy],
    )

    # result 是一个 EvaluationResult 对象，可直接取平均值
    faithfulness_score = result["faithfulness"]
    relevancy_score = result["answer_relevancy"]

    return float(faithfulness_score), float(relevancy_score)
