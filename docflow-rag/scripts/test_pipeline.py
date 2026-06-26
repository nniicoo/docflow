"""
RAG Pipeline 端到端测试脚本。

使用方式：
    cd docflow-rag
    python scripts/test_pipeline.py

功能：
1. 创建一个测试文档并上传到后端
2. 发送 3 个测试问题
3. 打印完整的检索 + 改写 + 回答过程（用于演示和调试）

前置条件：
- 后端已启动：uvicorn app.main:app --port 8000
- .env 中已配置 OPENAI_API_KEY
"""

import os
import sys
import json
import tempfile
import requests

# 后端地址
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# 测试文档内容
# ---------------------------------------------------------------------------
# 用一段包含多种信息的文本作为测试文档，覆盖不同类型的查询
TEST_DOCUMENT = """# DocFlow RAG 技术文档

## 1. 系统概述

DocFlow RAG 是一个基于检索增强生成（Retrieval-Augmented Generation）的文档问答系统。
系统采用混合检索策略，结合 BM25 稀疏检索和向量稠密检索，通过 RRF 融合算法合并两路结果。

## 2. 技术架构

### 2.1 Embedding 模型

系统使用 BAAI/bge-m3 模型进行文本向量化，输出 1024 维稠密向量。
bge-m3 支持多语言（中英文），使用余弦相似度进行相似度计算。
在编码时，存储端使用 "passage: " 前缀，查询端使用 "query: " 前缀。

### 2.2 向量数据库

使用 Qdrant 作为向量数据库，默认端口 6333（HTTP）和 6334（gRPC）。
Qdrant 支持余弦相似度、欧氏距离等多种距离度量。

### 2.3 BM25 检索

BM25 是基于词频统计的经典检索算法，核心公式包含 IDF 和 TF 两项。
BM25Okapi 的参数 k1=1.5 控制词频饱和，b=0.75 控制文档长度归一化。

### 2.4 混合检索

混合检索（Hybrid Search）同时使用 BM25 和向量检索，通过 RRF（Reciprocal Rank Fusion）
融合排序。RRF 公式：score = 1/(rank + 60)，对两路得分求和后排序。

### 2.5 Reranker

使用 BAAI/bge-reranker-v2-m3 作为精排模型，基于 Cross-Encoder 架构。
与 Bi-Encoder 不同，Cross-Encoder 将 query 和 document 拼接后做全层交叉注意力，
精度更高但速度更慢。两阶段策略：粗排 top_k=20，精排 top_k=5。

### 2.6 查询改写

Query Rewrite 使用 LLM 将多轮对话中的模糊问题改写为完整的独立查询。
例如："它和向量检索有什么区别？" 改写为 "BM25 和向量检索有什么区别？"

### 2.7 回答生成

Answer Generator 使用 GLM-4-Flash 模型，基于检索结果生成带引用标注的回答。
每个关键句子用 [1][2] 标注引用来源，防止 LLM 幻觉。

## 3. 部署说明

系统支持 Docker 一键部署：
- qdrant: 向量数据库服务
- app: FastAPI 后端服务
- frontend: Streamlit 前端服务

模型预下载到 Docker 镜像中，首次启动不需要联网下载。
"""

# ---------------------------------------------------------------------------
# 测试问题
# ---------------------------------------------------------------------------
TEST_QUESTIONS = [
    "bge-m3 模型输出多少维的向量？",
    "BM25 和向量检索有什么区别？",
    "什么是 Lost in the Middle？",
]


def print_separator(title: str = ""):
    """打印分隔线。"""
    if title:
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")
    else:
        print(f"{'─' * 60}")


def print_json(data: dict, indent: int = 2):
    """打印 JSON 数据（中文不转义）。"""
    print(json.dumps(data, ensure_ascii=False, indent=indent))


def main():
    """主函数：上传文档 → 逐题提问 → 打印完整过程。"""

    print_separator("DocFlow RAG Pipeline 端到端测试")
    print(f"后端地址: {BACKEND_URL}")

    # -----------------------------------------------------------------
    # 第一步：检查后端是否可达
    # -----------------------------------------------------------------
    print_separator("1. 检查后端状态")
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code == 200:
            print("✅ 后端可达")
            print_json(resp.json())
        else:
            print(f"❌ 后端返回异常状态码: {resp.status_code}")
            sys.exit(1)
    except requests.ConnectionError:
        print(f"❌ 无法连接后端 ({BACKEND_URL})")
        print("   请先启动后端: uvicorn app.main:app --port 8000")
        sys.exit(1)

    # -----------------------------------------------------------------
    # 第二步：创建测试文档并上传
    # -----------------------------------------------------------------
    print_separator("2. 上传测试文档")

    # 将测试内容写入临时文件
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write(TEST_DOCUMENT)
            tmp_path = f.name

        # 上传到后端
        with open(tmp_path, "rb") as f:
            files = {"file": ("test_doc.md", f, "text/markdown")}
            resp = requests.post(
                f"{BACKEND_URL}/api/ingest/upload",
                files=files,
                timeout=120,
            )

        if resp.status_code == 200:
            result = resp.json()
            print(f"✅ 上传成功")
            print(f"   文件名: {result['file_name']}")
            print(f"   索引块数: {result['chunks_indexed']}")
        else:
            print(f"❌ 上传失败: {resp.text}")
            sys.exit(1)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    # -----------------------------------------------------------------
    # 第三步：逐题提问，打印完整过程
    # -----------------------------------------------------------------
    print_separator("3. 测试问答")

    session_id = "test-pipeline-demo"

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print_separator(f"问题 {i}: {question}")

        # 调用后端 /api/query/chat
        resp = requests.post(
            f"{BACKEND_URL}/api/query/chat",
            json={
                "query": question,
                "session_id": session_id,
            },
            timeout=60,
        )

        if resp.status_code != 200:
            print(f"❌ 请求失败 ({resp.status_code}): {resp.text}")
            continue

        data = resp.json()

        # 打印改写后的查询
        rewritten = data.get("rewritten_query", "")
        if rewritten and rewritten != question:
            print(f"\n🔎 改写后查询: {rewritten}")
        else:
            print(f"\n🔎 查询未改写（已足够清晰）")

        # 打印回答
        print(f"\n💬 回答:\n{data['answer']}")

        # 打印引用来源
        citations = data.get("citations", [])
        if citations:
            print(f"\n📎 引用来源 ({len(citations)} 条):")
            for j, cite in enumerate(citations, 1):
                print(f"   [{j}] {cite.get('source', '未知')} — {cite.get('text_snippet', '')[:60]}...")
        else:
            print(f"\n📎 无引用来源")

        print_separator()

    # -----------------------------------------------------------------
    # 第四步：查看对话历史
    # -----------------------------------------------------------------
    print_separator("4. 对话历史")

    resp = requests.get(
        f"{BACKEND_URL}/api/query/sessions/{session_id}/history",
        timeout=10,
    )

    if resp.status_code == 200:
        history = resp.json().get("history", [])
        print(f"共 {len(history)} 条消息:")
        for msg in history:
            role = "👤 用户" if msg["role"] == "user" else "🤖 助手"
            content = msg["content"][:80]
            print(f"  {role}: {content}...")
    else:
        print(f"❌ 获取历史失败: {resp.text}")

    print_separator("测试完成！")


if __name__ == "__main__":
    main()
