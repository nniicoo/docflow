# 🤖 DocFlow — AI 求职知识助手

> 基于 **Agentic RAG** 的智能求职辅助系统，支持 6 种任务类型自动路由

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-orange.svg)
![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)

<p align="center">
  <img src="docs/screenshot.png" alt="DocFlow 界面截图" width="80%">
</p>

---

## ✨ 项目亮点

| 特性 | 说明 |
|------|------|
| 🎯 **6 种任务类型** | 文档问答、JD 总结、简历风险分析、关键点提取、面试题生成、学习路线规划 |
| 🔄 **Agentic RAG** | Planner → Retriever → Analysis → Response 四阶段 Agent 工作流 |
| 🔍 **混合检索** | BM25 + 向量检索 + RRF 融合，兼顾精确匹配与语义理解 |
| 📊 **二阶段精排** | 粗排 top_20 → Cross-Encoder 精排 top_5 |
| 💬 **多轮对话** | Query Rewrite 解决指代消解问题 |
| 📝 **引用锚定** | Citation Grounding，每个关键句子标注来源 |
| 🧠 **双层记忆** | 会话记忆（内存）+ 长期记忆（SQLite） |
| 📈 **自动评估** | RAGAS 框架，Faithfulness / Answer Relevancy 指标 |
| 🐳 **一键部署** | Docker Compose 编排三容器 |

---

## 🏗️ 系统架构

```
用户输入
    │
    ▼
┌──────────────────────────────────────────────────────┐
│                  Planner Agent                        │
│  • 规则分类 + LLM 分类（两阶段意图识别）              │
│  • Query Rewrite（多轮对话指代消解）                   │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│                  Retriever Agent                      │
│  ┌──────────┐    ┌──────────────┐    ┌────────────┐  │
│  │  BM25    │    │ Qdrant 向量  │    │ RRF 融合   │  │
│  │ 稀疏检索  │    │  稠密检索    │    │ score=Σ    │  │
│  └────┬─────┘    └──────┬───────┘    │ 1/(r+60)   │  │
│       └────────┬────────┘           └─────┬──────┘  │
│         top_20 ──→ BGE-Reranker 精排 ──→ top_5      │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│                  Analysis Agent                       │
│  • 任务类型专属分析 Prompt                             │
│  • 结构化数据提取                                      │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│                  Response Agent                       │
│  • Citation Grounding（[N] 引用锚定）                 │
│  • 任务类型专属格式化                                  │
└──────────────────────┬───────────────────────────────┘
                       ▼
              带引用的回答 + Agent Trace
```

---

## 🚀 快速开始

### 方式一：Docker Compose（推荐）

```bash
# 1. 克隆项目
git clone https://github.com/your-username/docflow.git
cd docflow/docflow-rag

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 API Key

# 3. 启动服务
docker-compose up -d

# 4. 访问应用
# - API 文档: http://localhost:8000/docs
# - 前端界面: http://localhost:8500
```

### 方式二：本地开发

```bash
# 1. 克隆项目
git clone https://github.com/your-username/docflow.git
cd docflow/docflow-rag

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 安装依赖
# 轻量版（推荐，无需 GPU）
pip install -r requirements-remote.txt

# 完整版（支持本地 Embedding/Reranker，需要 GPU）
pip install -r requirements.txt

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 API Key

# 5. 启动 Qdrant（需要先安装 Docker）
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest

# 6. 启动后端
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 7. 启动前端（新终端）
streamlit run frontend/app.py
```

---

## 📁 项目结构

```
docflow-rag/
├── app/                        # 后端应用
│   ├── api/routes/             # API 路由
│   │   ├── ingest.py           # 文档上传与索引
│   │   ├── query.py            # 查询与对话
│   │   ├── eval.py             # RAG 评估
│   │   └── agent.py            # Agentic RAG 工作流
│   ├── core/
│   │   └── config.py           # 配置管理（Pydantic Settings）
│   ├── ingestion/
│   │   ├── document_parser.py  # 文档解析（PDF/DOCX/TXT/MD）
│   │   └── vector_store.py     # Qdrant 向量存储
│   ├── retrieval/
│   │   ├── bm25_retriever.py   # BM25 稀疏检索
│   │   ├── hybrid_retriever.py # 混合检索（BM25 + 向量）
│   │   └── reranker.py         # BGE-Reranker 精排
│   ├── generation/
│   │   ├── query_rewriter.py   # 查询改写（多轮对话）
│   │   ├── answer_generator.py # 答案生成
│   │   └── session_manager.py  # 会话管理
│   ├── agent/                  # Agentic RAG
│   │   ├── graph.py            # LangGraph 工作流定义
│   │   ├── router.py           # 任务路由
│   │   ├── state.py            # 状态定义
│   │   └── nodes/              # Agent 节点
│   │       ├── planner.py      # 规划节点
│   │       ├── retriever.py    # 检索节点
│   │       ├── analysis.py     # 分析节点
│   │       └── response.py     # 响应节点
│   ├── memory/
│   │   ├── memory_manager.py   # 记忆管理器
│   │   ├── session_memory.py   # 会话记忆
│   │   └── long_term_memory.py # 长期记忆（SQLite）
│   ├── tools/                  # Agent 工具
│   │   ├── retrieval_tool.py   # 检索工具
│   │   ├── summarization_tool.py
│   │   ├── citation_tool.py    # 引用提取
│   │   └── evaluation_tool.py  # 质量评估
│   ├── trace/
│   │   ├── trace_manager.py    # 追踪管理
│   │   └── custom_trace.py     # 自定义追踪
│   ├── evaluation/
│   │   └── ragas_evaluator.py  # RAGAS 评估
│   └── main.py                 # FastAPI 应用入口
├── frontend/
│   ├── app.py                  # Streamlit 前端
│   └── agent_visualization.py  # Agent 可视化
├── scripts/                    # 工具脚本
├── tests/                      # 测试
├── data/                       # 数据目录
│   └── rag_knowledge.md        # 示例知识库
├── docker-compose.yml          # Docker 编排
├── Dockerfile                  # 后端镜像
├── Dockerfile.frontend         # 前端镜像
├── requirements.txt            # 完整依赖
├── requirements-remote.txt     # 轻量依赖
└── .env.example                # 环境变量模板
```

---

## 🔧 配置说明

### 环境变量（.env）

```bash
# LLM 配置（使用智谱 GLM-4-Flash）
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4
OPENAI_MODEL_NAME=glm-4-flash

# Qdrant 配置
QDRANT_HOST=localhost
QDRANT_PORT=6333
COLLECTION_NAME=docflow

# Embedding 模式
# remote = 智谱 API（推荐，无需 GPU）
# local = 本地 bge-m3（需下载 ~2GB）
EMBED_MODE=remote

# Reranker（可选，需下载 ~1GB）
ENABLE_RERANKER=false

# 检索参数
CHUNK_SIZE=512
CHUNK_OVERLAP=64
TOP_K_RETRIEVAL=20
TOP_K_RERANK=5
```

---

## 📖 使用指南

### 1. 上传文档

支持格式：PDF、DOCX、TXT、Markdown

通过 API：
```bash
curl -X POST "http://localhost:8000/api/ingest/upload" \
  -F "file=@your_document.pdf"
```

通过前端：左侧边栏 → 文档管理 → 上传文档

### 2. 智能对话

支持 6 种任务类型，系统会自动识别：

| 任务类型 | 示例查询 |
|---------|---------|
| 💬 文档问答 | "什么是微服务架构？" |
| 📋 JD 总结 | "总结这个岗位的核心要求" |
| ⚠️ 简历风险分析 | "我的简历有什么问题？" |
| 🎯 关键点提取 | "这个 JD 的核心技能是什么？" |
| 🎤 面试题生成 | "基于这个 JD 生成面试题" |
| 📚 学习路线规划 | "如何补齐这个岗位的技能差距？" |

### 3. 查看 Agent Trace

每次对话都会生成执行追踪，记录每个 Agent 节点的输入/输出/耗时。

---

## 🛠️ 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| Web 框架 | FastAPI | 异步支持、自动 API 文档 |
| Agent 框架 | LangGraph | 状态机模型、可视化支持 |
| 向量数据库 | Qdrant | 开源、Rust 高性能 |
| 稀疏检索 | rank_bm25 | BM25Okapi 实现 |
| 融合算法 | RRF (k=60) | 倒数排名融合 |
| Embedding | bge-m3 / 智谱 embedding-3 | 多语言支持 |
| Reranker | bge-reranker-v2-m3 | Cross-Encoder 精排 |
| LLM | GLM-4-Flash | 免费/低成本、中文效果好 |
| 记忆存储 | SQLite + 内存 | 轻量级、无需额外服务 |
| 评估 | RAGAS | RAG 标准评估框架 |
| 前端 | Streamlit | 快速原型、Python 全栈 |
| 部署 | Docker Compose | 一键启动、环境隔离 |

---

## 📊 评估指标

使用 RAGAS 框架评估：

- **Faithfulness（忠实度）**：回答中有多大比例的内容能从检索上下文中找到依据
- **Answer Relevancy（答案相关性）**：回答与问题的语义相关程度

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

## 📄 许可证

MIT License

---

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) / [LangGraph](https://github.com/langchain-ai/langgraph)
- [Qdrant](https://github.com/qdrant/qdrant)
- [RAGAS](https://github.com/explodinggradients/ragas)
- [BGE](https://github.com/FlagOpen/FlagEmbedding)
- [智谱 AI](https://open.bigmodel.cn/)
