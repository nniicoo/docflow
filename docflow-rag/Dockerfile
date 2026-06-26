# ============================================================================
# DocFlow RAG — 多阶段 Docker 构建
# ============================================================================
# 阶段 1 (base):   安装系统依赖 + Python 依赖
# 阶段 2 (models): 预下载 Embedding 和 Reranker 模型到镜像中
# 阶段 3 (final):  复制代码，设置启动命令
#
# 为什么预下载模型？
#   bge-m3 (~2GB) 和 bge-reranker-v2-m3 (~1GB) 首次运行时会从
#   HuggingFace 下载，在 Dockerfile 中预下载可以：
#   1. 避免容器首次启动时的长时间等待
#   2. 避免运行时依赖外部网络（离线环境也能用）
#   3. 利用 Docker layer cache，模型层不变时不重新下载
# ============================================================================

# ---------------------------------------------------------------------------
# 阶段 1：基础依赖
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

WORKDIR /code

# 安装系统依赖
# build-essential: 编译 C 扩展（部分 pip 包需要）
# git: FlagEmbedding 安装时可能需要
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# 先复制 requirements.txt 单独安装，利用 Docker layer cache
# 只要 requirements.txt 不变，这一层就不会重建
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# 阶段 2：预下载模型
# ---------------------------------------------------------------------------
# 在构建阶段下载模型，模型会被打包进镜像
# 这样容器启动时不需要再下载，实现"开箱即用"
FROM base AS models

# 预下载 Embedding 模型 (BAAI/bge-m3)
# SentenceTransformer 会自动下载到 ~/.cache/huggingface/hub/
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
print('Downloading bge-m3...'); \
model = SentenceTransformer('BAAI/bge-m3'); \
print('bge-m3 downloaded OK')"

# 预下载 Reranker 模型 (BAAI/bge-reranker-v2-m3)
# FlagReranker 同样使用 HuggingFace 缓存
RUN python -c "\
from FlagEmbedding import FlagReranker; \
print('Downloading bge-reranker-v2-m3...'); \
model = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True); \
print('bge-reranker-v2-m3 downloaded OK')"

# ---------------------------------------------------------------------------
# 阶段 3：最终镜像
# ---------------------------------------------------------------------------
FROM models AS final

WORKDIR /code

# 复制应用代码
COPY . .

# 创建数据目录（用于持久化 BM25 索引等）
RUN mkdir -p /code/data

# 暴露端口
# 8000: FastAPI 后端
# 8501: Streamlit 前端（由 docker-compose 单独管理）
EXPOSE 8000

# 启动 FastAPI 后端
# --host 0.0.0.0: 允许容器外部访问
# --reload: 开发模式，代码变更自动重启（生产环境应去掉）
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
