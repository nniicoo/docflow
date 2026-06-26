from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # --- LLM (GLM-4-Flash via OpenAI-compatible API) ---
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://open.bigmodel.cn/api/paas/v4"
    OPENAI_MODEL_NAME: str = "glm-4-flash"

    # --- Qdrant ---
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    COLLECTION_NAME: str = "docflow"

    # --- Embedding ---
    # EMBED_MODE: "local" = 本地 bge-m3 模型（需下载 ~2GB），"remote" = 智谱 API
    EMBED_MODE: str = "remote"
    EMBED_MODEL: str = "BAAI/bge-m3"                 # 仅 EMBED_MODE=local 时生效
    ZHIPU_EMBED_MODEL: str = "embedding-3"            # 仅 EMBED_MODE=remote 时生效

    # --- Reranker ---
    # 本地 reranker 需要下载 ~1GB 模型，设为 false 可跳过
    ENABLE_RERANKER: bool = False
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    # --- Chunking ---
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # --- Retrieval ---
    TOP_K_RETRIEVAL: int = 20
    TOP_K_RERANK: int = 5

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    """Cached singleton for app settings."""
    return Settings()
