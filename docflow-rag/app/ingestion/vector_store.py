"""
Embedding 服务与向量存储模块。

负责：
1. 将文本转换为向量（本地 bge-m3 或远程智谱 API）
2. 管理 Qdrant 向量数据库的 collection 生命周期
3. 执行向量的写入与相似度检索
"""

from typing import List, Dict, Optional, Union
from uuid import uuid4
import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)


# bge-m3 模型的向量输出维度
# 这是模型架构决定的固定值，与输入文本无关
BGE_M3_DIMENSION = 1024


class EmbeddingService:
    """
    本地 Embedding 服务（单例）。

    将文本转换为稠密向量，供后续向量检索使用。
    使用 BAAI/bge-m3 模型，输出 1024 维向量。

    为什么用单例模式？
    ------------------
    SentenceTransformer 加载模型是一个昂贵操作：
    - 首次加载需要从磁盘/网络读取几百 MB 的模型权重
    - 会占用大量 GPU/CPU 内存
    如果每次调用都 new 一个实例，会导致：
    1. 重复加载浪费时间（几秒到几十秒）
    2. 内存中存在多份模型副本，可能 OOM
    单例保证整个应用生命周期内只加载一次模型。
    """

    _instance: Optional["EmbeddingService"] = None

    def __new__(cls) -> "EmbeddingService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            settings = get_settings()
            from sentence_transformers import SentenceTransformer
            cls._instance.model = SentenceTransformer(settings.EMBED_MODEL)
        return cls._instance

    def encode(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        将文本列表编码为向量列表。

        Args:
            texts: 待编码的文本列表
            is_query: True 时加 "query: " 前缀，False 时加 "passage: " 前缀

        Returns:
            与输入等长的向量列表，每个向量为 1024 维 float 列表
        """
        prefix = "query: " if is_query else "passage: "
        prefixed_texts = [prefix + text for text in texts]
        embeddings = self.model.encode(prefixed_texts, normalize_embeddings=True)
        return embeddings.tolist()


class RemoteEmbeddingService:
    """
    远程 Embedding 服务（智谱 API）。

    通过智谱 OpenAI 兼容接口调用 embedding-3 模型，
    将文本转换为向量。无需本地下载模型，节省磁盘和内存。

    优点：
    - 无需下载 ~2GB 模型权重
    - 无需安装 PyTorch / sentence-transformers
    - 启动速度快（无模型加载）

    缺点：
    - 需要联网
    - 每次调用有网络延迟（~100-200ms）
    - 文档文本会发送到智谱服务器
    """

    def __init__(self):
        from openai import OpenAI
        settings = get_settings()
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )
        self.model = settings.ZHIPU_EMBED_MODEL
        logger.info(f"RemoteEmbeddingService 初始化完成，模型: {self.model}")

    def encode(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        通过智谱 API 将文本列表编码为向量列表。

        Args:
            texts: 待编码的文本列表
            is_query: 保留参数以兼容接口，远程 API 不区分 query/passage

        Returns:
            与输入等长的向量列表，每个向量为 1024 维 float 列表
        """
        # 智谱 embedding API 支持批量调用，最多 25 条/次
        # 分批处理以支持任意数量的文本
        all_embeddings = []
        batch_size = 25
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=BGE_M3_DIMENSION,  # 指定 1024 维，兼容现有 Qdrant collection
            )
            for item in response.data:
                all_embeddings.append(item.embedding)

        return all_embeddings


def get_embedder() -> Union[EmbeddingService, RemoteEmbeddingService]:
    """
    根据配置返回对应的 Embedding 服务实例。

    EMBED_MODE=local  → 本地 bge-m3（需下载 ~2GB 模型）
    EMBED_MODE=remote → 智谱 API（需联网，无需下载）
    """
    settings = get_settings()
    if settings.EMBED_MODE == "local":
        logger.info("使用本地 Embedding 模型")
        return EmbeddingService()
    else:
        logger.info("使用远程 Embedding API")
        return RemoteEmbeddingService()


class QdrantStore:
    """
    Qdrant 向量存储管理器。

    封装 Qdrant 的 collection 管理、数据写入和向量检索操作。
    每条记录（point）由三部分组成：
    - id：唯一标识（我们使用 UUID）
    - vector：稠密向量（1024 维）
    - payload：附着的业务数据，不参与向量计算，但可在检索后被读取或用于过滤
    """

    def __init__(self):
        """初始化 Qdrant 客户端，连接到配置指定的 Qdrant 实例。"""
        settings = get_settings()
        self.client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
        )
        self.collection_name = settings.COLLECTION_NAME

    def init_collection(self) -> None:
        """
        初始化 collection，如果不存在则创建。

        向量维度设为 1024，距离度量用余弦相似度。
        """
        collections = self.client.get_collections().collections
        existing_names = {c.name for c in collections}

        if self.collection_name not in existing_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=BGE_M3_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: List[Dict]) -> List[str]:
        """
        批量写入文档块到 Qdrant。

        Args:
            chunks: 文档块列表，每个元素需包含:
                - chunk_id: 唯一标识
                - text: 文本内容
                - metadata: 元数据字典

        Returns:
            写入成功的 chunk_id 列表
        """
        if not chunks:
            return []

        embedder = get_embedder()
        texts = [chunk["text"] for chunk in chunks]
        vectors = embedder.encode(texts, is_query=False)

        points = []
        for chunk, vector in zip(chunks, vectors):
            points.append(
                PointStruct(
                    id=chunk["chunk_id"],
                    vector=vector,
                    payload={
                        "text": chunk["text"],
                        "chunk_id": chunk["chunk_id"],
                        **chunk.get("metadata", {}),
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        return [chunk["chunk_id"] for chunk in chunks]

    def vector_search(
        self,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict]:
        """
        执行向量相似度检索。

        Args:
            query_vector: 查询向量（1024 维 float 列表）
            top_k: 返回最相似的前 K 条结果

        Returns:
            检索结果列表，每个元素包含:
            - chunk_id: 块唯一标识
            - text: 原始文本
            - score: 相似度分数（0~1，越大越相似）
            - 其他 payload 中的元数据字段
        """
        # qdrant-client >= 1.18 使用 query_points 替代 search
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        search_results = []
        for result in response.points:
            search_results.append({
                "chunk_id": result.payload.get("chunk_id"),
                "text": result.payload.get("text"),
                "score": result.score,
                **{
                    k: v
                    for k, v in result.payload.items()
                    if k not in ("text", "chunk_id")
                },
            })

        return search_results
