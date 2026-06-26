"""
文档上传与索引接口。

POST /api/ingest/upload
- 接收文件上传
- 解析 → 分块 → 向量写入 Qdrant + 更新 BM25 索引
"""

import os
import tempfile
import logging
from typing import Dict

from fastapi import APIRouter, UploadFile, File, Request, HTTPException

from app.ingestion.document_parser import DocumentProcessor
from app.core.config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/ingest", tags=["ingest"])

# 支持的文件格式（与 DocumentParser.SUPPORTED_EXTENSIONS 保持一致）
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@router.post("/upload")
async def upload_and_ingest(
    request: Request,
    file: UploadFile = File(...),
) -> Dict:
    """
    上传文件并建立索引。

    完整流程：
    1. 校验文件格式
    2. 将上传文件保存到临时目录
    3. DocumentProcessor 解析 + 分块
    4. QdrantStore 写入向量索引
    5. 重建 BM25 索引（包含所有已入库的 chunks）
    6. 清理临时文件

    Returns:
        {"status": "success", "chunks_indexed": int, "file_name": str}
    """
    # -----------------------------------------------------------------
    # 第一步：校验文件格式
    # -----------------------------------------------------------------
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {ext}，支持: {list(ALLOWED_EXTENSIONS)}",
        )

    # -----------------------------------------------------------------
    # 第二步：保存上传文件到临时目录
    # -----------------------------------------------------------------
    # UploadFile 是一个流式对象，需要先落盘才能被 DocumentProcessor 处理
    # 使用 NamedTemporaryFile 保证文件名唯一，且关闭后可被删除
    tmp_path = None
    try:
        # 创建临时文件，suffix 保留原始后缀名（DocumentParser 按后缀选解析器）
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=ext
        ) as tmp:
            # 读取上传文件的全部内容并写入临时文件
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        logger.info(f"文件已保存到临时路径: {tmp_path}，开始处理...")

        # -----------------------------------------------------------------
        # 第三步：解析 + 分块
        # -----------------------------------------------------------------
        processor = DocumentProcessor()
        chunks = processor.process_file(tmp_path)
        logger.info(f"文档解析完成，共 {len(chunks)} 个块")

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="文档解析结果为空，请检查文件内容",
            )

        # -----------------------------------------------------------------
        # 第四步：写入 Qdrant 向量索引
        # -----------------------------------------------------------------
        # 从 app.state 获取单例（main.py 启动时初始化）
        qdrant_store = request.app.state.qdrant_store
        qdrant_store.upsert_chunks(chunks)
        logger.info(f"向量索引写入完成，共 {len(chunks)} 条")

        # -----------------------------------------------------------------
        # 第五步：更新 BM25 索引
        # -----------------------------------------------------------------
        # 将新 chunks 追加到全局 chunk 列表，然后重建 BM25 索引
        # 注意：这里采用"全量重建"策略，简单可靠
        # 如果文档量很大，应改为增量更新（需要自建倒排索引）
        all_chunks = request.app.state.all_chunks
        all_chunks.extend(chunks)

        bm25_retriever = request.app.state.bm25_retriever
        bm25_retriever.build_index(all_chunks)
        logger.info(f"BM25 索引重建完成，总块数: {len(all_chunks)}")

        # 持久化 BM25 索引到磁盘，下次启动可直接加载
        settings = get_settings()
        bm25_index_path = os.path.join("data", "bm25_index.pkl")
        bm25_retriever.save_index(bm25_index_path)

        return {
            "status": "success",
            "chunks_indexed": len(chunks),
            "file_name": file.filename,
        }

    except HTTPException:
        # HTTPException 直接抛出，不做包装
        raise
    except Exception as e:
        logger.exception("文档索引失败")
        raise HTTPException(
            status_code=500,
            detail=f"文档索引失败: {str(e)}",
        )
    finally:
        # -----------------------------------------------------------------
        # 第六步：清理临时文件
        # -----------------------------------------------------------------
        # 无论成功失败都删除临时文件，避免磁盘泄漏
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
