"""
知识库批量索引脚本

将 data/ 目录下的知识库文档批量索引到 Qdrant + BM25。

使用方法：
    cd docflow-rag
    python scripts/ingest_knowledge_base.py

前提条件：
    - Qdrant 已启动（docker run -d -p 6333:6333 qdrant/qdrant:latest）
    - .env 已配置 API Key
"""

import os
import sys

# 确保从项目根目录导入
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


def main():
    from app.core.config import get_settings
    from app.ingestion.document_parser import DocumentProcessor
    from app.ingestion.vector_store import get_embedder, QdrantStore
    from app.retrieval.bm25_retriever import BM25Retriever

    settings = get_settings()

    # 知识库文件列表
    knowledge_files = [
        "data/rag_knowledge.md",
        "data/job_seeking_knowledge.md",
    ]

    print("=" * 50)
    print("DocFlow 知识库批量索引")
    print("=" * 50)
    print(f"Embedding: {settings.EMBED_MODE}")
    print(f"Qdrant: {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
    print()

    # 初始化组件
    print("[1/4] 初始化组件...")
    embedder = get_embedder()
    qdrant = QdrantStore()
    qdrant.init_collection()
    processor = DocumentProcessor()
    bm25 = BM25Retriever()
    all_chunks = []

    # 处理每个文件
    total_chunks = 0
    for filepath in knowledge_files:
        full_path = os.path.join(project_root, filepath)
        if not os.path.exists(full_path):
            print(f"  SKIP {filepath} (not found)")
            continue

        print(f"\n[2/4] 处理 {filepath}...")
        try:
            chunks = processor.process_file(full_path)
            print(f"  -> {len(chunks)} chunks")
            all_chunks.extend(chunks)
            total_chunks += len(chunks)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

    if not all_chunks:
        print("\nNo chunks to index. Exiting.")
        return

    # 写入 Qdrant
    print(f"\n[3/4] 写入 Qdrant ({total_chunks} chunks)...")
    qdrant.upsert_chunks(all_chunks)
    print("  Done.")

    # 构建 BM25 索引
    print(f"\n[4/4] 构建 BM25 索引...")
    bm25.build_index(all_chunks)
    bm25_path = os.path.join(project_root, "data", "bm25_index.pkl")
    bm25.save_index(bm25_path)
    print(f"  Saved to {bm25_path}")

    print()
    print("=" * 50)
    print(f"Done! Indexed {total_chunks} chunks from {len(knowledge_files)} files.")
    print("=" * 50)


if __name__ == "__main__":
    main()
