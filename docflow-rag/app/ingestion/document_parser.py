"""
文档解析与分块模块。

负责：
1. 解析多种格式的文档（PDF、DOCX、TXT、Markdown）为纯文本
2. 将长文本按滑动窗口策略切分为固定大小的块
3. 为每个块附加元数据并生成唯一 ID
"""

import uuid
from pathlib import Path
from typing import List, Dict, Optional

from app.core.config import get_settings


class DocumentParser:
    """
    文档解析器。

    根据文件后缀名自动选择对应的解析策略，
    将 PDF、DOCX、TXT、Markdown 文件统一转换为纯文本。
    对于 PDF/DOCX，会按页/段落解析并记录页码信息。
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf": "_parse_pdf",
        ".docx": "_parse_docx",
        ".txt": "_parse_txt",
        ".md": "_parse_md",
        ".markdown": "_parse_md",
    }

    def parse(self, file_path: str) -> List[Dict]:
        """
        解析文档，返回按页/段落组织的文本片段列表。

        Args:
            file_path: 文档的文件路径

        Returns:
            包含 text 和 page 信息的字典列表

        Raises:
            ValueError: 不支持的文件格式
            FileNotFoundError: 文件不存在
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式: {ext}，"
                f"支持的格式: {list(self.SUPPORTED_EXTENSIONS.keys())}"
            )

        method_name = self.SUPPORTED_EXTENSIONS[ext]
        method = getattr(self, method_name)
        return method(path)

    def _parse_pdf(self, path: Path) -> List[Dict]:
        """
        解析 PDF 文件，按页提取文本。

        优先使用 pdfplumber（支持更多 PDF 格式，包括表格、扫描件 OCR），
        回退到 pypdf（纯文本 PDF 更快）。

        Args:
            path: PDF 文件路径

        Returns:
            每页一个 dict，含 text 和 page 字段
        """
        pages = []

        # 优先用 pdfplumber（支持更好）
        try:
            import pdfplumber
            with pdfplumber.open(str(path)) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text and text.strip():
                        pages.append({
                            "text": text.strip(),
                            "page": i + 1,
                        })
            if pages:
                return pages
        except Exception:
            pass

        # 回退到 pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        "text": text.strip(),
                        "page": i + 1,
                    })
        except Exception:
            pass

        return pages

    def _parse_docx(self, path: Path) -> List[Dict]:
        """
        解析 DOCX 文件，按段落提取文本。

        使用 python-docx 读取 Word 文档，将连续段落合并为文本块。
        每 ~500 字符 作为一个逻辑"页"，方便后续分块和引用定位。

        Args:
            path: DOCX 文件路径

        Returns:
            文本块列表，含 text 和 page 字段
        """
        from docx import Document

        doc = Document(str(path))
        paragraphs = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)

        if not paragraphs:
            return []

        # 将段落合并为较大的文本块（每块约 2000 字符）
        # 避免每个短段落单独成块导致检索碎片化
        blocks = []
        current_block = []
        current_len = 0
        block_index = 1

        for para in paragraphs:
            current_block.append(para)
            current_len += len(para)

            # 每 2000 字符左右切一块
            if current_len >= 2000:
                blocks.append({
                    "text": "\n\n".join(current_block),
                    "page": block_index,
                })
                current_block = []
                current_len = 0
                block_index += 1

        # 剩余段落作为最后一块
        if current_block:
            blocks.append({
                "text": "\n\n".join(current_block),
                "page": block_index,
            })

        return blocks

    def _parse_txt(self, path: Path) -> List[Dict]:
        """解析纯文本文件。"""
        text = path.read_text(encoding="utf-8")
        return [{"text": text.strip(), "page": 1}]

    def _parse_md(self, path: Path) -> List[Dict]:
        """解析 Markdown 文件。"""
        text = path.read_text(encoding="utf-8")
        return [{"text": text.strip(), "page": 1}]


class TextChunker:
    """
    文本分块器。

    采用滑动窗口策略将长文本切分为固定大小的块，
    相邻块之间有重叠区域以保证语义连贯性。
    """

    def __init__(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) 必须小于 "
                f"chunk_size ({self.chunk_size})"
            )

    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """
        将文本切分为多个块，每个块附带元数据。

        Args:
            text: 待切分的文本
            metadata: 要附加到每个块的基础元数据

        Returns:
            块列表，每个元素含 text 和 metadata
        """
        metadata = metadata or {}

        if len(text) <= self.chunk_size:
            return [{
                "text": text,
                "metadata": {**metadata, "chunk_index": 0},
            }]

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "metadata": {**metadata, "chunk_index": chunk_index},
                })
                chunk_index += 1

            start = end - self.chunk_overlap

        return chunks


class DocumentProcessor:
    """
    文档处理器（门面类）。

    整合 DocumentParser 和 TextChunker，提供一站式文档处理能力。
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        self.parser = DocumentParser()
        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def process_file(self, file_path: str) -> List[Dict]:
        """
        处理单个文档，返回带元数据和唯一 ID 的块列表。

        Args:
            file_path: 文档文件路径

        Returns:
            块列表，每个元素含 chunk_id、text、metadata
        """
        pages = self.parser.parse(file_path)
        source_name = Path(file_path).name

        all_chunks = []

        for page_data in pages:
            base_metadata = {
                "source": source_name,
                "page": page_data["page"],
            }

            chunks = self.chunker.chunk_text(
                text=page_data["text"],
                metadata=base_metadata,
            )
            all_chunks.extend(chunks)

        for chunk in all_chunks:
            chunk["chunk_id"] = str(uuid.uuid4())

        return all_chunks
