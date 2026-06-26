"""
文档解析模块的单元测试。

覆盖三个核心类的基本功能：
1. DocumentParser - 文件解析
2. TextChunker - 文本分块
3. DocumentProcessor - 端到端处理
"""

import tempfile
import os
from pathlib import Path

import pytest

from app.ingestion.document_parser import DocumentParser, TextChunker, DocumentProcessor


# ============================================================
# DocumentParser 测试
# ============================================================

class TestDocumentParser:
    """DocumentParser 的功能测试。"""

    def test_parse_txt(self, tmp_path):
        """测试解析 TXT 文件。"""
        # 准备：创建一个临时 TXT 文件
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Hello World\n这是测试文本", encoding="utf-8")

        # 执行：解析文件
        parser = DocumentParser()
        result = parser.parse(str(txt_file))

        # 验证：TXT 文件应返回单个元素，page 为 1
        assert len(result) == 1
        assert result[0]["page"] == 1
        assert "Hello World" in result[0]["text"]
        assert "测试文本" in result[0]["text"]

    def test_parse_markdown(self, tmp_path):
        """测试解析 Markdown 文件。"""
        # 准备：创建一个临时 Markdown 文件
        md_content = "# 标题\n\n这是一段 **Markdown** 文本。\n\n## 子标题\n\n- 列表项1\n- 列表项2"
        md_file = tmp_path / "test.md"
        md_file.write_text(md_content, encoding="utf-8")

        # 执行
        parser = DocumentParser()
        result = parser.parse(str(md_file))

        # 验证：应保留原始 Markdown 格式
        assert len(result) == 1
        assert result[0]["page"] == 1
        assert "# 标题" in result[0]["text"]
        assert "**Markdown**" in result[0]["text"]

    def test_unsupported_format(self, tmp_path):
        """测试不支持的文件格式应抛出 ValueError。"""
        # 准备：创建一个 .xyz 文件
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("content", encoding="utf-8")

        # 验证：应抛出 ValueError
        parser = DocumentParser()
        with pytest.raises(ValueError, match="不支持的文件格式"):
            parser.parse(str(bad_file))

    def test_file_not_found(self):
        """测试文件不存在时应抛出 FileNotFoundError。"""
        parser = DocumentParser()
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/file.txt")


# ============================================================
# TextChunker 测试
# ============================================================

class TestTextChunker:
    """TextChunker 的功能测试。"""

    def test_short_text_no_split(self):
        """短文本不应被切分。"""
        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        text = "这是一段短文本"
        result = chunker.chunk_text(text)

        # 短于 chunk_size 的文本应原样返回
        assert len(result) == 1
        assert result[0]["text"] == text
        assert result[0]["metadata"]["chunk_index"] == 0

    def test_long_text_split(self):
        """长文本应被切分为多个块。"""
        chunker = TextChunker(chunk_size=10, chunk_overlap=3)
        # 创建一个长度为 25 的文本
        text = "abcdefghijklmnopqrstuvwxy"
        result = chunker.chunk_text(text)

        # 应产生多个块
        assert len(result) > 1

        # 每个块长度不超过 chunk_size
        for chunk in result:
            assert len(chunk["text"]) <= 10

    def test_chunk_metadata(self):
        """每个块应包含正确的 metadata。"""
        chunker = TextChunker(chunk_size=10, chunk_overlap=2)
        text = "a" * 25  # 25 个字符
        metadata = {"source": "test.txt", "page": 1}
        result = chunker.chunk_text(text, metadata=metadata)

        for i, chunk in enumerate(result):
            # 验证元数据完整性
            assert chunk["metadata"]["source"] == "test.txt"
            assert chunk["metadata"]["page"] == 1
            assert chunk["metadata"]["chunk_index"] == i

    def test_overlap_preserves_continuity(self):
        """重叠区域应保证相邻块之间的文本连续性。"""
        chunker = TextChunker(chunk_size=10, chunk_overlap=3)
        # 使用可识别的文本便于验证重叠
        text = "0123456789ABCDEFGHIJ"
        result = chunker.chunk_text(text)

        # 验证相邻块之间有重叠
        if len(result) >= 2:
            first_chunk = result[0]["text"]
            second_chunk = result[1]["text"]

            # 第一个块的末尾应与第二个块的开头有重叠
            overlap_text = first_chunk[-3:]  # 取第一个块末尾的重叠部分
            assert second_chunk.startswith(overlap_text)

    def test_invalid_overlap(self):
        """overlap >= chunk_size 应抛出 ValueError。"""
        with pytest.raises(ValueError, match="chunk_overlap"):
            TextChunker(chunk_size=10, chunk_overlap=10)

        with pytest.raises(ValueError, match="chunk_overlap"):
            TextChunker(chunk_size=10, chunk_overlap=15)


# ============================================================
# DocumentProcessor 测试
# ============================================================

class TestDocumentProcessor:
    """DocumentProcessor 的端到端测试。"""

    def test_process_txt_file(self, tmp_path):
        """测试完整处理一个 TXT 文件。"""
        # 准备：创建较长的文本以触发分块
        long_text = "这是测试句子。" * 100  # 约 700 字符
        txt_file = tmp_path / "long_doc.txt"
        txt_file.write_text(long_text, encoding="utf-8")

        # 执行：使用小块大小以确保分块
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        chunks = processor.process_file(str(txt_file))

        # 验证：应产生多个块
        assert len(chunks) > 1

        # 验证每个块的结构完整性
        for chunk in chunks:
            # 必须包含这三个顶层字段
            assert "chunk_id" in chunk
            assert "text" in chunk
            assert "metadata" in chunk

            # chunk_id 必须是有效的 UUID 格式
            assert len(chunk["chunk_id"]) == 36  # UUID4 格式：8-4-4-4-12
            assert chunk["chunk_id"].count("-") == 4

            # metadata 必须包含必需字段
            assert chunk["metadata"]["source"] == "long_doc.txt"
            assert chunk["metadata"]["page"] == 1
            assert "chunk_index" in chunk["metadata"]

    def test_chunk_ids_are_unique(self, tmp_path):
        """所有 chunk_id 应该全局唯一。"""
        txt_file = tmp_path / "unique_test.txt"
        txt_file.write_text("abcde" * 200, encoding="utf-8")

        processor = DocumentProcessor(chunk_size=50, chunk_overlap=10)
        chunks = processor.process_file(str(txt_file))

        # 收集所有 chunk_id，检查是否有重复
        chunk_ids = [c["chunk_id"] for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "存在重复的 chunk_id"

    def test_process_markdown(self, tmp_path):
        """测试处理 Markdown 文件。"""
        md_content = "# 文档标题\n\n" + "段落内容。" * 50
        md_file = tmp_path / "test.md"
        md_file.write_text(md_content, encoding="utf-8")

        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        chunks = processor.process_file(str(md_file))

        # 验证来源标记为 .md 文件
        assert len(chunks) > 0
        assert all(c["metadata"]["source"] == "test.md" for c in chunks)
