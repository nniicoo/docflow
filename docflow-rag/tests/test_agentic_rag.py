"""
Agentic RAG 单元测试

测试新模块的功能：
1. 记忆模块
2. 追踪模块
3. 路由模块
4. Agent 状态
"""

import pytest
import asyncio
from datetime import datetime


# 测试记忆模块
class TestMemoryModule:
    """记忆模块测试"""

    @pytest.fixture
    def memory_manager(self):
        """创建记忆管理器实例"""
        from app.memory.memory_manager import MemoryManager
        return MemoryManager(db_path="data/test_memory.db")

    @pytest.mark.asyncio
    async def test_session_memory(self, memory_manager):
        """测试会话记忆功能"""
        session_id = "test_session_1"
        user_id = "test_user_1"

        # 获取初始上下文
        context = await memory_manager.get_context(session_id, user_id)
        assert len(context['chat_history']) == 0

        # 更新记忆
        await memory_manager.update_memory(
            session_id=session_id,
            user_id=user_id,
            query="测试查询",
            answer="测试回答",
        )

        # 验证更新
        context = await memory_manager.get_context(session_id, user_id)
        assert len(context['chat_history']) == 2  # user + assistant

        # 清空会话
        await memory_manager.clear_session(session_id)
        context = await memory_manager.get_context(session_id, user_id)
        assert len(context['chat_history']) == 0

    @pytest.mark.asyncio
    async def test_long_term_memory(self, memory_manager):
        """测试长期记忆功能"""
        user_id = "test_user_2"

        # 获取用户上下文
        context = await memory_manager.get_context("session_1", user_id)
        assert 'long_term_context' in context

        # 获取用户统计
        stats = await memory_manager.get_user_stats(user_id)
        assert 'conversation_count' in stats


# 测试追踪模块
class TestTraceModule:
    """追踪模块测试"""

    @pytest.fixture
    def trace_manager(self):
        """创建追踪管理器实例"""
        from app.trace.trace_manager import TraceManager
        return TraceManager(enable_custom=True)

    @pytest.mark.asyncio
    async def test_trace_lifecycle(self, trace_manager):
        """测试追踪生命周期"""
        trace_id = "test_trace_1"

        # 开始追踪
        await trace_manager.start_trace(trace_id, {"query": "测试查询"})

        # 记录步骤
        await trace_manager.log_step(
            trace_id=trace_id,
            step_name="planner",
            input_data={"query": "测试查询"},
            output_data={"task_type": "qa"},
            duration_ms=100.0,
        )

        # 结束追踪
        await trace_manager.end_trace(trace_id, {"answer": "测试回答"})

        # 获取追踪信息
        trace = await trace_manager.get_trace(trace_id)
        assert trace is not None
        assert trace['status'] == 'success'
        assert len(trace['steps']) == 1

    @pytest.mark.asyncio
    async def test_trace_stats(self, trace_manager):
        """测试追踪统计"""
        # 创建多个追踪
        for i in range(3):
            trace_id = f"test_trace_{i}"
            await trace_manager.start_trace(trace_id, {"query": f"查询 {i}"})
            await trace_manager.end_trace(trace_id, {"answer": f"回答 {i}"})

        # 获取统计信息
        stats = await trace_manager.get_trace_stats()
        assert stats['total_traces'] >= 3
        assert stats['success_traces'] >= 3


# 测试路由模块
class TestRouterModule:
    """路由模块测试"""

    def test_get_all_task_types(self):
        """测试获取所有任务类型"""
        from app.agent.router import get_all_task_types

        task_types = get_all_task_types()
        assert len(task_types) == 6

        # 验证任务类型
        task_type_ids = [tt['id'] for tt in task_types]
        assert 'qa' in task_type_ids
        assert 'summary' in task_type_ids
        assert 'risk' in task_type_ids
        assert 'key_points' in task_type_ids
        assert 'interview' in task_type_ids
        assert 'learning' in task_type_ids

    def test_classify_query_intent(self):
        """测试查询意图分类"""
        from app.agent.router import classify_query_intent

        # 测试文档问答
        result = classify_query_intent("这个函数的作用是什么？")
        assert result['task_type'] == 'qa'

        # 测试文档总结
        result = classify_query_intent("请总结这篇文章的主要内容")
        assert result['task_type'] == 'summary'

        # 测试关键点提取
        result = classify_query_intent("提取这个文档的关键信息")
        assert result['task_type'] == 'key_points'

        # 测试面试题生成
        result = classify_query_intent("基于这个文档生成面试题")
        assert result['task_type'] == 'interview'

        # 测试学习路线生成
        result = classify_query_intent("给我一个学习这个技术的路线")
        assert result['task_type'] == 'learning'


# 测试 Agent 状态
class TestAgentState:
    """Agent 状态测试"""

    def test_create_initial_state(self):
        """测试创建初始状态"""
        from app.agent.state import create_initial_state

        state = create_initial_state(
            query="测试查询",
            session_id="session_1",
            user_id="user_1",
        )

        assert state['query'] == "测试查询"
        assert state['session_id'] == "session_1"
        assert state['user_id'] == "user_1"
        assert state['task_type'] == "qa"  # 默认值
        assert state['start_time'] is not None

    def test_retrieved_chunk_model(self):
        """测试 RetrievedChunk 模型"""
        from app.agent.state import RetrievedChunk

        chunk = RetrievedChunk(
            chunk_id="chunk_1",
            text="测试文本",
            source="test.pdf",
            page=1,
            rrf_score=0.9,
            bm25_score=0.8,
            vector_score=0.85,
        )

        assert chunk.chunk_id == "chunk_1"
        assert chunk.text == "测试文本"
        assert chunk.source == "test.pdf"
        assert chunk.page == 1
        assert chunk.rrf_score == 0.9

    def test_citation_model(self):
        """测试 Citation 模型"""
        from app.agent.state import Citation

        citation = Citation(
            chunk_id="chunk_1",
            source="test.pdf",
            text_snippet="测试文本片段...",
            page=1,
        )

        assert citation.chunk_id == "chunk_1"
        assert citation.source == "test.pdf"
        assert citation.page == 1


# 测试工具模块
class TestToolsModule:
    """工具模块测试"""

    def test_retrieval_tool_initialization(self):
        """测试检索工具初始化"""
        from app.tools.retrieval_tool import RetrievalTool

        tool = RetrievalTool()
        assert tool.hybrid_retriever is None
        assert tool.reranker is None

    def test_citation_tool(self):
        """测试引用工具"""
        from app.tools.citation_tool import CitationTool
        from app.agent.state import RetrievedChunk

        tool = CitationTool()

        # 创建测试数据
        chunks = [
            RetrievedChunk(
                chunk_id="chunk_1",
                text="测试文本 1",
                source="test.pdf",
                page=1,
                rrf_score=0.9,
                bm25_score=0.8,
                vector_score=0.85,
            ),
            RetrievedChunk(
                chunk_id="chunk_2",
                text="测试文本 2",
                source="test.pdf",
                page=2,
                rrf_score=0.8,
                bm25_score=0.7,
                vector_score=0.75,
            ),
        ]

        # 测试引用提取
        answer = "这是测试回答 [1] 和 [2]"
        citations = asyncio.run(tool.execute(answer, chunks))
        assert len(citations) == 2


# 运行测试
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
