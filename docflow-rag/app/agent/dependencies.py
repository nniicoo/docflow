"""
Agent 依赖注入模块

提供 Agent 节点所需的依赖组件，包括：
- 检索工具
- LLM 客户端
- 记忆管理器
- 追踪管理器
"""

from typing import Optional
from app.tools.retrieval_tool import RetrievalTool
from app.tools.summarization_tool import SummarizationTool
from app.tools.citation_tool import CitationTool
from app.tools.evaluation_tool import EvaluationTool
from app.memory.memory_manager import MemoryManager
from app.trace.trace_manager import TraceManager


class OpenAILLMAdapter:
    """
    AsyncOpenAI 客户端适配器。

    将 openai.AsyncOpenAI 的 chat.completions.create 接口
    适配为 LangChain 风格的 ainvoke 接口，供 SummarizationTool / EvaluationTool 使用。
    """

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    async def ainvoke(self, messages: list):
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,
            max_tokens=2000,
        )

        class _Result:
            def __init__(self, content):
                self.content = content

        return _Result(response.choices[0].message.content)


class AgentDependencies:
    """
    Agent 依赖容器

    管理 Agent 节点所需的所有依赖组件。
    """

    def __init__(self):
        """初始化依赖容器"""
        self.retrieval_tool: Optional[RetrievalTool] = None
        self.summarization_tool: Optional[SummarizationTool] = None
        self.citation_tool: Optional[CitationTool] = None
        self.evaluation_tool: Optional[EvaluationTool] = None
        self.memory_manager: Optional[MemoryManager] = None
        self.trace_manager: Optional[TraceManager] = None
        self._initialized = False

    def initialize(
        self,
        hybrid_retriever=None,
        reranker=None,
        llm=None,
        db_path: str = "data/memory.db",
    ):
        """
        初始化所有依赖

        Args:
            hybrid_retriever: 混合检索器实例
            reranker: 重排序器实例（可选）
            llm: AsyncOpenAI 客户端实例（可选）
            db_path: SQLite 数据库路径
        """
        # 初始化检索工具
        self.retrieval_tool = RetrievalTool(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
        )

        # 将 AsyncOpenAI 客户端适配为 LangChain 风格接口
        adapted_llm = None
        if llm is not None:
            from app.core.config import get_settings
            settings = get_settings()
            adapted_llm = OpenAILLMAdapter(llm, settings.OPENAI_MODEL_NAME)

        # 初始化总结工具
        self.summarization_tool = SummarizationTool(llm=adapted_llm)

        # 初始化引用工具
        self.citation_tool = CitationTool()

        # 初始化评估工具
        self.evaluation_tool = EvaluationTool(llm=adapted_llm)

        # 初始化记忆管理器
        self.memory_manager = MemoryManager(db_path=db_path)

        # 初始化追踪管理器
        self.trace_manager = TraceManager(enable_custom=True)

        self._initialized = True

    def is_initialized(self) -> bool:
        """检查是否已初始化"""
        return self._initialized

    def get_retrieval_tool(self) -> RetrievalTool:
        """获取检索工具"""
        if not self.retrieval_tool:
            raise RuntimeError("检索工具未初始化")
        return self.retrieval_tool

    def get_summarization_tool(self) -> SummarizationTool:
        """获取总结工具"""
        if not self.summarization_tool:
            raise RuntimeError("总结工具未初始化")
        return self.summarization_tool

    def get_citation_tool(self) -> CitationTool:
        """获取引用工具"""
        if not self.citation_tool:
            raise RuntimeError("引用工具未初始化")
        return self.citation_tool

    def get_evaluation_tool(self) -> EvaluationTool:
        """获取评估工具"""
        if not self.evaluation_tool:
            raise RuntimeError("评估工具未初始化")
        return self.evaluation_tool

    def get_memory_manager(self) -> MemoryManager:
        """获取记忆管理器"""
        if not self.memory_manager:
            raise RuntimeError("记忆管理器未初始化")
        return self.memory_manager

    def get_trace_manager(self) -> TraceManager:
        """获取追踪管理器"""
        if not self.trace_manager:
            raise RuntimeError("追踪管理器未初始化")
        return self.trace_manager


# 全局依赖容器实例
_agent_dependencies: Optional[AgentDependencies] = None


def get_agent_dependencies() -> AgentDependencies:
    """
    获取全局依赖容器

    Returns:
        AgentDependencies: 依赖容器实例
    """
    global _agent_dependencies
    if _agent_dependencies is None:
        _agent_dependencies = AgentDependencies()
    return _agent_dependencies


def initialize_agent_dependencies(
    hybrid_retriever=None,
    reranker=None,
    llm=None,
    db_path: str = "data/memory.db",
):
    """
    初始化全局依赖容器

    Args:
        hybrid_retriever: 混合检索器实例
        reranker: 重排序器实例（可选）
        llm: LLM 客户端实例（可选）
        db_path: SQLite 数据库路径
    """
    global _agent_dependencies
    _agent_dependencies = AgentDependencies()
    _agent_dependencies.initialize(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        llm=llm,
        db_path=db_path,
    )
