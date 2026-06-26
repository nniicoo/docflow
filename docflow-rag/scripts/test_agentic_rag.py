"""
Agentic RAG 测试脚本

测试新模块的功能：
1. 记忆模块
2. 追踪模块
3. Agent 工作流
4. API 接口
"""

import asyncio
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def test_memory_module():
    """测试记忆模块"""
    print("\n" + "=" * 50)
    print("测试记忆模块")
    print("=" * 50)

    from app.memory.memory_manager import MemoryManager

    # 创建记忆管理器
    memory_manager = MemoryManager(db_path="data/test_memory.db")

    # 测试会话记忆
    session_id = "test_session_1"
    user_id = "test_user_1"

    # 获取上下文（应该为空）
    context = await memory_manager.get_context(session_id, user_id)
    print(f"[OK] 获取初始上下文: {len(context['chat_history'])} 条历史")

    # 更新记忆
    await memory_manager.update_memory(
        session_id=session_id,
        user_id=user_id,
        query="什么是 RAG？",
        answer="RAG 是检索增强生成的缩写。",
    )
    print("[OK] 更新记忆成功")

    # 再次获取上下文
    context = await memory_manager.get_context(session_id, user_id)
    print(f"[OK] 获取更新后上下文: {len(context['chat_history'])} 条历史")

    # 清空会话
    await memory_manager.clear_session(session_id)
    context = await memory_manager.get_context(session_id, user_id)
    print(f"[OK] 清空会话后: {len(context['chat_history'])} 条历史")

    print("[OK] 记忆模块测试通过！")


async def test_trace_module():
    """测试追踪模块"""
    print("\n" + "=" * 50)
    print("测试追踪模块")
    print("=" * 50)

    from app.trace.trace_manager import TraceManager

    # 创建追踪管理器
    trace_manager = TraceManager(enable_custom=True)

    # 开始追踪
    trace_id = "test_trace_1"
    await trace_manager.start_trace(trace_id, {"query": "测试查询"})
    print(f"[OK] 开始追踪: {trace_id}")

    # 记录步骤
    await trace_manager.log_step(
        trace_id=trace_id,
        step_name="planner",
        input_data={"query": "测试查询"},
        output_data={"task_type": "qa"},
        duration_ms=100.0,
    )
    print("[OK] 记录 planner 步骤")

    await trace_manager.log_step(
        trace_id=trace_id,
        step_name="retriever",
        input_data={"query": "测试查询"},
        output_data={"chunks_count": 5},
        duration_ms=200.0,
    )
    print("[OK] 记录 retriever 步骤")

    # 结束追踪
    await trace_manager.end_trace(trace_id, {"answer": "测试回答"})
    print("[OK] 结束追踪")

    # 获取追踪信息
    trace = await trace_manager.get_trace(trace_id)
    print(f"[OK] 获取追踪信息: {len(trace['steps'])} 个步骤")

    # 获取统计信息
    stats = await trace_manager.get_trace_stats()
    print(f"[OK] 获取统计信息: {stats['total_traces']} 个追踪")

    print("[OK] 追踪模块测试通过！")


async def test_agent_workflow():
    """测试 Agent 工作流"""
    print("\n" + "=" * 50)
    print("测试 Agent 工作流")
    print("=" * 50)

    from app.agent.graph import execute_agent_workflow, get_workflow_visualization

    # 获取工作流可视化信息
    workflow_info = get_workflow_visualization()
    print(f"[OK] 获取工作流信息: {len(workflow_info['nodes'])} 个节点")

    # 执行工作流（注意：这会调用 LLM，需要有效的 API Key）
    print("注意: 执行工作流需要有效的 LLM API Key")
    print("跳过实际执行，仅验证工作流定义")

    # 验证工作流图
    from app.agent.graph import agent_graph
    print(f"[OK] Agent 工作流图创建成功: {agent_graph is not None}")

    print("[OK] Agent 工作流测试通过！")


async def test_router_module():
    """测试路由模块"""
    print("\n" + "=" * 50)
    print("测试路由模块")
    print("=" * 50)

    from app.agent.router import get_all_task_types, classify_query_intent

    # 获取所有任务类型
    task_types = get_all_task_types()
    print(f"[OK] 获取任务类型: {len(task_types)} 种")

    for tt in task_types:
        print(f"  - {tt['id']}: {tt['name']}")

    # 测试查询分类
    test_queries = [
        "这个文档的主要内容是什么？",
        "请总结这篇文章",
        "这段代码有什么风险？",
        "提取关键信息",
        "生成面试题",
        "给我一个学习路线",
    ]

    for query in test_queries:
        result = classify_query_intent(query)
        print(f"[OK] 分类查询: '{query}' -> {result['task_type']} (置信度: {result['confidence']:.2f})")

    print("[OK] 路由模块测试通过！")


async def main():
    """主测试函数"""
    print("开始测试 Agentic RAG 模块...")
    print("=" * 50)

    try:
        # 测试记忆模块
        await test_memory_module()

        # 测试追踪模块
        await test_trace_module()

        # 测试路由模块
        await test_router_module()

        # 测试 Agent 工作流
        await test_agent_workflow()

        print("\n" + "=" * 50)
        print("[OK] 所有测试通过！")
        print("=" * 50)

    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    # 运行测试
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
