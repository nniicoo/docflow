"""
性能测试脚本

测试 Agentic RAG 系统的性能：
1. 记忆模块性能
2. 追踪模块性能
3. 路由模块性能
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import time
import asyncio
import statistics
from typing import List


async def test_memory_performance():
    """测试记忆模块性能"""
    print("\n" + "=" * 50)
    print("测试记忆模块性能")
    print("=" * 50)

    from app.memory.memory_manager import MemoryManager

    memory_manager = MemoryManager(db_path="data/perf_test_memory.db")

    # 测试会话记忆写入性能
    session_id = "perf_session_1"
    user_id = "perf_user_1"
    num_operations = 100

    # 写入测试
    write_times = []
    for i in range(num_operations):
        start_time = time.time()
        await memory_manager.update_memory(
            session_id=session_id,
            user_id=user_id,
            query=f"测试查询 {i}",
            answer=f"测试回答 {i}",
        )
        write_times.append(time.time() - start_time)

    # 读取测试
    read_times = []
    for i in range(num_operations):
        start_time = time.time()
        await memory_manager.get_context(session_id, user_id)
        read_times.append(time.time() - start_time)

    # 统计结果
    print(f"写入操作 {num_operations} 次:")
    print(f"  平均耗时: {statistics.mean(write_times)*1000:.2f} ms")
    print(f"  最小耗时: {min(write_times)*1000:.2f} ms")
    print(f"  最大耗时: {max(write_times)*1000:.2f} ms")
    print(f"  标准差: {statistics.stdev(write_times)*1000:.2f} ms")

    print(f"\n读取操作 {num_operations} 次:")
    print(f"  平均耗时: {statistics.mean(read_times)*1000:.2f} ms")
    print(f"  最小耗时: {min(read_times)*1000:.2f} ms")
    print(f"  最大耗时: {max(read_times)*1000:.2f} ms")
    print(f"  标准差: {statistics.stdev(read_times)*1000:.2f} ms")

    # 清理
    await memory_manager.clear_session(session_id)

    return {
        "write_avg_ms": statistics.mean(write_times) * 1000,
        "read_avg_ms": statistics.mean(read_times) * 1000,
    }


async def test_trace_performance():
    """测试追踪模块性能"""
    print("\n" + "=" * 50)
    print("测试追踪模块性能")
    print("=" * 50)

    from app.trace.trace_manager import TraceManager

    trace_manager = TraceManager(enable_custom=True)

    num_traces = 50
    steps_per_trace = 5

    # 测试追踪创建性能
    create_times = []
    for i in range(num_traces):
        trace_id = f"perf_trace_{i}"
        start_time = time.time()
        await trace_manager.start_trace(trace_id, {"query": f"测试查询 {i}"})
        create_times.append(time.time() - start_time)

    # 测试步骤记录性能
    step_times = []
    for i in range(num_traces):
        trace_id = f"perf_trace_{i}"
        for j in range(steps_per_trace):
            start_time = time.time()
            await trace_manager.log_step(
                trace_id=trace_id,
                step_name=f"step_{j}",
                input_data={"input": f"输入 {j}"},
                output_data={"output": f"输出 {j}"},
                duration_ms=100.0,
            )
            step_times.append(time.time() - start_time)

    # 测试追踪结束性能
    end_times = []
    for i in range(num_traces):
        trace_id = f"perf_trace_{i}"
        start_time = time.time()
        await trace_manager.end_trace(trace_id, {"answer": f"回答 {i}"})
        end_times.append(time.time() - start_time)

    # 统计结果
    print(f"创建追踪 {num_traces} 次:")
    print(f"  平均耗时: {statistics.mean(create_times)*1000:.2f} ms")
    print(f"  最小耗时: {min(create_times)*1000:.2f} ms")
    print(f"  最大耗时: {max(create_times)*1000:.2f} ms")

    print(f"\n记录步骤 {num_traces * steps_per_trace} 次:")
    print(f"  平均耗时: {statistics.mean(step_times)*1000:.2f} ms")
    print(f"  最小耗时: {min(step_times)*1000:.2f} ms")
    print(f"  最大耗时: {max(step_times)*1000:.2f} ms")

    print(f"\n结束追踪 {num_traces} 次:")
    print(f"  平均耗时: {statistics.mean(end_times)*1000:.2f} ms")
    print(f"  最小耗时: {min(end_times)*1000:.2f} ms")
    print(f"  最大耗时: {max(end_times)*1000:.2f} ms")

    # 测试统计查询性能
    start_time = time.time()
    stats = await trace_manager.get_trace_stats()
    stats_time = time.time() - start_time

    print(f"\n获取统计信息:")
    print(f"  耗时: {stats_time*1000:.2f} ms")
    print(f"  总追踪数: {stats['total_traces']}")

    return {
        "create_avg_ms": statistics.mean(create_times) * 1000,
        "step_avg_ms": statistics.mean(step_times) * 1000,
        "end_avg_ms": statistics.mean(end_times) * 1000,
    }


async def test_router_performance():
    """测试路由模块性能"""
    print("\n" + "=" * 50)
    print("测试路由模块性能")
    print("=" * 50)

    from app.agent.router import classify_query_intent

    test_queries = [
        "这个函数的作用是什么？",
        "请总结这篇文章的主要内容",
        "这段代码有什么风险？",
        "提取这个文档的关键信息",
        "基于这个文档生成面试题",
        "给我一个学习这个技术的路线",
        "这个文档的主要内容是什么？",
        "请总结这篇文章",
        "分析一下这个方案的问题",
        "列出这个方案的核心要点",
    ]

    num_iterations = 100

    # 测试路由性能
    route_times = []
    for _ in range(num_iterations):
        for query in test_queries:
            start_time = time.time()
            classify_query_intent(query)
            route_times.append(time.time() - start_time)

    # 统计结果
    print(f"路由分类 {len(route_times)} 次:")
    print(f"  平均耗时: {statistics.mean(route_times)*1000:.2f} ms")
    print(f"  最小耗时: {min(route_times)*1000:.2f} ms")
    print(f"  最大耗时: {max(route_times)*1000:.2f} ms")
    print(f"  标准差: {statistics.stdev(route_times)*1000:.2f} ms")

    return {
        "route_avg_ms": statistics.mean(route_times) * 1000,
    }


async def main():
    """主测试函数"""
    print("开始性能测试...")
    print("=" * 50)

    try:
        # 测试记忆模块性能
        memory_results = await test_memory_performance()

        # 测试追踪模块性能
        trace_results = await test_trace_performance()

        # 测试路由模块性能
        router_results = await test_router_performance()

        # 汇总结果
        print("\n" + "=" * 50)
        print("性能测试汇总")
        print("=" * 50)
        print(f"记忆模块 - 写入平均: {memory_results['write_avg_ms']:.2f} ms")
        print(f"记忆模块 - 读取平均: {memory_results['read_avg_ms']:.2f} ms")
        print(f"追踪模块 - 创建平均: {trace_results['create_avg_ms']:.2f} ms")
        print(f"追踪模块 - 步骤平均: {trace_results['step_avg_ms']:.2f} ms")
        print(f"追踪模块 - 结束平均: {trace_results['end_avg_ms']:.2f} ms")
        print(f"路由模块 - 分类平均: {router_results['route_avg_ms']:.2f} ms")

        # 保存结果
        import json
        results = {
            "memory": memory_results,
            "trace": trace_results,
            "router": router_results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open("performance_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"\n结果已保存到: performance_results.json")
        print("=" * 50)

    except Exception as e:
        print(f"\n性能测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
