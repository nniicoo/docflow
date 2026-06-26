"""
自定义追踪模块 - 基于内存的追踪实现

提供完整的 Agent 执行追踪功能，包括：
- 追踪开始/结束
- 步骤记录
- 追踪查询
- 追踪统计
"""

from typing import Dict, List, Optional, Any
from datetime import datetime
from app.agent.state import TraceStep


class CustomTrace:
    """
    自定义追踪实现

    使用内存存储追踪信息，支持：
    - 追踪生命周期管理
    - 步骤详细记录
    - 追踪查询和统计
    """

    def __init__(self):
        """初始化追踪存储"""
        self.traces: Dict[str, dict] = {}

    async def start(self, trace_id: str, input_data: dict):
        """
        开始追踪

        Args:
            trace_id: 追踪 ID
            input_data: 输入数据
        """
        self.traces[trace_id] = {
            "trace_id": trace_id,
            "input": input_data,
            "steps": [],
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "output": None,
            "status": "running",
            "error": None,
        }

    async def log_step(
        self,
        trace_id: str,
        step_name: str,
        input_data: dict,
        output_data: dict,
        duration_ms: float,
        status: str = "success",
        error: Optional[str] = None,
    ):
        """
        记录步骤

        Args:
            trace_id: 追踪 ID
            step_name: 步骤名称
            input_data: 输入数据
            output_data: 输出数据
            duration_ms: 耗时（毫秒）
            status: 状态（success/error）
            error: 错误信息（如果有）
        """
        if trace_id not in self.traces:
            print(f"警告: 追踪 {trace_id} 不存在")
            return

        step = {
            "step_name": step_name,
            "input": self._sanitize_data(input_data),
            "output": self._sanitize_data(output_data),
            "duration_ms": duration_ms,
            "timestamp": datetime.now().isoformat(),
            "status": status,
            "error": error,
        }

        self.traces[trace_id]["steps"].append(step)

    async def end(self, trace_id: str, output_data: dict, status: str = "success", error: Optional[str] = None):
        """
        结束追踪

        Args:
            trace_id: 追踪 ID
            output_data: 输出数据
            status: 最终状态（success/error）
            error: 错误信息（如果有）
        """
        if trace_id not in self.traces:
            print(f"警告: 追踪 {trace_id} 不存在")
            return

        trace = self.traces[trace_id]
        trace["end_time"] = datetime.now().isoformat()
        trace["output"] = self._sanitize_data(output_data)
        trace["status"] = status
        trace["error"] = error

        # 计算总耗时
        start_time = datetime.fromisoformat(trace["start_time"])
        end_time = datetime.fromisoformat(trace["end_time"])
        trace["total_duration_ms"] = (end_time - start_time).total_seconds() * 1000

    async def get_trace(self, trace_id: str) -> Optional[dict]:
        """
        获取追踪信息

        Args:
            trace_id: 追踪 ID

        Returns:
            dict: 追踪信息，如果不存在返回 None
        """
        return self.traces.get(trace_id)

    async def list_traces(
        self,
        limit: int = 100,
        status: Optional[str] = None,
        start_time: Optional[str] = None,
    ) -> List[dict]:
        """
        列出追踪

        Args:
            limit: 返回数量限制
            status: 状态过滤
            start_time: 开始时间过滤

        Returns:
            List[dict]: 追踪列表
        """
        traces = list(self.traces.values())

        # 状态过滤
        if status:
            traces = [t for t in traces if t["status"] == status]

        # 时间过滤
        if start_time:
            traces = [t for t in traces if t["start_time"] >= start_time]

        # 按开始时间倒序排序
        traces.sort(key=lambda x: x["start_time"], reverse=True)

        return traces[:limit]

    async def get_trace_stats(self) -> dict:
        """
        获取追踪统计信息

        Returns:
            dict: 统计信息
        """
        total_traces = len(self.traces)
        success_traces = sum(1 for t in self.traces.values() if t["status"] == "success")
        error_traces = sum(1 for t in self.traces.values() if t["status"] == "error")
        running_traces = sum(1 for t in self.traces.values() if t["status"] == "running")

        # 计算平均耗时
        completed_traces = [t for t in self.traces.values() if t.get("total_duration_ms")]
        avg_duration = (
            sum(t["total_duration_ms"] for t in completed_traces) / len(completed_traces)
            if completed_traces else 0
        )

        # 计算步骤统计
        total_steps = sum(len(t["steps"]) for t in self.traces.values())
        avg_steps = total_steps / total_traces if total_traces > 0 else 0

        return {
            "total_traces": total_traces,
            "success_traces": success_traces,
            "error_traces": error_traces,
            "running_traces": running_traces,
            "avg_duration_ms": round(avg_duration, 2),
            "total_steps": total_steps,
            "avg_steps_per_trace": round(avg_steps, 2),
        }

    async def get_step_stats(self, trace_id: str) -> dict:
        """
        获取单个追踪的步骤统计

        Args:
            trace_id: 追踪 ID

        Returns:
            dict: 步骤统计
        """
        trace = self.traces.get(trace_id)
        if not trace:
            return {}

        steps = trace["steps"]
        if not steps:
            return {"total_steps": 0}

        # 按步骤名称分组统计
        step_stats = {}
        for step in steps:
            name = step["step_name"]
            if name not in step_stats:
                step_stats[name] = {
                    "count": 0,
                    "total_duration_ms": 0,
                    "avg_duration_ms": 0,
                }

            step_stats[name]["count"] += 1
            step_stats[name]["total_duration_ms"] += step["duration_ms"]

        # 计算平均耗时
        for name, stats in step_stats.items():
            stats["avg_duration_ms"] = stats["total_duration_ms"] / stats["count"]

        return {
            "total_steps": len(steps),
            "step_stats": step_stats,
        }

    async def delete_trace(self, trace_id: str) -> bool:
        """
        删除追踪

        Args:
            trace_id: 追踪 ID

        Returns:
            bool: 是否删除成功
        """
        if trace_id in self.traces:
            del self.traces[trace_id]
            return True
        return False

    async def clear_traces(self):
        """清空所有追踪"""
        self.traces.clear()

    def _sanitize_data(self, data: dict) -> dict:
        """
        清理数据（移除不可序列化的内容）

        Args:
            data: 原始数据

        Returns:
            dict: 清理后的数据
        """
        sanitized = {}
        for key, value in data.items():
            try:
                # 尝试 JSON 序列化测试
                import json
                json.dumps(value)
                sanitized[key] = value
            except (TypeError, ValueError):
                # 如果不能序列化，转换为字符串
                sanitized[key] = str(value)
        return sanitized
