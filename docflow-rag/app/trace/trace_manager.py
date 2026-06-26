"""
追踪管理器 - 统一管理追踪信息

提供统一的追踪接口，支持：
- 多追踪后端（自定义 Trace、LangSmith）
- 追踪生命周期管理
- 追踪查询和统计
"""

import logging
from typing import Optional, List, Dict, Any
from app.trace.custom_trace import CustomTrace

logger = logging.getLogger(__name__)


class TraceManager:
    """
    追踪管理器

    统一管理追踪信息，支持多个追踪后端。
    当前实现使用自定义 Trace，预留 LangSmith 接口。
    """

    def __init__(
        self,
        enable_custom: bool = True,
        enable_langsmith: bool = False,
        langsmith_api_key: Optional[str] = None,
    ):
        """
        初始化追踪管理器

        Args:
            enable_custom: 启用自定义追踪（默认 True）
            enable_langsmith: 启用 LangSmith 追踪（默认 False）
            langsmith_api_key: LangSmith API Key（可选）
        """
        self.tracers = []

        # 初始化自定义追踪
        if enable_custom:
            self.custom_trace = CustomTrace()
            self.tracers.append(self.custom_trace)
        else:
            self.custom_trace = None

        # 初始化 LangSmith 追踪（可选）
        self.langsmith_trace = None
        if enable_langsmith:
            try:
                # 预留 LangSmith 接口
                # 实际实现需要 langsmith 包
                # from app.trace.langsmith_trace import LangSmithTrace
                # self.langsmith_trace = LangSmithTrace(api_key=langsmith_api_key)
                # self.tracers.append(self.langsmith_trace)
                print("LangSmith 追踪暂未实现，使用自定义追踪")
            except Exception as e:
                print(f"初始化 LangSmith 追踪失败: {e}")

    async def start_trace(self, trace_id: str, input_data: dict):
        """
        开始追踪

        Args:
            trace_id: 追踪 ID
            input_data: 输入数据
        """
        for tracer in self.tracers:
            try:
                await tracer.start(trace_id, input_data)
            except Exception as e:
                print(f"追踪开始失败 ({tracer.__class__.__name__}): {e}")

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
        for tracer in self.tracers:
            try:
                await tracer.log_step(
                    trace_id, step_name, input_data, output_data,
                    duration_ms, status, error
                )
            except Exception as e:
                print(f"步骤记录失败 ({tracer.__class__.__name__}): {e}")

    async def end_trace(
        self,
        trace_id: str,
        output_data: dict,
        status: str = "success",
        error: Optional[str] = None,
    ):
        """
        结束追踪

        Args:
            trace_id: 追踪 ID
            output_data: 输出数据
            status: 最终状态（success/error）
            error: 错误信息（如果有）
        """
        for tracer in self.tracers:
            try:
                await tracer.end(trace_id, output_data, status, error)
            except Exception as e:
                print(f"追踪结束失败 ({tracer.__class__.__name__}): {e}")

    async def get_trace(self, trace_id: str) -> Optional[dict]:
        """
        获取追踪信息

        Args:
            trace_id: 追踪 ID

        Returns:
            dict: 追踪信息，如果不存在返回 None
        """
        # 优先从自定义追踪获取
        if self.custom_trace:
            return await self.custom_trace.get_trace(trace_id)

        # 如果没有自定义追踪，尝试从其他追踪器获取
        for tracer in self.tracers:
            try:
                trace = await tracer.get_trace(trace_id)
                if trace:
                    return trace
            except Exception as e:
                print(f"获取追踪失败 ({tracer.__class__.__name__}): {e}")

        return None

    async def list_traces(
        self,
        limit: int = 100,
        status: Optional[str] = None,
    ) -> List[dict]:
        """
        列出追踪

        Args:
            limit: 返回数量限制
            status: 状态过滤

        Returns:
            List[dict]: 追踪列表
        """
        if self.custom_trace:
            return await self.custom_trace.list_traces(limit, status)

        return []

    async def get_trace_stats(self) -> dict:
        """
        获取追踪统计信息

        Returns:
            dict: 统计信息
        """
        if self.custom_trace:
            return await self.custom_trace.get_trace_stats()

        return {}

    async def get_step_stats(self, trace_id: str) -> dict:
        """
        获取单个追踪的步骤统计

        Args:
            trace_id: 追踪 ID

        Returns:
            dict: 步骤统计
        """
        if self.custom_trace:
            return await self.custom_trace.get_step_stats(trace_id)

        return {}

    async def delete_trace(self, trace_id: str) -> bool:
        """
        删除追踪

        Args:
            trace_id: 追踪 ID

        Returns:
            bool: 是否删除成功
        """
        success = False
        for tracer in self.tracers:
            try:
                result = await tracer.delete_trace(trace_id)
                if result:
                    success = True
            except Exception as e:
                print(f"删除追踪失败 ({tracer.__class__.__name__}): {e}")

        return success

    async def clear_traces(self):
        """清空所有追踪"""
        for tracer in self.tracers:
            try:
                await tracer.clear_traces()
            except Exception as e:
                print(f"清空追踪失败 ({tracer.__class__.__name__}): {e}")

    async def get_trace_summary(self, trace_id: str) -> Optional[dict]:
        """获取追踪摘要（用于前端展示）"""
        trace = await self.get_trace(trace_id)
        if not trace:
            return None

        # 构建摘要
        summary = {
            "trace_id": trace["trace_id"],
            "status": trace["status"],
            "start_time": trace["start_time"],
            "end_time": trace["end_time"],
            "total_duration_ms": trace.get("total_duration_ms", 0),
            "total_steps": len(trace["steps"]),
            "input_summary": self._summarize_data(trace["input"]),
            "output_summary": self._summarize_data(trace["output"]) if trace["output"] else None,
            "steps_summary": [
                {
                    "name": step["step_name"],
                    "duration_ms": step["duration_ms"],
                    "status": step["status"],
                }
                for step in trace["steps"]
            ],
        }

        return summary

    def _summarize_data(self, data: dict) -> dict:
        """总结数据（用于摘要）"""
        if not isinstance(data, dict):
            return {"_raw": str(data)[:100]}

        summary = {}
        for key, value in data.items():
            if isinstance(value, str):
                summary[key] = value[:100] + "..." if len(value) > 100 else value
            elif isinstance(value, list):
                summary[key] = f"List[{len(value)}]"
            elif isinstance(value, dict):
                summary[key] = f"Dict[{', '.join(str(k) for k in value.keys())}]"
            else:
                summary[key] = value

        return summary
