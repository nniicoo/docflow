"""
DocFlow Agentic RAG — 统一前端。

集成两大功能模块：
  Tab 1: 智能对话（调用 Agent 工作流）
  Tab 2: 工作流可视化（Mermaid 图 + 执行追踪）

启动方式：
    cd docflow-rag
    streamlit run frontend/app.py
"""

import os
import uuid
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# 页面设置
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DocFlow Agentic RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 自定义样式
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* 引用来源卡片 */
    .citation-card {
        background: #f0f7ff;
        border-left: 3px solid #4a90d9;
        padding: 8px 12px;
        margin: 4px 0;
        border-radius: 4px;
        font-size: 0.85em;
    }
    /* 文档状态标签 */
    .doc-tag {
        display: inline-block;
        background: #e8f5e9;
        color: #2e7d32;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8em;
        margin: 2px;
    }
    /* 任务类型徽章 */
    .task-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
        margin-right: 8px;
    }
    .task-qa { background: #e3f2fd; color: #1565c0; }
    .task-summary { background: #e8f5e9; color: #2e7d32; }
    .task-risk { background: #fce4ec; color: #c62828; }
    .task-key_points { background: #fff3e0; color: #e65100; }
    .task-interview { background: #f3e5f5; color: #6a1b9a; }
    .task-learning { background: #e0f7fa; color: #00695c; }
    /* Trace 步骤 */
    .trace-step {
        background: #fafafa;
        border-left: 3px solid #6c757d;
        padding: 6px 12px;
        margin: 4px 0;
        border-radius: 4px;
        font-size: 0.85em;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 任务类型中文映射（求职场景）
# ---------------------------------------------------------------------------
TASK_TYPE_NAMES = {
    "qa": "💬 文档问答",
    "summary": "📋 JD/文档总结",
    "risk": "⚠️ 简历风险分析",
    "key_points": "🎯 关键点提取",
    "interview": "🎤 面试题生成",
    "learning": "📚 学习路线规划",
}

# ---------------------------------------------------------------------------
# 初始化 session_state
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []

# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🤖 DocFlow")
    st.caption("AI 求职知识助手 · Agentic RAG")
    st.divider()

    # ---- 文档管理 ----
    st.subheader("📁 文档管理")

    uploaded_files = st.file_uploader(
        "上传文档",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="支持 PDF、Word、TXT、Markdown 格式",
    )

    if st.button("📤 上传并索引", disabled=not uploaded_files, use_container_width=True):
        progress = st.progress(0)
        success_count = 0

        for i, uf in enumerate(uploaded_files):
            progress.progress((i + 1) / len(uploaded_files), text=f"正在处理: {uf.name}")
            try:
                files = {"file": (uf.name, uf.getvalue(), uf.type)}
                resp = requests.post(
                    f"{BACKEND_URL}/api/ingest/upload",
                    files=files,
                    timeout=120,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    st.session_state.indexed_docs.append({
                        "name": result["file_name"],
                        "chunks": result["chunks_indexed"],
                    })
                    success_count += 1
                else:
                    st.error(f"❌ {uf.name}: {resp.json().get('detail', resp.text)}")
            except requests.ConnectionError:
                st.error("❌ 无法连接后端")
                break
            except Exception as e:
                st.error(f"❌ {uf.name}: {e}")

        progress.empty()
        if success_count > 0:
            st.success(f"✅ 成功索引 {success_count} 个文档")

    st.divider()

    # ---- 已索引文档 ----
    st.subheader("📋 已索引文档")
    if st.session_state.indexed_docs:
        for doc in st.session_state.indexed_docs:
            st.markdown(f'<span class="doc-tag">📄 {doc["name"]}</span> <small>{doc["chunks"]} 块</small>', unsafe_allow_html=True)
    else:
        st.caption("暂无文档，请先上传")

    st.divider()

    # ---- 会话控制 ----
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ 清空对话", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("🔄 新会话", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.session_state.chat_history = []
            st.rerun()

    st.caption(f"会话 ID: `{st.session_state.session_id}`")

# ===========================================================================
# 主区域：三 Tab 布局
# ===========================================================================
tab_chat, tab_workflow = st.tabs(["💬 智能对话", "📊 工作流可视化"])


# ============================================================================
# Tab 1: 智能对话
# ============================================================================
with tab_chat:
    st.header("💬 智能对话")
    st.caption("基于 Agentic RAG 的多任务智能问答，支持文档问答、总结、风险分析、面试题生成等")

    # 欢迎提示
    if not st.session_state.indexed_docs:
        st.info("👋 请先在左侧上传文档（JD、简历、技术文档等），然后在这里提问。\n\n"
                "💡 **支持的任务类型：** 文档问答 · JD 总结 · 简历风险分析 · 关键点提取 · 面试题生成 · 学习路线规划")

    # 展示对话历史
    for msg in st.session_state.chat_history:
        role = msg["role"]
        with st.chat_message(role):
            # 助手消息：显示任务类型和置信度
            if role == "assistant":
                task_type = msg.get("task_type", "qa")
                confidence = msg.get("confidence", 0.0)
                task_name = TASK_TYPE_NAMES.get(task_type, task_type)

                col_badge, col_conf = st.columns([1, 2])
                with col_badge:
                    st.markdown(f'<span class="task-badge task-{task_type}">{task_name}</span>', unsafe_allow_html=True)
                with col_conf:
                    st.caption(f"置信度: {confidence:.0%}")

            st.markdown(msg["content"])

            # 助手消息：显示引用来源
            if role == "assistant" and msg.get("citations"):
                with st.expander(f"📎 查看引用来源 ({len(msg['citations'])} 条)", expanded=False):
                    for i, cite in enumerate(msg["citations"], 1):
                        source = cite.get("source", "未知来源")
                        snippet = cite.get("text_snippet", "")
                        page = cite.get("page", "")
                        page_info = f" · 第{page}页" if page else ""
                        st.markdown(
                            f'<div class="citation-card">'
                            f'<b>[{i}]</b> {source}{page_info}<br>'
                            f'<small>{snippet[:120]}{"..." if len(snippet) > 120 else ""}</small>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            # 助手消息：显示 Agent Trace
            if role == "assistant" and msg.get("trace_steps"):
                with st.expander("🔍 Agent 执行过程", expanded=False):
                    for step in msg["trace_steps"]:
                        step_name = step.get("step_name", "unknown")
                        duration = step.get("duration_ms", 0)
                        step_output = step.get("output", {})

                        st.markdown(f'<div class="trace-step">', unsafe_allow_html=True)
                        col_name, col_time = st.columns([2, 1])
                        with col_name:
                            st.markdown(f"**{step_name}**")
                        with col_time:
                            st.caption(f"⏱ {duration:.0f}ms")

                        # 显示精简的输出摘要
                        if isinstance(step_output, dict):
                            summary = step_output.get("task_type") or step_output.get("analysis_type") or ""
                            if summary:
                                st.caption(f"类型: {summary}")
                        st.markdown("</div>", unsafe_allow_html=True)

    # 用户输入
    user_input = st.chat_input("输入你的问题...（如：基于这个 JD 生成面试题、分析我的简历有什么问题）")

    if user_input:
        # 显示用户消息
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # 获取回答
        with st.chat_message("assistant"):
            with st.spinner("🤖 Agent 工作流执行中（Planner → Retriever → Analysis → Response）..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/api/agent/chat",
                        json={
                            "query": user_input,
                            "session_id": st.session_state.session_id,
                            "user_id": "default",
                        },
                        timeout=120,
                    )

                    if resp.status_code == 200:
                        data = resp.json()

                        # 显示任务类型和置信度
                        task_type = data.get("task_type", "qa")
                        confidence = data.get("confidence", 0.0)
                        task_name = TASK_TYPE_NAMES.get(task_type, task_type)

                        col_badge, col_conf = st.columns([1, 2])
                        with col_badge:
                            st.markdown(f'<span class="task-badge task-{task_type}">{task_name}</span>', unsafe_allow_html=True)
                        with col_conf:
                            st.caption(f"置信度: {confidence:.0%}")

                        # 显示回答
                        st.markdown(data["answer"])

                        # 显示引用来源
                        if data.get("citations"):
                            with st.expander(f"📎 查看引用来源 ({len(data['citations'])} 条)", expanded=False):
                                for i, cite in enumerate(data["citations"], 1):
                                    source = cite.get("source", "未知来源")
                                    snippet = cite.get("text_snippet", "")
                                    page = cite.get("page", "")
                                    page_info = f" · 第{page}页" if page else ""
                                    st.markdown(
                                        f'<div class="citation-card">'
                                        f'<b>[{i}]</b> {source}{page_info}<br>'
                                        f'<small>{snippet[:120]}{"..." if len(snippet) > 120 else ""}</small>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )

                        # 显示 Agent Trace
                        trace_steps = data.get("trace_steps", [])
                        if trace_steps:
                            with st.expander("🔍 Agent 执行过程", expanded=False):
                                for step in trace_steps:
                                    step_name = step.get("step_name", "unknown")
                                    duration = step.get("duration_ms", 0)

                                    st.markdown(f'<div class="trace-step">', unsafe_allow_html=True)
                                    col_name, col_time = st.columns([2, 1])
                                    with col_name:
                                        st.markdown(f"**{step_name}**")
                                    with col_time:
                                        st.caption(f"⏱ {duration:.0f}ms")

                                    step_output = step.get("output", {})
                                    if isinstance(step_output, dict):
                                        summary = step_output.get("task_type") or step_output.get("analysis_type") or ""
                                        if summary:
                                            st.caption(f"类型: {summary}")
                                    st.markdown("</div>", unsafe_allow_html=True)

                        # 记录到历史
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": data["answer"],
                            "citations": data.get("citations", []),
                            "task_type": data.get("task_type", "qa"),
                            "confidence": data.get("confidence", 0.0),
                            "trace_steps": data.get("trace_steps", []),
                        })
                    else:
                        error_msg = resp.json().get("detail", resp.text)
                        st.error(f"请求失败: {error_msg}")

                except requests.ConnectionError:
                    st.error("❌ 无法连接后端，请确认后端已启动（http://localhost:8000）")
                except Exception as e:
                    st.error(f"❌ 异常: {e}")


# ============================================================================
# Tab 2: 工作流可视化
# ============================================================================
with tab_workflow:
    st.header("📊 工作流可视化")
    st.caption("查看 Agentic RAG 的工作流结构和执行追踪")

    sub_tab_graph, sub_tab_trace = st.tabs(["工作流图", "执行追踪"])

    # ---- 工作流图 ----
    with sub_tab_graph:
        st.subheader("工作流结构")

        try:
            # 获取工作流信息
            wf_resp = requests.get(f"{BACKEND_URL}/api/agent/workflow", timeout=10)
            if wf_resp.status_code == 200:
                workflow_info = wf_resp.json()

                # 显示节点信息
                nodes = workflow_info.get("nodes", [])
                cols = st.columns(len(nodes))
                for i, node in enumerate(nodes):
                    with cols[i]:
                        st.info(f"**{node['name']}**\n\n{node['description']}")

                # 显示 Mermaid 图表
                st.subheader("流程图")
                mermaid_resp = requests.get(f"{BACKEND_URL}/api/agent/workflow/mermaid", timeout=10)
                if mermaid_resp.status_code == 200:
                    mermaid_def = mermaid_resp.json().get("mermaid", "")
                    if mermaid_def:
                        mermaid_html = f"""
                        <div class="mermaid">
                            {mermaid_def}
                        </div>
                        <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
                        <script>
                            mermaid.initialize({{ startOnLoad: true }});
                        </script>
                        """
                        st.components.v1.html(mermaid_html, height=500)

                # 显示边信息
                st.subheader("连接关系")
                edges = workflow_info.get("edges", [])
                for edge in edges:
                    from_node = edge.get("from", "?")
                    to_node = edge.get("to", "?")
                    edge_type = edge.get("type", "?")
                    st.write(f"- **{from_node}** → **{to_node}** ({edge_type})")

                # 显示任务类型
                st.subheader("支持的任务类型")
                task_types = workflow_info.get("task_types", [])
                cols = st.columns(3)
                for i, tt in enumerate(task_types):
                    with cols[i % 3]:
                        st.markdown(f'<span class="task-badge task-{tt["id"]}">{tt["name"]}</span>', unsafe_allow_html=True)
                        st.caption(tt["description"])
            else:
                st.warning("无法获取工作流信息")
        except requests.ConnectionError:
            st.error("❌ 无法连接后端")
        except Exception as e:
            st.error(f"❌ {e}")

    # ---- 执行追踪 ----
    with sub_tab_trace:
        st.subheader("最近执行追踪")

        try:
            traces_resp = requests.get(f"{BACKEND_URL}/api/agent/traces?limit=20", timeout=10)
            if traces_resp.status_code == 200:
                traces = traces_resp.json()

                if not traces:
                    st.info("暂无追踪记录。请先在「智能对话」中提问。")
                else:
                    for trace in traces:
                        trace_id = trace.get("trace_id", "?")
                        status = trace.get("status", "unknown")
                        duration = trace.get("total_duration_ms", 0)
                        steps_count = len(trace.get("steps", []))

                        status_icon = {"success": "🟢", "error": "🔴"}.get(status, "🟡")

                        with st.expander(f"{status_icon} {trace_id[:12]}... | {duration:.0f}ms | {steps_count} 步"):
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("状态", status)
                            with col2:
                                st.metric("总耗时", f"{duration:.0f} ms")
                            with col3:
                                st.metric("步骤数", steps_count)

                            for step in trace.get("steps", []):
                                step_name = step.get("step_name", "?")
                                step_dur = step.get("duration_ms", 0)
                                st.markdown(f"**{step_name}** — {step_dur:.0f}ms")
                                with st.expander("详情", expanded=False):
                                    col_in, col_out = st.columns(2)
                                    with col_in:
                                        st.write("**输入:**")
                                        st.json(step.get("input", {}))
                                    with col_out:
                                        st.write("**输出:**")
                                        st.json(step.get("output", {}))
            else:
                st.warning("无法获取追踪列表")
        except requests.ConnectionError:
            st.error("❌ 无法连接后端")
        except Exception as e:
            st.error(f"❌ {e}")

        # 手动查询
        st.divider()
        st.subheader("查询特定追踪")
        trace_id_input = st.text_input("输入追踪 ID", key="trace_id_query")
        if st.button("🔍 查询", key="btn_trace_query"):
            if trace_id_input:
                try:
                    trace_resp = requests.get(f"{BACKEND_URL}/api/agent/trace/{trace_id_input}", timeout=10)
                    if trace_resp.status_code == 200:
                        trace = trace_resp.json()
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("状态", trace.get("status", "?"))
                        with col2:
                            st.metric("总耗时", f"{trace.get('total_duration_ms', 0):.0f} ms")
                        with col3:
                            st.metric("步骤数", len(trace.get("steps", [])))

                        for step in trace.get("steps", []):
                            st.markdown(f"**{step.get('step_name', '?')}** — {step.get('duration_ms', 0):.0f}ms")
                            with st.expander("详情", expanded=False):
                                col_in, col_out = st.columns(2)
                                with col_in:
                                    st.write("**输入:**")
                                    st.json(step.get("input", {}))
                                with col_out:
                                    st.write("**输出:**")
                                    st.json(step.get("output", {}))
                    elif trace_resp.status_code == 404:
                        st.warning("未找到该追踪")
                    else:
                        st.error(f"查询失败: {trace_resp.text}")
                except Exception as e:
                    st.error(f"❌ {e}")
            else:
                st.warning("请输入追踪 ID")
