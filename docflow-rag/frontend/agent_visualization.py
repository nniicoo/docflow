"""
Agent 工作流可视化页面 — 已废弃

此页面的功能已合并到主应用 frontend/app.py 的「工作流可视化」Tab 中。
请使用主应用访问所有功能。
"""

import streamlit as st
import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def main():
    st.set_page_config(page_title="DocFlow - 已迁移", page_icon="🔄", layout="centered")
    st.title("🔄 页面已迁移")
    st.info(
        "工作流可视化功能已合并到 DocFlow 主应用中。\n\n"
        "请访问主应用，点击 **「工作流可视化」** Tab 查看工作流图和执行追踪。"
    )
    st.markdown("---")
    st.markdown(
        "👉 **主应用地址:** [http://localhost:8500](http://localhost:8500)\n\n"
        "启动命令: `streamlit run frontend/app.py`"
    )


if __name__ == "__main__":
    main()
