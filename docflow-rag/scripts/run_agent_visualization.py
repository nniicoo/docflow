"""
启动 DocFlow 统一前端（包含工作流可视化）

使用方法：
    python scripts/run_agent_visualization.py
"""

import subprocess
import sys
import os


def main():
    """启动统一前端"""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        os.path.join(project_root, "frontend", "app.py"),
        "--server.port", "8500",
        "--server.address", "localhost",
    ]

    print("=" * 50)
    print("启动 DocFlow Agentic RAG 统一前端")
    print("=" * 50)
    print(f"访问地址: http://localhost:8500")
    print("=" * 50)

    try:
        subprocess.run(cmd, cwd=project_root)
    except KeyboardInterrupt:
        print("\n前端已停止")
    except Exception as e:
        print(f"启动失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
