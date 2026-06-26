"""
清理脚本 - 删除临时文件和缓存

使用方法：
    python scripts/cleanup.py
"""

import os
import shutil
from pathlib import Path


def cleanup_pycache():
    """删除 __pycache__ 目录"""
    project_root = Path(__file__).parent.parent
    count = 0

    for pycache_dir in project_root.rglob("__pycache__"):
        if pycache_dir.is_dir():
            shutil.rmtree(pycache_dir)
            count += 1
            print(f"删除: {pycache_dir}")

    print(f"共删除 {count} 个 __pycache__ 目录")


def cleanup_test_files():
    """删除测试产生的临时文件"""
    project_root = Path(__file__).parent.parent

    # 删除测试数据库
    test_db = project_root / "data" / "test_memory.db"
    if test_db.exists():
        test_db.unlink()
        print(f"删除: {test_db}")

    # 删除测试评估结果
    test_eval = project_root / "eval_results.json"
    if test_eval.exists():
        # 保留评估结果，但可以清空
        print(f"保留: {test_eval}")


def cleanup_pyc_files():
    """删除 .pyc 文件"""
    project_root = Path(__file__).parent.parent
    count = 0

    for pyc_file in project_root.rglob("*.pyc"):
        if pyc_file.is_file():
            pyc_file.unlink()
            count += 1
            print(f"删除: {pyc_file}")

    print(f"共删除 {count} 个 .pyc 文件")


def main():
    """主函数"""
    print("=" * 50)
    print("清理临时文件和缓存")
    print("=" * 50)

    # 清理 __pycache__
    cleanup_pycache()

    # 清理 .pyc 文件
    cleanup_pyc_files()

    # 清理测试文件
    cleanup_test_files()

    print("\n" + "=" * 50)
    print("清理完成！")
    print("=" * 50)


if __name__ == "__main__":
    main()
