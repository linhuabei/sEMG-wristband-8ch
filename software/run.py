# -*- coding: utf-8 -*-
"""启动器，文件名留成 ASCII，批处理不会乱码。"""
import os
import runpy
import sys

本目录 = os.path.dirname(os.path.abspath(__file__))


def main():
    参数 = list(sys.argv[1:])
    目标 = "main.py"
    if "--check" in 参数:
        参数.remove("--check")
        目标 = "check.py"
    目标路径 = os.path.join(本目录, 目标)
    if not os.path.isfile(目标路径):
        sys.stderr.write(f"[错误] 找不到 {目标}，请确认 run.py 与它放在同一目录\n")
        return 2
    sys.argv = [目标路径] + 参数
    runpy.run_path(目标路径, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
