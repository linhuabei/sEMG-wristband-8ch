"""资源目录只读，用户数据要跟着 exe 走，打包后两者不是同一个地方。"""
import os
import sys


def _resource_root():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _data_root():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_dir(name):
    d = os.path.join(_resource_root(), name)
    os.makedirs(d, exist_ok=True)
    return d


def data_dir(name):
    d = os.path.join(_data_root(), name)
    os.makedirs(d, exist_ok=True)
    return d
