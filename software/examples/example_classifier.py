# -*- coding: utf-8 -*-
"""示例：手势分类算法，直接用 RMS 阈值，不用训练也能跑。

TYPE = "gesture" 表示返回 (手势名, 置信度)。

ctx["features"] 里有：
  samples   (窗口长度, 8) 的滤波后信号
  rms       8 通道 RMS
  mav       8 通道平均绝对值
  zc        8 通道过零次数
  wl        8 通道波形长度
"""
import numpy as np

NAME = "RMS 阈值示例（内置风格）"
TYPE = "gesture"  # gesture 或 angles


def predict(ctx):
    f = ctx["features"]
    rms = np.asarray(f["rms"], dtype=np.float64)
    peak = float(np.max(np.abs(rms))) if rms.size else 0.0

    if peak > 0.30:
        return "握拳", min(0.99, 0.55 + peak * 0.8)
    if peak > 0.15:
        return "张开", min(0.99, 0.55 + peak * 0.8)
    return "无", 0.5
