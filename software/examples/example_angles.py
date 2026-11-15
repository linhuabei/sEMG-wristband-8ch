# -*- coding: utf-8 -*-
"""示例：连续角度回归算法骨架。

TYPE = "angles" 表示输出关节角度数组，单位是度。
这里拿 RMS 简单映射到 6 个"关节"演示格式，换成自己的模型只要改 predict。
"""
import numpy as np

NAME = "角度回归示例（骨架）"
TYPE = "angles"

JOINT_NAMES = ["肩", "肘", "腕", "指1", "指2", "指3"]


def predict(ctx):
    f = ctx["features"]
    rms = np.asarray(f["rms"], dtype=np.float64)
    act = float(np.max(rms)) if rms.size else 0.0
    # 占位：把活动强度映射成 0~90 度的伪角度
    return np.clip(act * 260.0, 0.0, 90.0) * np.ones(len(JOINT_NAMES))
