# -*- coding: utf-8 -*-
"""把 NinaPro 的连续信号切成 (C, T) 样本，每位受试者各走一遍：

读缓存 -> 带通+陷波+去均值 -> 标准化 -> 滑窗 -> 按第几次重复分组。

窗口不预先展开成大数组，只存 (受试者, 起始点)，取样本时再切，省内存。
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import Dataset

from config import APP_GESTURE_MAP, Config
from ninapro import load_subject
from preprocess import (ChannelScaler, add_gaussian_noise, apply_filters,
                        causal_stream_filter, rolling_zscore)


@dataclass
class SubjectSignals:
    """一位受试者预处理完的连续信号。"""

    subject: int
    emg: np.ndarray                 # (T, C) 已滤波 + 已标准化
    labels: np.ndarray              # (T,) 动作号，0 = 休息
    reps: np.ndarray                # (T,) 第几次重复
    angles: Optional[np.ndarray] = None   # (T, A) 已标准化的关节角
    angle_mean: Optional[np.ndarray] = None
    angle_std: Optional[np.ndarray] = None
    n_windows: int = 0


def prepare_subject(subject, cfg, verbose=False):
    if cfg.data.dataset == "custom":
        from custom_dataset import prepare_custom
        return prepare_custom(subject, cfg, verbose)

    d = load_subject(subject, cfg.data.exercise, cfg.data)
    buf = d["emg"]
    labels = (d["restimulus"] if cfg.data.use_restimulus else d["stimulus"]).astype(np.int64)
    reps = (d["rerepetition"] if cfg.data.use_restimulus else d["repetition"]).astype(np.int64)

    if cfg.data.label_mode == "app6":
        # NinaPro 动作号换成上位机手势，对不上的标 -1，后面筛窗口时扔掉
        lut = np.full(int(labels.max()) + 2, -1, dtype=np.int64)
        lut[0] = 0
        for code, mov in APP_GESTURE_MAP.items():
            if 0 < mov < lut.size:
                lut[mov] = code
        labels = lut[labels]

    if cfg.pre.style == "online":
        emg = causal_stream_filter(buf, cfg.pre.fs, cfg.pre.bandpass,
                                   cfg.pre.notch, cfg.pre.notch_q)
    else:
        emg = apply_filters(buf, cfg.pre.fs, cfg.pre.bandpass, cfg.pre.notch,
                            cfg.pre.notch_q, cfg.pre.detrend)

    tr = np.isin(reps, np.asarray(cfg.data.train_repetitions))
    if tr.sum() < 1000:
        tr = np.ones_like(tr, dtype=bool)

    if cfg.pre.norm == "rolling":
        # 插件也是这么做的，拿最近 6 s 的统计量
        emg = rolling_zscore(emg, int(cfg.pre.norm_window_s * cfg.pre.fs))
        scaler = None
    else:
        # 统计量只用训练重复估，别碰到测试集
        scaler = ChannelScaler().fit(emg[tr])
        emg = scaler.transform(emg)

    angles = angle_mean = angle_std = None
    if cfg.model.multi_task and "glove" in d:
        glove = np.asarray(d["glove"], dtype=np.float64)[:, cfg.data.angle_keep]
        if cfg.data.angle_smooth_hz and cfg.data.angle_smooth_hz > 0:
            from scipy import signal as _sig
            sos = _sig.butter(2, cfg.data.angle_smooth_hz / (cfg.pre.fs / 2.0),
                              output="sos")
            glove = _sig.sosfiltfilt(sos, glove, axis=0)
        gmean = glove[tr].mean(axis=0)
        gstd = glove[tr].std(axis=0)
        gstd[gstd < 1e-12] = 1.0
        angles = ((glove - gmean) / gstd).astype(np.float32)
        angle_mean, angle_std = gmean.astype(np.float32), gstd.astype(np.float32)

    if verbose:
        print(f"  [prep] S{subject}: {emg.shape[0]} 点，滤波 {cfg.pre.style}，"
              f"标准化 {cfg.pre.norm}")

    return SubjectSignals(subject=subject, emg=emg, labels=labels, reps=reps,
                          angles=angles, angle_mean=angle_mean, angle_std=angle_std)


def window_index(sig, cfg, reps, stride):
    W = cfg.window.length
    T = sig.emg.shape[0]
    if T < W:
        return np.empty(0, dtype=np.int64)
    starts = np.arange(0, T - W + 1, stride, dtype=np.int64)
    end = starts + W - 1
    ok = np.isin(sig.reps[end], np.asarray(reps))

    if cfg.data.dataset == "custom":
        # 自采数据里 -1 表示这一段不算数（过渡段、没标的地方）
        ok &= sig.labels[end] >= 0
    if getattr(cfg.window, "require_same_repetition", False):
        ok &= (sig.reps[starts] == sig.reps[end])
    if cfg.window.drop_unlabeled:
        # 重标注里 rerepetition=0 是过渡段，没标签
        ok &= sig.reps[end] > 0
    if cfg.data.label_mode == "app6":
        ok &= sig.labels[end] >= 0
    return starts[ok]


def build_index(signals, cfg):
    """拼出[(受试者下标, 起始点), ...]三份。"""
    train_pos, val_pos, test_pos = [], [], []
    for i, sig in enumerate(signals):
        for st in window_index(sig, cfg, cfg.data.train_repetitions, cfg.window.stride_train):
            train_pos.append((i, int(st)))
        for st in window_index(sig, cfg, cfg.data.val_repetitions, cfg.window.stride_val):
            val_pos.append((i, int(st)))
        for st in window_index(sig, cfg, cfg.data.test_repetitions, cfg.window.stride_test):
            test_pos.append((i, int(st)))

    def arr(p):
        return np.asarray(p, dtype=np.int64).reshape(-1, 2)

    return arr(train_pos), arr(val_pos), arr(test_pos)


class WindowDataset(Dataset):
    """按索引现切窗口。train=True 时加噪声/翻转/通道重排。"""

    def __init__(self, signals, positions, cfg, train=False, seed=0):
        self.signals = signals
        self.positions = positions
        self.W = cfg.window.length
        self.train = train
        self.gen = torch.Generator().manual_seed(seed)
        self.tcfg = cfg.train
        self.multi_task = cfg.model.multi_task
        self.angle_target = getattr(cfg.window, "angle_target", "tail")

    @property
    def WINDOW(self):
        return self.W

    def __len__(self):
        return len(self.positions)

    def _window(self, idx):
        s, st = self.positions[idx]
        sig = self.signals[int(s)]
        end = int(st) + self.W
        return sig, int(st), end

    def __getitem__(self, idx):
        sig, st, end = self._window(idx)
        x = np.ascontiguousarray(sig.emg[st:end].T)     # (W, C) -> (C, W)
        y = int(sig.labels[end - 1])
        item = {
            "x": x,
            "y": y,
            "subject": np.int16(sig.subject),
            "start": np.int64(st),
        }
        if self.multi_task and sig.angles is not None:
            # 回归目标取窗口最后 25 ms 的均值，贴"当前时刻"
            tail = max(1, self.W // 4) if self.angle_target == "tail" else self.W
            item["angles"] = sig.angles[end - tail:end].mean(axis=0)

        if self.train:
            seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=self.gen).item())
            rng = np.random.default_rng(seed)
            x = x.copy()
            lo, hi = self.tcfg.augment_noise_snr_db
            x = add_gaussian_noise(x, float(rng.uniform(lo, hi)), rng)
            if self.tcfg.augment_time_flip and rng.random() < 0.5:
                x = x[:, ::-1]
            if self.tcfg.augment_channel_shuffle and rng.random() < 0.5:
                perm = rng.permutation(x.shape[0])
                x = x[perm, :]
            item["x"] = np.ascontiguousarray(x)

        item["x"] = torch.from_numpy(np.ascontiguousarray(item["x"], dtype=np.float32))
        item["y"] = torch.tensor(y, dtype=torch.long)
        if "angles" in item:
            item["angles"] = torch.from_numpy(np.asarray(item["angles"], dtype=np.float32))
        return item


def split_summary(signals, train_pos, test_pos, cfg):
    """数一下每类有多少窗口，看类别平不平衡。"""
    def counts(pos):
        cnt = np.zeros(cfg.model.n_classes, dtype=np.int64)
        for s, st in pos:
            lab = int(signals[int(s)].labels[int(st) + cfg.window.length - 1])
            if 0 <= lab < cnt.size:
                cnt[lab] += 1
        return cnt

    return {"train": counts(train_pos), "test": counts(test_pos)}
