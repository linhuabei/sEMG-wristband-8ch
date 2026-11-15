# -*- coding: utf-8 -*-
"""离线预处理：带通、50Hz 陷波、去均值、每通道标准化。"""
import numpy as np
from scipy import signal


def design_filters(fs, band=(20.0, 450.0), notch=50.0, q=30.0):
    """返回带通和陷波的 SOS。"""
    nyq = fs / 2.0
    low, high = band[0] / nyq, min(0.98, band[1] / nyq)
    if low < high:
        sos_bp = signal.butter(4, [low, high], btype="band", output="sos")
    else:
        sos_bp = signal.butter(2, low, btype="high", output="sos")

    if 0 < notch < nyq:
        b, a = signal.iirnotch(notch / nyq, q)
        sos_notch = signal.tf2sos(b, a)
    else:
        sos_notch = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    return sos_bp, sos_notch


def apply_filters(sig, fs, band=(20.0, 450.0), notch=50.0, q=30.0, detrend=True):
    """sig: (T, C)，返回同形状 float32。"""
    sig = np.asarray(sig, dtype=np.float64)
    sos_bp, sos_notch = design_filters(fs, band, notch, q)
    y = signal.sosfiltfilt(sos_bp, sig, axis=0)
    y = signal.sosfiltfilt(sos_notch, y, axis=0)
    if detrend:
        y = y - y.mean(axis=0, keepdims=True)
    return y.astype(np.float32)


class ChannelScaler:
    """每通道 z-score。均值方差只在训练段上估，别拿测试集算。"""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, sig):
        sig = np.asarray(sig, dtype=np.float64)
        self.mean = sig.mean(axis=0)
        self.std = sig.std(axis=0)
        self.std[self.std < 1e-12] = 1.0
        return self

    def transform(self, sig):
        sig = np.asarray(sig, dtype=np.float64)
        return ((sig - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, sig):
        self.fit(sig)
        return self.transform(sig)


def add_gaussian_noise(x, snr_db, rng):
    """按给定信噪比（dB）加高斯白噪声。x 是 (C, T) 或 (T, C)。"""
    power = float(np.mean(x ** 2))
    if power <= 0:
        return x
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape).astype(x.dtype)
    return x + noise


class StreamingFilter:
    """上位机那套因果滤波的离线复刻，分块算但结果和逐点一样。

    上位机 signal_processor 用的是有状态的 sosfilt，这里初值也不缩放，
    所以同一段信号的输出能对上，训练和部署看到的输入分布才一致。
    """

    def __init__(self, fs, band=(20.0, 450.0), notch=50.0, q=30.0, channels=8,
                 clip=8.0):
        self.fs = fs
        self.channels = channels
        self.clip = clip
        nyq = fs / 2.0
        low, high = band[0] / nyq, min(0.98, band[1] / nyq)
        if low < high:
            self.sos_bp = signal.butter(4, [low, high], btype="band", output="sos")
        else:
            self.sos_bp = signal.butter(2, low, btype="high", output="sos")
        if 0 < notch < nyq:
            b, a = signal.iirnotch(notch / nyq, q)
            self.sos_notch = signal.tf2sos(b, a)
        else:
            self.sos_notch = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        self.reset()

    def reset(self):
        c = self.channels
        self.zi_bp = np.tile(signal.sosfilt_zi(self.sos_bp)[..., np.newaxis], (1, 1, c))
        self.zi_notch = np.tile(signal.sosfilt_zi(self.sos_notch)[..., np.newaxis],
                                (1, 1, c))
        self.zi_dc = np.zeros((1, c))

    def process(self, x):
        """x: (n, C)，状态留在内部，可以一块一块接着喂。"""
        x = np.asarray(x, dtype=np.float64)
        one = x.ndim == 1
        if one:
            x = x.reshape(1, -1)
        y, self.zi_bp = signal.sosfilt(self.sos_bp, x, axis=0, zi=self.zi_bp)
        y, self.zi_notch = signal.sosfilt(self.sos_notch, y, axis=0, zi=self.zi_notch)
        y, self.zi_dc = signal.lfilter([1.0, -1.0], [1.0, -0.995], y, axis=0,
                                       zi=self.zi_dc)
        if self.clip:
            y = np.clip(y, -self.clip, self.clip)
        return y[0] if one else y


def causal_stream_filter(sig, fs, band=(20.0, 450.0), notch=50.0, q=30.0, clip=8.0):
    """整段信号按上位机的方式因果滤波。"""
    return StreamingFilter(fs, band, notch, q, sig.shape[1], clip).process(sig)


def rolling_zscore(sig, win_samples):
    """因果滚动 z-score，每个点只用当前和往前 win_samples 个点。

    插件在线跑的时候就是用最近 6s 的统计量，训练里对齐它，
    模型拿到的输入分布才和实机上一样。
    """
    sig = np.asarray(sig, dtype=np.float64)
    n, c = sig.shape
    zeros = np.zeros((1, c))
    cs = np.cumsum(np.vstack([zeros, sig]), axis=0)
    cs2 = np.cumsum(np.vstack([zeros, sig ** 2]), axis=0)
    idx = np.arange(n) + 1
    lo = np.maximum(0, idx - int(win_samples))
    cnt = (idx - lo).reshape(-1, 1)
    mean = (cs[idx] - cs[lo]) / cnt
    var = (cs2[idx] - cs2[lo]) / cnt - mean ** 2
    var = np.maximum(var, 0.0)
    sd = np.sqrt(var)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return ((sig - mean) / sd).astype(np.float32)
