import numpy as np
from scipy import signal
from PyQt5.QtCore import QObject, pyqtSignal


class SignalProcessor(QObject):
    """8 通道流式滤波，顺手算 50ms 窗内的几个时域特征。"""

    filtered_data_ready = pyqtSignal(np.ndarray)
    features_ready = pyqtSignal(dict)

    def __init__(self, channels=8, sampling_rate=1000):
        super().__init__()
        self.channels = channels
        self.sampling_rate = sampling_rate

        # 两个开关对应「硬件控制」里的复选框
        self.bandpass_enabled = True
        self.notch_enabled = True

        self._design_filters()
        self._reset_state()

        self.feature_window = max(8, sampling_rate // 20)   # 50ms
        self._window = np.zeros((self.feature_window, channels))
        self._windex = 0
        self._tick = 0

    def _design_filters(self):
        nyq = self.sampling_rate / 2
        low = 20 / nyq
        high = min(0.98, 450 / nyq)
        if low < high:
            self.sos_bp = signal.butter(4, [low, high], btype='band', output='sos')
        else:
            # 采样率低到带宽不够时，只做高通
            self.sos_bp = signal.butter(2, low, btype='high', output='sos')

        notch = 50 / nyq
        if 0 < notch < 0.5:
            b, a = signal.iirnotch(notch, 30)
            self.sos_notch = signal.tf2sos(b, a)
        else:
            self.sos_notch = signal.butter(1, 0.99, btype='low', output='sos')

    def _reset_state(self):
        c = self.channels
        self._zi_bp = np.tile(signal.sosfilt_zi(self.sos_bp)[..., None], (1, 1, c))
        self._zi_notch = np.tile(signal.sosfilt_zi(self.sos_notch)[..., None], (1, 1, c))
        self._zi_dc = np.zeros((1, c))

    def process_data(self, raw_data):
        arr = np.asarray(raw_data, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size != self.channels:
                raise ValueError(f"期望 {self.channels} 通道, 收到 {arr.size}")
            x = arr.reshape(1, -1)
        elif arr.ndim == 2:
            x = arr
        else:
            raise ValueError("数据维度必须是 1D 或 2D")
        if x.shape[1] < self.channels:
            raise ValueError(f"期望至少 {self.channels} 通道, 收到 {x.shape[1]}")
        x = x[:, :self.channels]

        if self.bandpass_enabled:
            y, self._zi_bp = signal.sosfilt(self.sos_bp, x, axis=0, zi=self._zi_bp)
        else:
            y = x
        if self.notch_enabled:
            y, self._zi_notch = signal.sosfilt(self.sos_notch, y, axis=0,
                                               zi=self._zi_notch)

        # 一阶高通，把基线拽回 0；这级关掉波形会直接跑出屏幕，所以不提供开关
        y, self._zi_dc = signal.lfilter([1.0, -1.0], [1.0, -0.995], y, axis=0,
                                        zi=self._zi_dc)
        y = np.clip(y, -8.0, 8.0)

        filtered = y.astype(np.float32)
        if filtered.shape[0] == 1:
            filtered = filtered[0]
        self.filtered_data_ready.emit(filtered)

        # 每个点都进窗，但特征 50ms 才发一次，不然 UI 吃不消
        sample = filtered if filtered.ndim == 1 else filtered[-1]
        self._window[self._windex] = sample
        self._windex = (self._windex + 1) % self.feature_window
        self._tick += 1
        if self._tick >= max(1, self.sampling_rate // 20):
            self._tick = 0
            self.features_ready.emit(self._extract_features())

    def _extract_features(self):
        data = np.roll(self._window, -self._windex, axis=0).astype(np.float64)
        feat = {}
        feat['rms'] = np.sqrt(np.mean(data ** 2, axis=0))
        feat['mav'] = np.mean(np.abs(data), axis=0)
        feat['zc'] = np.sum(np.diff(np.signbit(data).astype(np.int8), axis=0) != 0,
                            axis=0)
        feat['wl'] = np.sum(np.abs(np.diff(data, axis=0)), axis=0)
        feat['samples'] = data.astype(np.float32)
        return feat

    def reset(self):
        self._reset_state()
        self._window[:] = 0.0
        self._windex = 0

    def set_bandpass(self, enabled):
        enabled = bool(enabled)
        if enabled == self.bandpass_enabled:
            return
        self.bandpass_enabled = enabled
        if enabled:
            # 重新打开时清一次，否则旧状态会让第一帧跳一下
            self._zi_bp = np.zeros_like(self._zi_bp)

    def set_notch(self, enabled):
        enabled = bool(enabled)
        if enabled == self.notch_enabled:
            return
        self.notch_enabled = enabled
        if enabled:
            self._zi_notch = np.zeros_like(self._zi_notch)

    def filter_state(self):
        return self.bandpass_enabled, self.notch_enabled

    def configure_sampling_rate(self, rate):
        rate = int(rate)
        if rate <= 0 or rate == self.sampling_rate:
            return
        self.sampling_rate = rate
        self._design_filters()
        self.feature_window = max(8, rate // 20)
        self._window = np.zeros((self.feature_window, self.channels))
        self._windex = 0
        self._tick = 0
        self.reset()
