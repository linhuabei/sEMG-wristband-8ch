# -*- coding: utf-8 -*-
"""算法配置。通道号、受试者号一律 1 基，跟 NinaPro 官方 README 对得上。"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

HERE = Path(__file__).resolve().parent
ALGO_DIR = HERE.parent
REPO_DIR = ALGO_DIR.parent
NINAPRO_DIR = ALGO_DIR / "公开数据集" / "Ninapro"
DB2_DIR = NINAPRO_DIR / "DB2"
CACHE_DIR = ALGO_DIR / "_cache"            # 删了也行，下次跑会重建
OUTPUT_DIR = ALGO_DIR / "outputs"          # 曲线/混淆矩阵/指标/权重
PLUGIN_DIR = ALGO_DIR / "plugins"          # 上位机算法插件


@dataclass
class DataConfig:
    """选哪些数据。"""

    dataset: str = "DB2"           # DB2：12 通道、40 位受试者、2 kHz
    # 换成自己采的数据：dataset="custom"，再指目录和文件名规则
    custom_dir: str = ""
    custom_pattern: str = "*.npz"
    custom_subject_regex: str = r"[Ss](\d+)"
    exercise: int = 1              # 1 = 练习 B（17 个手部动作，主实验），2/3 = C/D
    emg_channels: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)   # 手环就 8 路，只取 1-8
    subjects: Tuple[int, ...] = tuple(range(1, 41))
    exclude_subjects: Tuple[int, ...] = (20,)
    use_restimulus: bool = True    # 官方重标注版本，时间对齐好一些
    # "ninapro" 是 18 类；"app6" 按语义映射到上位机 6 个手势，对不上的动作丢掉
    label_mode: str = "ninapro"
    angle_source: str = "glove"
    angle_exclude_channels: Tuple[int, ...] = (20,)
    angle_smooth_hz: float = 5.0   # 关节角低通，0 = 不滤。手部姿态基本在 5 Hz 以内
    # 按第几次重复划分，别随机切窗口。相邻窗口 50% 重叠，随机分等于把同一段
    # 动作同时放进训练和测试，准确率会虚高一大截
    train_repetitions: Tuple[int, ...] = (1, 3, 4)
    val_repetitions: Tuple[int, ...] = (6,)
    test_repetitions: Tuple[int, ...] = (2, 5)

    @property
    def subject_list(self):
        drop = set(self.exclude_subjects)
        return [s for s in self.subjects if s not in drop]

    @property
    def emg_slice(self):
        return [c - 1 for c in self.emg_channels]

    @property
    def angle_keep(self):
        drop = set(self.angle_exclude_channels)
        return [c - 1 for c in range(1, 23) if c not in drop]

    def cache_path(self, subject: int) -> Path:
        return CACHE_DIR / f"{self.dataset}_s{subject}_E{self.exercise}.npz"


@dataclass
class PreprocessConfig:
    """滤波参数，跟固件和上位机 signal_processor.py 对齐。"""

    fs: int = 2000
    bandpass: Tuple[float, float] = (20.0, 450.0)
    notch: float = 50.0
    notch_q: float = 30.0
    detrend: bool = True
    # "online" 用上位机那套因果滤波，训练和部署一条链路，默认就它；
    # "offline" 是零相位 filtfilt，数字好看但实机上会有域偏移
    style: str = "online"
    norm: str = "rolling"          # "rolling" 滚动标准化（跟插件一致）/ "global" 整段
    norm_window_s: float = 6.0     # 滚动窗口长度，得跟插件里对上


@dataclass
class WindowConfig:
    """滑窗分段。"""

    length: int = 200              # W=200，2000 Hz 下正好 100 ms
    stride_train: int = 200        # 不重叠，CPU 上省时间，精度基本不掉
    stride_val: int = 200
    stride_test: int = 50          # 25 ms，75% 重叠，跟项目书一致
    drop_unlabeled: bool = True    # 丢掉没标签的采样点
    angle_target: str = "tail"     # 回归目标取窗口最后 25 ms
    # 打开后窗口内 200 点必须落在同一个重复段，跨边界的全丢掉，每个受试者少两三个窗口
    require_same_repetition: bool = False


@dataclass
class ModelConfig:
    """CNN-Transformer 结构。"""

    conv1_channels: int = 32
    conv2_channels: int = 64       # = d_model
    kernel_size: int = 5
    d_model: int = 64
    n_heads: int = 8
    n_layers: int = 2
    dim_feedforward: int = 128     # 前馈是深度可分离卷积，轻量
    dropout: float = 0.2
    use_pos_encoding: bool = True
    n_classes: int = 18            # 休息 + 17 个动作
    n_angles: int = 21             # 22 路去掉第 20 路
    multi_task: bool = False       # 打开后同时回归关节角


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128          # 项目书写 32；CPU 上批大一点跑得快，精度差不多
    lr: float = 1e-3
    weight_decay: float = 1e-4
    early_stop_patience: int = 5
    cosine_annealing: bool = True
    label_smoothing: float = 0.02
    class_weight: str = "none"     # "balanced" 按类倒数加权，压一下"一直猜休息"
    gesture_loss_weight: float = 1.0
    angle_loss_weight: float = 0.2
    calibrate: bool = True         # 连续输出时用验证集拟合逐通道仿射
    augment_noise_snr_db: Tuple[float, float] = (10.0, 30.0)
    augment_time_flip: bool = True
    # 通道重排项目书里写了，但实测会把电极和通道的对应关系打乱，8 通道学不动，
    # 默认关掉，要试就加 --channel-shuffle
    augment_channel_shuffle: bool = False
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"           # auto / cpu / cuda


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    pre: PreprocessConfig = field(default_factory=PreprocessConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


# 练习 B 的 17 个动作，混淆矩阵和报告里用
DB2_EX1_NAMES = {
    0: "休息",
    1: "拇指竖起",
    2: "食指中指伸",
    3: "无名指小指屈",
    4: "拇指对指小指",
    5: "五指张开",
    6: "握拳",
    7: "食指伸出",
    8: "并指内收",
    9: "旋后-中指轴",
    10: "旋前-中指轴",
    11: "旋后-小指轴",
    12: "旋前-小指轴",
    13: "腕屈",
    14: "腕伸",
    15: "桡偏",
    16: "尺偏",
    17: "握拳腕伸",
}

# 上位机 code -> NinaPro 动作号，挑的是语义最接近的那个
APP_GESTURE_MAP = {
    1: 6,    # 握拳     <- 6 握拳
    2: 5,    # 十指张开 <- 5 五指张开
    3: 4,    # OK手势   <- 4 拇指对指（形态最接近）
    4: 1,    # 比大拇指 <- 1 拇指竖起
    5: 2,    # 比耶     <- 2 食指中指伸
    6: 3,    # 捏合     <- 3 无名指小指屈（近似）
}
APP_GESTURE_NAMES = {0: "休息", 1: "握拳", 2: "十指张开", 3: "OK手势",
                     4: "比大拇指", 5: "比耶", 6: "捏合"}
