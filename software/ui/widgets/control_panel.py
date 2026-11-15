"""右侧控制栏。控制页摆常用操作，调试页放设备命令台。"""
import os
import subprocess

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel,
                             QPushButton, QScrollArea, QTabWidget,
                             QVBoxLayout, QWidget)

from core.paths import data_dir as user_data_dir
from ui.themes.pixel_theme import PixelTheme
from ui.widgets.imu_view import IMU面板


class 右侧控制栏(QFrame):
    """常驻右侧的控制栏。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("controlPanel")
        self.setFixedWidth(300)

        C = PixelTheme.COLORS
        self.setStyleSheet(
            "QFrame#controlPanel {"
            f"background-color:{C['surface']};"
            f"border-left:1px solid {C['border']};"
            "}"
            f"QLabel#ctrlGroupTitle {{color:{C['primary']};"
            "font-size:14px;font-weight:bold;background:transparent;}"
            f"QLabel#ctrlValue {{color:{C['text_primary']};"
            "font-size:15px;font-weight:bold;background:transparent;}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        outer.addWidget(self.tabs)

        self.tab_control = QWidget()
        ctrl_outer = QVBoxLayout(self.tab_control)
        ctrl_outer.setContentsMargins(0, 0, 0, 0)
        ctrl_outer.setSpacing(0)

        # 窗口矮的时候这页能滚
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        ctrl_outer.addWidget(scroll)

        self.body = QVBoxLayout(inner)
        self.body.setContentsMargins(12, 14, 12, 14)
        self.body.setSpacing(10)

        sub = QLabel("采集、录制与保存集中于此栏，切换页面时保持可用")
        sub.setObjectName("hintText")
        sub.setWordWrap(True)
        self.body.addWidget(sub)

        self.grp_device, self.lay_device = self._group("设备状态")
        self.grp_capture, self.lay_capture = self._group("采集（硬件）")
        self.grp_filter, self.lay_filter = self._group("滤波")
        self.grp_imu, self.lay_imu = self._group("IMU 姿态（LSM6DSR）")
        self.grp_record, self.lay_record = self._group("录制波形")
        self.grp_dataset, self.lay_dataset = self._group("自采数据集")
        self.grp_train, self.lay_train = self._group("标定采集")
        for card in (self.grp_device, self.grp_capture, self.grp_filter,
                     self.grp_imu,
                     self.grp_record, self.grp_dataset, self.grp_train):
            self.body.addWidget(card)
        self.body.addStretch(1)

        self.conn_label = QLabel("未连接")
        self.conn_label.setObjectName("ctrlValue")
        self.lay_device.addWidget(self.conn_label)
        self.device_name_label = QLabel("—")
        self.device_name_label.setObjectName("hintText")
        self.device_name_label.setWordWrap(True)
        self.lay_device.addWidget(self.device_name_label)

        self.chk_bandpass = QCheckBox("带通 20–450 Hz")
        self.chk_bandpass.setChecked(True)
        self.chk_bandpass.setCursor(Qt.PointingHandCursor)
        self.chk_notch = QCheckBox("带阻 50 Hz（工频陷波）")
        self.chk_notch.setChecked(True)
        self.chk_notch.setCursor(Qt.PointingHandCursor)
        self.lay_filter.addWidget(self.chk_bandpass)
        self.lay_filter.addWidget(self.chk_notch)
        ftip = QLabel("关闭后该级被旁路，波形为原始码值（直流阻断始终保留）")
        ftip.setObjectName("hintText")
        ftip.setWordWrap(True)
        self.lay_filter.addWidget(ftip)

        self.imu_panel = IMU面板()
        self.lay_imu.addWidget(self.imu_panel)

        self.tabs.addTab(self.tab_control, "控制")

        self.tab_debug = QWidget()
        self.debug_lay = QVBoxLayout(self.tab_debug)
        self.debug_lay.setContentsMargins(0, 0, 0, 0)
        self.debug_lay.setSpacing(0)
        self.tabs.addTab(self.tab_debug, "调试")

        # attach 时填
        self.monitor = None
        self.capture = None
        self.training = None

    def _group(self, title):
        card = QFrame()
        card.setObjectName("infoCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        cap = QLabel(title)
        cap.setObjectName("ctrlGroupTitle")
        lay.addWidget(cap)
        return card, lay

    @staticmethod
    def _pair(*widgets):
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for w in widgets:
            row.addWidget(w)
        return row

    def _open_btn(self, folder_name):
        显示名 = {
            "captured_data": "采集数据",
            "training_data": "训练数据",
            "recordings": "波形录制",
        }
        btn = QPushButton(f"打开 {显示名.get(folder_name, folder_name)} 目录")
        btn.setObjectName("funcBtn")
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(lambda: self._open_folder(folder_name))
        return btn

    @staticmethod
    def _open_folder(name):
        path = user_data_dir(name)
        try:
            os.startfile(path)          # Windows
        except Exception:
            try:
                subprocess.Popen(["explorer", path])
            except Exception:
                pass

    def attach(self, monitor, capture, training, debug_view=None):
        """把各页面的控件搬进来。"""
        self.monitor = monitor
        self.capture = capture
        self.training = training

        # 采样率和帧率徽标由监视页的定时器刷
        self.lay_device.addWidget(monitor.fs_badge)
        self.lay_device.addWidget(monitor.fps_badge)

        self.lay_capture.addLayout(
            self._pair(monitor.btn_acq_start, monitor.btn_acq_stop))
        self.lay_capture.addWidget(monitor.rate_box)

        self.lay_record.addLayout(self._pair(monitor.btn_rec))
        self.lay_record.addWidget(monitor.rec_label)
        self.lay_record.addWidget(self._open_btn("recordings"))

        self.lay_dataset.addLayout(
            self._pair(capture.btn_start, capture.btn_stop))
        self.lay_dataset.addWidget(capture.状态)
        self.lay_dataset.addWidget(capture.路径)
        self.lay_dataset.addWidget(self._open_btn("captured_data"))

        self.lay_train.addLayout(self._pair(training.sb, training.eb))
        tip = QLabel("动作提示见「用户迁移 → 标定采集」页")
        tip.setObjectName("hintText")
        tip.setWordWrap(True)
        self.lay_train.addWidget(tip)

        if debug_view is not None:
            self.debug_lay.addWidget(debug_view)

    def set_connected(self, connected, device_name=""):
        """连上或断开时更新状态，采集类操作跟着锁。"""
        C = PixelTheme.COLORS
        self.conn_label.setText("已连接" if connected else "未连接")
        self.conn_label.setStyleSheet(
            f"color:{C['success'] if connected else C['text_dim']};"
            "font-size:15px;font-weight:bold;background:transparent;"
        )
        self.device_name_label.setText(device_name or "—")
        # 滤波和调试页不锁，断线后还要看日志
        for card in (self.grp_capture, self.grp_record,
                     self.grp_dataset, self.grp_train):
            card.setEnabled(bool(connected))
