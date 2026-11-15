"""八通道实时波形页。"""
import csv
import os
import time

from core.paths import data_dir as user_data_dir

import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QSizePolicy, QMenu, QAction,
                             QPushButton, QButtonGroup)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
import pyqtgraph as pg

from ui.themes.pixel_theme import PixelTheme


class ChannelMonitorView(QWidget):
    """8 路滚动波形，带录制和采样率切换。"""

    def __init__(self, signal_processor):
        super().__init__()
        self.signal_processor = signal_processor
        self.channels = 8
        self.buffer_size = 800
        self.data_buffers = [np.zeros(self.buffer_size) for _ in range(8)]
        self.current_index = 0
        self.has_data = False
        self.ch_colors = list(PixelTheme.TRACE_COLORS)
        self._rate_callback = None
        self._start_callback = None
        self._stop_callback = None
        self._rate_buttons = {}
        self.recording = False
        self._csv_file = None
        self._csv_writer = None
        self._rec_count = 0
        self._rec_path = None
        self.sample_rate = 1000

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)

        self.fps_badge = PixelTheme.badge(
            "接收：-- 帧/s", PixelTheme.COLORS['text_secondary']
        )
        self.fs_badge = PixelTheme.badge("1000 Hz", PixelTheme.COLORS['secondary'])

        # 这几个控件实际摆在右侧的 control_panel 里，这里只管建出来
        self.ctrl_box = QWidget(self)
        ctrl = QHBoxLayout(self.ctrl_box)
        ctrl.setContentsMargins(0, 0, 0, 0)
        ctrl.setSpacing(6)
        self.btn_acq_start = QPushButton("开始采集")
        self.btn_acq_start.setObjectName("acqStartBtn")
        self.btn_acq_start.setCursor(Qt.PointingHandCursor)
        self.btn_acq_start.clicked.connect(self._on_acq_start)
        ctrl.addWidget(self.btn_acq_start)
        self.btn_acq_stop = QPushButton("停止采集")
        self.btn_acq_stop.setObjectName("acqStopBtn")
        self.btn_acq_stop.setCursor(Qt.PointingHandCursor)
        self.btn_acq_stop.clicked.connect(self._on_acq_stop)
        ctrl.addWidget(self.btn_acq_stop)

        self.btn_rec = QPushButton("开始录制")
        self.btn_rec.setObjectName("recBtn")
        self.btn_rec.setCursor(Qt.PointingHandCursor)
        self.btn_rec.clicked.connect(self._on_rec_clicked)
        ctrl.addWidget(self.btn_rec)

        self.rate_box = QWidget()
        rate_lay = QHBoxLayout(self.rate_box)
        rate_lay.setContentsMargins(0, 0, 0, 0)
        rate_lay.setSpacing(2)
        self.rate_group = QButtonGroup(self)
        self.rate_group.setExclusive(True)
        for sps in (1000, 2000):
            btn = QPushButton(f"{sps} Hz")
            btn.setObjectName("rateBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(30)
            btn.clicked.connect(lambda checked, s=sps: self._on_rate_clicked(s))
            self._rate_buttons[sps] = btn
            self.rate_group.addButton(btn)
            rate_lay.addWidget(btn)
        self.set_rate_control_enabled(False)

        # 徽标也挪去右侧了，页面只留标题和波形
        header, _ = PixelTheme.page_header(
            "连接与监视",
            "连接设备后显示 8 通道实时波形 · 滤波开关见右侧「硬件控制 → 滤波」",
            badges=[],
        )
        root.addLayout(header)

        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plot_widget.setBackground('#ffffff')
        self.plot_widget.setMinimumHeight(320)

        self.plots = []
        self.curves = []
        for i in range(8):
            plot = self.plot_widget.addPlot(row=i // 2, col=i % 2)
            plot.showGrid(x=True, y=True, alpha=0.16)
            plot.setYRange(-1.2, 1.2)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setTitle(f'CH{i + 1}', color=self.ch_colors[i], size='11pt')
            plot.scene().sigMouseClicked.connect(self._on_mouse_clicked)

            y_axis = plot.getAxis('left')
            y_axis.setPen(pg.mkPen('#d3dde7'))
            y_axis.setTextPen('#5f7083')
            y_axis.setWidth(52)
            y_axis.setStyle(tickLength=-4)
            y_axis.setTickFont(QFont("Microsoft YaHei", 10))

            x_axis = plot.getAxis('bottom')
            x_axis.setPen(pg.mkPen('#d3dde7'))
            x_axis.setTextPen('#5f7083')
            x_axis.setStyle(tickLength=-4)
            x_axis.setTickFont(QFont("Microsoft YaHei", 10))

            curve = plot.plot(pen=pg.mkPen(color=self.ch_colors[i], width=1.4))
            self.plots.append(plot)
            self.curves.append(curve)

        # 8 路贴太紧会糊成一片，间距给大点
        self.plot_widget.ci.layout.setContentsMargins(2, 8, 2, 0)
        self.plot_widget.ci.layout.setSpacing(14)

        root.addWidget(self.plot_widget, 1)

        bottom_bar = QHBoxLayout()
        bottom_bar.setContentsMargins(2, 0, 2, 0)
        hint = QLabel("波形按满量程归一化 · 标题显示实时 RMS · 右键菜单可自动缩放")
        hint.setObjectName("hintText")
        bottom_bar.addWidget(hint)
        bottom_bar.addStretch()
        self.rec_label = QLabel("录制：未开始")
        self.rec_label.setObjectName("recLabel")
        root.addLayout(bottom_bar)

        self.frame_count = 0
        self.fps_timer = QTimer(self)
        self.fps_timer.timeout.connect(self._calc_fps)
        self.fps_timer.start(1000)
        self.update_timer = QTimer(self)
        self.update_timer.timeout.connect(self._update_plots)
        self.update_timer.start(33)
        self.stats_timer = QTimer(self)
        self.stats_timer.timeout.connect(self._update_ch_stats)
        self.stats_timer.start(500)

    def _on_mouse_clicked(self, event):
        if event.button() == Qt.RightButton:
            pt = event.screenPos().toPoint()
            for plot in self.plots:
                if plot.isVisible():
                    menu = QMenu(self)
                    menu.setFont(QFont("Microsoft YaHei", 10))
                    act_auto = QAction("自动缩放", self)
                    act_auto.triggered.connect(lambda checked, p=plot: p.autoRange())
                    act_reset = QAction("重置视图", self)
                    act_reset.triggered.connect(
                        lambda checked, p=plot: p.setYRange(-1.2, 1.2)
                    )
                    menu.addAction(act_auto)
                    menu.addAction(act_reset)
                    menu.exec_(pt)
                    event.accept()
                    return

    def update_plot(self, filtered_data):
        self.has_data = True
        for i in range(8):
            self.data_buffers[i][self.current_index] = filtered_data[i]
        self.current_index = (self.current_index + 1) % self.buffer_size
        self.frame_count += 1
        # 录的就是屏幕上这份滤波数据
        if self.recording and self._csv_writer is not None:
            row = [f"{time.time():.6f}"]
            row += [f"{float(v):.6f}" for v in filtered_data]
            self._csv_writer.writerow(row)
            self._rec_count += 1
            if self._rec_count % 1000 == 0:
                self._update_rec_label()

    def _update_plots(self):
        for i in range(8):
            if self.plots[i].isVisible():
                self.curves[i].setData(
                    np.roll(self.data_buffers[i], -self.current_index)
                )

    def _calc_fps(self):
        self.fps_badge.setText(f"接收 {self.frame_count} 帧/s")
        self.frame_count = 0

    def _update_ch_stats(self):
        if not self.has_data:
            return
        for i in range(self.channels):
            data = np.roll(self.data_buffers[i], -self.current_index)
            rms = float(np.sqrt(np.mean(data * data)))
            if self.plots[i].isVisible():
                self.plots[i].setTitle(
                    f'CH{i + 1} · RMS {rms:.3f}',
                    color=self.ch_colors[i], size='11pt'
                )

    def apply_trace_colors(self, colors):
        palette = list(colors)
        while len(palette) < self.channels:
            palette.extend(palette)
        self.ch_colors = palette[:self.channels]
        for i in range(self.channels):
            self.curves[i].setPen(pg.mkPen(color=self.ch_colors[i], width=1.4))
            if not self.has_data:
                self.plots[i].setTitle(
                    f'CH{i + 1}', color=self.ch_colors[i], size='11pt'
                )
        if self.has_data:
            self._update_ch_stats()

    def clear_data(self):
        # 换模式时不清一下，波形会带着上一段的残留
        self.has_data = False
        self.current_index = 0
        self.frame_count = 0
        for i in range(self.channels):
            self.data_buffers[i][:] = 0.0
        for i in range(self.channels):
            self.plots[i].setTitle(
                f'CH{i + 1}', color=self.ch_colors[i], size='11pt'
            )

    def set_sampling_rate(self, rate):
        self.sample_rate = int(rate)
        self.fs_badge.setText(f"{int(rate)} Hz")
        self.set_current_rate(int(rate))

    def set_acquisition_control(self, start_cb, stop_cb):
        """主窗口把开始/停止采集的回调塞进来。"""
        self._start_callback = start_cb
        self._stop_callback = stop_cb

    def set_rate_control(self, callback):
        self._rate_callback = callback

    def set_rate_control_enabled(self, enabled):
        for btn in self._rate_buttons.values():
            btn.setEnabled(bool(enabled))
        self.btn_acq_start.setEnabled(bool(enabled))
        self.btn_acq_stop.setEnabled(bool(enabled))
        self.btn_rec.setEnabled(bool(enabled))
        if not enabled and self.recording:
            self._stop_recording()   # 断开连接时别留个半截文件

    def set_current_rate(self, sps):
        btn = self._rate_buttons.get(int(sps))
        if btn is not None:
            btn.setChecked(True)

    def _on_acq_start(self):
        if self._start_callback is not None:
            self._start_callback()

    def _on_acq_stop(self):
        if self._stop_callback is not None:
            self._stop_callback()

    def _on_rec_clicked(self):
        if self.recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if self.recording:
            return
        rec_dir = user_data_dir("recordings")
        name = time.strftime("sEMG_%Y%m%d_%H%M%S.csv")
        path = os.path.join(rec_dir, name)

        self._csv_file = open(path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        header = ["timestamp"]
        header += [f"CH{i + 1}" for i in range(self.channels)]
        self._csv_writer.writerow(header)

        self.recording = True
        self._rec_path = path
        self._rec_count = 0
        self.btn_rec.setText("停止录制")
        self.btn_rec.setStyleSheet(
            "QPushButton#recBtn {"
            "background-color:#b3261e;color:#ffffff;"
            "border:1px solid #b3261e;border-radius:4px;"
            "padding:6px 14px;font-weight:bold;"
            "}"
        )
        self.rec_label.setStyleSheet("color:#b3261e;font-size:13px;font-weight:bold;")
        self._update_rec_label()

    def _stop_recording(self):
        if self._csv_writer is not None:
            self._csv_file.flush()
            self._csv_file.close()
        self._csv_file = None
        self._csv_writer = None
        was_recording = self.recording
        self.recording = False
        self.btn_rec.setText("开始录制")
        self.btn_rec.setStyleSheet("")
        self.rec_label.setStyleSheet("")
        if was_recording and self._rec_path:
            self.rec_label.setText(
                f"已保存：{os.path.basename(self._rec_path)}"
                f"（{self._rec_count} 个采样点）"
            )
        else:
            self.rec_label.setText("录制：未开始")

    def _update_rec_label(self):
        if self.recording and self._rec_path:
            self.rec_label.setText(
                f"录制中：{self._rec_count} 个采样点 · "
                f"{os.path.basename(self._rec_path)}"
            )

    def _on_rate_clicked(self, sps):
        if self._rate_callback is not None:
            self._rate_callback(sps)
