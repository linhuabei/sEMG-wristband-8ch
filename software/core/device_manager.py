<<<<<<< HEAD
"""设备通信（只走 BLE）：扫描、连接，再把解析好的 EMG 帧转给信号处理。"""
=======
"""
设备通信管理模块 - BLE版本

数据来源：连接 ESP32 后固件自动开始 ADS1298 流式采集，
二进制帧在 ESP32Controller 中解析后经 emg_data_received 送达。

（注：早期版本内置过"测试模式"模拟波形，现已删除——数据必须来自真实硬件。）
"""
>>>>>>> 6809a3ec6d59a250691456d98fb7ad698656ee4f
import asyncio
import re
import threading
import time

import numpy as np
from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from core.emg_protocol import normalize_raw
from core.esp32_controller import ESP32Controller, ConnectionState

# 固件回的一行：IMU:AX=0.012,AY=-0.003,AZ=0.998,GX=0.12,GY=-0.34,GZ=0.05
_IMU_RE = re.compile(
    r"IMU:AX=(-?[\d.]+),AY=(-?[\d.]+),AZ=(-?[\d.]+),"
    r"GX=(-?[\d.]+),GY=(-?[\d.]+),GZ=(-?[\d.]+)"
)


class DeviceManager(QObject):
    """设备管理器，只走 BLE。"""

    connection_changed = pyqtSignal(bool)
    data_received = pyqtSignal(np.ndarray)
    devices_found = pyqtSignal(list)
    error_occurred = pyqtSignal(str)
    pin_status_updated = pyqtSignal(dict)
    esp_response = pyqtSignal(str)
    emg_config_changed = pyqtSignal(int, int, int)  # sps, bits, channels
    imu_sample = pyqtSignal(dict)      # ax/ay/az (g) + gx/gy/gz (dps) + t
    imu_unavailable = pyqtSignal(str)  # IMU 读不到时的原因

    def __init__(self):
        super().__init__()
        self.connected = False
        self.connection_type = None

        self.esp32 = ESP32Controller()
        self.esp32.connection_state_changed.connect(self._on_ble_state_changed)
        self.esp32.error_occurred.connect(self.error_occurred.emit)
        self.esp32.response_received.connect(self._on_text_response)
        self.esp32.emg_data_received.connect(self._on_emg_frame)
        self.esp32.emg_config_changed.connect(self.emg_config_changed)

        self.loop = None
        self._thread = None

        # 最新一帧，归一化后的 float32
        self._latest_emg_data = None

<<<<<<< HEAD
        # IMU 20Hz 轮询，够画姿态了；读不到会自己停
=======
        # IMU 轮询（20 Hz，够姿态了）
>>>>>>> 6809a3ec6d59a250691456d98fb7ad698656ee4f
        self._imu_polling = False
        self._imu_poll_pending = False
        self._imu_timer = QTimer(self)
        self._imu_timer.setInterval(50)
        self._imu_timer.timeout.connect(self._poll_imu)

    def scan_devices(self):
        def scan_task():
            try:
                loop = asyncio.new_event_loop()
                found = loop.run_until_complete(self.esp32.scan_devices())
                self.devices_found.emit(found)
                loop.close()
            except Exception as e:
                self.error_occurred.emit(f"扫描失败: {e}")

        threading.Thread(target=scan_task, daemon=True).start()

    def connect_device(self, device_info):
        """连上后自动开始采集。事件循环只建一次，断线重连也在这个循环里跑。"""
        if self.loop is not None and self._thread is not None and self._thread.is_alive():
            asyncio.run_coroutine_threadsafe(
                self._connect_and_stream(device_info), self.loop
            )
            return

        self._thread = threading.Thread(
            target=self._run_loop, args=(device_info,), daemon=True
        )
        self._thread.start()

    def _run_loop(self, device_info):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        try:
            loop.run_until_complete(self._connect_and_stream(device_info))
            loop.run_forever()
        except Exception as e:
            self.error_occurred.emit(f"连接失败: {e}")
        finally:
            if self.loop is loop:
                self.loop = None

    async def _connect_and_stream(self, device_info):
        """首次连接和断线重连都走这里。"""
        try:
            success = await self.esp32.connect(device_info['address'])
            if not success:
                self.error_occurred.emit("连接失败，请确认设备已开机且处于有效范围内")
                return
            self.connected = True
            self.connection_type = 'ble'
            self.connection_changed.emit(True)
            # 不等它，界面该动还是动
            asyncio.create_task(self._auto_start_emg())
        except Exception as e:
            self.error_occurred.emit(f"连接失败: {e}")

    async def _auto_start_emg(self):
        """连上就开采集，老固件没这个命令就提示一下，不因此掉线。"""
        try:
            await asyncio.sleep(0.3)
            response = await self.esp32.start_emg()
            self.esp_response.emit(response)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.error_occurred.emit(f"自动开启采集失败: {e}")

    def _on_emg_frame(self, raw_frame):
        data = normalize_raw(raw_frame)
        self._latest_emg_data = data
        self.data_received.emit(data)

    def set_imu_polling(self, enabled):
        self._imu_polling = bool(enabled)
        if self._imu_polling and self.connected:
            self._imu_timer.start()
        else:
            self._imu_timer.stop()

    def _poll_imu(self):
        if not self.connected:
            self._imu_timer.stop()
            return
        self._imu_poll_pending = True
        self.send_esp_command("IMU")

    def _on_text_response(self, text):
        if text.startswith("IMU:"):
            match = _IMU_RE.search(text)
            if match:
                vals = [float(v) for v in match.groups()]
                self.imu_sample.emit({
                    "ax": vals[0], "ay": vals[1], "az": vals[2],
                    "gx": vals[3], "gy": vals[4], "gz": vals[5],
                    "t": time.time(),
                })
            if self._imu_poll_pending:
                self._imu_poll_pending = False
                return          # 轮询回来的别往命令台刷，不然日志全是 IMU
        elif text.startswith("ERROR: IMU"):
            self._imu_poll_pending = False
            self.set_imu_polling(False)
            self.imu_unavailable.emit(text)
        self.esp_response.emit(text)

    def disconnect_device(self):
        if self.connected and self.loop:
            async def _stop_and_close():
                try:
                    await asyncio.wait_for(self.esp32.stop_emg(), timeout=0.8)
                except Exception:
                    pass
                try:
                    await self.esp32.disconnect()
                except Exception:
                    pass
            try:
                asyncio.run_coroutine_threadsafe(_stop_and_close(), self.loop)
            except Exception:
                pass

        self.connected = False
        self.connection_changed.emit(False)

    def send_esp_command(self, cmd):
        if self.loop:
            async def _send():
                try:
                    response = await self.esp32.send_command(cmd)
                    self.esp_response.emit(response)
                except Exception as e:
                    self.error_occurred.emit(str(e))
                    # 发不出去说明链路已经没了，顺手把界面状态改过来
                    if not self.esp32.is_connected:
                        self._mark_disconnected()
            asyncio.run_coroutine_threadsafe(_send(), self.loop)
        else:
            self.error_occurred.emit(f"设备未连接，命令未发送: {cmd}")
            self._mark_disconnected()

    def _mark_disconnected(self):
        if not self.connected:
            return
        self.connected = False
        self.connection_changed.emit(False)

    def set_pin(self, pin, value):
        self.send_esp_command(f"PIN{pin}={value}")

    def read_pin(self, pin):
        self.send_esp_command(f"READ{pin}")

    def read_all_status(self):
        self.send_esp_command("ALL")

    def scan_i2c(self):
        self.send_esp_command("I2C_SCAN")

    def spi_test(self):
        self.send_esp_command("SPI_TEST")

    def start_emg(self):
        self.send_esp_command("EMG_START")

    def stop_emg(self):
        self.send_esp_command("EMG_STOP")

    def ads_init(self):
        self.send_esp_command("ADS_INIT")

    def read_imu(self):
        self.send_esp_command("IMU")

    def set_emg_sps(self, sps):
        self.send_esp_command(f"EMG_SPS={int(sps)}")

    def led_on(self):
        self.set_pin(8, 1)

    def led_off(self):
        self.set_pin(8, 0)

    def _on_ble_state_changed(self, state):
        if state == ConnectionState.CONNECTED:
            self.connected = True
        elif state in (ConnectionState.DISCONNECTED, ConnectionState.ERROR):
            self.connected = False
            self.connection_changed.emit(False)
