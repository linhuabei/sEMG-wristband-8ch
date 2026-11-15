#pragma once

namespace diag {

// READ 命令读这几个脚时不是看电平，而是看灯/IMU/总线
int readSpecialPin(int pin);

// 两条 I2C 都扫一遍，GP01/03 和 GP04/05
void scanI2C();

}  // namespace diag
