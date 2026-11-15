#pragma once

#include <Arduino.h>

namespace imu {

// 两条 I2C（GP01/03、GP04/05）和两个地址 0x6A/0x6B 都试，
// 认到就配成 416Hz，±4g / ±500dps
bool begin();

bool readRaw(int16_t raw[6]);

bool present();
uint8_t address();
uint8_t busId();

}  // namespace imu
