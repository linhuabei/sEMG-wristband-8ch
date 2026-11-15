#pragma once

#include <stddef.h>
#include <stdint.h>

namespace emg {

// 不直接依赖 BLE，发送函数由上层注入，这样 PC 上也能跑单测
using Sender = bool (*)(const uint8_t *data, size_t len);

void setSender(Sender sender);

void configure(bool bits24, uint8_t framesPerNotify);
void reset();       // 开采集时清 seq 和统计
void resetBatch();  // 停采集时把没发完的半包丢掉，累计数不清

void append(const int32_t ch[8]);
void flush();

size_t frameLength();
bool bits24();
uint8_t framesPerNotify();

uint32_t frameCount();
uint32_t packetCount();
uint32_t failCount();

}  // namespace emg
