#pragma once

#include <Arduino.h>

#include "../app/config.h"

namespace ads {

// 配好 GPIO/SPI/寄存器，返回芯片 ID，正常是 0x92
uint8_t initAll();

// RDATAC 下读一帧，8 通道 24bit
bool readChannels(int32_t ch[EMG_CHANNELS]);

// 采样率/增益/测试信号一变就把寄存器整片重写
void configure();

void startConversion();
void stopConversion();

void setSampleRate(uint16_t sps);
uint16_t sampleRate();

// 只认 1/2/3/4/6/8/12，别的一律返回 false
bool setGainByValue(int gain);
uint8_t gainValue();

void setTestSignal(bool on);
bool testSignal();

uint8_t readRegister(uint8_t reg);
void writeRegister(uint8_t reg, uint8_t val);

void debugReport(bool streaming);
void spiBusReport();
void spiTest();

}  // namespace ads
