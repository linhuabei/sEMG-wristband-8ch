#pragma once

#include <Arduino.h>

namespace cmd {

// 上位机通过 BLE 写过来的一行文本，交给这儿解析
void handle(const String &command);

}  // namespace cmd
