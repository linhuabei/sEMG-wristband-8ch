#pragma once

#include <Arduino.h>

namespace ble {

using CommandHandler = void (*)(const String &cmd);
using ConnectionHandler = void (*)(bool connected);

void setHandlers(CommandHandler commandHandler,
                 ConnectionHandler connectionHandler);

void begin();

bool isConnected();
bool notify(const uint8_t *data, size_t len);
void sendText(const String &msg);

// 协商出来的 ATT MTU，没连上时是 23
uint16_t peerMtu();

}  // namespace ble
