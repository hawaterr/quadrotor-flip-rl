// MSP v1: the request/response protocol Betaflight speaks over UART.

#pragma once

#include <Arduino.h>

constexpr uint8_t MSP_RAW_IMU = 102;
constexpr uint8_t MSP_ATTITUDE = 108;

// Request `cmd` and copy the `len` byte reply into `out`; false on timeout, error reply, wrong size or bad checksum.
// `out` can be an int16 array: MSP and the ESP32 are both little-endian.
bool mspRequest(Stream &port, uint8_t cmd, void *out, uint8_t len);
