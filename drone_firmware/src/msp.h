// MSP v1: the request/response protocol Betaflight speaks over UART.

#pragma once

#include <Arduino.h>

constexpr uint8_t MSP_RAW_IMU = 102;
constexpr uint8_t MSP_ATTITUDE = 108;
constexpr uint8_t MSP_SET_MOTOR = 214;  // payload: 8 x uint16 (1000 = stop, 2000 = full), only works disarmed

// Send `cmd` with an optional payload and copy the `outLen` byte reply into `out`.
// False on timeout, error reply, wrong size or bad checksum.
// `out` and `payload` can be int16 arrays: MSP and the ESP32 are both little-endian.
bool mspRequest(Stream &port, uint8_t cmd, void *out, uint8_t outLen, const void *payload, uint8_t payloadLen);
