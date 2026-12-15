// MSP v1: the request/response protocol Betaflight speaks over UART.

#pragma once

#include <Arduino.h>

constexpr uint8_t MSP_STATUS = 101;
constexpr uint8_t MSP_RAW_IMU = 102;
constexpr uint8_t MSP_ATTITUDE = 108;
constexpr uint8_t MSP_SET_RAW_RC = 200;  // payload: uint16 per channel (1000-2000)

// Send `cmd` with an optional payload and copy the first `outLen` bytes of the reply into `out`.
// False on timeout, error reply, too short a reply or bad checksum.
// `out` and `payload` can be int16 arrays: MSP and the ESP32 are both little-endian.
bool mspRequest(Stream &port, uint8_t cmd, void *out, uint8_t outLen, const void *payload, uint8_t payloadLen);
