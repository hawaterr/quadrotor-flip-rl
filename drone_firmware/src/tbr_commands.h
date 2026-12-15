// Thrust + body rate (TBR) commands, sent to Betaflight as RC channels.

#pragma once

#include <Arduino.h>

constexpr float MAX_RATE = 15.0f;  // rad/s at full stick; must match the sim and Betaflight's rate profile

// throttle: 0 to 1. Rates: rad/s, x forward, y left, z up (as in the sim). False if the FC did not acknowledge.
// Call at 10 Hz or more, or Betaflight sees a lost signal.
bool sendTbr(Stream &port, float throttle, float roll, float pitch, float yaw, bool armed);
