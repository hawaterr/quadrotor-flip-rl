#include "tbr_commands.h"

#include "msp.h"

constexpr uint16_t RC_MIN = 1000;
constexpr uint16_t RC_MID = 1500;
constexpr uint16_t RC_MAX = 2000;

static uint16_t rateToRc(float rate) {
  return lroundf(RC_MID + (RC_MAX - RC_MID) * constrain(rate / MAX_RATE, -1.0f, 1.0f));
}

static uint16_t throttleToRc(float throttle) {
  return lroundf(RC_MIN + (RC_MAX - RC_MIN) * constrain(throttle, 0.0f, 1.0f));
}

bool sendTbr(Stream &port, float throttle, float roll, float pitch, float yaw, bool armed) {
  const uint16_t channels[] = {
      rateToRc(roll),
      rateToRc(pitch),
      throttleToRc(throttle),
      rateToRc(-yaw),  // Betaflight's yaw is positive to the right
      armed ? RC_MAX : RC_MIN,  // AUX1
      RC_MIN, RC_MIN, RC_MIN,   // AUX2-4
  };
  return mspRequest(port, MSP_SET_RAW_RC, nullptr, 0, channels, sizeof(channels));
}
