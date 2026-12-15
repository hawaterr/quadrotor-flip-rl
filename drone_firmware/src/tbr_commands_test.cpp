// Thrust + body rate bench test, PROPS OFF: arm, then command roll, pitch, yaw and thrust for 2 s each, then disarm.
//
// THE MOTORS START BY THEMSELVES 10 s after power-on (battery, USB unplugged). To stop early, unplug the battery.
// Betaflight setup: configs/betaflight_tbr_commands_test.txt
// Command: pio run -e tbr_commands_test -t upload
// LED: slow blink = countdown, solid = sending a step, fast blink = no FC reply or arming refused, off = done.

#include <Arduino.h>

#include "msp.h"
#include "tbr_commands.h"

constexpr uint32_t FC_BAUD = 115200;
constexpr uint32_t FC_TIMEOUT_MS = 50;
constexpr uint32_t SEND_PERIOD_MS = 20;
constexpr uint32_t COUNTDOWN_MS = 10000;
constexpr uint32_t STEP_MS = 2000;
constexpr uint32_t PAUSE_MS = 1000;
constexpr uint32_t SLOW_BLINK_MS = 500;
constexpr uint32_t FAST_BLINK_MS = 100;

constexpr uint8_t LED_ON = LOW;  // the XIAO's LED lights when its pin is low
constexpr uint8_t LED_OFF = HIGH;

struct Command {
  float throttle;          // 0 to 1
  float roll, pitch, yaw;  // rad/s
};

constexpr Command NEUTRAL = {0.0f, 0.0f, 0.0f, 0.0f};
// Keep throttle below 0.25, where Betaflight's airmode latches on.
constexpr Command STEPS[] = {
    {0.15f, 2.0f, 0.0f, 0.0f},  // roll: motors 3, 4 speed up
    {0.15f, 0.0f, 2.0f, 0.0f},  // pitch: 1, 3
    {0.15f, 0.0f, 0.0f, 2.0f},  // yaw: 1, 4 (2, 3 if yaw_motors_reversed)
    {0.20f, 0.0f, 0.0f, 0.0f},  // thrust: all four
};

HardwareSerial &fc = Serial1;
static bool armingFailed = false;

static void setLed(bool on) { digitalWrite(LED_BUILTIN, on ? LED_ON : LED_OFF); }

static void blink(uint32_t halfPeriodMs) { setLed((millis() / halfPeriodMs) % 2); }

static bool send(const Command &c, bool armed) {
  const uint32_t start = millis();
  const bool ok = sendTbr(fc, c.throttle, c.roll, c.pitch, c.yaw, armed);
  const uint32_t elapsed = millis() - start;
  if (elapsed < SEND_PERIOD_MS) delay(SEND_PERIOD_MS - elapsed);
  return ok;
}

static void hold(const Command &c, uint32_t ms) {
  for (uint32_t start = millis(); millis() - start < ms;) send(c, true);
}

static bool isArmed() {
  uint8_t status[10];
  return mspRequest(fc, MSP_STATUS, status, sizeof(status), nullptr, 0) && (status[6] & 1);  // first flight mode flag = ARM
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  fc.begin(FC_BAUD, SERIAL_8N1, D7, D6);  // RX, TX
  fc.setTimeout(FC_TIMEOUT_MS);

  for (uint32_t start = millis(); millis() - start < COUNTDOWN_MS;) {
    blink(send(NEUTRAL, false) ? SLOW_BLINK_MS : FAST_BLINK_MS);
  }

  setLed(false);
  hold(NEUTRAL, PAUSE_MS);  // arm
  armingFailed = !isArmed();
  if (armingFailed) return;

  for (const Command &step : STEPS) {
    setLed(true);
    hold(step, STEP_MS);
    setLed(false);
    hold(NEUTRAL, PAUSE_MS);
  }
}

void loop() {
  send(NEUTRAL, false);
  if (armingFailed) blink(FAST_BLINK_MS);
}
