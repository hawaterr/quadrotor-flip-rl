// Motor bench test, PROPS OFF: spin motors 1-4 one at a time for 1 s, at 5, 10, 20, then 40 % throttle, then stop.
//
// Runs on its own at power-on (USB unplugged, battery powers FC + ESP32). The LED is the only feedback:
// fast blink = waiting for FC/ESCs to boot, solid = a motor is spinning, slow blink = done.
// Command: pio run -e motor_test -t upload

#include <Arduino.h>

#include "msp.h"

constexpr uint32_t FC_BAUD = 115200;
constexpr uint32_t FC_TIMEOUT_MS = 50;
constexpr uint32_t BOOT_WAIT_MS = 5000;
constexpr uint32_t SPIN_MS = 1000;
constexpr uint32_t PAUSE_MS = 500;
constexpr uint32_t RESEND_MS = 50;  // resend while spinning so a lost frame doesn't matter

constexpr uint8_t NUM_MOTORS = 4;
constexpr uint16_t MOTOR_STOP = 1000;
constexpr uint16_t SPEEDS[] = {1050, 1100, 1200, 1400};  // throttle above idle doubles each round

constexpr uint8_t LED_ON = LOW;  // the XIAO's LED lights when its pin is low
constexpr uint8_t LED_OFF = HIGH;

HardwareSerial &fc = Serial1;

// Hold `motor` (0-based, -1 = none) at `value` and the others stopped, for `ms`.
static void setMotors(int motor, uint16_t value, uint32_t ms) {
  uint16_t motors[8];  // MSP_SET_MOTOR always carries 8 motors
  for (uint16_t &m : motors) m = MOTOR_STOP;
  if (motor >= 0) motors[motor] = value;
  for (uint32_t start = millis(); millis() - start < ms; delay(RESEND_MS)) {
    mspRequest(fc, MSP_SET_MOTOR, nullptr, 0, motors, sizeof(motors));
  }
}

static void blink(uint32_t halfPeriodMs) { digitalWrite(LED_BUILTIN, (millis() / halfPeriodMs) % 2 ? LED_ON : LED_OFF); }

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  fc.begin(FC_BAUD, SERIAL_8N1, D7, D6);  // RX, TX
  fc.setTimeout(FC_TIMEOUT_MS);

  for (uint32_t start = millis(); millis() - start < BOOT_WAIT_MS;) blink(100);

  for (uint16_t speed : SPEEDS) {
    for (int motor = 0; motor < NUM_MOTORS; motor++) {
      digitalWrite(LED_BUILTIN, LED_ON);
      setMotors(motor, speed, SPIN_MS);
      digitalWrite(LED_BUILTIN, LED_OFF);
      setMotors(-1, MOTOR_STOP, PAUSE_MS);
    }
  }
}

void loop() { blink(1000); }
