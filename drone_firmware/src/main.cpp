// Read IMU and attitude from a Betaflight FC over MSP (UART) and print them over USB serial.
//
// Wiring: D6 (GPIO43, TX) -> FC RX, D7 (GPIO44, RX) -> FC TX, common GND.
// Command: pio run -t upload -t monitor

#include <Arduino.h>

#include "msp.h"

constexpr uint32_t USB_BAUD = 115200;
constexpr uint32_t FC_BAUD = 115200;  // must match the MSP baud in Betaflight's Ports tab
constexpr uint32_t FC_TIMEOUT_MS = 50;
constexpr uint32_t PRINT_PERIOD_MS = 50;
constexpr uint32_t BLINK_HALF_PERIOD_MS = 500;

HardwareSerial &fc = Serial1;

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(USB_BAUD);
  fc.begin(FC_BAUD, SERIAL_8N1, D7, D6);  // RX, TX
  fc.setTimeout(FC_TIMEOUT_MS);
}

void loop() {
  digitalWrite(LED_BUILTIN, (millis() / BLINK_HALF_PERIOD_MS) % 2);  // shows the firmware is running

  int16_t imu[9];  // acc xyz, gyro xyz, mag xyz
  int16_t att[3];  // roll, pitch (0.1 deg), yaw (deg)
  if (mspRequest(fc, MSP_RAW_IMU, imu, sizeof(imu), nullptr, 0) &&
      mspRequest(fc, MSP_ATTITUDE, att, sizeof(att), nullptr, 0)) {
    Serial.printf("acc %6d %6d %6d | gyro %6d %6d %6d | roll %6.1f pitch %6.1f yaw %4d\n", imu[0], imu[1], imu[2],
                  imu[3], imu[4], imu[5], att[0] / 10.0, att[1] / 10.0, att[2]);
  } else {
    Serial.println("no/bad reply from FC");
  }
  delay(PRINT_PERIOD_MS);
}
