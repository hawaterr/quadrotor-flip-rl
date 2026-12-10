// Read IMU and attitude from a Betaflight FC over MSP (UART) and print them over USB serial.
//
// Wiring: D6 (GPIO43, TX) -> FC RX, D7 (GPIO44, RX) -> FC TX, common GND.
// Command: pio run -t upload -t monitor

#include <Arduino.h>

constexpr uint32_t USB_BAUD = 115200;
constexpr uint32_t FC_BAUD = 115200;  // must match the MSP baud in Betaflight's Ports tab
constexpr uint32_t FC_TIMEOUT_MS = 50;
constexpr uint32_t PRINT_PERIOD_MS = 50;
constexpr uint32_t BLINK_HALF_PERIOD_MS = 500;

constexpr uint8_t MSP_RAW_IMU = 102;
constexpr uint8_t MSP_ATTITUDE = 108;

HardwareSerial &fc = Serial1;

// MSP v1 request without payload: '$M<', size = 0, cmd, checksum (size ^ cmd = cmd).
void sendRequest(uint8_t cmd) {
  const uint8_t frame[] = {'$', 'M', '<', 0, cmd, cmd};
  fc.write(frame, sizeof(frame));
}

// Read one MSP v1 response for `cmd` into `payload`; false on timeout, error reply, wrong size or bad checksum.
bool readResponse(uint8_t cmd, uint8_t *payload, uint8_t len) {
  if (!fc.find("$M>")) return false;  // skips garbage until the frame start
  uint8_t head[2];                    // size, cmd
  if (fc.readBytes(head, sizeof(head)) != sizeof(head)) return false;
  if (head[0] != len || head[1] != cmd) return false;
  if (fc.readBytes(payload, len) != len) return false;
  uint8_t checksum;
  if (fc.readBytes(&checksum, 1) != 1) return false;
  uint8_t expected = head[0] ^ head[1];
  for (uint8_t i = 0; i < len; i++) expected ^= payload[i];
  return checksum == expected;
}

// Request `cmd` and decode the reply as N int16 (little-endian on both sides).
template <size_t N>
bool request(uint8_t cmd, int16_t (&out)[N]) {
  while (fc.available()) fc.read();  // drop leftovers of an earlier failed reply
  sendRequest(cmd);
  return readResponse(cmd, reinterpret_cast<uint8_t *>(out), sizeof(out));
}

// Wiring debug: request once more and print whatever bytes come back, in hex.
void printRawReply() {
  while (fc.available()) fc.read();
  sendRequest(MSP_RAW_IMU);
  delay(FC_TIMEOUT_MS);
  Serial.printf("no/bad reply from FC, got %d bytes:", fc.available());
  while (fc.available()) Serial.printf(" %02X", fc.read());
  Serial.println();
}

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
  if (request(MSP_RAW_IMU, imu) && request(MSP_ATTITUDE, att)) {
    Serial.printf("acc %6d %6d %6d | gyro %6d %6d %6d | roll %6.1f pitch %6.1f yaw %4d\n", imu[0], imu[1], imu[2],
                  imu[3], imu[4], imu[5], att[0] / 10.0, att[1] / 10.0, att[2]);
  } else {
    printRawReply();
  }
  delay(PRINT_PERIOD_MS);
}
