#include "msp.h"

// Request without payload: '$M<', size = 0, cmd, checksum (size ^ cmd = cmd).
static void sendRequest(Stream &port, uint8_t cmd) {
  const uint8_t frame[] = {'$', 'M', '<', 0, cmd, cmd};
  port.write(frame, sizeof(frame));
}

static bool readResponse(Stream &port, uint8_t cmd, uint8_t *payload, uint8_t len) {
  if (!port.find("$M>")) return false;  // skips garbage until the frame start
  uint8_t head[2];                      // size, cmd
  if (port.readBytes(head, sizeof(head)) != sizeof(head)) return false;
  if (head[0] != len || head[1] != cmd) return false;
  if (port.readBytes(payload, len) != len) return false;
  uint8_t checksum;
  if (port.readBytes(&checksum, 1) != 1) return false;
  uint8_t expected = head[0] ^ head[1];
  for (uint8_t i = 0; i < len; i++) expected ^= payload[i];
  return checksum == expected;
}

bool mspRequest(Stream &port, uint8_t cmd, void *out, uint8_t len) {
  while (port.available()) port.read();  // drop leftovers of an earlier failed reply
  sendRequest(port, cmd);
  return readResponse(port, cmd, static_cast<uint8_t *>(out), len);
}
