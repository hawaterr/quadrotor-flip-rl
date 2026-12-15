#include "msp.h"

// '$M<', size, cmd, payload, checksum (XOR of size, cmd and payload).
static void sendRequest(Stream &port, uint8_t cmd, const uint8_t *payload, uint8_t len) {
  const uint8_t head[] = {'$', 'M', '<', len, cmd};
  port.write(head, sizeof(head));
  uint8_t checksum = len ^ cmd;
  for (uint8_t i = 0; i < len; i++) checksum ^= payload[i];
  port.write(payload, len);
  port.write(checksum);
}

static bool readResponse(Stream &port, uint8_t cmd, uint8_t *payload, uint8_t len) {
  if (!port.find("$M>")) return false;  // skips garbage until the frame start
  uint8_t head[2];                      // size, cmd
  if (port.readBytes(head, sizeof(head)) != sizeof(head)) return false;
  if (head[0] < len || head[1] != cmd) return false;
  if (port.readBytes(payload, len) != len) return false;
  uint8_t expected = head[0] ^ head[1];
  for (uint8_t i = 0; i < len; i++) expected ^= payload[i];
  for (uint8_t i = len; i < head[0]; i++) {  // longer reply: checksum only
    uint8_t extra;
    if (port.readBytes(&extra, 1) != 1) return false;
    expected ^= extra;
  }
  uint8_t checksum;
  if (port.readBytes(&checksum, 1) != 1) return false;
  return checksum == expected;
}

bool mspRequest(Stream &port, uint8_t cmd, void *out, uint8_t outLen, const void *payload, uint8_t payloadLen) {
  while (port.available()) port.read();  // drop leftovers of an earlier failed reply
  sendRequest(port, cmd, static_cast<const uint8_t *>(payload), payloadLen);
  return readResponse(port, cmd, static_cast<uint8_t *>(out), outLen);
}
