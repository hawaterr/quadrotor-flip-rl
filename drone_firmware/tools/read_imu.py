"""Read IMU and attitude from a Betaflight FC over MSP (laptop <-> USB-UART adapter, no ESP32).

Command: python drone_firmware/tools/read_imu.py --port /dev/ttyACM0
"""

import argparse
import struct
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import serial
from matplotlib import animation

MSP_RAW_IMU = 102
MSP_ATTITUDE = 108
HEAD_LEN = 3  # direction, size, cmd
RAW_IMU_LEN = 18  # 9 x int16: acc, gyro, mag
ATTITUDE_LEN = 6  # 3 x int16: roll, pitch, yaw
HISTORY = 300  # gyro samples shown
GYRO_RANGE = 2000  # initial y-axis half-range of the gyro plot

# A flat box (long in x = forward, wide in y, thin in z) as 8 corners and 12 edges.
BOX_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-0.6, 0.6) for sz in (-0.15, 0.15)], dtype=float)
BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(BOX_CORNERS[i] != BOX_CORNERS[j]) == 1]


def encode_request(cmd: int, payload: bytes = b"") -> bytes:
    """Build an MSP v1 request frame: '$M<', size, cmd, payload, XOR checksum."""
    body = bytes([len(payload), cmd]) + payload
    checksum = 0
    for b in body:
        checksum ^= b
    return b"$M<" + body + bytes([checksum])


def read_response(port: serial.Serial, cmd: int) -> bytes | None:
    """Read one MSP v1 response for `cmd`; return its payload, or None on timeout/error/bad checksum."""
    header = port.read_until(b"$M")  # skip garbage until the frame start
    if not header.endswith(b"$M"):
        return None
    head = port.read(HEAD_LEN)
    if len(head) < HEAD_LEN or head[0:1] != b">":
        return None  # b"!" is an MSP error reply
    size, got_cmd = head[1], head[2]
    rest = port.read(size + 1)  # payload + checksum
    if len(rest) < size + 1 or got_cmd != cmd:
        return None
    payload, checksum = rest[:size], rest[size]
    expected = size ^ got_cmd
    for b in payload:
        expected ^= b
    return payload if checksum == expected else None


def request(port: serial.Serial, cmd: int) -> bytes | None:
    port.write(encode_request(cmd))
    return read_response(port, cmd)


def rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Body-to-world rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in radians."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def plot_live(port: serial.Serial) -> None:
    """Show a rotating 3D box (attitude) next to a scrolling gyro plot, updated from the FC."""
    fig = plt.figure(figsize=(11, 5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_gyro = fig.add_subplot(1, 2, 2)

    ax3d.set_xlim(-1, 1)
    ax3d.set_ylim(-1, 1)
    ax3d.set_zlim(-1, 1)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel("x (forward)")
    ax3d.set_ylabel("y (right)")
    ax3d.set_zlabel("z (up)")
    box_lines = [ax3d.plot([], [], [], color="tab:blue")[0] for _ in BOX_EDGES]
    nose = ax3d.plot([], [], [], color="tab:red", linewidth=3)[0]  # marks the front
    title = ax3d.set_title("")

    history = {k: deque([0.0] * HISTORY, maxlen=HISTORY) for k in ("gx", "gy", "gz")}
    gyro_lines = {k: ax_gyro.plot(range(HISTORY), list(history[k]), label=k)[0] for k in history}
    ax_gyro.set_xlim(0, HISTORY)
    ax_gyro.set_ylim(-GYRO_RANGE, GYRO_RANGE)
    ax_gyro.set_title("gyro (raw MSP units)")
    ax_gyro.legend(loc="upper right")

    def update(_frame: int) -> list:
        imu = request(port, MSP_RAW_IMU)
        att = request(port, MSP_ATTITUDE)
        if imu is None or att is None or len(imu) < RAW_IMU_LEN or len(att) < ATTITUDE_LEN:
            title.set_text("no/bad reply from FC")
            return []
        gyro = struct.unpack("<3h", imu[6:12])
        roll, pitch, yaw = struct.unpack("<3h", att[:6])
        rot = rotation(np.radians(roll / 10), np.radians(pitch / 10), np.radians(yaw))
        for line, (a, b) in zip(box_lines, BOX_EDGES, strict=True):
            p = rot @ BOX_CORNERS[[a, b]].T
            line.set_data_3d(p[0], p[1], p[2])
        p = rot @ np.array([[0, 1.4], [0, 0], [0, 0]])
        nose.set_data_3d(p[0], p[1], p[2])
        title.set_text(f"roll {roll / 10:.1f}  pitch {pitch / 10:.1f}  yaw {yaw}")
        for key, value in zip(history, gyro, strict=True):
            history[key].append(value)
            gyro_lines[key].set_ydata(list(history[key]))
        return []

    _anim = animation.FuncAnimation(fig, update, interval=20, cache_frame_data=False)  # must stay referenced
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    with serial.Serial(args.port, args.baud, timeout=0.1) as port:
        plot_live(port)


if __name__ == "__main__":
    main()
