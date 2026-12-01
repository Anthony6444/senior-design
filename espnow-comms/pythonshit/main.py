"""Minimal live viewer for the ESP-NOW hub (hub.ino with OUTPUT_CSV 1).

Usage:  python live_view.py [serial-port]
        (port is auto-detected if omitted)

Keep the sensor still for ~1 s after starting: the gyro bias is measured then.
"""
import collections
import math
import sys
import threading

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
import serial
import serial.tools.list_ports
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

BAUD, WINDOW_S = 921600, 10
GROUP_NAMES = {0: "Accel", 1: "Gyro", 2: "Force"}
COLORS = ["#FF453A", "#30D158", "#0A84FF"]
ACCEL, GYRO = 0, 1
GYRO_LSB_PER_DPS = 32.8      # must match the node: ±1000 °/s
MAHONY_KP = 2.0              # how strongly gravity corrects tilt drift
BIAS_SAMPLES = 1000          # ~1 s at 1 kHz

streams = {}                 # (device, group) -> deque of [t_s, v0, v1, v2...]
lock = threading.Lock()
latest_t = 0.0


class Orientation:
    """Gyro integration with accelerometer tilt correction (Mahony filter)."""
    def __init__(self):
        self.q = np.array([1.0, 0, 0, 0])       # w, x, y, z
        self.accel = None
        self.last_t = None
        self.bias, self.bias_sum, self.bias_n = np.zeros(3), np.zeros(3), 0

    def update_accel(self, a):
        self.accel = np.asarray(a, float)

    def update_gyro(self, t, g_raw):
        g_raw = np.asarray(g_raw, float)
        if self.bias_n < BIAS_SAMPLES:          # assume still at startup: learn gyro bias
            self.bias_sum += g_raw; self.bias_n += 1
            self.bias = self.bias_sum / self.bias_n
            self.last_t = t
            return
        dt = t - self.last_t if self.last_t is not None else 0.0
        self.last_t = t
        if not 0 < dt < 0.05:
            return
        g = np.radians((g_raw - self.bias) / GYRO_LSB_PER_DPS)
        w, x, y, z = self.q
        if self.accel is not None and np.linalg.norm(self.accel) > 0:
            a = self.accel / np.linalg.norm(self.accel)
            v = np.array([2 * (x * z - w * y), 2 * (w * x + y * z), w * w - x * x - y * y + z * z])
            g = g + MAHONY_KP * np.cross(a, v)    # nudge toward measured gravity
        gx, gy, gz = g
        dq = 0.5 * np.array([-x * gx - y * gy - z * gz,
                              w * gx + y * gz - z * gy,
                              w * gy - x * gz + z * gx,
                              w * gz + x * gy - y * gx])
        self.q = self.q + dq * dt
        self.q /= np.linalg.norm(self.q)


orient = {}                  # device -> Orientation
zero_q = {}                  # device -> reference quaternion set by "Zero"


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def euler_deg(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [math.degrees(v) for v in (roll, pitch, yaw)]


def find_port():
    for p in serial.tools.list_ports.comports():
        if p.vid is not None:                  # any USB serial device (ttyUSB, ttyACM, cu.usb*)
            return p.device
    sys.exit("No USB serial port found; pass one as an argument.")


def reader(port):
    global latest_t
    ser = serial.Serial(port, BAUD, timeout=0.05)
    ser.reset_input_buffer()
    ser.read_until(b"\n")                                  # drop the partial first line
    last_raw, wraps, buf = 0, 0, b""
    widths, bad, last_report = {}, 0, 0
    while True:
        buf += ser.read(max(1, ser.in_waiting))            # read in chunks; readline() is too slow
        *lines, buf = buf.split(b"\n")
        rows = []
        for line in lines:
            line = line.decode(errors="ignore").strip()
            if line.startswith(("S,", "L,")):
                print(line)
            if not line.startswith("D,"):
                continue
            try:
                _, dev, grp, t, *vals = line.split(",")
                dev, grp, raw = int(dev), int(grp), int(t)
                vals = [float(v) for v in vals]
            except ValueError:
                bad += 1
                continue
            if len(vals) != widths.setdefault((dev, grp), len(vals)):
                bad += 1                                   # truncated/garbled line
                continue
            if raw < last_raw - 2**31:                     # 32-bit µs clock wrapped
                wraps += 1
            last_raw = raw
            t_s = (raw + wraps * 2**32) / 1e6
            rows.append(((dev, grp), [t_s, *vals]))
        if rows:
            with lock:
                for (dev, grp), row in rows:
                    streams.setdefault((dev, grp), collections.deque(maxlen=WINDOW_S * 1200)).append(row)
                    if grp == ACCEL:
                        orient.setdefault(dev, Orientation()).update_accel(row[1:4])
                    elif grp == GYRO:
                        orient.setdefault(dev, Orientation()).update_gyro(row[0], row[1:4])
                latest_t = max(latest_t, rows[-1][1][0])
        if bad and bad != last_report and bad % 100 == 0:
            print(f"# {bad} malformed lines skipped so far")
            last_report = bad


def make_block():
    """A flat box (sensor board) with a coloured face per axis direction."""
    sx, sy, sz = 2.0, 1.2, 0.3
    v = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]) / 2
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],   # -x, +x
                      [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],   # -y, +y
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])  # -z, +z
    c = [(.35, .35, .38, 1), (1, .27, .23, 1), (.35, .35, .38, 1), (.19, .82, .35, 1),
         (.25, .25, .28, 1), (.04, .52, 1, 1)]
    colors = np.array([c[i // 2] for i in range(12)])
    return gl.GLMeshItem(vertexes=v, faces=faces, faceColors=colors, smooth=False, drawEdges=True,
                         edgeColor=(1, 1, 1, .4))


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else find_port()
    threading.Thread(target=reader, args=(port,), daemon=True).start()

    app = pg.mkQApp("Live Data")
    win = QtWidgets.QWidget()
    win.setWindowTitle(f"Live Data — {port}")
    win.resize(1500, 800)
    layout = QtWidgets.QHBoxLayout(win)

    plots_widget = pg.GraphicsLayoutWidget()
    layout.addWidget(plots_widget, stretch=3)

    side = QtWidgets.QVBoxLayout()
    layout.addLayout(side, stretch=2)
    view = gl.GLViewWidget()
    view.setCameraPosition(distance=6, elevation=25, azimuth=-60)
    grid = gl.GLGridItem()
    grid.translate(0, 0, -1.5)                          # floor below the block
    view.addItem(grid)
    block = make_block()
    view.addItem(block)
    side.addWidget(view, stretch=1)
    angles = QtWidgets.QLabel("Waiting for gyro… keep the sensor still")
    angles.setStyleSheet("font: 14px monospace;")
    side.addWidget(angles)
    zero_btn = QtWidgets.QPushButton("Zero orientation")
    side.addWidget(zero_btn)

    def zero():
        with lock:
            for dev, o in orient.items():
                zero_q[dev] = o.q.copy()
    zero_btn.clicked.connect(zero)
    win.show()

    plots = {}

    def update():
        with lock:
            snapshot = {k: np.array(v) for k, v in streams.items() if v}
            now = latest_t
            dev = min(orient) if orient else None
            q = orient[dev].q.copy() if dev is not None else None
            ready = dev is not None and orient[dev].bias_n >= BIAS_SAMPLES
            ref = zero_q.get(dev)
        for key in sorted(snapshot):
            data = snapshot[key]
            if key not in plots:
                d, grp = key
                p = plots_widget.addPlot(row=len(plots), col=0,
                                         title=f"Device {d} · {GROUP_NAMES.get(grp, grp)} (raw)")
                p.setXRange(-WINDOW_S, 0)
                p.showGrid(x=True, y=True, alpha=0.2)
                p.addLegend(offset=(5, 5))
                plots[key] = [p.plot(pen=pg.mkPen(COLORS[i % 3], width=1), name="xyz"[i] if i < 3 else str(i))
                              for i in range(data.shape[1] - 1)]
            x = data[:, 0] - now
            for i, curve in enumerate(plots[key]):
                curve.setData(x, data[:, i + 1])
        if q is not None and ready:
            if ref is not None:
                q = qmul(qconj(ref), q)                 # rotation since "Zero" was pressed
            tr = pg.Transform3D()
            tr.rotate(QtGui.QQuaternion(*q))
            block.setTransform(tr)
            r, p_, y = euler_deg(q)
            angles.setText(f"Device {dev}   roll {r:7.1f}°   pitch {p_:7.1f}°   yaw {y:7.1f}°")

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(33)
    app.exec()


if __name__ == "__main__":
    main()
