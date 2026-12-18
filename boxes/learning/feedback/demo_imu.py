"""Rotate a 3D box in the terminal by turning the IMU by hand.

The hindbrain (Arduino Nano) must be running "hindbrain_with_sensing.ino".
It streams the LSM6DSOX IMU as plain CSV lines at about 50 Hz:

    ax,ay,az,gx,gy,gz

acceleration in m/s^2 followed by angular velocity in rad/s. This script only
reads that stream - it sends no commands.

The box is drawn with ANSI escape codes and Unicode Braille characters: each
terminal cell holds a 2x4 grid of dots, drawn without any external packages
and with very little data sent over SSH. Edge colours show the body axes:

    X = red, Y = green, Z = blue

Orientation comes from a small complementary filter: the gyroscope is
integrated for fast, smooth turns, while the accelerometer slowly corrects
the tilt (pitch and roll) toward gravity. A 6-axis IMU has no absolute heading
reference, so yaw (rotation around vertical) comes from the gyro alone and
drifts slowly. Press r to re-level the box and reset yaw to zero.

Controls:
    q  quit
    r  re-level to gravity and reset yaw

Usage:
    python demo_imu.py
    python demo_imu.py --simulate
    python demo_imu.py --port /dev/ttyACM0
"""

import argparse
import math
import os
import select
import shutil
import sys
import termios
import time
import tty

try:
    import serial
except ImportError:  # only needed when talking to the real IMU
    serial = None

# ---------------------------------------------------------------------------
# Serial / filter settings
# ---------------------------------------------------------------------------
DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 115200
DEFAULT_FPS = 25

ARDUINO_RESET_WAIT = 2.0   # seconds to wait after opening the serial port
CALIBRATION_SAMPLES = 80   # ~1.6 s at the sketch's 50 Hz stream rate
CALIBRATION_TIMEOUT = 4.0  # give up if no valid IMU lines arrive
MAX_DT = 0.1               # clamp integration step after a serial pause
ACCEL_KP = 0.7             # how strongly gravity corrects tilt (1/s)
GRAVITY = 9.80665

# ---------------------------------------------------------------------------
# Terminal drawing
# ---------------------------------------------------------------------------
# Braille dot bits for one 2x4 character cell, indexed [row][column].
BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)
POPCOUNT = [bin(i).count("1") for i in range(256)]
ASCII_SHADE = " .:-=+*#%@"

# ANSI SGR codes for the body axes: X = red, Y = green, Z = blue.
AXIS_COLORS = ("\x1b[91m", "\x1b[92m", "\x1b[94m")
ANSI_RESET = "\x1b[0m"

# A box (not a cube) so the three body directions are easy to tell apart.
HX, HY, HZ = 1.0, 0.75, 0.55
BOX_VERTICES = (
    (-HX, -HY, -HZ), (HX, -HY, -HZ), (HX, HY, -HZ), (-HX, HY, -HZ),
    (-HX, -HY, HZ), (HX, -HY, HZ), (HX, HY, HZ), (-HX, HY, HZ),
)

# Each face is a counter-clockwise loop of vertex indices plus its outward
# normal.
BOX_FACES = (
    ((0, 3, 2, 1), (0.0, 0.0, -1.0)),
    ((4, 5, 6, 7), (0.0, 0.0, 1.0)),
    ((0, 1, 5, 4), (0.0, -1.0, 0.0)),
    ((2, 3, 7, 6), (0.0, 1.0, 0.0)),
    ((0, 4, 7, 3), (-1.0, 0.0, 0.0)),
    ((1, 2, 6, 5), (1.0, 0.0, 0.0)),
)
BOX_RADIUS = math.sqrt(HX * HX + HY * HY + HZ * HZ)


def vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_normalize(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n > 0.0:
        return (v[0] / n, v[1] / n, v[2] / n)
    return (0.0, 0.0, 0.0)


def make_camera(azimuth_deg=35.0, elevation_deg=25.0):
    """Return (direction_to_eye, screen_right, screen_up) in world space."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    to_eye = (
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    )
    forward = (-to_eye[0], -to_eye[1], -to_eye[2])
    right = vec_normalize(vec_cross(forward, (0.0, 0.0, 1.0)))
    up = vec_cross(right, forward)
    return to_eye, right, up


CAMERA_DIR, CAMERA_RIGHT, CAMERA_UP = make_camera()


# ---------------------------------------------------------------------------
# Quaternion orientation math (pure Python, no numpy)
# ---------------------------------------------------------------------------
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_normalize(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def quat_from_axis_angle(axis, angle):
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12 or angle == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    s = math.sin(angle * 0.5) / n
    return (math.cos(angle * 0.5), ax * s, ay * s, az * s)


def quat_rotate(q, v):
    """Rotate a body-frame vector into world coordinates with q (body -> world)."""
    w, x, y, z = q
    vx, vy, vz = v
    return (
        (1.0 - 2.0 * (y * y + z * z)) * vx
        + 2.0 * (x * y - w * z) * vy
        + 2.0 * (x * z + w * y) * vz,
        2.0 * (x * y + w * z) * vx
        + (1.0 - 2.0 * (x * x + z * z)) * vy
        + 2.0 * (y * z - w * x) * vz,
        2.0 * (x * z - w * y) * vx
        + 2.0 * (y * z + w * x) * vy
        + (1.0 - 2.0 * (x * x + y * y)) * vz,
    )


def quat_from_up(up):
    """Quaternion that rotates a body-frame 'up' vector to world +Z (zero yaw)."""
    ax, ay, az = vec_normalize(up)
    # Shortest rotation taking (ax, ay, az) to (0, 0, 1).
    cx, cy = ay, -ax
    n = math.sqrt(cx * cx + cy * cy)
    if n < 1e-9:
        if az >= 0.0:
            return (1.0, 0.0, 0.0, 0.0)
        return (0.0, 1.0, 0.0, 0.0)  # upside down: 180 deg around X
    angle = math.atan2(n, az)
    s = math.sin(angle * 0.5) / n
    return (math.cos(angle * 0.5), cx * s, cy * s, 0.0)


def quat_from_euler(yaw, pitch, roll):
    """Body -> world quaternion for Z (yaw), Y (pitch), X (roll)."""
    qyaw = quat_from_axis_angle((0.0, 0.0, 1.0), yaw)
    qpitch = quat_from_axis_angle((0.0, 1.0, 0.0), pitch)
    qroll = quat_from_axis_angle((1.0, 0.0, 0.0), roll)
    return quat_normalize(quat_mul(quat_mul(qyaw, qpitch), qroll))


def euler_angles(q):
    """Return (yaw, pitch, roll) in radians from a body -> world quaternion."""
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return yaw, pitch, roll


def update_orientation(q, gyro, accel, dt):
    """Integrate the gyro and nudge tilt toward gravity (complementary filter)."""
    if dt <= 0.0:
        return q

    gx, gy, gz = gyro
    ax, ay, az = accel
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm > 1e-6:
        ax /= norm
        ay /= norm
        az /= norm
        w, x, y, z = q
        # Estimated world +Z ("up") direction in the body frame: R(q)^T * Z.
        vx = 2.0 * (x * z - w * y)
        vy = 2.0 * (y * z + w * x)
        vz = w * w - x * x - y * y + z * z
        # Tilt error between measured up and estimated up.
        ex = ay * vz - az * vy
        ey = az * vx - ax * vz
        ez = ax * vy - ay * vx
        # Trust the accelerometer only near 1 g so hand accelerations do not
        # disturb the tilt estimate.
        trust = max(0.0, min(1.0, 1.0 - abs(norm - GRAVITY) / (0.5 * GRAVITY)))
        k = ACCEL_KP * trust
        gx += k * ex
        gy += k * ey
        gz += k * ez

    rate = math.sqrt(gx * gx + gy * gy + gz * gz)
    if rate > 1e-12:
        dq = quat_from_axis_angle((gx, gy, gz), rate * dt)
        q = quat_mul(q, dq)
    return quat_normalize(q)


# ---------------------------------------------------------------------------
# Serial stream
# ---------------------------------------------------------------------------
def parse_imu_line(line):
    """Parse 'ax,ay,az,gx,gy,gz'; return a 6-tuple or None for other lines."""
    parts = line.strip().split(b",")
    if len(parts) != 6:
        return None
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        return None


def open_serial(port, baud):
    if serial is None:
        raise SystemExit(
            "PySerial is required for the live IMU (pip install pyserial), "
            "or run with --simulate."
        )
    try:
        ser = serial.Serial(port, baudrate=baud, timeout=0)
    except serial.SerialException as exc:
        raise SystemExit(f"Could not open {port}: {exc}") from exc
    print(f"Opened {port} at {baud} baud; waiting for the Arduino to reset...")
    time.sleep(ARDUINO_RESET_WAIT)  # the Nano resets when the port is opened
    ser.reset_input_buffer()
    return ser


def calibrate(ser, samples=CALIBRATION_SAMPLES, timeout=CALIBRATION_TIMEOUT):
    """Measure gyro bias and mean acceleration while the IMU is still."""
    print("Keep the IMU still: calibrating gyro...")
    buf = b""
    gyro_sum = [0.0, 0.0, 0.0]
    accel_sum = [0.0, 0.0, 0.0]
    count = 0
    deadline = time.monotonic() + timeout

    while count < samples and time.monotonic() < deadline:
        waiting = ser.in_waiting
        if waiting:
            buf += ser.read(waiting)
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                values = parse_imu_line(line)
                if values is not None:
                    for i in range(3):
                        accel_sum[i] += values[i]
                        gyro_sum[i] += values[i + 3]
                    count += 1
                    if count >= samples:
                        break
        else:
            time.sleep(0.005)

    if count == 0:
        raise SystemExit(
            "No IMU data received. Is the Arduino running "
            "hindbrain_with_sensing.ino, and is the port correct?"
        )

    bias = tuple(v / count for v in gyro_sum)
    accel = tuple(v / count for v in accel_sum)
    print(
        f"Gyro bias: {bias[0]:+.4f}, {bias[1]:+.4f}, {bias[2]:+.4f} rad/s "
        f"({count} samples)"
    )
    return bias, accel


# ---------------------------------------------------------------------------
# Terminal renderer
# ---------------------------------------------------------------------------
def draw_line(cells, colors, x0, y0, x1, y1, color, dot_w, dot_h):
    """Draw a coloured line between two points in Braille-dot coordinates."""
    dx = x1 - x0
    dy = y1 - y0
    steps = int(max(abs(dx), abs(dy)) * 1.5) + 1
    for i in range(steps + 1):
        t = i / steps
        x = int(math.floor(x0 + dx * t + 0.5))
        y = int(math.floor(y0 + dy * t + 0.5))
        if 0 <= x < dot_w and 0 <= y < dot_h:
            cx = x >> 1
            cy = y >> 2
            cells[cy][cx] |= BRAILLE_BITS[y & 3][x & 1]
            colors[cy][cx] = color


def build_frame(q, cols, rows, status, footer, ascii_mode=False):
    """Return the screen as a list of rows, each exactly `cols` visible chars."""
    if cols < 30 or rows < 10:
        msg = " Terminal too small - enlarge the window"
        return [msg[:cols].ljust(cols)] * rows

    object_rows = rows - 2
    dot_w = cols * 2
    dot_h = object_rows * 4
    cells = [[0] * cols for _ in range(object_rows)]
    colors = [[None] * cols for _ in range(object_rows)]

    # Rotate the box into world space, then project it with the fixed camera.
    world_verts = [quat_rotate(q, v) for v in BOX_VERTICES]
    scale = (min(dot_w, dot_h) * 0.44) / BOX_RADIUS
    center_x = dot_w * 0.5
    center_y = dot_h * 0.5
    projected = []
    for wx, wy, wz in world_verts:
        sx = (
            wx * CAMERA_RIGHT[0]
            + wy * CAMERA_RIGHT[1]
            + wz * CAMERA_RIGHT[2]
        )
        sy = wx * CAMERA_UP[0] + wy * CAMERA_UP[1] + wz * CAMERA_UP[2]
        projected.append((center_x + sx * scale, center_y - sy * scale))

    # Draw the edges of front-facing faces only. For a convex box this hides
    # the back edges and gives a solid look without needing a z-buffer.
    for indices, normal in BOX_FACES:
        n = quat_rotate(q, normal)
        facing = n[0] * CAMERA_DIR[0] + n[1] * CAMERA_DIR[1] + n[2] * CAMERA_DIR[2]
        if facing <= 0.0:
            continue
        for i in range(4):
            a = indices[i]
            b = indices[(i + 1) % 4]
            va = BOX_VERTICES[a]
            vb = BOX_VERTICES[b]
            diffs = (
                abs(va[0] - vb[0]),
                abs(va[1] - vb[1]),
                abs(va[2] - vb[2]),
            )
            if diffs[0] >= diffs[1] and diffs[0] >= diffs[2]:
                axis = 0
            elif diffs[1] >= diffs[2]:
                axis = 1
            else:
                axis = 2
            pa = projected[a]
            pb = projected[b]
            draw_line(
                cells, colors,
                pa[0], pa[1], pb[0], pb[1],
                AXIS_COLORS[axis], dot_w, dot_h,
            )

    lines = [status[:cols].ljust(cols)]

    for row in range(object_rows):
        row_cells = cells[row]
        row_colors = colors[row]
        parts = []
        active = None
        for col in range(cols):
            bits = row_cells[col]
            if bits:
                color = row_colors[col] or ANSI_RESET
                if color != active:
                    parts.append(color)
                    active = color
                if ascii_mode:
                    parts.append(ASCII_SHADE[min(9, POPCOUNT[bits])])
                else:
                    parts.append(chr(0x2800 + bits))
            else:
                if active is not None:
                    parts.append(ANSI_RESET)
                    active = None
                parts.append(" ")
        if active is not None:
            parts.append(ANSI_RESET)
        lines.append("".join(parts))

    lines.append(footer[:cols].ljust(cols))
    return lines


# ---------------------------------------------------------------------------
# Event loop / terminal setup
# ---------------------------------------------------------------------------
def run_demo(q, ser, bias, last_accel, fps, ascii_mode, simulate):
    out = sys.stdout
    stdin_fd = sys.stdin.fileno()
    serial_fd = ser.fileno() if ser is not None else None

    old_termios = termios.tcgetattr(stdin_fd)
    tty.setcbreak(stdin_fd)  # no echo, no line buffering, Ctrl+C still works

    frame_period = 1.0 / fps
    next_frame = time.monotonic()
    sim_start = time.monotonic()
    last_sample_time = None
    rx_buffer = b""
    last_size = None

    # Alternate screen, hidden cursor, cleared.
    out.write("\x1b[?1049h\x1b[?25l\x1b[H\x1b[2J")
    out.flush()
    try:
        running = True
        while running:
            now = time.monotonic()
            timeout = max(0.0, next_frame - now)
            watch = [stdin_fd]
            if serial_fd is not None:
                watch.append(serial_fd)
            try:
                readable, _, _ = select.select(watch, [], [], timeout)
            except InterruptedError:
                readable = []

            # Keyboard: q quits, r re-levels to gravity and resets yaw.
            if stdin_fd in readable:
                keys = os.read(stdin_fd, 16)
                if not keys:
                    running = False
                for key in keys:
                    if key in (ord("q"), ord("Q"), 3):
                        running = False
                    elif key in (ord("r"), ord("R")):
                        if last_accel is not None:
                            q = quat_from_up(last_accel)
                        else:
                            q = (1.0, 0.0, 0.0, 0.0)

            # Serial: collect complete CSV lines and integrate the gyro.
            if serial_fd is not None and serial_fd in readable:
                waiting = ser.in_waiting
                if waiting:
                    rx_buffer += ser.read(waiting)
                samples = []
                while b"\n" in rx_buffer:
                    line, rx_buffer = rx_buffer.split(b"\n", 1)
                    values = parse_imu_line(line)
                    if values is not None:
                        samples.append(values)
                if samples:
                    read_time = time.monotonic()
                    if last_sample_time is None:
                        total_dt = 0.0
                    else:
                        total_dt = read_time - last_sample_time
                        total_dt = min(MAX_DT, max(0.0, total_dt))
                    dt_each = total_dt / len(samples)
                    for ax, ay, az, gx, gy, gz in samples:
                        gyro = (
                            gx - bias[0],
                            gy - bias[1],
                            gz - bias[2],
                        )
                        q = update_orientation(q, gyro, (ax, ay, az), dt_each)
                        last_accel = (ax, ay, az)
                    last_sample_time = read_time

            if simulate:
                t = time.monotonic() - sim_start
                q = quat_from_euler(
                    t * 0.9,
                    0.55 * math.sin(t * 0.7),
                    0.45 * math.sin(t * 0.5 + 0.6),
                )

            now = time.monotonic()
            if now >= next_frame:
                cols, rows = shutil.get_terminal_size((80, 24))
                yaw, pitch, roll = euler_angles(q)
                mode = " [SIMULATE]" if simulate else ""
                status = (
                    f" demo_imu{mode}   yaw {math.degrees(yaw):+4.0f}"
                    f"  pitch {math.degrees(pitch):+4.0f}"
                    f"  roll {math.degrees(roll):+4.0f} deg"
                )
                footer = (
                    " turn the IMU by hand   |   "
                    "r: re-level / reset   q: quit"
                )
                lines = build_frame(
                    q, cols, rows, status, footer, ascii_mode=ascii_mode
                )

                size = (cols, rows)
                if size != last_size:
                    out.write("\x1b[H\x1b[2J")
                    last_size = size
                else:
                    out.write("\x1b[H")
                out.write("\r\n".join(lines))
                out.flush()
                next_frame = now + frame_period
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_termios)
        out.write(ANSI_RESET + "\x1b[?25h\x1b[?1049l")
        out.flush()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Rotate a 3D box in the terminal using the LSM6DSOX IMU."
    )
    parser.add_argument(
        "--port",
        default=DEFAULT_PORT,
        help=f"serial port of the hindbrain (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=DEFAULT_BAUD,
        help=f"serial baud rate (default: {DEFAULT_BAUD})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"render frames per second (default: {DEFAULT_FPS})",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="animate without an IMU (no serial port needed)",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="use ASCII shading instead of Unicode Braille characters",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.fps < 1:
        raise SystemExit("--fps must be at least 1")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("demo_imu must be run in an interactive terminal.")

    ser = None
    try:
        if args.simulate:
            print("Simulation mode - no IMU connected.")
            q = (1.0, 0.0, 0.0, 0.0)
            bias = (0.0, 0.0, 0.0)
            last_accel = (0.0, 0.0, GRAVITY)
        else:
            ser = open_serial(args.port, args.baud)
            bias, accel = calibrate(ser)
            q = quat_from_up(accel)
            last_accel = accel
            ser.reset_input_buffer()  # start the render loop on fresh samples

        encoding = (sys.stdout.encoding or "").lower()
        ascii_mode = args.ascii or ("utf" not in encoding)
        print("Starting terminal demo - turn the IMU by hand. Press q to quit.")
        time.sleep(0.3)  # let the message appear before switching screens
        run_demo(q, ser, bias, last_accel, args.fps, ascii_mode, args.simulate)
    finally:
        if ser is not None:
            ser.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
