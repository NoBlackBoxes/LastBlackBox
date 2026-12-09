"""Drive the NB3 robot in a square using gyro feedback (P control).

The hindbrain (Arduino Nano) must be running "hindbrain_with_sensing.ino".
It understands the usual wheel commands (l<angle>, r<angle>, e, d) plus a
new query command:

    ?  ->  replies with one line: ax,ay,az,gx,gy,gz
           acceleration in m/s^2, angular velocity in rad/s

The robot drives forwards for 2 seconds, stops, turns 90 degrees to the
right, and repeats - four times makes a square.

The important idea: while driving "straight" the two wheels never run at
exactly the same speed, so the robot slowly curves. We measure the turning
rate (angular velocity) with the gyroscope and use a proportional (P)
controller to trim the relative wheel speeds until the turning rate is zero.
The same gyro tells us when we have turned exactly 90 degrees.

With --debug the human-readable messages move to stderr and stdout becomes a
CSV trace instead:

    t,event,side,left,right,angle_deg,rate_dps

(left and right are wheel speeds, positive = forwards for both wheels; a
positive angle is a turn to the left.)

One row is written for every gyro sample and for every change in the wheel
command, plus a row for each phase change (CALIBRATION_START, DRIVE_START,
TURN_END, ...). plot_navigation.py reads this to draw the run.
"""

import argparse
import math
import sys
import time

import serial
from serial.tools import list_ports


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Drive the robot in a square using gyro feedback.")
    parser.add_argument(
        "--debug", action="store_true",
        help="write a machine-readable CSV log to stdout instead of "
             "human-readable messages (read by plot_navigation.py)")
    return parser.parse_args()


ARGS = parse_args()
DEBUG = ARGS.debug
T0 = time.monotonic()


def info(*args, **kwargs):
    """Human-readable output: to stderr in debug mode, so stdout stays pure CSV."""
    if DEBUG:
        print(*args, file=sys.stderr, **kwargs)
    else:
        print(*args, **kwargs)


def warn(*args, **kwargs):
    """Warnings always go to stderr, so they never end up in the CSV on stdout."""
    print(*args, file=sys.stderr, **kwargs)


# ---------------------------------------------------------------------------
# Serial link to the hindbrain
# ---------------------------------------------------------------------------
BAUD_RATE = 115200


def find_serial_port():
    """Enumerate the serial ports and return the alphabetically first one."""
    devices = sorted(port.device for port in list_ports.comports())
    if not devices:
        raise RuntimeError("No serial ports found - is the hindbrain plugged in?")
    return devices[0]


SERIAL_PORT = find_serial_port()
info(f"Using serial port {SERIAL_PORT}")

# ---------------------------------------------------------------------------
# Servo conventions (same as drive.py)
#   left wheel : 90 = stop, 180 = full speed forwards
#   right wheel: 90 = stop,   0 = full speed forwards (mounted in reverse!)
# ---------------------------------------------------------------------------
STOP = 90

# ---------------------------------------------------------------------------
# Robot geometry / control constants - tune these for your robot
# ---------------------------------------------------------------------------
BASE_SPEED = 40        # average wheel speed while driving (0-90 servo units)
TURN_SPEED = 35        # wheel speed used when spinning on the spot
KP = 40.0              # proportional gain: servo units of correction per rad/s
DRIVE_TIME = 2.0       # seconds to drive along each side of the square
TURN_TIMEOUT = 6.0     # give up on a turn after this many seconds
COAST_TIME = 0.5       # seconds to keep sampling after a stop command
GYRO_Z_SIGN = 1        # set to -1 if the IMU is mounted upside down
GYRO_BIAS = 0.0        # measured zero-rate offset, rad/s (set by calibrate_gyro)

# ---------------------------------------------------------------------------
# Debug log state (only used when --debug)
#   Each row is: t,event,side,left,right,angle_deg,rate_dps
#   "event" is empty for ordinary samples and names the phase change
#   otherwise. Sample rows are written on every gyro read, so the log shows
#   what the robot actually did between commands - including after a stop.
#   left/right are wheel speeds in servo units away from stop, positive for
#   forwards on both wheels (so "spin right" is 35,-35).
# ---------------------------------------------------------------------------
CSV_HEADER = "t,event,side,left,right,angle_deg,rate_dps"

_yaw_angle = 0.0          # integrated heading, radians (positive = left)
_yaw_rate = 0.0           # most recent bias-corrected yaw rate, rad/s
_yaw_last_time = None     # timestamp of the previous integration sample
_command = (STOP, STOP)   # last wheel command sent, (left, right) servo values
_side = 0                 # which side of the square we are driving (1-4)


def log_row(event=""):
    """Append one row to the debug log (no-op unless --debug)."""
    if not DEBUG:
        return
    left_speed = _command[0] - STOP   # positive = left wheel forwards
    right_speed = STOP - _command[1]  # positive = right wheel forwards
    print(f"{time.monotonic() - T0:.4f},{event},{_side},{left_speed},"
          f"{right_speed},{math.degrees(_yaw_angle):.2f},"
          f"{math.degrees(_yaw_rate):.2f}", flush=True)


# Open serial port (the Arduino resets when the port opens, so wait a moment)
ser = serial.Serial(port=SERIAL_PORT, baudrate=BAUD_RATE, timeout=0.1)
time.sleep(2.0)

if DEBUG:
    print(CSV_HEADER, flush=True)


def send(command):
    """Send one command line to the hindbrain."""
    ser.write((command + "\n").encode())


def set_wheels(left, right):
    """Set the two wheel servos, clamping to the valid 0-180 range."""
    global _command
    left = max(0, min(180, round(left)))
    right = max(0, min(180, round(right)))
    send(f"l{left}")
    send(f"r{right}")
    if (left, right) != _command:
        _command = (left, right)
        log_row("WHEELS")


def set_wheel_speeds(v_left, v_right):
    """Drive the wheels at the given speeds, in servo units away from stop.

    Positive means forwards for BOTH wheels. The right servo is mounted in
    reverse, so its "forwards" is a value below 90.
    """
    set_wheels(STOP + v_left, STOP - v_right)


def stop():
    set_wheels(STOP, STOP)


def read_imu():
    """Ask the hindbrain for one IMU reading.

    Returns (ax, ay, az, gx, gy, gz), or None if the reply was not valid.
    Motor commands are silent, so the answer to '?' is the only line the
    hindbrain sends back.
    """
    ser.reset_input_buffer()
    send("?")
    parts = ser.readline().decode(errors="ignore").strip().split(",")
    if len(parts) != 6:
        return None
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        return None


def read_yaw_rate():
    """Return the bias-corrected angular velocity around the vertical axis.

    Positive means turning left (counter-clockwise seen from above). Each call
    also integrates the rate into the global heading `_yaw_angle` and adds one
    sample to the debug log.
    """
    global _yaw_angle, _yaw_rate, _yaw_last_time

    reading = read_imu()
    now = time.monotonic()
    if reading is None:
        _yaw_last_time = now  # don't integrate across the missing sample
        return None

    _yaw_rate = GYRO_Z_SIGN * reading[5] - GYRO_BIAS  # gz is last on the line
    if _yaw_last_time is not None:
        _yaw_angle += _yaw_rate * (now - _yaw_last_time)
    _yaw_last_time = now
    log_row()
    return _yaw_rate


def calibrate_gyro(samples=100):
    """Measure the gyro's zero-rate bias while the robot is standing still."""
    global GYRO_BIAS, _yaw_last_time

    info("Keep the robot still: calibrating gyro...")
    log_row("CALIBRATION_START")
    total = 0.0
    count = 0
    for _ in range(samples):
        reading = read_imu()
        if reading is not None:
            total += GYRO_Z_SIGN * reading[5]
            count += 1
        time.sleep(0.01)
    if count == 0:
        raise RuntimeError("No IMU data received - is the hindbrain running "
                           "hindbrain_with_sensing.ino?")
    GYRO_BIAS = total / count
    _yaw_last_time = None  # start integrating from this heading
    info(f"Gyro bias: {GYRO_BIAS:+.4f} rad/s")
    log_row("CALIBRATION_END")
    return GYRO_BIAS


def drive_straight(duration):
    """Drive forwards for `duration` seconds, holding angular velocity at 0.

    P control: the further the measured turning rate is from the goal (zero),
    the harder we trim the relative wheel speeds. The average speed stays at
    BASE_SPEED, so the robot keeps moving while it straightens itself out.
    """
    global _yaw_last_time

    _yaw_last_time = None  # ignore the pause before we actually start moving
    start = time.monotonic()
    while time.monotonic() - start < duration:
        yaw_rate = read_yaw_rate()
        if yaw_rate is None:
            continue

        error = 0.0 - yaw_rate          # goal: no rotation at all
        turn = KP * error               # proportional correction

        # Mix the correction into the two wheels. Positive `turn` speeds up
        # the right wheel and slows the left one, rotating the robot left.
        # The average speed stays BASE_SPEED, so we keep driving while we steer.
        set_wheel_speeds(BASE_SPEED - turn, BASE_SPEED + turn)
        time.sleep(0.02)
    stop()


def turn_right_90():
    """Spin on the spot until the gyro says we have turned 90 deg to the right."""
    global _yaw_last_time

    _yaw_last_time = None  # ignore the pause before we actually start spinning
    target = _yaw_angle - math.pi / 2.0  # 90 degrees right of where we started
    start = time.monotonic()
    while _yaw_angle > target:
        if time.monotonic() - start > TURN_TIMEOUT:
            warn("Turn timed out - check GYRO_Z_SIGN and the gyro wiring")
            break
        if read_yaw_rate() is None:
            continue

        # Spin right: left wheel forwards, right wheel backwards
        set_wheel_speeds(TURN_SPEED, -TURN_SPEED)
        time.sleep(0.01)
    stop()


def observe_coast(duration=COAST_TIME):
    """Keep sampling after a stop command so the log shows any coasting.

    The motors are already stopped; we only keep reading (and logging) the
    gyro. This is what makes it possible to see whether the robot carries on
    rotating after stop() and how long it takes to settle.
    """
    end = time.monotonic() + duration
    while time.monotonic() < end:
        read_yaw_rate()
        time.sleep(0.01)


# ---------------------------------------------------------------------------
# Main: drive a square
# ---------------------------------------------------------------------------
info("Motors enabled")
send("e")
log_row("MOTORS_ENABLED")
try:
    calibrate_gyro()
    for side in range(4):
        _side = side + 1
        info(f"Side {_side}: forwards for {DRIVE_TIME:.0f} s")
        log_row("DRIVE_START")
        drive_straight(DRIVE_TIME)
        log_row("DRIVE_END")
        observe_coast()
        info("Turning 90 degrees right")
        log_row("TURN_START")
        turn_right_90()
        log_row("TURN_END")
        observe_coast()
    info("Square complete")
    log_row("SQUARE_COMPLETE")
finally:
    stop()
    send("d")
    log_row("MOTORS_OFF")
    time.sleep(0.2)
    ser.close()
    info("Motors disabled, serial port closed")

# FIN
