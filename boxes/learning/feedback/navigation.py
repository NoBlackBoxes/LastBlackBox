"""Drive the NB3 robot in a square using gyro feedback (P control).

The hindbrain (Arduino Nano) must be running "hindbrain_with_sensing.ino".
It understands the usual wheel commands (l<angle>, r<angle>, e, d) plus:

    s  ->  start streaming IMU lines: ax,ay,az,gx,gy,gz
    S  ->  stop streaming
    ?  ->  replies with a single line in the same format

Each line contains acceleration in m/s^2 followed by angular velocity in
rad/s. The line has no prefix, so the same stream works with the Arduino
Serial Plotter. This script starts the stream and reads one new sample per
control update.

The robot drives forwards for 2 seconds, stops, turns 90 degrees to the
right, and repeats - four times makes a square.

The important idea: while driving "straight" the two wheels never run at
exactly the same speed, so the robot slowly curves. We measure the turning
rate (angular velocity) with the gyroscope and use a proportional (P)
controller to trim the relative wheel speeds until the turning rate is zero.
The same gyro tells us when we have turned exactly 90 degrees.
"""

import time

import serial

# ---------------------------------------------------------------------------
# Serial link to the hindbrain
# ---------------------------------------------------------------------------
SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200
SERIAL_TIMEOUT = 0.05   # seconds to wait for the next streamed line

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
GYRO_Z_SIGN = 1        # set to -1 if the IMU is mounted upside down

# Open serial port (the Arduino resets when the port opens, so wait a moment)
ser = serial.Serial(port=SERIAL_PORT, baudrate=BAUD_RATE, timeout=SERIAL_TIMEOUT)
time.sleep(2.0)


def send(command):
    """Send one command line to the hindbrain."""
    ser.write((command + "\n").encode())


def set_wheels(left, right):
    """Set the two wheel servos, clamping to the valid 0-180 range."""
    left = max(0, min(180, round(left)))
    right = max(0, min(180, round(right)))
    send(f"l{left}")
    send(f"r{right}")


def set_wheel_speeds(v_left, v_right):
    """Drive the wheels at the given speeds, in servo units away from stop.

    Positive means forwards for BOTH wheels. The right servo is mounted in
    reverse, so its "forwards" is a value below 90.
    """
    set_wheels(STOP + v_left, STOP - v_right)


def stop():
    set_wheels(STOP, STOP)


def read_imu(timeout=None):
    """Return (timestamp, values) from the next valid streamed line, or None.

    The hindbrain streams plain CSV lines: ax,ay,az,gx,gy,gz. Any line that
    is not exactly six numbers (startup or error text) is ignored.
    """
    if timeout is None:
        timeout = SERIAL_TIMEOUT
    deadline = time.monotonic() + timeout
    while True:
        line = ser.readline()
        if line:
            parts = line.decode(errors="ignore").strip().split(",")
            if len(parts) == 6:
                try:
                    values = tuple(float(p) for p in parts)
                except ValueError:
                    pass
                else:
                    return time.monotonic(), values
        if time.monotonic() >= deadline:
            return None


def settle(duration):
    """Wait while draining the stream so stale samples do not pile up."""
    end = time.monotonic() + duration
    while time.monotonic() < end:
        read_imu()


def calibrate_gyro(samples=100, timeout=5.0):
    """Measure the gyro's zero-rate bias while the robot is standing still."""
    print("Keep the robot still: calibrating gyro...")
    total = 0.0
    count = 0
    deadline = time.monotonic() + timeout
    while count < samples and time.monotonic() < deadline:
        sample = read_imu()
        if sample is None:
            continue
        _, values = sample
        total += GYRO_Z_SIGN * values[5]  # gz is the last value on the line
        count += 1
    if count == 0:
        raise RuntimeError("No IMU data received - is the hindbrain running "
                           "hindbrain_with_sensing.ino and streaming?")
    bias = total / count
    print(f"Gyro bias: {bias:+.4f} rad/s ({count} samples)")
    return bias


def drive_straight(duration, bias):
    """Drive forwards for `duration` seconds, holding angular velocity at 0.

    P control: the further the measured turning rate is from the goal (zero),
    the harder we trim the relative wheel speeds. The average speed stays at
    BASE_SPEED, so the robot keeps moving while it straightens itself out.
    """
    start = time.monotonic()
    set_wheel_speeds(BASE_SPEED, BASE_SPEED)
    while time.monotonic() - start < duration:
        sample = read_imu()
        if sample is None:
            continue
        _, values = sample
        yaw_rate = GYRO_Z_SIGN * values[5] - bias

        error = 0.0 - yaw_rate          # goal: no rotation at all
        turn = KP * error               # proportional correction

        # Mix the correction into the two wheels. Positive `turn` speeds up
        # the right wheel and slows the left one, rotating the robot left.
        # The average speed stays BASE_SPEED, so we keep driving while we steer.
        set_wheel_speeds(BASE_SPEED - turn, BASE_SPEED + turn)
    stop()


def turn_right_90(bias):
    """Spin on the spot until the gyro says we have turned 90 deg right."""
    target = -3.141592653589793 / 2.0  # -90 degrees in radians
    angle = 0.0
    last = time.monotonic()
    start = last

    # Spin right: left wheel forwards, right wheel backwards
    set_wheel_speeds(TURN_SPEED, -TURN_SPEED)
    while angle > target:
        if time.monotonic() - start > TURN_TIMEOUT:
            print("Turn timed out - check GYRO_Z_SIGN and the gyro wiring")
            break
        sample = read_imu()
        if sample is None:
            continue
        now, values = sample
        yaw_rate = GYRO_Z_SIGN * values[5] - bias
        angle += yaw_rate * (now - last)  # integrate angular velocity -> angle
        last = now
    stop()


# ---------------------------------------------------------------------------
# Main: drive a square
# ---------------------------------------------------------------------------
print("Motors enabled")
ser.reset_input_buffer()  # drop startup text so parsing starts clean
send("e")
send("s")                 # start the IMU stream
try:
    bias = calibrate_gyro()
    for side in range(4):
        print(f"Side {side + 1}: forwards for {DRIVE_TIME:.0f} s")
        drive_straight(DRIVE_TIME, bias)
        settle(0.3)  # let the robot settle before turning
        print("Turning 90 degrees right")
        turn_right_90(bias)
        settle(0.3)
    print("Square complete")
finally:
    stop()
    send("S")  # stop the IMU stream
    send("d")
    time.sleep(0.2)
    ser.close()
    print("Motors disabled, serial port closed")

# FIN
