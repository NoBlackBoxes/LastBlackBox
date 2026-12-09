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
"""

import time

import serial

# ---------------------------------------------------------------------------
# Serial link to the hindbrain
# ---------------------------------------------------------------------------
SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200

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
ser = serial.Serial(port=SERIAL_PORT, baudrate=BAUD_RATE, timeout=0.1)
time.sleep(2.0)


def send(command):
    """Send one command line to the hindbrain."""
    ser.write((command + "\n").encode())


def set_wheels(left, right):
    """Set the two wheel servos, clamping to the valid 0-180 range."""
    left = max(0, min(180, int(round(left))))
    right = max(0, min(180, int(round(right))))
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


def read_imu():
    """Ask the hindbrain for one IMU reading.

    Returns (ax, ay, az, gx, gy, gz), or None if no valid line arrived.
    The hindbrain also prints acknowledgements ("Setting left wheel to ...")
    so we skip any line that is not six comma-separated numbers.
    """
    ser.reset_input_buffer()
    send("?")
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        line = ser.readline().decode(errors="ignore").strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 6:
            continue
        try:
            return tuple(float(p) for p in parts)
        except ValueError:
            continue
    return None


def read_yaw_rate():
    """Return the angular velocity around the vertical (Z) axis, in rad/s.

    Positive means turning left (counter-clockwise seen from above).
    """
    reading = read_imu()
    if reading is None:
        return None
    return GYRO_Z_SIGN * reading[5]  # gz is the last value on the line


def calibrate_gyro(samples=100):
    """Measure the gyro's zero-rate bias while the robot is standing still."""
    print("Keep the robot still: calibrating gyro...")
    total = 0.0
    count = 0
    for _ in range(samples):
        rate = read_yaw_rate()
        if rate is not None:
            total += rate
            count += 1
        time.sleep(0.01)
    if count == 0:
        raise RuntimeError("No IMU data received - is the hindbrain running "
                           "hindbrain_with_sensing.ino?")
    bias = total / count
    print(f"Gyro bias: {bias:+.4f} rad/s")
    return bias


def drive_straight(duration, bias):
    """Drive forwards for `duration` seconds, holding angular velocity at 0.

    P control: the further the measured turning rate is from the goal (zero),
    the harder we trim the relative wheel speeds. The average speed stays at
    BASE_SPEED, so the robot keeps moving while it straightens itself out.
    """
    start = time.monotonic()
    while time.monotonic() - start < duration:
        rate = read_yaw_rate()
        if rate is None:
            continue
        yaw_rate = rate - bias

        error = 0.0 - yaw_rate          # goal: no rotation at all
        turn = KP * error               # proportional correction

        # Mix the correction into the two wheels. Positive `turn` speeds up
        # the right wheel and slows the left one, rotating the robot left.
        # The average speed stays BASE_SPEED, so we keep driving while we steer.
        set_wheel_speeds(BASE_SPEED - turn, BASE_SPEED + turn)
        time.sleep(0.02)
    stop()


def turn_right_90(bias):
    """Spin on the spot until the gyro says we have turned 90 deg right."""
    target = -3.141592653589793 / 2.0  # -90 degrees in radians
    angle = 0.0
    last = time.monotonic()
    start = last
    while angle > target:
        if time.monotonic() - start > TURN_TIMEOUT:
            print("Turn timed out - check GYRO_Z_SIGN and the gyro wiring")
            break
        rate = read_yaw_rate()
        now = time.monotonic()
        if rate is None:
            last = now
            continue
        yaw_rate = rate - bias
        angle += yaw_rate * (now - last)  # integrate angular velocity -> angle
        last = now

        # Spin right: left wheel forwards, right wheel backwards
        set_wheel_speeds(TURN_SPEED, -TURN_SPEED)
        time.sleep(0.01)
    stop()


# ---------------------------------------------------------------------------
# Main: drive a square
# ---------------------------------------------------------------------------
print("Motors enabled")
send("e")
try:
    bias = calibrate_gyro()
    for side in range(4):
        print(f"Side {side + 1}: forwards for {DRIVE_TIME:.0f} s")
        drive_straight(DRIVE_TIME, bias)
        time.sleep(0.3)  # let the robot settle before turning
        print("Turning 90 degrees right")
        turn_right_90(bias)
        time.sleep(0.3)
    print("Square complete")
finally:
    stop()
    send("d")
    time.sleep(0.2)
    ser.close()
    print("Motors disabled, serial port closed")

# FIN
