"""Drive the NB3 robot through a routine using gyro feedback.

The hindbrain (Arduino Nano) must be running "hindbrain_with_sensing.ino".
It understands the usual wheel commands (l<angle>, r<angle>, e, d) plus a
new query command:

    ?  ->  replies with one line: ax,ay,az,gx,gy,gz
           acceleration in m/s^2, angular velocity in rad/s

What the robot does comes from a routine file: routine.txt next to this
script by default, or whatever `--routine FILE` names. routine.py owns the
format, which is one instruction per line, times in seconds and angles in
degrees:

    drive 3      drive forwards for 3 seconds, holding a straight heading
    left 90      spin on the spot 90 degrees to the left
    right 90     spin on the spot 90 degrees to the right
    move 2 45    drive for 2 seconds while turning 45 degrees left (an arc)
    pause 1      stand still for 1 second
    repeat 4     do the instructions that follow four times ...
    end          ... up to here (may be nested)

Blank lines and anything after '#' are ignored, so a routine is just a list
of moves that a student can edit in any text editor. routine.txt is an
out-and-back test (drive 3 s, turn 180, drive 3 s, turn 180) that only works
if the robot retraces its own track; routine_square.txt drives a square.

The important idea: while driving "straight" the two wheels never run at
exactly the same speed, so the robot slowly curves. We measure the turning
rate (angular velocity) with the gyroscope and steer with a correction built
from it, so the robot holds the heading it started on. The turns use the same
gyro, integrated into a heading, and the same steering command - the only
difference is that a turn asks for a new heading and does not ask the robot
to travel, so the wheels run in opposite directions and it spins on the spot.

Steering is the same law seen two ways. On the turning rate it is a PI
controller: KP acts on the rate and KI on its running total. Because the
heading *is* that running total, the identical line is a PD controller on the
heading, with KI doing the proportional work and KP the derivative - the angle
still to go pulls the robot towards the target, the measured rate damps the
approach. The names follow the rate framing, so KP is the derivative gain of
the heading loop and there is no separate KD.

With --debug the human-readable messages move to stderr and stdout becomes a
CSV trace instead. debug_log.py owns that format, and plot_navigation.py reads
it to draw the run.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import debug_log
import routine
import serial
from serial.tools import list_ports


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Drive the robot through a routine using gyro feedback.")
    parser.add_argument(
        "--debug", action="store_true",
        help="write a machine-readable CSV log to stdout instead of "
             "human-readable messages (read by plot_navigation.py)")
    parser.add_argument(
        "--routine", metavar="FILE",
        help="file of movement instructions "
             "(default: routine.txt next to this script)")
    return parser.parse_args()


ARGS = parse_args()
DEBUG = ARGS.debug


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

# The serial link. It only becomes usable once connect() has run: until then
# this is an unopened serial object, so nothing is sent down a port that might
# not be there.
PORT = serial.Serial()


def find_serial_port():
    """Enumerate the serial ports and return the alphabetically first one."""
    devices = sorted(port.device for port in list_ports.comports())
    if not devices:
        raise RuntimeError("No serial ports found - is the hindbrain plugged in?")
    return devices[0]

# ---------------------------------------------------------------------------
# Servo conventions (same as drive.py)
#   left wheel : 90 = stop, 180 = full speed forwards
#   right wheel: 90 = stop,   0 = full speed forwards (mounted in reverse!)
# ---------------------------------------------------------------------------
STOP = 90

# ---------------------------------------------------------------------------
# Control constants - tune these for your robot
#   The comments say what each one is; the readme says how it was chosen.
# ---------------------------------------------------------------------------
BASE_SPEED = 40        # average wheel speed while driving (0-90 servo units)
KP = 12.0              # rate gain: steering per rad/s (the heading's D term)
KI = 250.0             # angle gain: steering per radian (the heading's P term)
MAX_STEER = 45         # clamp on the steering command (servo units)
MIN_STEER = 13         # motor deadband: below this the wheels only buzz
STALL_RATE = 0.40      # below this yaw rate (rad/s) the deadband floor starts
HEADING_TOLERANCE = math.radians(3.0)   # close enough to the heading asked for
SETTLE_RATE = 0.50     # ...and slow enough (rad/s) to call the turn finished
MOVE_TIMEOUT = 6.0     # give up on a move after this long, plus its duration
COAST_TIME = 0.5       # seconds to keep sampling after a stop command
GYRO_Z_SIGN = 1        # set to -1 if the IMU is mounted upside down
GYRO_BIAS = 0.0        # measured zero-rate offset, rad/s (set by calibrate_gyro)

# ---------------------------------------------------------------------------
# The routine: the list of moves to perform, read from a text file
#   routine.py owns the file format. It is loaded here, before the motors are
#   switched on, so a typo stops the script instead of making the robot do
#   something surprising.
# ---------------------------------------------------------------------------
ROUTINE = Path(ARGS.routine) if ARGS.routine else routine.DEFAULT_FILE

try:
    STEPS = routine.load(ROUTINE)
except routine.RoutineError as error:
    raise SystemExit(error) from None

# ---------------------------------------------------------------------------
# Robot state: where the gyro says the robot is pointing
# ---------------------------------------------------------------------------
_yaw_angle = 0.0          # integrated heading, radians (positive = left)
_yaw_rate = 0.0           # most recent bias-corrected yaw rate, rad/s
_yaw_last_time = None     # timestamp of the previous integration sample


# ---------------------------------------------------------------------------
# Talking to the hindbrain
# ---------------------------------------------------------------------------
def connect():
    """Open the serial link to the hindbrain.

    The Arduino resets when the port opens, so wait a moment before sending
    anything, or the first command is lost.
    """
    global PORT
    name = find_serial_port()
    info(f"Using serial port {name}")
    PORT = serial.Serial(port=name, baudrate=BAUD_RATE, timeout=0.1)
    time.sleep(2.0)


def send(command):
    """Send one command line to the hindbrain."""
    PORT.write((command + "\n").encode())


def set_wheels(left, right):
    """Set the two wheel servos, clamping to the valid 0-180 range."""
    left = max(0, min(180, round(left)))
    right = max(0, min(180, round(right)))
    send(f"l{left}")
    send(f"r{right}")
    debug_log.wheels(left - STOP, STOP - right)   # positive = forwards, both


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
    PORT.reset_input_buffer()
    send("?")
    parts = PORT.readline().decode(errors="ignore").strip().split(",")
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
    debug_log.sample(_yaw_angle, _yaw_rate)
    return _yaw_rate


def calibrate_gyro(samples=100):
    """Measure the gyro's zero-rate bias while the robot is standing still."""
    global GYRO_BIAS, _yaw_last_time

    info("Keep the robot still: calibrating gyro...")
    debug_log.event("CALIBRATION_START")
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
    debug_log.event("CALIBRATION_END")
    return GYRO_BIAS


def move(seconds, radians=0.0):
    """Drive forwards for `seconds`, turning through `radians` on the way.

    One controller does both jobs. The robot has two inputs - the average
    speed of the wheels, which decides how fast it travels, and the difference
    between them, which decides how fast it rotates - so a straight line is
    just a move that is not asked to turn, and a spin on the spot is a move
    that is not asked to travel. `radians` is positive for a turn to the left.

    The steering is a PD controller on the heading. KI times the angle still
    to go pulls the robot towards the heading it was asked for; -KP times the
    measured rate holds it back, so it eases into the target instead of
    sailing past it. In the language of the turning rate the same line is a PI
    controller, KP on the rate and KI on its integral, because the heading is
    that integral. So there is no separate KD: KP *is* the derivative gain of
    the heading loop, and KP / KI (about 50 ms here) is how far ahead it looks.

    Time and angle end the move differently, because a drive is measured in
    seconds and a turn in degrees:

      * seconds > 0  - stop when the time is up. An arc is a drive that
        happens to steer, so the clock is what ends it.
      * seconds == 0 - spin until the gyro says the heading has been reached
        and the robot has stopped rotating.
    """
    global _yaw_last_time

    target = _yaw_angle + radians         # the heading we want to end up on
    base = BASE_SPEED if seconds > 0 else 0.0
    _yaw_last_time = None  # ignore the pause before we actually start moving

    start = time.monotonic()
    limit = seconds + MOVE_TIMEOUT
    while True:
        elapsed = time.monotonic() - start
        if elapsed > limit:
            warn(f"Move timed out {math.degrees(_yaw_angle - target):+.1f} deg "
                 "from the heading asked for - check GYRO_Z_SIGN and the "
                 "gyro wiring")
            break

        yaw_rate = read_yaw_rate()
        if yaw_rate is None:
            continue

        remaining = target - _yaw_angle   # radians still to go (+ = left)
        if seconds > 0:
            if elapsed >= seconds:
                break
        elif abs(remaining) < HEADING_TOLERANCE and abs(yaw_rate) < SETTLE_RATE:
            break

        # Positive `steer` turns left: the right wheel speeds up and the left
        # one slows down. The average stays at `base`, so steering never
        # changes how fast the robot travels.
        steer = KI * remaining - KP * yaw_rate
        steer = max(-MAX_STEER, min(MAX_STEER, steer))

        # Motor deadband: a differential below MIN_STEER does not move the
        # robot, it only buzzes, and the steering term drops below it with a
        # few degrees still to go. Push it up to MIN_STEER so the robot creeps
        # the rest of the way instead of stalling. Only when spinning (a drive
        # has both wheels turning already, so there is no deadband to clear)
        # and only while the robot is slow - STALL_RATE is set above the rate
        # that a MIN_STEER creep sustains, so this takes over before friction
        # has stopped the robot rather than shoving it from a standstill.
        if (base == 0.0 and 0.0 < abs(steer) < MIN_STEER
                and abs(yaw_rate) < STALL_RATE):
            steer = math.copysign(MIN_STEER, steer)

        set_wheel_speeds(base - steer, base + steer)
        time.sleep(0.01)   # one gyro sample: the IMU only updates at 104 Hz
    stop()


def observe_coast(seconds=COAST_TIME):
    """Keep sampling after a stop command so the log shows any coasting.

    The motors are already stopped; we only keep reading (and logging) the
    gyro. This is what makes it possible to see whether the robot carries on
    rotating after stop() and how long it takes to settle.
    """
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        read_yaw_rate()
        time.sleep(0.01)


# ---------------------------------------------------------------------------
# Main: what actually happens, in order
# ---------------------------------------------------------------------------
def main():
    """Connect to the robot, calibrate the gyro, then run the routine."""
    debug_log.start(DEBUG)
    connect()
    info("Motors enabled")
    send("e")
    debug_log.event("MOTORS_ENABLED")
    try:
        info(f"Routine {ROUTINE.name}: {len(STEPS)} moves")
        calibrate_gyro()
        for number, (action, value) in enumerate(STEPS, start=1):
            debug_log.set_move(number)
            info(f"{number}/{len(STEPS)}: {routine.describe(action, value)}")
            if action == "move":
                seconds, radians = value
                # Log a spin as a turn and everything else as a drive, so the
                # plot keeps drawing the phases it always has.
                event = "TURN" if seconds == 0.0 else "DRIVE"
                debug_log.event(event + "_START")
                move(seconds, radians)
                debug_log.event(event + "_END")
                observe_coast()
            else:  # pause
                debug_log.event("PAUSE_START")
                stop()
                observe_coast(value)
                debug_log.event("PAUSE_END")
        info(f"Routine complete ({len(STEPS)} moves)")
        debug_log.event("PATH_COMPLETE")
    finally:
        stop()
        send("d")
        debug_log.event("MOTORS_OFF")
        time.sleep(0.2)
        PORT.close()
        info("Motors disabled, serial port closed")


if __name__ == "__main__":
    main()

# FIN
