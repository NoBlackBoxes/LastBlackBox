"""The machine-readable trace that plot_navigation.py draws.

Run navigation.py with --debug and it writes this to stdout instead of
messages, one row for every gyro sample, every change of the wheel command,
and every phase change:

    t,event,move,left,right,angle_deg,rate_dps

    t          seconds since the trace started
    event      the phase change (DRIVE_START, TURN_END, PAUSE_START, ...), or
               empty for an ordinary sample
    move       which instruction of the routine was running
    left/right wheel speeds in servo units away from stop, positive for
               forwards on both wheels (so "spin right" is +v,-v)
    angle_deg  integrated heading, positive for a turn to the left
    rate_dps   measured yaw rate

Nothing here knows about the robot. It is handed the numbers, and it remembers
the last few it was given so that any call can write a complete row.
"""

import math
import time

HEADER = "t,event,move,left,right,angle_deg,rate_dps"

_enabled = False     # only write rows when asked (--debug)
_start = 0.0         # when the trace started, for the `t` column
_move = 0            # which instruction of the routine is running
_left = 0            # the wheel speeds in the last row, to spot changes
_right = 0
_angle = 0.0         # the last gyro reading, in radians
_rate = 0.0


def start(enabled):
    """Start the trace, printing the header if it is enabled."""
    global _enabled, _start
    _enabled = enabled
    _start = time.monotonic()
    if enabled:
        print(HEADER, flush=True)


def set_move(number):
    """Record which instruction of the routine is running."""
    global _move
    _move = number


def sample(angle_rad, rate_rad):
    """Log one gyro reading. Radians: the units the controller works in."""
    global _angle, _rate
    _angle = angle_rad
    _rate = rate_rad
    _write("")


def event(name):
    """Log a phase change, for example "DRIVE_START"."""
    _write(name)


def wheels(left, right):
    """Log the wheel speeds, but only when they have changed."""
    global _left, _right
    if (left, right) == (_left, _right):
        return
    _left = left
    _right = right
    _write("WHEELS")


def _write(event):
    if not _enabled:
        return
    print(f"{time.monotonic() - _start:.4f},{event},{_move},{_left},{_right},"
          f"{math.degrees(_angle):.2f},{math.degrees(_rate):.2f}", flush=True)
