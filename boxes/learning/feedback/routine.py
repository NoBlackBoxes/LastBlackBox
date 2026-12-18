"""Read a choreography file into a list of moves for navigation.py.

A routine is a plain text file, one instruction per line, so a student can
choreograph the robot in any text editor:

    drive <seconds>          drive forwards, holding a straight heading
    left <degrees>           spin on the spot to the left
    right <degrees>          spin on the spot to the right
    move <seconds> <degrees> drive while turning (an arc)
    pause <seconds>          stop and wait
    repeat <n>               do the instructions that follow n times ...
    end                      ... up to here (may be nested)

`drive`, `left` and `right` are shorthand for `move 3 0`, `move 0 90` and
`move 0 -90`, so every instruction that moves the robot becomes a single
(duration, heading) pair.

Blank lines, and anything after a '#', are ignored. Times are in seconds and
angles in degrees, because that is how you would describe the move out loud;
the angles are converted to radians here, because that is what the controller
wants.

This module knows nothing about robots or serial ports, so it can be read and
tested on its own. Mistakes raise RoutineError with the file name and the line
number, which is what makes a typo easy to find.
"""

import math
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent / "routine.txt"

MAX_REPEAT = 100     # a routine that repeats more often than this is a typo
MAX_STEPS = 1000     # ...and so is one with more moves than this


class RoutineError(Exception):
    """A routine file that cannot be read, or that makes no sense."""


def load(path):
    """Read `path` and return its moves as a list of (action, value) pairs.

    A move is ("move", (duration, turn_angle)): seconds to travel, and radians
    to turn (positive is a turn to the left). A pause is ("pause", seconds).
    Performing them in order is the whole routine.
    """
    try:
        text = path.read_text()
    except OSError as error:
        raise RoutineError(f"cannot read {path}: {error.strerror}") from None

    moves = []
    repeats = []   # stack of (count, first move of the block)

    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip().lower()
        if not line:
            continue
        try:
            words = line.split()
            action = words[0]

            if action == "repeat":
                count = int(words[1])
                if not 1 <= count <= MAX_REPEAT:
                    raise ValueError(f"repeat count must be 1 to {MAX_REPEAT}")
                repeats.append((count, len(moves)))
                continue

            if action == "end":
                if not repeats:
                    raise ValueError("'end' without a matching 'repeat'")
                count, first = repeats.pop()
                block = moves[first:]
                moves[first:] = block * count   # the block, count times over
                continue

            moves.append(_instruction(words))

        except (IndexError, ValueError) as error:
            raise RoutineError(f"{path}:{number}: {error}") from None

    if repeats:
        raise RoutineError(f"{path}: 'repeat' without a matching 'end'")
    if not moves:
        raise RoutineError(f"{path}: no instructions found")
    if len(moves) > MAX_STEPS:
        raise RoutineError(f"{path}: {len(moves)} moves is more than the "
                           f"{MAX_STEPS} this script allows")
    return moves


def describe(action, value):
    """One human-readable line describing a move, for the console log."""
    if action == "pause":
        return f"pause for {value:.1f} s"

    duration, turn_angle = value
    if duration == 0.0:
        return (f"turn {abs(math.degrees(turn_angle)):.0f} degrees "
                f"{_way(turn_angle)}")
    if turn_angle == 0.0:
        return f"forwards for {duration:.1f} s"
    return (f"{duration:.1f} s while turning "
            f"{abs(math.degrees(turn_angle)):.0f} degrees "
            f"{_way(turn_angle)}")


def _instruction(words):
    """Turn the words of one line into a (action, value) pair."""
    action = words[0]

    if action == "move":
        if len(words) != 3:
            raise ValueError("expected: move <seconds> <degrees>")
        return "move", (_number(words, 1, action), math.radians(
            _number(words, 2, action)))

    if len(words) != 2:
        raise ValueError(f"expected one number after {action!r}")
    value = _number(words, 1, action)

    if action == "drive":
        _check_not_negative(value, action)
        return "move", (value, 0.0)
    if action == "pause":
        _check_not_negative(value, action)
        return "pause", value
    if action == "left":
        return "move", (0.0, math.radians(value))
    if action == "right":
        return "move", (0.0, -math.radians(value))
    raise ValueError(f"unknown instruction {action!r}")


def _number(words, index, action):
    """The number at `words[index]`, or a helpful complaint."""
    try:
        return float(words[index])
    except IndexError:
        raise ValueError(f"expected a number after {action!r}") from None
    except ValueError:
        raise ValueError(f"{words[index]!r} is not a number "
                         f"(for {action!r})") from None


def _check_not_negative(value, action):
    if value < 0:
        raise ValueError(f"{action} needs a positive number of seconds")


def _way(turn_angle):
    return "left" if turn_angle > 0 else "right"
