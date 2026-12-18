"""Plot a navigation.py run so we can see what the robot actually did.

This script runs `navigation.py --debug` as a subprocess, captures the CSV
trace it writes to stdout, and draws two time-aligned graphs:

  1. the integrated yaw angle (degrees) - how far the robot has turned;
  2. the measured yaw rate (degrees/second) - how fast it is turning.

Vertical lines mark the phase changes (drive / turn start and end) and the
large changes in the commanded wheel speeds, so it is easy to check whether
the robot keeps rotating after a stop command, and how far it coasts.

The raw CSV is saved next to the plot so it can be inspected or replotted.

Usage:
    python plot_navigation.py                    # record a run and plot it
    python plot_navigation.py --log run.csv      # plot an existing log
    python plot_navigation.py --out square.png   # choose the output file

Requires matplotlib.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # the robot has no display; we only save files
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
NAVIGATION = SCRIPT_DIR / "navigation.py"

FIELDS = ("t", "event", "move", "left", "right", "angle_deg", "rate_dps")

# Vertical line styling per event. Wheel changes are handled separately
# (there are far too many of them to draw every one).
EVENT_STYLES = {
    "MOTORS_ENABLED": ("tab:green", 1.5, "-"),
    "MOTORS_OFF": ("tab:green", 1.5, "-"),
    "PATH_COMPLETE": ("tab:green", 1.5, "-"),
    "CALIBRATION_START": ("tab:orange", 1.2, ":"),
    "CALIBRATION_END": ("tab:orange", 1.2, ":"),
    "DRIVE_START": ("tab:blue", 1.2, "--"),
    "DRIVE_END": ("tab:blue", 1.2, "--"),
    "TURN_START": ("tab:red", 1.6, "-"),
    "TURN_END": ("tab:red", 1.6, "-"),
    "PAUSE_START": ("tab:gray", 1.2, ":"),
    "PAUSE_END": ("tab:gray", 1.2, ":"),
}

# Short names for the plot: the raw event names are too long to fit as labels.
EVENT_LABELS = {
    "MOTORS_ENABLED": "motors on",
    "MOTORS_OFF": "motors off",
    "PATH_COMPLETE": "done",
    "CALIBRATION_START": "calibrating",
    "CALIBRATION_END": "calibrated",
    "DRIVE_START": "drive",
    "DRIVE_END": "stop",
    "TURN_START": "turn",
    "TURN_END": "stop",
    "PAUSE_START": "wait",
    "PAUSE_END": "go",
}

# A wheel change smaller than this is just the P controller trimming; only
# label the big transitions (start driving, stop, spin up, spin down).
WHEELS_LABEL_MIN_DELTA = 10


def parse_log(text):
    """Turn the CSV written by `navigation.py --debug` into a list of dicts.

    Any line that is not a complete record is skipped, so a truncated final
    line or a stray message cannot break the plot.
    """
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) != len(FIELDS) or parts[0].startswith("t"):
            continue
        try:
            rows.append({
                "t": float(parts[0]),
                "event": parts[1].strip(),
                "move": int(parts[2]),
                "left": int(parts[3]),
                "right": int(parts[4]),
                "angle_deg": float(parts[5]),
                "rate_dps": float(parts[6]),
            })
        except ValueError:
            continue
    rows.sort(key=lambda row: row["t"])
    return rows


def record(csv_path, extra=()):
    """Run navigation.py in debug mode and save (and return) its CSV output."""
    command = [sys.executable, str(NAVIGATION), "--debug", *extra]
    print("Running: " + " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True,
                            check=False)

    if result.stderr.strip():
        print("--- messages from navigation.py ---")
        print(result.stderr.rstrip())
    if result.returncode != 0:
        print(f"navigation.py exited with status {result.returncode}")

    csv_path.write_text(result.stdout)
    print(f"Saved raw log to {csv_path}")
    return result.stdout


def wheel_changes(rows):
    """Return the times at which the commanded wheel speeds changed a lot."""
    changes = []
    previous = None
    for row in rows:
        command = (row["left"], row["right"])
        if previous is not None and command != previous:
            delta = max(abs(command[0] - previous[0]),
                        abs(command[1] - previous[1]))
            if delta >= WHEELS_LABEL_MIN_DELTA:
                changes.append((row["t"], command))
        previous = command
    return changes


def annotate(angle_axes, rate_axes, rows):
    """Draw a vertical line for every event and every big wheel command."""
    level = 0
    for row in rows:
        event = row["event"]
        if event in EVENT_STYLES:
            color, width, style = EVENT_STYLES[event]
            for axes in (angle_axes, rate_axes):
                axes.axvline(row["t"], color=color, linewidth=width,
                             linestyle=style, alpha=0.8)
            # Stagger the labels in three rows so that events which happen at
            # the same moment (e.g. MOTORS_OFF then PATH_COMPLETE) stay apart.
            angle_axes.annotate(
                EVENT_LABELS[event],
                xy=(row["t"], 1.0 - 0.075 * (level % 3)),
                xycoords=("data", "axes fraction"),
                xytext=(3, 0), textcoords="offset points",
                rotation=90, ha="right", va="bottom",
                fontsize=7, color=color)
            level += 1

    for time_s, (left, right) in wheel_changes(rows):
        for axes in (angle_axes, rate_axes):
            axes.axvline(time_s, color="0.55", linewidth=0.7, alpha=0.8)
        angle_axes.annotate(
            f"{left},{right}", xy=(time_s, 0.0),
            xycoords=("data", "axes fraction"),
            rotation=90, ha="right", va="bottom", fontsize=6, color="0.45")


def plot(rows, out_path):
    """Draw the angle and rate traces and save them to `out_path`."""
    if not rows:
        raise SystemExit("The log contains no samples - did navigation.py run?")

    times = [row["t"] for row in rows]
    angles = [row["angle_deg"] for row in rows]
    rates = [row["rate_dps"] for row in rows]

    figure, (angle_axes, rate_axes) = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]})

    angle_axes.plot(times, angles, color="tab:purple", linewidth=1.4)
    rate_axes.plot(times, rates, color="tab:cyan", linewidth=1.0)
    rate_axes.axhline(0.0, color="0.4", linewidth=0.8, linestyle=":")

    # The four corners we are aiming for.
    for corner in range(1, 5):
        angle_axes.axhline(-90.0 * corner, color="0.85", linewidth=0.8,
                           linestyle=":")

    angle_axes.set_ylabel("yaw angle (deg)")
    rate_axes.set_ylabel("yaw rate (deg/s)")
    rate_axes.set_xlabel("time (s)")
    for axes in (angle_axes, rate_axes):
        axes.grid(alpha=0.25)
    figure.suptitle("navigation.py - gyro trace (dotted lines: 90 deg corners)")

    annotate(angle_axes, rate_axes, rows)

    figure.tight_layout()
    figure.savefig(out_path, dpi=120)
    plt.close(figure)


def summarise(rows):
    """Print how far each turn actually went, and how much it coasted."""
    turns = [index for index, row in enumerate(rows)
             if row["event"] == "TURN_START"]
    if not turns:
        print("No turns found in the log.")
        return

    print()
    print(" turn  turned(deg)  coast(deg)  settle(s)")
    print(" ----  -----------  ----------  ---------")
    for number, index in enumerate(turns, start=1):
        start_row = rows[index]
        end_row = next((row for row in rows[index:]
                        if row["event"] == "TURN_END"), None)
        if end_row is None:
            print(f" {number:>4}  (turn never finished)")
            continue

        # Everything between the stop and the next phase change is the coast.
        aftermath = [row for row in rows
                     if row["t"] > end_row["t"]]
        next_phase = next((row["t"] for row in aftermath
                           if row["event"] in ("DRIVE_START", "PAUSE_START",
                                               "MOTORS_OFF")),
                          None)
        window = [row for row in aftermath
                  if next_phase is None or row["t"] < next_phase]

        turned = start_row["angle_deg"] - end_row["angle_deg"]
        coast = (end_row["angle_deg"] - window[-1]["angle_deg"]) if window else 0.0
        settled = next((row["t"] for row in window
                        if abs(row["rate_dps"]) < 5.0), None)
        settle = (settled - end_row["t"]) if settled is not None else float("nan")
        print(f" {number:>4}  {turned:>11.1f}  {coast:>10.1f}  {settle:>9.3f}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Record a navigation.py run and plot its gyro trace.")
    parser.add_argument("--log", help="plot an existing CSV log instead of "
                                      "recording a new run")
    parser.add_argument("--csv", default="navigation_debug.csv",
                        help="where to save the recorded CSV "
                             "(default: navigation_debug.csv)")
    parser.add_argument("--out", default="navigation_debug.png",
                        help="where to save the plot "
                             "(default: navigation_debug.png)")
    parser.add_argument("--routine", metavar="FILE",
                        help="routine file for navigation.py "
                             "(default: navigation.py's own default)")
    args = parser.parse_args()

    extra = ["--routine", args.routine] if args.routine else []

    if args.log:
        text = Path(args.log).read_text()
    else:
        text = record(Path(args.csv), extra)

    rows = parse_log(text)
    summarise(rows)
    plot(rows, Path(args.out))
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
