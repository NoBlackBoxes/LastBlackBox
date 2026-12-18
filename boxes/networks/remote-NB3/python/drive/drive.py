# Requires the "sshkeyboard" library, installed into your *active* virtual environment:
#    pip install sshkeyboard
import os
import time

import serial
from sshkeyboard import listen_keyboard

# ------------------------------------------------------------------------------
# The "hindbrain" (Arduino Nano) expects one command per line, if running the sketch "hindbrain-serial.ino". 
# The commands are:
#
#     <letter><angle>   for example "p90", "l180", "r0"
#     <letter>          for example "e", "d"
#
#     p <angle>   pan servo              (0-180)
#     t <angle>   tilt servo             (0-180)
#     l <angle>   left drive wheel       (90 = stop, 180 = drive forwards)
#     r <angle>   right drive wheel      (90 = stop,   0 = drive forwards)
#     e           enable  (power the motors)
#     d           disable (unpower the motors)
#
# *** IMPORTANT ***
# The RIGHT wheel is mounted in reverse, so it needs a value LESS than 90 to
# drive the robot FORWARDS. The LEFT wheel is mounted the normal way round, so
# it needs a value GREATER than 90 to drive forwards. That is why LEFT_FORWARD
# and RIGHT_FORWARD sit at opposite ends of the 0-180 range below.
# ------------------------------------------------------------------------------

# The Nano appears as ttyUSB* or ttyACM* depending on the USB-serial chip and
# the driver that grabs it, so try the likely names in order
PORTS = ["/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0"]
BAUDRATE = 115200           # must match the hindbrain sketch

# Servo angles
MIN_ANGLE = 0               # one end of the servo range
MAX_ANGLE = 180             # the other end of the servo range
STOP = 90                   # both wheels: no motion
LEFT_FORWARD = MAX_ANGLE    # left wheel drives forwards
RIGHT_FORWARD = MIN_ANGLE   # right wheel drives forwards (mounted in reverse!)
STEP = 10                   # degrees to move the pan/tilt servos per keypress

# Specify global states
quit = False
moving = False
pan = STOP
tilt = STOP

# Turn key echo on or off. Whatever happens, this must be undone before the
# script exits, otherwise the shell is left with no echo (typing looks dead)
def set_echo(enabled):
    os.system("stty echo" if enabled else "stty -echo")

# Try each port in turn, return the first serial connection that works
def open_serial():
    for port in PORTS:
        try:
            ser = serial.Serial(port=port, baudrate=BAUDRATE)
        except (serial.SerialException, OSError) as error:
            continue
        print(f"Connected to {port}")
        return ser
    print(f"Could not open serial port; is your Arduino connected?")
    return None

def main():
    # Open the serial port BEFORE touching the terminal, so a missing device
    # cannot leave the terminal in a broken state
    ser = open_serial()
    if ser is None:
        print("No serial port found. Tried: " + ", ".join(PORTS))
        return 1

    time.sleep(2.00) # Wait for connection before sending any data

    # Every command must end with a newline character (the Arduino serial monitor
    # adds this for you, but PySerial does not)
    def send(command):
        ser.write((command + "\n").encode())
        time.sleep(0.05)

    # Send the two wheel angles in one go
    def set_wheels(left, right):
        send(f"l{left}")
        send(f"r{right}")

    # Stop both wheels
    def stop():
        set_wheels(STOP, STOP)

    # Key press handler
    def press(key):
        global quit, moving, pan, tilt

        # Quit? (stop the wheels and unpower the motors)
        if key == "q":
            print("\rQuitting (motors disabled)     ", end="", flush=True)
            stop()                 # wheels back to 90 (stopped)
            send("d")              # unpower the motors
            moving = False
            quit = True
            return False

        # Pan and tilt: one small step per key press (hold the key to sweep)
        # NOTE: swap the +/- below if your pan or tilt servo faces the other way
        if key == "j":             # pan left
            pan = max(pan - STEP, MIN_ANGLE)
            send(f"p{pan}")
            print(f"\rPan: {pan} (press 'q' to quit)     ", end="", flush=True)
            return True

        if key == "l":             # pan right
            pan = min(pan + STEP, MAX_ANGLE)
            send(f"p{pan}")
            print(f"\rPan: {pan} (press 'q' to quit)     ", end="", flush=True)
            return True

        if key == "i":             # tilt up
            tilt = min(tilt + STEP, MAX_ANGLE)
            send(f"t{tilt}")
            print(f"\rTilt: {tilt} (press 'q' to quit)    ", end="", flush=True)
            return True

        if key == "k":             # tilt down
            tilt = max(tilt - STEP, MIN_ANGLE)
            send(f"t{tilt}")
            print(f"\rTilt: {tilt} (press 'q' to quit)    ", end="", flush=True)
            return True

        # Driving (arrow keys): only start a new movement once the last one stopped
        if not moving:
            # Forward? (left wheel > 90, right wheel < 90 - see note above)
            if key == "up":
                print("\rForward (press 'q' to quit)    ", end="", flush=True)
                set_wheels(LEFT_FORWARD, RIGHT_FORWARD)
                moving = True
            # Backward? (left wheel < 90, right wheel > 90)
            if key == "down":
                print("\rBackward (press 'q' to quit)   ", end="", flush=True)
                set_wheels(MIN_ANGLE, MAX_ANGLE)
                moving = True
            # Left? (left wheel backwards, right wheel forwards)
            if key == "left":
                print("\rLeft (press 'q' to quit)       ", end="", flush=True)
                set_wheels(MIN_ANGLE, MIN_ANGLE)
                moving = True
            # Right? (left wheel forwards, right wheel backwards)
            if key == "right":
                print("\rRight (press 'q' to quit)      ", end="", flush=True)
                set_wheels(MAX_ANGLE, MAX_ANGLE)
                moving = True
        return True

    # Key release handler
    def release(key):
        global moving
        if (key == "up") or (key == "down") or (key == "left") or (key == "right"):
            print("\rStopped (press 'q' to quit)    ", end="", flush=True)
            stop()
            moving = False
        return True

    # Turn off key echo, and make sure it is always turned back on - even if
    # we crash or the user interrupts with Ctrl-C
    set_echo(False)
    try:
        # Power up the motors (the hindbrain leaves them unpowered after it resets)
        send("e")
        print("Motors enabled")
        print("  Arrow keys : drive (hold a key to keep moving, release to stop)")
        print("  j / l      : pan left / right")
        print("  i / k      : tilt up / down")
        print("  q          : quit")

        # Listen for keyboard events
        listen_keyboard(on_press=press, on_release=release, delay_second_char=0.10, until="q")
    finally:
        # Always restore the terminal, then leave the motors safe
        set_echo(True)
        print()
        try:
            stop()      # wheels back to 90 (stopped)
            send("d")   # unpower the motors
        except (serial.SerialException, OSError) as error:
            print(f"Could not stop the motors: {error}")
        ser.close()

    return 0

if __name__ == "__main__":
    raise SystemExit(main())

#FIN

