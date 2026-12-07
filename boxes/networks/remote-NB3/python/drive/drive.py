# Requires installing sshkeyboard (on the system Python, which this script uses):
#    sudo pip3 install --break-system-packages sshkeyboard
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

# Turn off key echo
os.system("stty -echo")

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

# Open serial port
ser = serial.Serial(port='/dev/ttyUSB0', baudrate=115200)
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

# Power up the motors (the hindbrain leaves them unpowered after it resets)
send("e")
print("Motors enabled")
print("  Arrow keys : drive (hold a key to keep moving, release to stop)")
print("  j / l      : pan left / right")
print("  i / k      : tilt up / down")
print("  q          : quit")

# Start key listening thread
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
        tilt = min(tilt - STEP, MAX_ANGLE)
        send(f"t{tilt}")
        print(f"\rTilt: {tilt} (press 'q' to quit)    ", end="", flush=True)
        return True

    if key == "k":             # tilt down
        tilt = max(tilt + STEP, MIN_ANGLE)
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

def release(key):
    global moving
    if (key == "up") or (key == "down") or (key == "left") or (key == "right"):
        print("\rStopped (press 'q' to quit)    ", end="", flush=True)
        stop()
        moving = False
    return True

# Listen for keyboard events
listen_keyboard(on_press=press, on_release=release, delay_second_char=0.10, until="q")

# Turn on key echo
os.system("stty echo")
print()

# Close serial port
ser.close()

#FIN

