import serial
import time
import curses

# Servo angles
MIN_ANGLE = 0               # one end of the servo range
MAX_ANGLE = 180             # the other end of the servo range
STOP = 90                   # both wheels: no motion
LEFT_FORWARD = MAX_ANGLE    # left wheel drives forwards
RIGHT_FORWARD = MIN_ANGLE   # right wheel drives forwards (mounted in reverse!)

# get the curses screen window
screen = curses.initscr()

# turn off input echoing
curses.noecho()

# respond to keys immediately (don't wait for enter)
curses.cbreak()

# map arrow keys to special values
screen.keypad(True)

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

try:
    while True:
        char = screen.getch()
        if char == ord('q'):
            break
        elif char == ord('x'):
            screen.addstr(0, 0, 'STOP ')
            stop()
        elif char == curses.KEY_RIGHT:
            screen.addstr(0, 0, 'right')
            set_wheels(MAX_ANGLE, MAX_ANGLE)
        elif char == curses.KEY_LEFT:
            screen.addstr(0, 0, 'left ')       
            set_wheels(MIN_ANGLE, MIN_ANGLE)
        elif char == curses.KEY_UP:
            screen.addstr(0, 0, 'up   ')       
            set_wheels(LEFT_FORWARD, RIGHT_FORWARD)
        elif char == curses.KEY_DOWN:
            screen.addstr(0, 0, 'down ')
            set_wheels(MIN_ANGLE, MAX_ANGLE)
finally:
    # shut down
    stop()                  # wheels back to 90 (stopped)
    send("d")               # unpower the motors
    curses.nocbreak(); screen.keypad(0); curses.echo()
    curses.endwin()
    ser.close()

#FIN

