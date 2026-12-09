# Imports
import time, serial
import LBB.config as Config
import NB3.Server.server as Server

# Servo angles
MIN_ANGLE = 0               # one end of the servo range
MAX_ANGLE = 180             # the other end of the servo range
STOP = 90                   # both wheels: no motion
LEFT_FORWARD = MAX_ANGLE    # left wheel drives forwards
RIGHT_FORWARD = MIN_ANGLE   # right wheel drives forwards (mounted in reverse!)

# Specify site root
site_root = f"{Config.repo_path}/boxes/servers/python/remote-NB3_GUI/site"

# Every command must end with a newline character (the Arduino serial monitor
# adds this for you, but PySerial does not)
def send(command):
   ser.write((command + "\n").encode())
   time.sleep(0.05)

# Send the two wheel angles in one go
def set_wheels(left, right):
   send(f"l{left}")
   send(f"r{right}")

# Define command handler
def command_handler(command):
   if command == 'forward':
      set_wheels(LEFT_FORWARD, RIGHT_FORWARD)
   elif command == 'backward':
      set_wheels(MIN_ANGLE, MAX_ANGLE)
   elif command == 'left':
      set_wheels(MIN_ANGLE, MIN_ANGLE)
   elif command == 'right':
      set_wheels(MAX_ANGLE, MAX_ANGLE)
   elif command == 'stop':
      set_wheels(STOP, STOP)
   elif command == "do_action":
      # ADD YOUR COMMAND RESPONSES AFTER HERE ------->
      # - What action should your robot do when the "?" is pressed?
      print("Action Triggered!")
      # <------- ADD YOUR COMMAND BEFORE RESPONSES HERE        
      pass
   else:
      pass

# Open serial port
ser = serial.Serial(port='/dev/ttyUSB0', baudrate=115200)
time.sleep(2.00) # Wait for connection before sending any data

# Power up the motors (the hindbrain leaves them unpowered after it resets)
send("e")
print("Motors enabled")

# Start Server (for streaming)
interface = Server.get_wifi_interface()
server = Server.Server(root=site_root, interface=interface, command_handler=command_handler)
server.start()
server.status()

# Run "NB3 Remote Control Website" Server
try:
    while True:
        time.sleep(1.0)
except KeyboardInterrupt:
    server.stop()
    set_wheels(STOP, STOP)  # wheels back to 90 (stopped)
    send("d")               # unpower the motors
    ser.close()
