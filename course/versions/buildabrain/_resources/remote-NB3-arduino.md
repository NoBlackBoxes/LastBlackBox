# Remote-NB3 : Arduino Code

## Upload the "Hindbrain" sketch to your Arduino
This code will run on your Arduino (the NB3's *hindbrain*). It listens for commands sent over the serial (USB) cable - one command per line - and responds by moving the pan and tilt servos, and the left and right drive wheels.

- Arduino sketch: [hindbrain-serial.ino](/boxes/networks/remote-NB3/arduino/hindbrain-serial/hindbrain-serial.ino)

Each command is a single letter, followed by the servo angle (0-180), and ends with a *newline*:

| Command | Effect |
|---------|--------|
| `p<angle>` | Pan servo (0-180) |
| `t<angle>` | Tilt servo (0-180) |
| `l<angle>` | Left drive wheel (90 = stop, 180 = forwards, 0 = backwards) |
| `r<angle>` | Right drive wheel (90 = stop, 0 = forwards, 180 = backwards) |
| `e` | Enable (power) the motors |
| `d` | Disable (unpower) the motors |

For example, sending `l180` and then `r0` drives the robot forwards, and sending `l90` and then `r90` stops it.

**Notes**:
- Your servo motors must be connected to pin 9 (right wheel), pin 10 (left wheel), pin 3 (pan) and pin 4 (tilt) of your Arduino Nano.
- The motors are *unpowered* when the Arduino starts (so you can move the servos by hand). Send the `e` command before sending any motion commands.
- The **right wheel is mounted in reverse**, so it needs a value *less than* 90 to drive the robot *forwards* (and *more than* 90 to drive it backwards). The left wheel is mounted the normal way round.
- Every command must end with a newline character. The Arduino serial monitor adds this automatically, but PySerial does not.

## Remote Control your NB3
If you connect to your NB3's Raspberry Pi via SSH, then you can run commands on your Raspberry Pi remotely. The Python code [here](/boxes/networks/remote-NB3/python/drive/drive.py) listens for keypresses and sends the appropriate commands to your Arduino: the arrow keys drive forwards, backwards, or turn; `j` and `l` pan the head left and right; `i` and `k` tilt it up and down (hold a key down to keep moving). You can exit this Python code by pressing 'q' to quit.

To run this code, you can navigate to the folder containing the file and run it with Python.
```bash
cd $HOME/NoBlackBoxes/LastBlackBox/boxes/networks/remote-NB3/python/drive
python drive.py
```

...or you can use a "shortcut" command we have added to your Linux terminal (which just does the same as the above...more succinctly)
```bash
Drive
```
