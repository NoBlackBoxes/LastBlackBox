# Networks : Remote NB3 : drive

Drive a remote NB3 from your terminal. Hold an arrow key to move, release it to stop, and press "q" to quit.

This script runs on the controlling computer. It uses the "sshkeyboard" library to detect key presses and the PySerial library to send one character at a time to the motor controller on the remote NB3.

| Key | Action |
|---|---|
| Up arrow | Forward |
| Down arrow | Backward |
| Left arrow | Turn left |
| Right arrow | Turn right |
| Release | Stop |
| "q" | Quit |

## Before you run

- The remote NB3 must be running the motor controller that listens for these commands: [serial_controller.ino](/boxes/networks/remote-NB3/arduino/serial_controller/serial_controller.ino)
- Connect the two with a USB serial cable.
- The script talks to `/dev/ttyUSB0` at 115200 baud. If your adapter appears under a different name, change the port in `drive.py`. To see which ports exist:

```bash
ls /dev/ttyUSB*
```

## Run

1. Activate the LBB Python environment. Your prompt should then start with `(LBB)`:

```bash
Activate
```

2. Start the script:

```bash
python drive.py
```

3. Hold an arrow key to drive, and press "q" when you are finished.

While the script runs, the terminal reports the current action:

```
Forward (press 'q') to quit
Stopped (press 'q') to quit
```

On the demo NB3 image you can type `Drive` instead. That alias calls the environment's Python directly, so you do not need to activate the environment first.

## If it does not start

**`ModuleNotFoundError`**
The LBB Python environment is either not active or missing a package. Run `Activate` first; the error message explains how to install the missing package. If `Activate` reports that the environment does not exist, follow the [virtual environment setup guide](/boxes/python/virtual_environments/README.md).

**`could not open port /dev/ttyUSB0`**
The hindbrain is not connected, or your adapter uses a different device name. Check the available ports with `ls /dev/ttyUSB*` and update the port in `drive.py`.
