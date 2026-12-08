# Networks : Remote NB3 : drive

Uses the "sshkeyboard" python library to monitor key presses (and when you *hold* the key down) and the PySerial library to send serial commands.

## Install
The "sshkeyboard" library must be installed in the **LBB Python environment**, never in the system Python.

```bash
Activate
pip install sshkeyboard
```

If `Activate` reports that the environment does not exist yet, follow the [virtual environment setup guide](/boxes/python/virtual_environments/README.md) first.

**Note**: `sshkeyboard` is already part of the standard LBB package list, so the `pip install` above is normally a no-op. PySerial is provided by the OS (`python3-serial`) and is visible inside the LBB environment because it is created with `--system-site-packages`. If PySerial is missing, install it with APT:

```bash
sudo apt install python3-serial
```

Python packages belong in the LBB environment. Use APT only for system-level dependencies such as PySerial.

## Run
```bash
Activate
python drive.py
```

On the demo NB3 image, the `Drive` alias calls the environment's Python directly:
```bash
Drive
```
