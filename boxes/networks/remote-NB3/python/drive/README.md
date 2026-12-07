# Networks : Remote NB3 : drive

Uses the "sshkeyboard" python library to monitor key presses (and when you *hold* the key down) and the PySerial library to send serial commands.

## Install
You just install the "sshkeyboard" library

```bash
sudo pip3 install --break-system-packages sshkeyboard
```

**Note**: Recent versions of Raspberry Pi OS (and Debian 12 onwards) mark the system Python as *externally managed*, so a plain `pip3 install` is refused with an `externally-managed-environment` error. The `--break-system-packages` flag tells pip that you really do want to add the package to the system Python, which is the interpreter this script uses. The PySerial library that the script also needs is already installed on your NB3.
