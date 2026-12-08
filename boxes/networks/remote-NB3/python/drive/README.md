# Networks : Remote NB3 : drive

Uses the "sshkeyboard" python library to monitor key presses (and when you *hold* the key down) and the PySerial library to send serial commands.

**⚠️ Setup Required**: Before running the script, make sure you have set up and activated the LBB Python virtual environment. Follow the [Virtual Environment Setup Guide](../../../../python/virtual_environments/README.md) first.

## Install
With your virtual environment activated, you just install the "sshkeyboard" library

```bash
pip install sshkeyboard
```

**Note**: Because the library is installed *inside* the virtual environment, no `sudo` (and no `--break-system-packages` flag) is needed. The PySerial library that the script also needs is already installed on your NB3, and is visible to the environment through its "--system-site-packages" setting.
