# Python : Virtual Environments

Virtual environments are self-contained installations of Python. All of the packages you install and changes you make only affect this *local* environment.

---
## Create a virtual environment

- Create a Python virtual environment in the **repository root** called ".venv"
  - `.venv` is the conventional Python environment folder and is already ignored by Git.
  - The "--prompt LBB" option keeps the shell prompt labeled "(LBB)" even though the folder is ".venv".
  - If working on your NB3, then include the "--system-site-packages" flag to use libraries (packages) already installed within your RPi (NB3's) OS.

```bash
cd $HOME/NoBlackBoxes/LastBlackBox                       # Navigate to repository root
python -m venv .venv --prompt LBB --system-site-packages # On your NB3
```

- Activate the virtual environment
```bash
cd $HOME/NoBlackBoxes/LastBlackBox  # Navigate to repository root
source .venv/bin/activate
```
  - *Note*: You will have to do this each time you want to use your custom Python installation. However, you can setup a Linux "alias" to create a simple shortcut command to *Activate* your LBB environment from anywhere in the terminal folder system. See instructions [here](/boxes/linux/shell/README.md).
  - *Note*: Existing NB3s with a legacy `_tmp/LBB` environment can keep using it; the `Activate` alias falls back to that folder when `.venv` is absent.

## Install packages inside the environment
Activate the LBB environment before installing Python packages:
```bash
source $HOME/NoBlackBoxes/LastBlackBox/.venv/bin/activate
pip install <package>
```

If `(LBB)` appears at the start of your shell prompt, the environment is active. System-level dependencies (for example, `portaudio19-dev`, `python3-serial`, or `python3-picamera2`) are installed with `sudo apt install ...`.

## Install useful packages

```bash
# Debian Linux (APT)
sudo apt install python3-dev build-essential # might be required tp build some python packages
sudo apt install portaudio19-dev # required for 64-bit pyaudio build

# Python (PIP)
pip install --upgrade pip     # Upgrade pip
pip install numpy             # Numerical processing
pip install scipy             # Scientific algorithms
pip install matplotlib        # Mathematical plots
pip install setuptools        # Tools for working with Python packages
pip install wheel             # Extracting (and compressing) "wheels" (package downloads)
pip install pyaudio           # Python audio library
pip install wave              # Wave file tools
pip install soundfile         # Sound file tools (support additional sound formats)
pip install sshkeyboard       # Key press and release detection via SSH 
pip install netifaces         # Discover network interface names and addresses
```

## Add local (LBB and NB3) libraries to Python paths
You can include custom Python libraries by adding a ".pth" file to the *site-packages* folder with the absolute path to your library.

```bash
# Get the current Python version (into an environment variable that can be used by Linux)
PYTHON_VERSION=$(python -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Python version is $PYTHON_VERSION"

# Select the LBB environment (new .venv, or legacy _tmp/LBB)
VENV="$HOME/NoBlackBoxes/LastBlackBox/.venv"
[ -x "$VENV/bin/python" ] || VENV="$HOME/NoBlackBoxes/LastBlackBox/_tmp/LBB"

# Insert the local libraries path (libs) into (>) a *.pth file contained in your LBB virtual environment
echo "$HOME/NoBlackBoxes/LastBlackBox/libs" > "$VENV/lib/python${PYTHON_VERSION}/site-packages/local.pth"
echo "LastBlackBox python libraries (libs) folder added to search path (as local.pth)"
```
