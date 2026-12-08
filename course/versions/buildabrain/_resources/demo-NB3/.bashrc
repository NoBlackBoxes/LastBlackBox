# -----------
# NBB Student
# -----------

# Default Commands
# ----------------
[[ $- != *i* ]] && return # If not running interactively, don't do anything

alias ls='ls --color=auto'
alias grep='grep --color=auto'
PS1='[\u@\h \W]\$ '

# Export environment variables
export LBB="${HOME}/NoBlackBoxes/LastBlackBox"

# LBB Aliases
# -----------
# Prefer the consolidated .venv; fall back to the legacy _tmp/LBB
alias Activate='if [ -f "${LBB}/.venv/bin/activate" ]; then source "${LBB}/.venv/bin/activate"; else source "${LBB}/_tmp/LBB/bin/activate"; fi'

# Demo Python interpreter (prefer .venv, fall back to legacy _tmp/LBB)
LBB_VENV="${LBB}/.venv"
if [ ! -x "${LBB_VENV}/bin/python" ]; then
    LBB_VENV="${LBB}/_tmp/LBB"
fi
LBB_PYTHON="${LBB_VENV}/bin/python"

# Demo Aliases (run with the LBB environment's Python; no Activate needed)
# ------------------------------------------------------------------------
alias Sync="${LBB}/course/versions/buildabrain/_resources/demo-NB3/sync.sh"
alias Drive="${LBB_PYTHON} ${LBB}/boxes/networks/remote-NB3/python/drive/drive.py"
alias Stream="${LBB_PYTHON} ${LBB}/boxes/vision/stream-NB3/stream.py"
alias Drone="${LBB_PYTHON} ${LBB}/boxes/vision/drone-NB3/drone.py"
alias Listen="${LBB_PYTHON} ${LBB}/boxes/intelligence/NPU/listen-NB3/listen.py"
alias Look="${LBB_PYTHON} ${LBB}/boxes/intelligence/NPU/look-NB3/look.py"
alias Music="${LBB_PYTHON} ${LBB}/boxes/audio/i2s/python/output/play_wav.py ${LBB}/_tmp/sounds/Rose_Mars_APT.wav"

# Student Aliases
# ---------------
alias MyDrone="${LBB_PYTHON} ${LBB}/boxes/vision/drone-NB3/my_drone.py"
alias MyListen="${LBB_PYTHON} ${LBB}/boxes/intelligence/NPU/listen-NB3/my_listen.py"
alias MyLook="${LBB_PYTHON} ${LBB}/boxes/intelligence/NPU/look-NB3/my_look.py"

# Cosmetics
# ---------
PS1='\[\e[1;32m\]\u@\[\e[0;33m\]\h\[\e[0m\]:\[\e[1;34m\]\w\[\e[0m\]\$ ' # Fancy colored prompt
