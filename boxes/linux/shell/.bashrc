# Default Commands
# ----------------
[[ $- != *i* ]] && return # If not running interactively, don't do anything

alias ls='ls --color=auto'
alias grep='grep --color=auto'
PS1='[\u@\h \W]\$ '

# LBB Environment Variables
# -------------------------
export LBB="${HOME}/NoBlackBoxes/LastBlackBox"

# LBB Aliases
# -----------
# Prefer the consolidated .venv; fall back to the legacy _tmp/LBB
alias Activate='if [ -f "${LBB}/.venv/bin/activate" ]; then source "${LBB}/.venv/bin/activate"; else source "${LBB}/_tmp/LBB/bin/activate"; fi'

# Cosmetics
# ---------
PS1='\[\e[1;32m\]\u@\[\e[0;33m\]\h\[\e[0m\]:\[\e[1;34m\]\w\[\e[0m\]\$ ' # Fancy colored prompt
