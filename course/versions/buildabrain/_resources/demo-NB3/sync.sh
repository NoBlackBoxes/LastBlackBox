#!/bin/bash -i
set -eu

# Sync "The Last Black Box" GitHub repo
echo "Syncing LBB Git Repo..."
git -C ${LBB} pull

# Prefer the consolidated .venv; fall back to the legacy _tmp/LBB
VENV="${LBB}/.venv"
if [ ! -x "${VENV}/bin/python" ]; then
    VENV="${LBB}/_tmp/LBB"
fi
if [ ! -x "${VENV}/bin/python" ]; then
    echo "LBB Python environment not found. Create it with:"
    echo "  cd ${LBB} && python -m venv .venv --prompt LBB --system-site-packages"
    exit 1
fi

# Get the current Python version from the LBB environment (not the system Python)
PYTHON_VERSION=$("${VENV}/bin/python" -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Python version is $PYTHON_VERSION"

# Insert the local libraries path (libs) into (>) a *.pth file contained in your LBB virtual environment
echo "${LBB}/libs" > "${VENV}/lib/python${PYTHON_VERSION}/site-packages/local.pth"
echo "LastBlackBox python libraries (libs) folder added to search path (as local.pth)"

# Copy custom .bashrc to home directory
echo "Copying custom .bashrc..."
cp ${LBB}/course/versions/buildabrain/_resources/demo-NB3/.bashrc ${HOME}/.

# Sourcing .bashrc
echo "Sourcing .bashrc..."
source ${HOME}/.bashrc

echo "Sync Complete."
