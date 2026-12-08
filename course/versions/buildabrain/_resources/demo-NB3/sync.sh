#!/bin/bash -i
set -eu

# Require the LBB Python environment to be active
if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "The LBB Python environment is not active. Activate it first:"
    echo "  Activate"
    exit 1
fi
echo "Python environment: ${VIRTUAL_ENV}"

# Sync "The Last Black Box" GitHub repo
echo "Syncing LBB Git Repo..."
git -C ${LBB} pull

# Get the current Python version from the active environment
PYTHON_VERSION=$(python -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Python version is $PYTHON_VERSION"

# Insert the local libraries path (libs) into (>) a *.pth file contained in your LBB virtual environment
echo "${LBB}/libs" > "${VIRTUAL_ENV}/lib/python${PYTHON_VERSION}/site-packages/local.pth"
echo "LastBlackBox python libraries (libs) folder added to search path (as local.pth)"

# Copy custom .bashrc to home directory
echo "Copying custom .bashrc..."
cp ${LBB}/course/versions/buildabrain/_resources/demo-NB3/.bashrc ${HOME}/.

# Sourcing .bashrc
echo "Sourcing .bashrc..."
source ${HOME}/.bashrc

echo "Sync Complete."
