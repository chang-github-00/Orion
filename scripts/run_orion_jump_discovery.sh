#!/bin/bash
#
# Launch a JUMP Discovery run via run_orion_jump_discovery.py.
# Single problem, repeated MAXIMUM_RUNS times. Resume continues past the
# highest existing attempt id under RESUME_OUTPUT_DIR.

set -e

# Run from Orion root regardless of where the script is invoked from
cd "$(dirname "$0")/.."

# Load defaults from .env (HOST_VM_FILE, VM_USER, VM_PASSWORD, GITHUB_API_KEY, ...)
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# ---------------------------------------------------------------------------
# Resume / output
# ---------------------------------------------------------------------------
export RESUME_MODE="true"
export RESUME_OUTPUT_DIR="/Users/machang/Documents/research-work/CellMMAgent/results/JumpDiscovery_stable"

# ---------------------------------------------------------------------------
# Agent YAML config (lives under Orion/config/)
# ---------------------------------------------------------------------------
export CONFIG_FILE="vmware_jumpdiscovery.yaml"

# ---------------------------------------------------------------------------
# Problem source — single JUMP problem directory
# ---------------------------------------------------------------------------
export HOST_INPUT_DIR="/Users/machang/Documents/research-work/CellMMAgent/JUMPDiscovery"

# ---------------------------------------------------------------------------
# Iteration / submission
# ---------------------------------------------------------------------------
export MAXIMUM_RUNS="50"
export REPO_URL="https://github.com/chang-github-00/JUMPDiscovery_12_12"

# ---------------------------------------------------------------------------
# VM / host paths (typically inherited from .env; shown here for reference)
# ---------------------------------------------------------------------------
export HOST_VM_FILE="/Users/machang/Documents/research-work/os-agent/OSWorld/vmware_vm_data/UbuntuBio/Ubuntu.vmx"
export VM_WORKING_DIR="/home/user/Documents/WorkingDir"
export VM_USER="user"
export VM_PASSWORD="password"
export ENV_NAME="python39"

echo "RESUME_MODE         = $RESUME_MODE"
echo "RESUME_OUTPUT_DIR   = $RESUME_OUTPUT_DIR"
echo "CONFIG_FILE         = $CONFIG_FILE"
echo "HOST_INPUT_DIR      = $HOST_INPUT_DIR"
echo "MAXIMUM_RUNS        = $MAXIMUM_RUNS"
echo "REPO_URL            = $REPO_URL"
echo "HOST_VM_FILE        = $HOST_VM_FILE"

python -m sweagent.run.run_orion_jump_discovery

echo
echo "Script execution completed!"
