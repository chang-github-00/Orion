#!/bin/bash
#
# Launch a LabBench QA evaluation via run_orion_labbench.py.
# Switch BENCHMARK between dbqa / litqa2 / figqa for the three subsets.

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
export RESUME_OUTPUT_DIR="/Users/machang/Documents/research-work/CellMMAgent/results/LabBench_1_5"

# ---------------------------------------------------------------------------
# Agent YAML config (lives under Orion/config/)
# ---------------------------------------------------------------------------
export CONFIG_FILE="vmware_labbench.yaml"

# ---------------------------------------------------------------------------
# Benchmark split: "dbqa", "litqa2", or "figqa"
# ---------------------------------------------------------------------------
export BENCHMARK="figqa"

# ---------------------------------------------------------------------------
# Screen resolution (passed both to DesktopEnv and to set_guest_resolution)
# ---------------------------------------------------------------------------
export SCREEN_WIDTH="1200"
export SCREEN_HEIGHT="800"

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
echo "BENCHMARK           = $BENCHMARK"
echo "SCREEN              = ${SCREEN_WIDTH}x${SCREEN_HEIGHT}"
echo "HOST_VM_FILE        = $HOST_VM_FILE"

python -m sweagent.run.run_orion_labbench

echo
echo "Script execution for $BENCHMARK completed!"
