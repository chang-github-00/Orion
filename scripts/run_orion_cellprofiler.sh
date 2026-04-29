#!/bin/bash
#
# Launch a CellProfiler train or test run via run_orion_cellprofiler.py.
# Toggle the train/test mode by changing CELLPROFILER_MODE below.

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
# Mode: "train" or "test"
# ---------------------------------------------------------------------------
export CELLPROFILER_MODE="train"

# ---------------------------------------------------------------------------
# Resume / output
# ---------------------------------------------------------------------------
export RESUME_MODE="true"
export RESUME_OUTPUT_DIR="/Users/machang/Documents/research-work/CellMMAgent/results/AWM_COCO_Online_gui_swe_test_new_vm"

# ---------------------------------------------------------------------------
# Agent YAML config (lives under Orion/config/)
#   train: vmware_cell.yaml
#   test:  vmware_cell_test.yaml
# ---------------------------------------------------------------------------
export CONFIG_FILE="vmware_cell.yaml"

# ---------------------------------------------------------------------------
# Problem source (only the matching one is read for the chosen mode)
# ---------------------------------------------------------------------------
export HOST_TRAINING_DIR="/Users/machang/Documents/research-work/CellMMAgent/Cellprofiler-Dataset/CellProfiler-Training"
export HOST_TESTING_DIR="/Users/machang/Documents/research-work/CellMMAgent/CellProfiler-Dataset/CellProfiler-Testing"

# ---------------------------------------------------------------------------
# VM / host paths (typically inherited from .env; shown here for reference)
# ---------------------------------------------------------------------------
export HOST_VM_FILE="/Users/machang/Documents/research-work/os-agent/OSWorld/vmware_vm_data/UbuntuBio/Ubuntu.vmx"
export VM_WORKING_DIR="/home/user/Documents/WorkingDir"
export VM_USER="user"
export VM_PASSWORD="password"
export ENV_NAME="python39"

echo "CELLPROFILER_MODE   = $CELLPROFILER_MODE"
echo "CONFIG_FILE         = $CONFIG_FILE"
echo "RESUME_MODE         = $RESUME_MODE"
echo "RESUME_OUTPUT_DIR   = $RESUME_OUTPUT_DIR"
echo "HOST_TRAINING_DIR   = $HOST_TRAINING_DIR"
echo "HOST_TESTING_DIR    = $HOST_TESTING_DIR"
echo "HOST_VM_FILE        = $HOST_VM_FILE"

python -m sweagent.run.run_orion_cellprofiler

echo
echo "Script execution completed!"
