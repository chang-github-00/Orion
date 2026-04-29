#!/bin/bash
#
# Launch a QuPath tutorial-training or pathology-segmentation run via
# run_orion_qupath.py. Toggle modes by changing QUPATH_MODE below.
#
# Modes:
#   tutorial     — single problem, learns from HOST_TRAINING_DIR
#   segmentation — multi-problem evaluation under HOST_TESTING_DIR
#                  (auto-detects ki67 vs metastasis from the path)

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
# Mode: "tutorial" or "segmentation"
# ---------------------------------------------------------------------------
export QUPATH_MODE="segmentation"

# ---------------------------------------------------------------------------
# Resume / output
# ---------------------------------------------------------------------------
export RESUME_MODE="true"
export RESUME_OUTPUT_DIR="/c/Users/MAC54/Documents/CellMMAgent/results/COCO_Meta_Seg_11_13"

# ---------------------------------------------------------------------------
# Agent YAML config (lives under Orion/config/)
#   tutorial:                   vmware_learn_qupath.yaml
#   segmentation (ki67):        vmware_qupath_ki67.yaml
#   segmentation (metastasis):  vmware_qupath_metastasis.yaml
#   segmentation (staging):     vmware_qupath_metastasis_staging.yaml
# ---------------------------------------------------------------------------
export CONFIG_FILE="vmware_qupath_metastasis.yaml"

# ---------------------------------------------------------------------------
# Problem source — only the variable matching QUPATH_MODE is read.
#   tutorial reads HOST_TRAINING_DIR
#   segmentation reads HOST_TESTING_DIR (path name decides ki67 vs metastasis)
# ---------------------------------------------------------------------------
export HOST_TRAINING_DIR="/Users/machang/Documents/research-work/CellMMAgent/Pathology-Dataset/Tutorial"
export HOST_TESTING_DIR="/c/Users/MAC54/Documents/CellMMAgent/Pathology-Dataset/metastasis_prediction"

# ---------------------------------------------------------------------------
# QuPath install path (consumed by the agent's tools at runtime)
# ---------------------------------------------------------------------------
export QUPATH_PATH="QuPath/bin/"

# ---------------------------------------------------------------------------
# VM / host paths (typically inherited from .env; shown here for reference)
# ---------------------------------------------------------------------------
export HOST_VM_FILE="/Users/machang/Documents/research-work/os-agent/OSWorld/vmware_vm_data/UbuntuBio/Ubuntu.vmx"
export VM_WORKING_DIR="/home/user/Documents/WorkingDir"
export VM_USER="user"
export VM_PASSWORD="password"
export ENV_NAME="python39"

echo "QUPATH_MODE         = $QUPATH_MODE"
echo "RESUME_MODE         = $RESUME_MODE"
echo "RESUME_OUTPUT_DIR   = $RESUME_OUTPUT_DIR"
echo "CONFIG_FILE         = $CONFIG_FILE"
if [ "$QUPATH_MODE" = "tutorial" ]; then
    echo "HOST_TRAINING_DIR   = $HOST_TRAINING_DIR"
else
    echo "HOST_TESTING_DIR    = $HOST_TESTING_DIR"
fi
echo "QUPATH_PATH         = $QUPATH_PATH"
echo "HOST_VM_FILE        = $HOST_VM_FILE"

python -m sweagent.run.run_orion_qupath

echo
echo "Script execution completed!"
