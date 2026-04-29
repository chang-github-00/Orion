#!/bin/bash

# Script to run CellProfiler learning similar to VS Code debug configuration
# Based on the debug config for SWE-agent

set -e  # Exit on any error

# Set working directory to parent folder where .env file is located
# cd "/Users/machang/Documents/research-work/CellMMAgent"

# echo "Changed working directory to: $(pwd)"




# # Start napari from the correct directory
# # python napari_mp.py &

# echo "Executing CellProfiler learning script..."
# echo

export RESUME_MODE="true"
export RESUME_OUTPUT_DIR="/Users/machang/Documents/research-work/CellMMAgent/results/JumpDiscovery_Iteration3_ITGAV_3_8/"
export CONFIG_FILE="vmware_jumpdiscovery.yaml"
export HOST_INPUT_DIR="/Users/machang/Documents/research-work/CellMMAgent/JUMPDiscovery_Bio_Refined_Human_Loop"
export REPO_URL="https://github.com/chang-github-00/JUMPDiscovery_Iteration2_refined"

RESUME_DIR="/Users/machang/Documents/research-work/CellMMAgent/results/JumpDiscovery_Iteration3_ITGAV_3_8/JUMPDiscovery_Bio_Refined_Human_Loop_attempt_443_2"

python -m sweagent.run.run_resume --previous_run_dir "$RESUME_DIR" 
echo
echo "Script execution completed!"