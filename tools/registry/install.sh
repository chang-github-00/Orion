#!/usr/bin/env bash

#!/usr/bin/env bash

# script_dir=$(dirname "$(readlink -f "$0")")
bundle_dir=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

export PYTHONPATH="$bundle_dir/lib":$PYTHONPATH

# Add conda to PATH
# Check common conda installation locations
# if [ -d "$HOME/miniconda3" ]; then
#     export PATH="$HOME/miniconda3/bin:$PATH"
#     source "$HOME/miniconda3/etc/profile.d/conda.sh"
# elif [ -d "$HOME/anaconda3" ]; then
#     export PATH="$HOME/anaconda3/bin:$PATH"
#     source "$HOME/anaconda3/etc/profile.d/conda.sh"
# elif [ -d "/opt/conda" ]; then
#     export PATH="/opt/conda/bin:$PATH"
#     source "/opt/conda/etc/profile.d/conda.sh"
# elif [ -d "/usr/local/miniconda3" ]; then
#     export PATH="/usr/local/miniconda3/bin:$PATH"
#     source "/usr/local/miniconda3/etc/profile.d/conda.sh"
# else
#     echo "Warning: Conda installation not found in common locations"
# fi

# export PATH="$HOME/miniconda3/bin:$PATH"

# # Initialize conda for bash
# if command -v conda >/dev/null 2>&1; then
#     eval "$(conda shell.bash hook)"
# fi

# conda activate cellagent || true

# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate cellagent