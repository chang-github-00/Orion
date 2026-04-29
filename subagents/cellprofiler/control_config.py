"""
CellProfiler GUI Subagent Control Configuration

Generates JSON configuration for launching CellProfiler GUI with given parameters.

Modes:
  new       Build a fresh file_list.txt and launch CellProfiler from scratch.
  continue  Skip the file-list build and the launch — the framework also
            skips the kill step (see ``orionagents.run_subagent``), so the
            existing CellProfiler window from the previous call is reused.
            Use this to keep a GUI session alive across multiple subagent
            invocations.
"""

import json
import os
from typing import Any, Dict

env_name = os.getenv("ENV_NAME", "python39")


def cellprofiler_gui_handler(
    instruction: str,
    mode: str,
    image_path: str,
    initial_pipeline_file: str = None,
    output_dir: str = None,
) -> Dict[str, Any]:
    """
    Generate the launch configuration for the CellProfiler GUI subagent.

    Args:
        instruction: Natural language instruction for the GUI operations.
        mode: ``"new"`` to launch fresh, ``"continue"`` to reuse the existing
              CellProfiler window without relaunching.
        image_path: Directory containing images to analyse (used on ``new``).
        initial_pipeline_file: Optional .cppipe to load on launch.
        output_dir: Optional CellProfiler output directory.

    Returns:
        Configuration dict consumed by the desktop env's setup controller.
        On ``mode="continue"`` the ``config`` list is empty so neither the
        file-list build nor the GUI launch is re-executed.
    """

    # Build file_list.txt inside the image directory by globbing common formats.
    file_list_path = f"{image_path}/file_list.txt"
    build_file_list_cmd = (
        f"python -c \"import glob, os; "
        f"files = glob.glob('{image_path}/*.tif') + glob.glob('{image_path}/*.png') + "
        f"glob.glob('{image_path}/*.TIFF') + glob.glob('{image_path}/*.TIF') + "
        f"glob.glob('{image_path}/*.jpg') + glob.glob('{image_path}/*.JPG') + "
        f"glob.glob('{image_path}/*.PNG') + glob.glob('{image_path}/*.gif'); "
        f"open('{file_list_path}', 'w').write('\\n'.join(os.path.abspath(f) for f in files))\""
    )

    cellprofiler_cmd = "cellprofiler"
    if initial_pipeline_file:
        cellprofiler_cmd += f" -p {initial_pipeline_file}"
    cellprofiler_cmd += f" --file-list {file_list_path}"
    if output_dir:
        cellprofiler_cmd += f" -o {output_dir}"

    launch_command = [
        "/bin/bash",
        "-c",
        (
            f". /home/user/miniforge3/etc/profile.d/conda.sh && "
            f"conda activate {env_name} && {cellprofiler_cmd} & "
            f"sleep 3 && wmctrl -r CellProfiler -b add,maximized_vert,maximized_horz"
        ),
    ]

    config: Dict[str, Any] = {
        "instruction": instruction,
        "source": "curated",
        "config": [
            {
                "type": "execute",
                "parameters": {"command": build_file_list_cmd},
            },
            {
                "type": "launch",
                "parameters": {"command": launch_command},
            },
        ],
        "related_apps": ["cellprofiler"],
    }

    if mode.lower() == "continue":
        # Reuse the existing CellProfiler window: skip file list rebuild and
        # launch. The framework also suppresses the kill step in this mode.
        config["config"] = []

    return config


def generate_cellprofiler_kill_config() -> str:
    """JSON config that pkill's CellProfiler. Suppressed on mode='continue'."""

    kill_command = ["/bin/bash", "-c", "pkill -f cellprofiler"]

    config = {
        "instruction": "Kill CellProfiler processes",
        "source": "curated",
        "config": [
            {
                "type": "execute",
                "parameters": {"command": kill_command},
            }
        ],
        "related_apps": ["cellprofiler"],
    }

    return json.dumps(config, indent=2)


__all__ = ["cellprofiler_gui_handler", "generate_cellprofiler_kill_config"]
