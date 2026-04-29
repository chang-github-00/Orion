"""
QuPath GUI Subagent Control Configuration

Generates JSON configuration for launching QuPath GUI with given parameters.
"""

import json
import os
from typing import Dict, Any


env_name = os.getenv("QUPATH_PATH", "qupath/build/dist/QuPath/bin")

def qupath_gui_handler(instruction: str, mode: str, project_path: str = None, image_name: str = None) -> str:
    """
    Generate JSON configuration for QuPath GUI subagent.
    
    Args:
        instruction: Natural language instruction for the GUI operations
        project_path: Optional path to QuPath project file
        image_name: Optional image name to open
        
    Returns:
        str: JSON configuration for GUI control
    """
    
    # Build QuPath command with optional project and image
    qupath_path = env_name

    qupath_cmd = f"export PATH=/home/user/{qupath_path}:$PATH && echo $PATH && QuPath"
    if project_path:
        qupath_cmd += f" --project {project_path}"
    if image_name:
        qupath_cmd += f" --image {image_name}"
    qupath_cmd += " & sleep 5 && wmctrl -r QuPath -b add,maximized_vert,maximized_horz"
    
    launch_command = [
        "/bin/bash",
        "-c",
        qupath_cmd
    ]
    
    # Create the configuration JSON
    config = {
        "instruction": instruction,
        "source": "curated",
        "config": [
            {
                "type": "launch",
                "parameters": {
                    "command": launch_command
                }
            }
        ],
        "related_apps": [
            "qupath"
        ]
    }
    
    if mode.lower() == "continue": # if continuing, clear launch commands
        config["config"] = []  # clear launch commands if not relaunching
    else:
        pass  # keep launch commands for new session
    
    return config


def generate_qupath_kill_config() -> str:
    """
    Generate JSON configuration to kill QuPath processes.
    
    Returns:
        str: JSON configuration for killing QuPath
    """
    
    kill_command = [
        "/bin/bash",
        "-c",
        "pkill -f QuPath"
    ]
    
    # Create the kill configuration JSON
    config = {
        "instruction": "Kill QuPath processes",
        "source": "curated",
        "config": [
            {
                "type": "execute",
                "parameters": {
                    "command": kill_command
                }
            }
        ],
        "related_apps": [
            "qupath"
        ]
    }
    
    return json.dumps(config, indent=2)


# Export the handler functions
__all__ = ['qupath_gui_handler', 'generate_qupath_kill_config']