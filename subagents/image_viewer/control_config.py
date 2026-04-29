"""
Image Viewer Subagent Control Configuration

Generates JSON configuration for launching image viewer using xdg-open.
"""

import json
import os
from typing import Dict, Any

def image_viewer_handler(image_path: str, instruction: str = "View and examine image details", mode: str = "continue") -> str:
    """
    Generate JSON configuration for image viewer subagent.
    
    Args:
        image_path: Path to the image file to open
        instruction: Natural language instruction for viewing the image
        mode: Session mode - 'continue' or 'new' (default: 'continue')
        
    Returns:
        str: JSON configuration for GUI control
    """
    
    if mode.lower() == "continue":
        viewer_cmd = f"xdg-open {image_path}"
    else:
        viewer_cmd = f"xdg-open {image_path} & sleep 3 && wmctrl -r 'Image Viewer' -b add,maximized_vert,maximized_horz"
    
    launch_command = [
        "/bin/bash",
        "-c",
        viewer_cmd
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
            "eog",
            "feh",
            "gwenview",
            "ristretto"
        ]
    }
    
    return json.dumps(config, indent=2)


def generate_image_viewer_kill_config() -> str:
    """
    Generate JSON configuration to kill image viewer processes.
    
    Returns:
        str: JSON configuration for killing image viewer applications
    """
    
    kill_command = [
        "/bin/bash",
        "-c",
        "pkill eog || true"
    ]
    
    # Create the kill configuration JSON
    config = {
        "instruction": "Kill image viewer processes",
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
            "eog",
            "feh",
            "gwenview",
            "ristretto",
            "xviewer",
            "gpicview"
        ]
    }
    
    return json.dumps(config, indent=2)


# Export the handler functions
__all__ = ['image_viewer_handler', 'generate_image_viewer_kill_config']