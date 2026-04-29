"""
Chromium GUI Subagent Control Configuration

Generates JSON configuration for launching Chromium browser GUI with given parameters.
"""

import json
import os
from typing import Dict, Any

def chromium_gui_handler(websites: str, instruction: str, mode: str = "continue") -> str:
    """
    Generate JSON configuration for Chromium GUI subagent.
    
    Args:
        websites: Space-separated list of websites to launch
        instruction: Natural language instruction for the browser operations
        mode: Session mode - 'continue' or 'new' (default: 'continue')
        
    Returns:
        str: JSON configuration for GUI control
    """
    
    # Parse websites - split by space and add http:// if not present
    website_list = websites.strip().split()
    formatted_urls = []
    for site in website_list:
        if not site.startswith(('http://', 'https://')):
            formatted_urls.append(f"https://{site}")
        else:
            formatted_urls.append(site)
    
    # Build chromium launch command with multiple URLs
    urls_arg = ' '.join(formatted_urls)
    
    if mode.lower() == "continue":
        chromium_cmd = f"chromium {urls_arg}"
    else:   
        chromium_cmd = f"chromium --new-window {urls_arg}"
        # if using proxy vpn
        # chromium_cmd = f"chromium --new-window --proxy-server=http://10.6.233.14:7890 {urls_arg}"
        chromium_cmd = f"chromium --new-window --proxy-server=http://192.168.1.3:7890 {urls_arg}"
    
    launch_command = [
        "/bin/bash",
        "-c",
        f"{chromium_cmd} & sleep 3 && wmctrl -r chromium -b add,maximized_vert,maximized_horz"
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
            "chrome",
            "chromium",
            "google-chrome"
        ]
    }
    
    return json.dumps(config, indent=2)


def generate_chromium_kill_config() -> str:
    """
    Generate JSON configuration to kill Chromium/Chrome processes.
    
    Returns:
        str: JSON configuration for killing Chromium browser
    """
    
    kill_command = [
        "/bin/bash",
        "-c",
        "pkill -f 'chrome|chromium' || true"
    ]
    
    # Create the kill configuration JSON
    config = {
        "instruction": "Kill Chromium/Chrome processes",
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
            "chrome",
            "chromium",
            "google-chrome"
        ]
    }
    
    return json.dumps(config, indent=2)


# Export the handler functions
__all__ = ['chromium_gui_handler', 'generate_chromium_kill_config']