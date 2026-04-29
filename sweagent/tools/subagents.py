"""
Dynamic Subagent Manager for GUI-based software control and automation.

This module provides automatic detection and integration of subagents from the subagents folder.
It dynamically creates Command objects from YAML configurations and integrates them into the
function calling system. Subagents are optional and only enabled for VMware environments.
"""

import json
import os
import sys
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from importlib.util import spec_from_file_location, module_from_spec

from sweagent.tools.commands import Command, Argument
from sweagent.utils.log import get_logger


class SubagentManager:
    """
    Manages dynamic detection and integration of subagents from the subagents folder.
    
    This class automatically:
    1. Scans the subagents directory for subdirectories containing config.yaml
    2. Loads configuration and control modules for each subagent
    3. Creates Command objects dynamically from YAML configurations
    4. Provides integration points for the tools system
    
    Subagents are optional and only enabled when explicitly requested (e.g., for VMware environments).
    """
    
    def __init__(self, subagents_base_path: Optional[str] = None, enabled: bool = False, subagent_bundles: Optional[List[Dict[str, Any]]] = None):
        """
        Initialize the SubagentManager.
        
        Args:
            subagents_base_path: Base path to subagents directory. If None, uses relative path.
            enabled: Whether subagents are enabled. Defaults to False for safety.
            subagent_bundles: List of specific subagent bundles to load. If None, discovers all.
        """
        self.logger = get_logger("subagents", emoji="🤖")
        self.enabled = enabled
        self.subagent_bundles = subagent_bundles or []
        
        # Determine subagents base path
        if subagents_base_path is None:
            # Default to ../../subagents relative to this file
            current_dir = Path(__file__).parent
            self.subagents_path = current_dir.parent.parent / "subagents"
        else:
            self.subagents_path = Path(subagents_base_path)
            
        self.subagents: Dict[str, Dict[str, Any]] = {}
        self.commands: List[Command] = []
        self._handlers: Dict[str, Callable] = {}
        
        # Only load specified subagents if enabled and bundles are configured
        if self.enabled and self.subagent_bundles:
            self._load_specified_subagents()
        else:
            if self.enabled and not self.subagent_bundles:
                self.logger.warning("Subagents enabled but no subagent_bundles specified - no subagents will be loaded")
            else:
                self.logger.debug("Subagents disabled - no subagents will be loaded")
    
    def _load_specified_subagents(self):
        """Load only the subagents specified in subagent_bundles configuration."""
        bundle_paths = [bundle['path'] for bundle in self.subagent_bundles]
        self.logger.info(f"Loading specified subagents: {bundle_paths}")
        
        for bundle in self.subagent_bundles:
            bundle_path = bundle['path']
            # Derive name from the last part of the path
            bundle_name = Path(bundle_path).name
            self.logger.info(f"Processing subagent bundle: {bundle_name} from path: {bundle_path}")
            
            # Resolve path relative to subagents base path
            if not bundle_path.startswith('/'):
                # Relative path from project root
                subagent_dir = self.subagents_path.parent / bundle_path
            else:
                # Absolute path
                subagent_dir = Path(bundle_path)
            
            if subagent_dir.exists() and (subagent_dir / "config.yaml").exists():
                try:
                    self._load_subagent(subagent_dir)
                except Exception as e:
                    self.logger.error(f"Failed to load specified subagent {bundle_name}: {e}")
            else:
                self.logger.warning(f"Specified subagent not found: {subagent_dir}")

    def _load_subagent(self, subagent_dir: Path):
        """
        Load a single subagent from its directory.
        
        Args:
            subagent_dir: Path to the subagent directory
        """
        subagent_name = subagent_dir.name
        config_path = subagent_dir / "config.yaml"
        control_path = subagent_dir / "control_config.py"
        
        self.logger.info(f"Loading subagent: {subagent_name}")
        
        # Load YAML configuration
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Load control module if it exists
        control_module = None
        if control_path.exists():
            control_module = self._load_control_module(control_path, subagent_name)
        
        self.subagents[subagent_name] = {
            'config': config,
            'control_module': control_module,
            'path': subagent_dir
        }
        
        # Create commands from the configuration
        self._create_commands_from_config(subagent_name, config, control_module)
    
    def _load_control_module(self, control_path: Path, subagent_name: str):
        """
        Dynamically load the control_config.py module for a subagent.
        
        Args:
            control_path: Path to the control_config.py file
            subagent_name: Name of the subagent
            
        Returns:
            The loaded module
        """
        try:
            spec = spec_from_file_location(f"{subagent_name}_control", control_path)
            if spec and spec.loader:
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
        except Exception as e:
            self.logger.error(f"Failed to load control module for {subagent_name}: {e}")
        return None
    
    def _create_commands_from_config(self, subagent_name: str, config: Dict, control_module):
        """
        Create Command objects from YAML configuration.
        
        Args:
            subagent_name: Name of the subagent
            config: Parsed YAML configuration
            control_module: Loaded control module (if any)
        """
        if 'tools' not in config:
            return
            
        for tool_name, tool_config in config['tools'].items():
            try:
                command = self._create_command(subagent_name, tool_name, tool_config, control_module)
                if command:
                    self.commands.append(command)
                    self.logger.info(f"Created command: {command.name}")
            except Exception as e:
                self.logger.error(f"Failed to create command {tool_name} for {subagent_name}: {e}")
    
    def _create_command(self, subagent_name: str, tool_name: str, tool_config: Dict, control_module) -> Optional[Command]:
        """
        Create a single Command object from tool configuration.
        
        Args:
            subagent_name: Name of the subagent
            tool_name: Name of the tool/command
            tool_config: Tool configuration from YAML
            control_module: Loaded control module
            
        Returns:
            Command object or None if creation fails
        """
        # Extract command information
        signature = tool_config.get('signature', tool_name)
        docstring = tool_config.get('docstring', f"Execute {tool_name} subagent")
        arguments_config = tool_config.get('arguments', [])
        
        # Create Argument objects
        arguments = []
        for arg_config in arguments_config:
            arg = Argument(
                name=arg_config['name'],
                type=arg_config['type'],
                description=arg_config['description'],
                required=arg_config.get('required', False)
            )
            arguments.append(arg)
        
        # Create the command
        command = Command(
            name=tool_name,
            signature=signature,
            docstring=docstring,
            arguments=arguments
        )
        
        # Create and store handler function
        handler_func = self._create_handler_function(subagent_name, tool_name, control_module)
        self._handlers[tool_name] = handler_func
        
        return command
    
    def _create_handler_function(self, subagent_name: str, tool_name: str, control_module) -> Callable:
        """
        Create a handler function for executing the subagent command.
        
        Args:
            subagent_name: Name of the subagent
            tool_name: Name of the tool/command
            control_module: Loaded control module
            
        Returns:
            Handler function
        """
        def handler(**kwargs) -> str:
            try:
                if control_module:
                    # Look for a handler function in the control module
                    handler_name = f"{tool_name}_gui_handler"
                    if hasattr(control_module, handler_name):
                        handler_func = getattr(control_module, handler_name)
                        result = handler_func(**kwargs)
                        
                        # Ensure result is JSON serializable
                        if isinstance(result, dict):
                            return json.dumps(result, indent=2)
                        elif isinstance(result, str):
                            return result
                        else:
                            return json.dumps({"result": str(result)}, indent=2)
                    else:
                        # Fallback: look for any function that matches the pattern
                        for attr_name in dir(control_module):
                            if attr_name.endswith('_handler') and callable(getattr(control_module, attr_name)):
                                handler_func = getattr(control_module, attr_name)
                                try:
                                    result = handler_func(**kwargs)
                                    if isinstance(result, dict):
                                        return json.dumps(result, indent=2)
                                    elif isinstance(result, str):
                                        return result
                                    else:
                                        return json.dumps({"result": str(result)}, indent=2)
                                except Exception:
                                    continue
                
                # Default fallback
                return json.dumps({
                    "subagent": subagent_name,
                    "tool": tool_name,
                    "arguments": kwargs,
                    "status": "executed",
                    "message": f"Executed {tool_name} with arguments: {kwargs}"
                }, indent=2)
                
            except Exception as e:
                error_result = {
                    "error": f"Failed to execute {tool_name}: {str(e)}",
                    "subagent": subagent_name,
                    "tool": tool_name,
                    "arguments": kwargs
                }
                return json.dumps(error_result, indent=2)
        
        return handler
    
    def get_commands(self) -> List[Command]:
        """
        Get all discovered subagent commands.
        
        Returns:
            List of Command objects
        """
        return self.commands.copy()
    
    def get_handler(self, command_name: str) -> Optional[Callable]:
        """
        Get the handler function for a specific command.
        
        Args:
            command_name: Name of the command
            
        Returns:
            Handler function or None if not found
        """
        return self._handlers.get(command_name)
    
    def execute_command(self, command_name: str, **kwargs) -> str:
        """
        Execute a subagent command by name.
        
        Args:
            command_name: Name of the command to execute
            **kwargs: Command arguments
            
        Returns:
            Execution result as JSON string
        """
        handler = self.get_handler(command_name)
        if handler:
            return handler(**kwargs)
        else:
            error_result = {
                "error": f"No handler found for command: {command_name}",
                "available_commands": list(self._handlers.keys())
            }
            return json.dumps(error_result, indent=2)
    
    def list_subagents(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about all discovered subagents.
        
        Returns:
            Dictionary of subagent information
        """
        result = {}
        for name, info in self.subagents.items():
            result[name] = {
                'path': str(info['path']),
                'tools': list(info['config'].get('tools', {}).keys()) if info['config'] else [],
                'has_control_module': info['control_module'] is not None
            }
        return result

    def get_kill_config(self, subagent_name: str) -> Optional[str]:
        """
        Get kill configuration for a specific subagent.
        
        Args:
            subagent_name: Name of the subagent
            
        Returns:
            Kill configuration as JSON string or None if not available
        """
        if subagent_name not in self.subagents:
            self.logger.warning(f"Subagent '{subagent_name}' not found")
            return None
            
        subagent_info = self.subagents[subagent_name]
        control_module = subagent_info.get('control_module')
        
        if not control_module:
            self.logger.warning(f"No control module found for subagent '{subagent_name}'")
            return None
        
        # Look for kill configuration function
        kill_func_name = f"generate_{subagent_name}_kill_config"
        if hasattr(control_module, kill_func_name):
            try:
                kill_func = getattr(control_module, kill_func_name)
                return kill_func()
            except Exception as e:
                self.logger.error(f"Error executing {kill_func_name}: {e}")
                return None
        else:
            self.logger.warning(f"No kill configuration function '{kill_func_name}' found for subagent '{subagent_name}'")
            return None

    def get_prompt(self, subagent_name: str) -> Optional[str]:
        """
        Get prompt for a specific subagent from its prompt.py file.
        
        Args:
            subagent_name: Name of the subagent
            
        Returns:
            Prompt string or None if not available
        """
        if subagent_name not in self.subagents:
            self.logger.warning(f"Subagent '{subagent_name}' not found")
            return None
            
        subagent_info = self.subagents[subagent_name]
        subagent_path = subagent_info['path']
        prompt_path = subagent_path / "prompt.py"
        
        if not prompt_path.exists():
            self.logger.warning(f"No prompt.py file found for subagent '{subagent_name}'")
            return None
            
        try:
            # Load the prompt module
            spec = spec_from_file_location(f"{subagent_name}_prompt", prompt_path)
            if spec and spec.loader:
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
                
                # Look for 'prompt' variable in the module
                if hasattr(module, 'prompt'):
                    return getattr(module, 'prompt')
                else:
                    self.logger.warning(f"No 'prompt' variable found in {subagent_name}/prompt.py")
                    return None
        except Exception as e:
            self.logger.error(f"Error loading prompt for {subagent_name}: {e}")
            return None


# Global instance of SubagentManager (disabled by default)
_subagent_manager = None

def get_subagent_manager() -> SubagentManager:
    """
    Get the global SubagentManager instance.
        
    Returns:
        SubagentManager instance
    """
    global _subagent_manager
    if _subagent_manager is None:
        _subagent_manager = SubagentManager()
    return _subagent_manager

def get_subagent_commands() -> List[Command]:
    """
    Get all subagent commands for integration with the tools system.
        
    Returns:
        List of Command objects
    """
    return get_subagent_manager().get_commands()

def parse_subagent_args(args_string: str, command_obj) -> dict:
    """
    Parse subagent arguments from the remaining argument string.
    
    Args:
        args_string: The remaining arguments after subagent name
        command_obj: The Command object with expected arguments
        
    Returns:
        Dictionary of parsed arguments
    """
    import shlex
    
    try:
        # Split arguments respecting quotes
        args_list = shlex.split(args_string)
        
        # Map positional arguments to expected command arguments
        command_kwargs = {}
        
        for i, arg_spec in enumerate(command_obj.arguments):
            if i < len(args_list):
                command_kwargs[arg_spec.name] = args_list[i]
            elif arg_spec.required:
                # For required arguments that are missing, use the entire remaining string
                if arg_spec.name == 'instruction' and len(args_list) > 0:
                    command_kwargs[arg_spec.name] = ' '.join(args_list)
                else:
                    raise ValueError(f"Required argument '{arg_spec.name}' missing")
        
        # If we have more arguments than expected and the first argument is 'instruction', 
        # combine all remaining args into the instruction
        if len(args_list) > len(command_obj.arguments):
            instruction_arg = next((arg for arg in command_obj.arguments if arg.name == 'instruction'), None)
            if instruction_arg:
                command_kwargs['instruction'] = ' '.join(args_list)
        
        return command_kwargs
        
    except Exception as e:
        # Fallback: treat all args as instruction
        return {'instruction': args_string}

# Export main classes and functions
__all__ = [
    'SubagentManager',
    'get_subagent_manager', 
    'get_subagent_commands',
    'parse_subagent_args'
]