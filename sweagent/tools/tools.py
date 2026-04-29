"""
This module contains the configuration for the tools that are made available to the agent.

The `ToolConfig` class is used to configure the tools that are available to the agent.
The `ToolHandler` class is used to handle the tools that are available to the agent.
"""

import asyncio
import json
import os
import re
from functools import cached_property
from pathlib import Path
from typing import Any
from typing import Literal

from pydantic import BaseModel, Field
from swerex.runtime.abstract import Command as RexCommand
from swerex.runtime.abstract import UploadRequest
from typing_extensions import Self

from sweagent.environment.swe_env import SWEEnv
from sweagent.environment.vmware import VMEnv
from sweagent.tools.bundle import Bundle
from sweagent.tools.commands import BASH_COMMAND, Command
from sweagent.tools.parsing import FunctionCallingParser, JsonParser, ParseFunction
from sweagent.tools.subagents import get_subagent_commands, get_subagent_manager
from sweagent.tools.utils import _guard_multiline_input, generate_command_docs
from sweagent.utils.log import get_logger


class ToolFilterConfig(BaseModel):
    """Filter out commands that are blocked by the environment
    (for example interactive commands like `vim`).
    """

    blocklist_error_template: str = "Operation '{{action}}' is not supported by this environment."
    """The error template to use when a command is blocked."""

    blocklist: list[str] = [
        "vim",
        "vi",
        "emacs",
        "nano",
        "nohup",
        "gdb",
        "less",
        "tail -f",
        "python -m venv",
        "make",
    ]
    """Block any command that starts with one of these"""

    blocklist_standalone: list[str] = [
        "python",
        "python3",
        "ipython",
        "bash",
        "sh",
        "/bin/bash",
        "/bin/sh",
        "nohup",
        "vi",
        "vim",
        "emacs",
        "nano",
        "su",
    ]
    """Block any command that matches one of these exactly"""

    block_unless_regex: dict[str, str] = {
        "radare2": r"\b(?:radare2)\b.*\s+-c\s+.*",
        "r2": r"\b(?:radare2)\b.*\s+-c\s+.*",
    }
    """Block any command that matches one of these names unless it also matches the regex"""


class ToolConfig(BaseModel):
    """Configuration for the tools that are made available to the agent."""

    type: Literal["local", "remote", "vmware"] = "remote"
    
    filter: ToolFilterConfig = ToolFilterConfig()
    """Filter out commands that are blocked by the environment
    (for example interactive commands like `vim`).
    """

    bundles: list[Bundle] = Field(default_factory=list)
    """The tool bundles to load."""

    propagate_env_variables: list[str] = []
    """Environment variables to propagate to the environment.
    This is useful if you want to propagate API keys or similar from your own environment to the
    environment in which the tools run.
    IMPORTANT NOTE: The value of the environment variables can be read in debug log files,
    so be careful with your API keys!
    """

    env_variables: dict[str, Any] = {
        "PAGER": "cat",
        "MANPAGER": "cat",
        "LESS": "-R",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
        "GIT_PAGER": "cat",
    }
    """Shorthand to set environment variables for the tools, effectively
    equivalent to adding `export VARNAME=value` to the `reset_commands`.
    """

    registry_variables: dict[str, Any] = {}
    """Populate the registry with these variables. Will be written out as json in the registry file."""

    submit_command: str = "submit"
    """The command/tool to use to submit the solution."""

    parse_function: ParseFunction = Field(default_factory=FunctionCallingParser)
    """The action parser that is responsible for parsing the model output into a thought and action.
    """

    enable_bash_tool: bool = True
    """Whether to enable the bash tool in addition to the other tools specified in bundles."""

    format_error_template: str = None  # type: ignore
    """Defaults to format_error_template in ParseFunction"""

    command_docs: str = None  # type: ignore
    """Automatically generated documentation generated based on
    the loaded tool bundles.
    """

    multi_line_command_endings: dict[str, str] = {}
    submit_command_end_name: str | None = None

    """Commands to install dependencies and tools.
    These commands are executed in a subprocess and are not part of the environment state.
    """

    reset_commands: list[str | list[str]] = []
    """Commands to reset the environment. They will also be called when we start the environment.
    Unlike `install_commands`, these commands are part of the environment state.
    """

    execution_timeout: int = 30
    """Timeout for executing commands in the environment"""

    install_timeout: int = 300
    """Timeout used for each of the installation commands"""

    total_execution_timeout: int = 18000
    """Timeout for executing all commands in the environment.
    Note: Does not interrupt running commands, but will stop the agent for the next step.
    """

    max_consecutive_execution_timeouts: int = 3
    """Maximum number of consecutive execution timeouts before the agent exits.
    """

    @cached_property
    def use_function_calling(self) -> bool:
        return isinstance(self.parse_function, FunctionCallingParser)

    @cached_property
    def state_commands(self) -> list[str]:
        """This property returns the state commands from all bundles.
        State commands are commands that are used to get the state of the environment
        (e.g., the current working directory).
        """
        return [bundle.state_command for bundle in self.bundles if bundle.state_command]

    # todo: move to ToolHandler?
    @cached_property
    def commands(self) -> list[Command]:
        """Read command files and return parsed command objects"""
        commands = []
        tool_sources: dict[str, Path] = {}  # Track which file each tool comes from
        # Add bash command if enabled
        if self.enable_bash_tool:
            commands.append(BASH_COMMAND)
            tool_sources[BASH_COMMAND.name] = Path("<builtin>")

        # Collect commands from all bundles
        for bundle in self.bundles:
            for command in bundle.commands:
                if command.name in tool_sources:
                    existing_source = tool_sources[command.name]
                    msg = (
                        f"Tool '{command.name}' is defined multiple times:\n"
                        f"  - First definition in: {existing_source}\n"
                        f"  - Duplicate definition in: {bundle.path}"
                    )
                    raise ValueError(msg)
                commands.append(command)
                tool_sources[command.name] = bundle.path

        return commands

    @cached_property
    def tools(self) -> list[dict]:
        return [command.get_function_calling_tool() for command in self.commands]

    # todo: can some of these be moved to ToolHandler?
    def model_post_init(self, __context):
        # for caching:
        commands = self.commands
        multi_line_command_endings = {
            command.name: command.end_name for command in commands if command.end_name is not None
        }
        self.tools

        # assert not self.enable_bash_tool and parse_function is FunctionCallingParser or JsonParser
        if not self.enable_bash_tool and not (
            isinstance(self.parse_function, FunctionCallingParser) or isinstance(self.parse_function, JsonParser)
        ):
            msg = f"Bash tool can only be disabled if {FunctionCallingParser.type} parser or {JsonParser.type} parser is used."
            raise ValueError(msg)

        self.multi_line_command_endings = multi_line_command_endings
        self.command_docs = generate_command_docs(
            self.commands,
            [],
            **self.env_variables,
        )
        if self.format_error_template is None:
            self.format_error_template = self.parse_function.format_error_template
        for command in commands:
            if command.name == self.submit_command:
                self.submit_command_end_name = command.end_name
                break


class SubagentToolConfig(ToolConfig):
    """Extended ToolConfig with subagent support for VMware environments."""
    
    # Redefine all essential fields from ToolConfig to ensure they work properly
    type: Literal["local", "remote", "vmware"] = "vmware"
    filter: ToolFilterConfig = ToolFilterConfig()
    bundles: list[Bundle] = Field(default_factory=list)
    propagate_env_variables: list[str] = []
    env_variables: dict[str, Any] = {
        "PAGER": "cat",
        "MANPAGER": "cat", 
        "LESS": "-R",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
        "GIT_PAGER": "cat",
    }
    registry_variables: dict[str, Any] = {}
    submit_command: str = "submit"
    parse_function: ParseFunction = Field(default_factory=FunctionCallingParser)
    enable_bash_tool: bool = True
    format_error_template: str = None  # type: ignore
    command_docs: str = None  # type: ignore
    multi_line_command_endings: dict[str, str] = {}
    submit_command_end_name: str | None = None
    reset_commands: list[str | list[str]] = []
    execution_timeout: int = 30
    install_timeout: int = 300
    total_execution_timeout: int = 18000
    max_consecutive_execution_timeouts: int = 3
    
    # Subagent-specific fields
    enable_subagents: bool = False
    """Whether to enable GUI subagents."""
    
    subagent_bundles: list[dict] = []
    """List of subagent bundles to load. Each bundle should have a 'path' field, name is derived from path."""
    
    def model_post_init(self, __context):
        # Initialize subagent manager first
        self._subagent_manager = None
        if self.enable_subagents:
            # Create a new SubagentManager instance with subagents enabled
            from sweagent.tools.subagents import SubagentManager
            # Pass the subagent bundles configuration to the manager
            self._subagent_manager = SubagentManager(enabled=True, subagent_bundles=self.subagent_bundles)
        
        # Replicate parent's model_post_init logic to ensure our overridden commands property is used
        # for caching:
        commands = self.commands  # This will use our overridden version with subagents
        multi_line_command_endings = {
            command.name: command.end_name for command in commands if command.end_name is not None
        }
        self.tools  # Cache the tools property

        # assert not self.enable_bash_tool and parse_function is FunctionCallingParser or JsonParser
        if not self.enable_bash_tool and not (
            isinstance(self.parse_function, FunctionCallingParser) or isinstance(self.parse_function, JsonParser)
        ):
            msg = f"Bash tool can only be disabled if {FunctionCallingParser.type} parser or {JsonParser.type} parser is used."
            raise ValueError(msg)

        self.multi_line_command_endings = multi_line_command_endings
        self.command_docs = generate_command_docs(
            self.commands,  # This will use our version with subagents
            [],
            **self.env_variables,
        )
        if self.format_error_template is None:
            self.format_error_template = self.parse_function.format_error_template
        for command in commands:
            if command.name == self.submit_command:
                self.submit_command_end_name = command.end_name
                break
    
    @property
    def subagent_manager(self):
        """Access to the SubagentManager instance."""
        return self._subagent_manager
    
    @property
    def subagents(self):
        """Access to loaded subagents information."""
        if self._subagent_manager:
            return self._subagent_manager.subagents
        return {}
    
    @cached_property 
    def commands(self) -> list[Command]:
        """Read command files and return parsed command objects, including subagents."""
        commands = []
        tool_sources: dict[str, Path] = {}  # Track which file each tool comes from
        
        # Add bash command if enabled
        if self.enable_bash_tool:
            commands.append(BASH_COMMAND)
            tool_sources[BASH_COMMAND.name] = Path("<builtin>")

        # Collect commands from all bundles
        for bundle in self.bundles:
            for command in bundle.commands:
                if command.name in tool_sources:
                    existing_source = tool_sources[command.name]
                    msg = (
                        f"Tool '{command.name}' is defined multiple times:\n"
                        f"  - First definition in: {existing_source}\n"
                        f"  - Duplicate definition in: {bundle.path}"
                    )
                    raise ValueError(msg)
                commands.append(command)
                tool_sources[command.name] = bundle.path
        
        # Add subagent commands if enabled and manager is available
        subagent_manager = getattr(self, '_subagent_manager', None)
        if self.enable_subagents and subagent_manager:
            try:
                subagent_commands = subagent_manager.get_commands()
                for command in subagent_commands:
                    if command.name in tool_sources:
                        existing_source = tool_sources[command.name]
                        msg = (
                            f"Tool '{command.name}' is defined multiple times:\n"
                            f"  - First definition in: {existing_source}\n"
                            f"  - Duplicate definition in: <subagents>"
                        )
                        raise ValueError(msg)
                    commands.append(command)
                    tool_sources[command.name] = Path("<subagents>")
            except Exception as e:
                # Log error but don't fail - subagents are optional
                logger = get_logger("subagent-tools", emoji="⚠️")
                logger.warning(f"Failed to load subagents: {e}")

        return commands


class ToolHandler:
    def __init__(self, tools: ToolConfig):
        """This class handles most of the tool usage. It has the following responsibilities:

        - Install the tools
        - Parse commands and handle multiline commands
        - Decide if an action should be blocked
        - Get the current state of the environment
        """
        # Always copy config to avoid shared state between different instances across threads
        self.config = tools.model_copy(deep=True)
        # partially initialized in `install_commands`.
        self._reset_commands = []
        self._command_patterns = self._get_command_patterns()
        self.logger = get_logger("swea-tools", emoji="🧰")
        # For testing: Return this state instead of querying the environment
        self.mock_state: dict[str, str] | None = None

    @classmethod
    def from_config(cls, config: ToolConfig) -> Self:
        return cls(config)

    # Installation & Reset
    # --------------------

    def install(self, env: SWEEnv) -> None:
        self._install_commands(env)
        self.reset(env)

    def reset(self, env: SWEEnv) -> None:
        self.logger.info("Resetting tools")
        env_variables = self.config.env_variables.copy() | {
            var: os.getenv(var) for var in self.config.propagate_env_variables
        }
        env.set_env_variables(env_variables)
        dev_path = os.environ.get("LOCAL_DEV_PATH", "/root")
        env.write_file(f"{dev_path}/.swe-agent-env", json.dumps(self.config.registry_variables))
        env.write_file(f"{dev_path}/state.json", "{}")
        env.communicate(" && ".join(self._reset_commands), check="raise", timeout=self.config.install_timeout)

    async def _upload_bundles(self, env: SWEEnv) -> None:
        dev_path = os.environ.get("LOCAL_DEV_PATH", "/root")
        await asyncio.gather(
            *(
                env.deployment.runtime.upload(
                    UploadRequest(source_path=bundle.path.as_posix(), target_path=f"/{dev_path}/tools/{bundle.path.name}")
                )
                for bundle in self.config.bundles
            )
        )

    async def _is_command_available(self, env, command: str, env_vars: dict[str, str]) -> None:
        if command == "bash":
            return
        try:
            await env.deployment.runtime.execute(
                RexCommand(command=f"which {command}", shell=True, check=True, env=env_vars)
            )
        except Exception:
            msg = f"Tool {command} is not available in the container."
            raise RuntimeError(msg) from None

    async def _check_available_commands(self, env: SWEEnv, env_vars: dict[str, str]) -> None:
        await asyncio.gather(
            *(self._is_command_available(env, command.name, env_vars) for command in self.config.commands)
        )

    def _install_commands(self, env: SWEEnv) -> None:
        """Make sure all commands are available in the container"""
        env.set_env_variables(self.config.env_variables)
        cwd = env.communicate("pwd", check="raise").strip()
        asyncio.run(self._upload_bundles(env))
        for bundle in self.config.bundles:
            cmds = [
                f"export PATH=/root/tools/{bundle.path.name}/bin:$PATH",
                f"chmod +x /root/tools/{bundle.path.name}/bin/*",
            ]
            if (bundle.path / "install.sh").exists():
                cmds.append(f"cd /root/tools/{bundle.path.name} && source install.sh")
            cmds.append(f"chmod +x /root/tools/{bundle.path.name}/bin/*")
            env.communicate(
                " && ".join(cmds),
                check="raise",
                timeout=self.config.install_timeout,
            )
        env.communicate(f"cd {cwd}", check="raise")
        path = env.communicate("echo $PATH", check="raise").strip()
        asyncio.run(self._check_available_commands(env, {"PATH": path}))

    # Getting state
    # -------------

    def _get_state(self, env: SWEEnv) -> dict[str, str]:
        """Retrieve the state from the environment"""
        try:
            dev_path = os.environ.get("LOCAL_DEV_PATH", "/root")
            state_str = env.read_file(f"{dev_path}/state.json")
        except FileNotFoundError:
            self.logger.warning("State file not found, returning empty state")
            return {}
        if not state_str.strip():
            self.logger.warning("State file is empty, returning empty state")
            return {}
        try:
            state = json.loads(state_str)
        except json.JSONDecodeError as e:
            msg = f"State {state_str!r} is not valid json. This is an internal error, please report it."
            raise ValueError(msg) from e
        if not isinstance(state, dict):
            msg = f"State commands must return a dictionary. Got {state!r} instead."
            raise ValueError(msg)
        return state

    def get_state(self, env: SWEEnv) -> dict[str, str]:
        """Execute state commands from all bundles and combine their results.
        This can be used to extract environment variables etc. from the environment.
        """
        if self.mock_state is not None:
            return self.mock_state

        for state_command in self.config.state_commands:
            env.communicate(state_command, check="warn")
        combined_state = self._get_state(env)
        self.logger.debug(f"Retrieved state from environment: {combined_state}")
        return combined_state

    # Blocking
    # --------

    def should_block_action(self, action: str) -> bool:
        """Check if the command should be blocked."""
        action = action.strip()
        if not action:
            return False
        if any(f.startswith(action) for f in self.config.filter.blocklist):
            return True
        if action in self.config.filter.blocklist_standalone:
            return True
        name = action.split()[0]
        if name in self.config.filter.block_unless_regex and not re.search(
            self.config.filter.block_unless_regex[name], action
        ):
            return True
        return False

    # Parsing & multiline commands
    # -----------------------------

    def check_for_submission_cmd(self, output: str) -> bool:
        """Function for checking submission request."""
        if r"<<SWE_AGENT_SUBMISSION>>" in output:
            return True
        return False

    def parse_actions(self, output: dict) -> tuple[str, str]:
        """Parse the model output into a thought and action."""
        return self.config.parse_function(output, self.config.commands)

    def guard_multiline_input(self, action: str) -> str:
        """Split action by multiline commands, then append the first line in each multiline command with "<< '{end_name}'".
        Multiline commands (which are specified by an end_name) are commands that span multiple lines and are terminated by a specific end_name.

        Their multi-line argument is sent using a heredoc, which is a way to send a multi-line string to a command in bash.
        """
        return _guard_multiline_input(action, self._get_first_multiline_cmd)

    def _get_first_multiline_cmd(self, action: str) -> re.Match | None:
        """Return the first match of a command pattern in the action string.
        Where first match is defined by the start of the match.

        The match object has three groups: (1) command name, (2) command arguments, (3) end name
        """
        patterns = {
            k: v
            for k, v in self._command_patterns.items()
            if k in self.config.multi_line_command_endings or k == self.config.submit_command
        }
        matches = list()
        for _, pat in patterns.items():
            match = pat.search(action)
            if match:
                matches.append(match)
        if len(matches) == 0:
            return None
        matches = sorted(matches, key=lambda x: x.start())
        return matches[0]

    def _get_command_patterns(self) -> dict[str, re.Pattern]:
        """Creates regular expressions for the commands"""

        _command_patterns = {}
        for command in self.config.commands:
            if command.end_name is not None:
                pat = re.compile(
                    rf"^\s*({command.name})\s*(.*?)^({command.end_name})\s*$",
                    re.DOTALL | re.MULTILINE,
                )
                _command_patterns[command.name] = pat
            else:
                pat = re.compile(rf"^\s*({command.name})\s*(.*?)$", re.MULTILINE)
                _command_patterns[command.name] = pat
        submit_pat = re.compile(
            rf"^\s*({self.config.submit_command})\s*(.*?)^({self.config.submit_command_end_name})\s*$",
            re.DOTALL | re.MULTILINE,
        )
        _command_patterns[self.config.submit_command] = submit_pat
        return _command_patterns



class LocalToolHandler:
    def __init__(self, tools: ToolConfig):
        """This class handles most of the tool usage. It has the following responsibilities:

        - Install the tools
        - Parse commands and handle multiline commands
        - Decide if an action should be blocked
        - Get the current state of the environment
        """
        # Always copy config to avoid shared state between different instances across threads
        self.config = tools.model_copy(deep=True)
        # partially initialized in `install_commands`.
        self._reset_commands = []
        self._command_patterns = self._get_command_patterns()
        self.logger = get_logger("swea-tools", emoji="🧰")
        # For testing: Return this state instead of querying the environment
        self.mock_state: dict[str, str] | None = None

    @classmethod
    def from_config(cls, config: ToolConfig) -> Self:
        return cls(config)

    # Installation & Reset
    # --------------------

    def install(self, env: SWEEnv) -> None:
        self._install_commands(env)
        self.reset(env)

    def reset(self, env: SWEEnv) -> None:
        self.logger.info("Resetting tools")
        env_variables = self.config.env_variables.copy() | {
            var: os.getenv(var) for var in self.config.propagate_env_variables
        }
        env.set_env_variables(env_variables)
        dev_path = env_variables.get("LOCAL_DEV_PATH", "/root")
        env.write_file(f"{dev_path}/.swe-agent-env", json.dumps(self.config.registry_variables))
        env.write_file(f"{dev_path}/state.json", "{}")
        env.communicate(" && ".join(self._reset_commands), check="raise", timeout=self.config.install_timeout)

    async def _upload_bundles(self, env: SWEEnv) -> None:
        dev_path = os.environ.get("LOCAL_DEV_PATH", "/root")
        await asyncio.gather(
            *(
                env.deployment.runtime.upload(
                    UploadRequest(source_path=bundle.path.as_posix(), target_path=f"{dev_path}/tools/{bundle.path.name}")
                )
                for bundle in self.config.bundles
            )
        )

    async def _is_command_available(self, env, command: str, env_vars: dict[str, str]) -> None:
        if command == "bash":
            return
        try:
            await env.deployment.runtime.execute(
                RexCommand(command=f"which {command}", shell=True, check=True, env=env_vars)
            )
        except Exception:
            msg = f"Tool {command} is not available in the container."
            raise RuntimeError(msg) from None

    async def _check_available_commands(self, env: SWEEnv, env_vars: dict[str, str]) -> None:
        await asyncio.gather(
            *(self._is_command_available(env, command.name, env_vars) for command in self.config.commands)
        )

    def _install_commands(self, env: SWEEnv) -> None:
        """Make sure all commands are available in the container"""
        env.set_env_variables(self.config.env_variables)
        cwd = env.communicate("pwd", check="raise").strip()

        # env.communicate("bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate cellagent'", check="raise")

        # Add bundle bin directories to PATH without copying/moving files
        path_additions = []
        for bundle in self.config.bundles:
            local_bundle_path = bundle.path.as_posix()
            bin_path = f"{local_bundle_path}/bin"
            
            # Check if bin directory exists
            if (bundle.path / "bin").exists():
                path_additions.append(bin_path)
                
                # Make executables in bin directory executable
                env.communicate(f"chmod +x {bin_path}/*", check="warn")
            
            # Run install script if it exists (from the original bundle location)
            if (bundle.path / "install.sh").exists():
                env.communicate(
                    f"cd {local_bundle_path} && source install.sh",
                    check="raise",
                    timeout=self.config.install_timeout,
                )
        
        # Add all bin paths to PATH for current session
        if path_additions:
            new_path = ":".join(path_additions)
            current_path = env.communicate("echo $PATH", check="raise").strip()
            env.communicate(f"export PATH={new_path}:{current_path}", check="raise")
            
            # Add PATH export to reset commands for persistence across sessions
            path_export = f"export PATH={new_path}:$PATH"
            if path_export not in self._reset_commands:
                self._reset_commands.append(path_export)
        
        env.communicate(f"cd {cwd}", check="raise")
        
        # Verify commands are available
        final_path = env.communicate("echo $PATH", check="raise").strip()
        asyncio.run(self._check_available_commands(env, {"PATH": final_path}))
        
        
        # activate conda environment if specified
        setup_commands = [
            "source ~/miniconda3/etc/profile.d/conda.sh",
            "conda activate cellagent",
            "export PATH=~/miniconda3/bin:$PATH"
        ]
        
        for cmd in setup_commands:
            env.communicate(cmd, check="raise", timeout=self.config.install_timeout)
            
        # check if the conda environment is activated
        conda_env_check = env.communicate("conda info --envs", check="raise").strip()
        
        # check the ip address to verify proxy is working if needed
        ip_check = env.communicate("curl -s ifconfig.me", check="warn").strip()
        self.logger.info(f"IP address info: {ip_check}")

    # Getting state
    # -------------

    def _get_state(self, env: SWEEnv) -> dict[str, str]:
        """Retrieve the state from the environment"""
        try:
            dev_path = os.environ.get("LOCAL_DEV_PATH", "/root")
            state_str = env.read_file(f"{dev_path}/state.json")
        except FileNotFoundError:
            self.logger.warning("State file not found, returning empty state")
            return {}
        if not state_str.strip():
            self.logger.warning("State file is empty, returning empty state")
            return {}
        try:
            state = json.loads(state_str)
        except json.JSONDecodeError as e:
            msg = f"State {state_str!r} is not valid json. This is an internal error, please report it."
            raise ValueError(msg) from e
        if not isinstance(state, dict):
            msg = f"State commands must return a dictionary. Got {state!r} instead."
            raise ValueError(msg)
        return state

    def get_state(self, env: SWEEnv) -> dict[str, str]:
        """Execute state commands from all bundles and combine their results.
        This can be used to extract environment variables etc. from the environment.
        """
        if self.mock_state is not None:
            return self.mock_state

        for state_command in self.config.state_commands:
            env.communicate(state_command, check="warn")
        combined_state = self._get_state(env)
        self.logger.debug(f"Retrieved state from environment: {combined_state}")
        return combined_state

    # Blocking
    # --------

    def should_block_action(self, action: str) -> bool:
        """Check if the command should be blocked."""
        action = action.strip()
        if not action:
            return False
        if any(f.startswith(action) for f in self.config.filter.blocklist):
            return True
        if action in self.config.filter.blocklist_standalone:
            return True
        name = action.split()[0]
        if name in self.config.filter.block_unless_regex and not re.search(
            self.config.filter.block_unless_regex[name], action
        ):
            return True
        return False

    # Parsing & multiline commands
    # -----------------------------

    def check_for_submission_cmd(self, output: str) -> bool:
        """Function for checking submission request."""
        if r"<<SWE_AGENT_SUBMISSION>>" in output:
            return True
        return False

    def parse_actions(self, output: dict) -> tuple[str, str]:
        """Parse the model output into a thought and action."""
        return self.config.parse_function(output, self.config.commands)

    def guard_multiline_input(self, action: str) -> str:
        """Split action by multiline commands, then append the first line in each multiline command with "<< '{end_name}'".
        Multiline commands (which are specified by an end_name) are commands that span multiple lines and are terminated by a specific end_name.

        Their multi-line argument is sent using a heredoc, which is a way to send a multi-line string to a command in bash.
        """
        return _guard_multiline_input(action, self._get_first_multiline_cmd)

    def _get_first_multiline_cmd(self, action: str) -> re.Match | None:
        """Return the first match of a command pattern in the action string.
        Where first match is defined by the start of the match.

        The match object has three groups: (1) command name, (2) command arguments, (3) end name
        """
        patterns = {
            k: v
            for k, v in self._command_patterns.items()
            if k in self.config.multi_line_command_endings or k == self.config.submit_command
        }
        matches = list()
        for _, pat in patterns.items():
            match = pat.search(action)
            if match:
                matches.append(match)
        if len(matches) == 0:
            return None
        matches = sorted(matches, key=lambda x: x.start())
        return matches[0]

    def _get_command_patterns(self) -> dict[str, re.Pattern]:
        """Creates regular expressions for the commands"""

        _command_patterns = {}
        for command in self.config.commands:
            if command.end_name is not None:
                pat = re.compile(
                    rf"^\s*({command.name})\s*(.*?)^({command.end_name})\s*$",
                    re.DOTALL | re.MULTILINE,
                )
                _command_patterns[command.name] = pat
            else:
                pat = re.compile(rf"^\s*({command.name})\s*(.*?)$", re.MULTILINE)
                _command_patterns[command.name] = pat
        submit_pat = re.compile(
            rf"^\s*({self.config.submit_command})\s*(.*?)^({self.config.submit_command_end_name})\s*$",
            re.DOTALL | re.MULTILINE,
        )
        _command_patterns[self.config.submit_command] = submit_pat
        return _command_patterns


class VMwareToolHandler:
    def __init__(self, tools: ToolConfig | SubagentToolConfig):
        """VMware-specific tool handler that copies tools to VMware VMs and activates conda before installation.

        - Copy tools files to VMware VM using vmrun
        - Activate conda environment before installation
        - Handle tool installation in VMware environment
        - Parse commands and handle multiline commands
        - Decide if an action should be blocked
        - Get the current state of the environment
        """
        # Always copy config to avoid shared state between different instances across threads
        self.config = tools.model_copy()
        # partially initialized in `install_commands`.
        self._reset_commands = []
        self._command_patterns = self._get_command_patterns()
        self.logger = get_logger("swea-tools-vmware", emoji="🔧")
        # For testing: Return this state instead of querying the environment
        self.mock_state: dict[str, str] | None = None

    @classmethod
    def from_config(cls, config: ToolConfig) -> Self:
        return cls(config)

    # Installation & Reset
    # --------------------

    def install(self, env: VMEnv) -> None:
        self._install_commands(env)
        self.reset(env)

    def reset(self, env: VMEnv) -> None:
        self.logger.info("Resetting VMware tools")
        env_variables = self.config.env_variables.copy() | {
            var: os.getenv(var) for var in self.config.propagate_env_variables
        }
        env.set_env_variables(env_variables)
        dev_path = env.vm_working_dir
        env.write_file(f"{dev_path}/.swe-agent-env", json.dumps(self.config.registry_variables))
        env.write_file(f"{dev_path}/state.json", "{}")
        env.communicate(" && ".join(self._reset_commands), check="raise", timeout=self.config.install_timeout)

    def _copy_bundles_to_vm(self, env: VMEnv) -> None:
        """Copy tool bundles to VMware VM using vmrun."""
        import subprocess
        
        dev_path = env.vm_working_dir
        vmware_config = env.deployment.vmware_config
        
        # Create tools directory in VM
        env.communicate(f"mkdir -p {dev_path}/tools", check="raise")
        
        for bundle in self.config.bundles:
            self.logger.info(f"Copying bundle {bundle.path.name} to VMware VM...")
            
            # Copy bundle to VM using vmrun
            try:
                result = subprocess.run([
                    "vmrun", "-T", "ws", "-gu", vmware_config.vm_user, "-gp", vmware_config.vm_password,
                    "copyFileFromHostToGuest", vmware_config.vm_path,
                    str(bundle.path), f"{dev_path}/tools/{bundle.path.name}"
                ], capture_output=True, text=True, timeout=120)
                
                if result.returncode == 0:
                    self.logger.info(f"✓ Bundle '{bundle.path.name}' copied successfully to VM")
                else:
                    self.logger.error(f"Failed to copy bundle '{bundle.path.name}' to VM: {result.stderr}")
                    raise RuntimeError(f"Failed to copy bundle to VM: {result.stderr}")
            except subprocess.TimeoutExpired:
                error_msg = f"Timeout copying bundle '{bundle.path.name}' to VM"
                self.logger.error(error_msg)
                raise RuntimeError(error_msg)
            except Exception as e:
                error_msg = f"Error copying bundle '{bundle.path.name}' to VM: {e}"
                self.logger.error(error_msg)
                raise RuntimeError(error_msg)

    def _is_command_available(self, env: VMEnv, command: str, env_vars: dict[str, str]) -> None:
        """Check if command is available in VMware VM."""
        if command == "bash":
            return
        try:
            result = env.communicate(f"which {command}", check="ignore")
            if not result.strip():
                msg = f"Tool {command} is not available in the VMware VM."
                raise RuntimeError(msg)
        except Exception:
            msg = f"Tool {command} is not available in the VMware VM."
            raise RuntimeError(msg)

    def _check_available_commands(self, env: VMEnv, env_vars: dict[str, str]) -> None:
        """Check all commands are available in VMware VM."""
        for command in self.config.commands:
            self._is_command_available(env, command.name, env_vars)

    def _install_commands(self, env: VMEnv) -> None:
        """Install tools in VMware VM with conda activation."""
        self.logger.info("Installing tools in VMware VM...")
        
        # Set environment variables
        env.set_env_variables(self.config.env_variables)
        cwd = env.communicate("pwd", check="raise").strip()
        
        # Activate conda environment first

        ENV_NAME = os.environ.get("ENV_NAME", "python39")

        conda_commands = [
            f"conda activate {ENV_NAME}",  # or whatever conda environment name is appropriate
        ]
        
        for cmd in conda_commands:
            self.logger.info(f"Running conda setup: {cmd}")
            env.communicate(cmd, check="raise", timeout=self.config.install_timeout)
        
        # Verify conda activation
        conda_check = env.communicate("conda info --envs", check="raise").strip()
        self.logger.info(f"Conda environments: {conda_check}")
        
        # Copy bundles to VM
        self._copy_bundles_to_vm(env)
        
        # Install and setup each bundle
        dev_path = env.vm_working_dir
        for bundle in self.config.bundles:
            bundle_path = f"{dev_path}/tools/{bundle.path.name}"
            
            cmds = [
                f"export PATH={bundle_path}/bin:$PATH",
                f"chmod +x {bundle_path}/bin/* || true",  # Use || true to handle case where bin/* doesn't exist
            ]
            
            # Run install script if it exists
            install_script = f"{bundle_path}/install.sh"
            if_install_exists = f"if [ -f {install_script} ]; then cd {bundle_path} && source install.sh; fi"
            cmds.append(if_install_exists)
            
            # Make executables executable again after install
            cmds.append(f"chmod +x {bundle_path}/bin/* || true")
            
            self.logger.info(f"Installing bundle {bundle.path.name}...")
            env.communicate(
                " && ".join(cmds),
                check="raise",
                timeout=self.config.install_timeout,
            )
            
            # Add to PATH for persistent sessions
            path_export = f"export PATH={bundle_path}/bin:$PATH"
            if path_export not in self._reset_commands:
                self._reset_commands.append(path_export)
        
        # Return to original directory
        env.communicate(f"cd {cwd}", check="raise")
        
        # Get final PATH and verify commands
        path = env.communicate("echo $PATH", check="raise").strip()
        self.logger.info(f"Final PATH: {path}")
        self._check_available_commands(env, {"PATH": path})
        
        # check the ip address to verify proxy is working if needed
        ip_check = env.communicate("curl -s ifconfig.me", check="warn").strip()
        self.logger.info(f"IP address info: {ip_check}")
        
        
        # Add conda activation to reset commands for persistence
        conda_reset_commands = [
           f"conda activate {ENV_NAME}",
        ]
        for cmd in conda_reset_commands:
            if cmd not in self._reset_commands:
                self._reset_commands.insert(0, cmd)  # Add at beginning

    # Getting state
    # -------------

    def _get_state(self, env: VMEnv) -> dict[str, str]:
        """Retrieve the state from the VMware environment"""
        try:
            dev_path = env.vm_working_dir
            state_str = env.read_file(f"{dev_path}/state.json")
        except FileNotFoundError:
            self.logger.warning("State file not found, returning empty state")
            return {}
        if not state_str.strip():
            self.logger.warning("State file is empty, returning empty state")
            return {}
        try:
            state = json.loads(state_str)
        except json.JSONDecodeError as e:
            msg = f"State {state_str!r} is not valid json. This is an internal error, please report it."
            raise ValueError(msg) from e
        if not isinstance(state, dict):
            msg = f"State commands must return a dictionary. Got {state!r} instead."
            raise ValueError(msg)
        return state

    def get_state(self, env: VMEnv) -> dict[str, str]:
        """Execute state commands from all bundles and combine their results.
        This can be used to extract environment variables etc. from the environment.
        """
        if self.mock_state is not None:
            return self.mock_state

        for state_command in self.config.state_commands:
            env.communicate(state_command, check="warn")
        combined_state = self._get_state(env)
        self.logger.debug(f"Retrieved state from VMware environment: {combined_state}")
        return combined_state

    # Blocking
    # --------

    def should_block_action(self, action: str) -> bool:
        """Check if the command should be blocked."""
        action = action.strip()
        if not action:
            return False
        if any(f.startswith(action) for f in self.config.filter.blocklist):
            return True
        if action in self.config.filter.blocklist_standalone:
            return True
        name = action.split()[0]
        if name in self.config.filter.block_unless_regex and not re.search(
            self.config.filter.block_unless_regex[name], action
        ):
            return True
        return False

    # Parsing & multiline commands
    # -----------------------------

    def check_for_submission_cmd(self, output: str) -> bool:
        """Function for checking submission request."""
        if r"<<SWE_AGENT_SUBMISSION>>" in output:
            return True
        return False

    def parse_actions(self, output: dict) -> tuple[str, str]:
        """Parse the model output into a thought and action."""
        return self.config.parse_function(output, self.config.commands)

    def guard_multiline_input(self, action: str) -> str:
        """Split action by multiline commands, then append the first line in each multiline command with "<< '{end_name}'".
        Multiline commands (which are specified by an end_name) are commands that span multiple lines and are terminated by a specific end_name.

        Their multi-line argument is sent using a heredoc, which is a way to send a multi-line string to a command in bash.
        """
        return _guard_multiline_input(action, self._get_first_multiline_cmd)

    def _get_first_multiline_cmd(self, action: str) -> re.Match | None:
        """Return the first match of a command pattern in the action string.
        Where first match is defined by the start of the match.

        The match object has three groups: (1) command name, (2) command arguments, (3) end name
        """
        patterns = {
            k: v
            for k, v in self._command_patterns.items()
            if k in self.config.multi_line_command_endings or k == self.config.submit_command
        }
        matches = list()
        for _, pat in patterns.items():
            match = pat.search(action)
            if match:
                matches.append(match)
        if len(matches) == 0:
            return None
        matches = sorted(matches, key=lambda x: x.start())
        return matches[0]

    def _get_command_patterns(self) -> dict[str, re.Pattern]:
        """Creates regular expressions for the commands"""

        _command_patterns = {}
        for command in self.config.commands:
            if command.end_name is not None:
                pat = re.compile(
                    rf"^\s*({command.name})\s*(.*?)^({command.end_name})\s*$",
                    re.DOTALL | re.MULTILINE,
                )
                _command_patterns[command.name] = pat
            else:
                pat = re.compile(rf"^\s*({command.name})\s*(.*?)$", re.MULTILINE)
                _command_patterns[command.name] = pat
        submit_pat = re.compile(
            rf"^\s*({self.config.submit_command})\s*(.*?)^({self.config.submit_command_end_name})\s*$",
            re.DOTALL | re.MULTILINE,
        )
        _command_patterns[self.config.submit_command] = submit_pat
        return _command_patterns


def get_tools(config: ToolConfig | SubagentToolConfig) -> ToolHandler | LocalToolHandler | VMwareToolHandler:
    if config.type == "local":
        return LocalToolHandler.from_config(config)
    elif config.type == "remote":
        return ToolHandler.from_config(config)
    elif config.type == "vmware":
        # VMware can work with either ToolConfig or SubagentToolConfig
        return VMwareToolHandler.from_config(config)
    else:
        raise ValueError(f"Unknown tool handler type: {config.type}")