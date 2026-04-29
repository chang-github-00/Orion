import asyncio
import logging
import shlex
import os
import subprocess
from pathlib import PurePath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field
from swerex.runtime.abstract import (
    BashAction,
    BashInterruptAction,
    CreateBashSessionRequest,
    ReadFileRequest,
    WriteFileRequest,
)
from swerex.runtime.abstract import Command as RexCommand

from sweagent.deployment.vmware import VMwareDeployment, VMwareDeploymentConfig
from sweagent.environment.hooks.abstract import CombinedEnvHooks, EnvHook
from sweagent.environment.repo import Repo, RepoConfig
from sweagent.utils.log import get_logger


class EnvironmentConfig(BaseModel):
    """Configure VMware-based environment for solving tasks."""

    vm_path: str = Field(description="Path to VMware VM file (.vmx)")
    vm_user: str = Field(description="VM username")
    vm_password: str = Field(description="VM password")
    host: str | None = Field(default=None, description="VM host (optional, auto-detected if None)")
    port: int = Field(default=4000, description="swerex-remote service port")
    working_directory: str = Field(default="/tmp", description="Working directory in VM")
    timeout: int = Field(default=30, description="Command timeout in seconds")
    
    repo: RepoConfig | None = Field(
        default=None,
        description="Repository options.",
        required=False,
    )
    post_startup_commands: list[str] = []
    post_startup_command_timeout: int = 500

    # pydantic config
    model_config = ConfigDict(extra="forbid")
    name: str = "vmware"


class VMEnv:
    def __init__(
        self,
        *,
        deployment: VMwareDeployment,
        repo: Repo | RepoConfig | None = None,
        post_startup_commands: list[str] | None = None,
        post_startup_command_timeout: int = 500,
        hooks: list[EnvHook] | None = None,
        name: str = "vmware",
        local_dev_path: str = ".",
        source_code: str | None = None,
        vm_working_dir: str = "/tmp",
    ):
        """VMware-based environment for solving tasks.

        Args:
            deployment: VMware deployment instance
            repo: Repository configuration object (optional)
            post_startup_commands: Commands to execute before starting the agent (optional)
            hooks: Environment hooks (used to inject custom functionality)
            name: Name of the environment
            local_dev_path: Path to local development directory
            source_code: Source code path for initialization
            vm_working_dir: Working directory inside the VM
        """
        super().__init__()
        self.deployment = deployment
        self.repo = repo
        self._post_startup_commands = post_startup_commands or []
        self.post_startup_command_timeout = post_startup_command_timeout
        self.logger = get_logger("vmware-env", emoji="🔧")
        self.name = name
        self.clean_multi_line_functions = lambda x: x
        self.local_dev_path = local_dev_path
        self.source_code = source_code
        self.vm_working_dir = vm_working_dir
        self._chook = CombinedEnvHooks()
        for hook in hooks or []:
            self.add_hook(hook)

    @classmethod
    def from_config(cls, config: EnvironmentConfig) -> Self:
        """Create a VMware environment instance from a configuration object."""
        config = config.model_copy(deep=True)
        
        # Create VMware deployment config
        vmware_config = VMwareDeploymentConfig(
            vm_path=config.vm_path,
            vm_user=config.vm_user,
            vm_password=config.vm_password,
            host=config.host,
            port=config.port,
            working_directory=config.working_directory,
            timeout=config.timeout,
        )
        
        return cls(
            deployment=VMwareDeployment(vmware_config),
            repo=config.repo,
            post_startup_commands=config.post_startup_commands,
            post_startup_command_timeout=config.post_startup_command_timeout,
            name=config.name,
            vm_working_dir=config.working_directory,
        )

    def add_hook(self, hook: EnvHook) -> None:
        """Add `EnvHook` to the environment.

        This allows to inject custom functionality at different stages of the environment
        lifecycle, in particular to connect SWE-agent to a new interface (like a GUI).
        """
        hook.on_init(env=self)
        self._chook.add_hook(hook)

    def start(self) -> None:
        """Start the VMware environment and reset it to a clean state."""
        self._init_deployment()
        self.reset()
        for command in self._post_startup_commands:
            self.communicate(command, check="raise", timeout=self.post_startup_command_timeout)

    def hard_reset(self):
        """Resets the environment and deployment, completely restarting the VM."""
        self.close()
        self.start()

    def reset(self):
        """Reset the environment to a clean state."""
        self.logger.info("Resetting VMware environment...")
        
        # Change to VM working directory
        self.communicate(f"cd {self.vm_working_dir}", check="raise")
        
        # Copy source code if provided
        if self.source_code and os.path.exists(self.source_code):
            self._copy_source_to_vm()
        
        if self.source_code is None:
            self.logger.info("No source code path provided, skipping copy to VM")
            # make sure local_dev_path exists
            if not self.path_exists(self.local_dev_path):
                self.logger.info(f"Creating local dev path in VM: {self.local_dev_path}")
                self.communicate(f"mkdir -p {shlex.quote(self.local_dev_path)}", check="raise")
            
        self._chook.on_environment_startup()

    def _copy_source_to_vm(self):
        """Copy source code from local to VM using vmrun."""
        if not self.source_code or not os.path.exists(self.source_code):
            self.logger.warning(f"Source code path does not exist: {self.source_code}")
            return

        self.logger.info(f"Copying source code from {self.source_code} to VM...")
        
        # Get VM config from deployment
        vm_config = self.deployment.vmware_config
        
        try:
            # Use vmrun to copy directory from host to guest
            result = subprocess.run([
                "vmrun", "-T", "ws", "-gu", vm_config.vm_user, "-gp", vm_config.vm_password,
                "copyFileFromHostToGuest", vm_config.vm_path,
                self.source_code, self.local_dev_path
            ], capture_output=True, text=True, timeout=120)
            
            if result.returncode == 0:
                self.logger.info("✓ Source code copied successfully to VM")
            else:
                self.logger.warning(f"vmrun copy failed with code {result.returncode}: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            self.logger.error("vmrun copy command timed out")
        except Exception as e:
            self.logger.error(f"Failed to copy source code to VM: {e}")


    def close(self) -> None:
        """Shutdown VMware deployment."""
        self.logger.info("Beginning VMware environment shutdown...")
        asyncio.run(self.deployment.stop())
        self._chook.on_close()

    def _init_deployment(self) -> None:
        """Initialize VMware deployment and create bash session."""
        self._chook.on_start_deployment()
        try:
            asyncio.run(self.deployment._stop_swerex_service())  # Ensure any previous deployment is stopped
        except Exception as e:
            self.logger.debug(f"Failed to stop previous deployment: {e}, perhaps it's already stopped?")
        asyncio.run(self.deployment.start())
        asyncio.run(
            self.deployment.runtime.create_session(
                CreateBashSessionRequest(startup_source=["/home/user/.bashrc"], startup_timeout=10)
            )
        )
        self.set_env_variables({"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PIP_PROGRESS_BAR": "off", "PAGER": "cat"})
        self.logger.info("VMware Environment Initialized")

    def interrupt_session(self):
        """Interrupt the current session."""
        self.logger.info("Interrupting VMware session")
        asyncio.run(self.deployment.runtime.run_in_session(BashInterruptAction()))

    def communicate(
        self,
        input: str,
        timeout: int | float = 60,
        *,
        check: Literal["warn", "ignore", "raise"] = "ignore",
        error_msg: str = "Command failed",
    ) -> str:
        """Execute a command in the running VM shell."""
        self.logger.log(logging.TRACE, "VM Input:\n%s", input)  # type: ignore
        rex_check = "silent" if check else "ignore"
        r = asyncio.run(
            self.deployment.runtime.run_in_session(
                BashAction(command=input, timeout=timeout, check=rex_check)
            )
        )
        output = r.output
        self.logger.log(logging.TRACE, "VM Output:\n%s", output)  # type: ignore
        
        if check != "ignore" and r.exit_code != 0:
            self.logger.error(f"{error_msg}:\n{output}")
            msg = f"VM Command {input!r} failed ({r.exit_code=}): {error_msg}"
            self.logger.error(msg)
            if check == "raise":
                self.close()
                raise RuntimeError(msg)
        return output

    def read_file(self, path: str | PurePath, encoding: str | None = None, errors: str | None = None) -> str:
        """Read file contents from VM."""
        r = asyncio.run(
            self.deployment.runtime.read_file(ReadFileRequest(path=str(path), encoding=encoding, errors=errors))
        )
        return r.content

    def write_file(self, path: str | PurePath, content: str) -> None:
        """Write content to file in VM."""
        asyncio.run(self.deployment.runtime.write_file(WriteFileRequest(path=str(path), content=content)))

    def path_exists(self, path: str | PurePath) -> bool:
        """Check if a file or directory exists in the VM."""
        try:
            result = self.communicate(f"test -e {shlex.quote(str(path))} && echo '1' || echo '0'", check="ignore")
            result = result.split()[0].strip()
            return result.strip() == "1"
        except Exception as e:
            self.logger.debug(f"Error checking path existence for {path}: {e}")
            return False

    def set_env_variables(self, env_variables: dict[str, str]) -> None:
        """Set environment variables in the VM."""
        if not env_variables:
            self.logger.debug("No environment variables to set")
            return
        _env_setters = [f"export {k}={shlex.quote(str(v))}" for k, v in env_variables.items()]
        command = " && ".join(_env_setters)
        self.communicate(command, check="raise")

    def execute_command(
        self,
        command: str,
        shell: bool = True,
        check: bool = False,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        """Execute a command in the VM independent of the session (i.e., as a subprocess)"""
        asyncio.run(
            self.deployment.runtime.execute(RexCommand(command=command, shell=shell, check=check, env=env, cwd=cwd))
        )
