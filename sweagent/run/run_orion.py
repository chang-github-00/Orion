"""Common runner infrastructure for Orion tasks.

Packages the shared machinery that every task entrypoint needs:

  * Environment-driven configuration (OrionConfig.from_env)
  * VM file utilities (vmrun wrappers: clean / copy / remove)
  * Agent config loading from YAML
  * DesktopEnv + VMwareDeployment + VMEnv construction
  * Problem-statement construction from VM-side files
  * Agent (and optional desktop-agent) construction
  * Wrapped agent.run() with a SIGALRM timeout

Task-specific scripts compose these primitives and supply their own
problem-list iteration, data-staging, and post-run logic.
"""

import functools
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

import sweagent.patches  # noqa: F401 - applies the swerex timeout fix

from sweagent.agent import AgentConfig, get_agent_from_config
from sweagent.agent.problem_statement import problem_statement_from_simplified_input
from sweagent.deployment.vmware import VMwareDeployment, VMwareDeploymentConfig
from sweagent.environment.vmware import VMEnv
from sweagent.operator.desktop_env.desktop_env import DesktopEnv


# Resolves to .../Submission_Materials/Orion (this file lives at Orion/sweagent/run/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_MODEL_NAME = "claude-opus-4-6"
DEFAULT_PER_INSTANCE_COST_LIMIT = 50.0
DEFAULT_AGENT_TIMEOUT = 72000


# ---------------------------------------------------------------------------
# Timeout helpers
# ---------------------------------------------------------------------------

class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("Function execution timed out")


def timeout(seconds: int):
    """SIGALRM-based timeout decorator (Unix only)."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(seconds)
            try:
                return func(*args, **kwargs)
            except TimeoutError:
                print(f"Function {func.__name__} timed out after {seconds} seconds")
                raise
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# VM file operations (vmrun wrappers)
# ---------------------------------------------------------------------------

def _vmrun_guest_bash(vm_path: str, vm_user: str, vm_password: str,
                      bash_command: str, timeout_s: int = 60) -> bool:
    try:
        result = subprocess.run(
            [
                "vmrun", "-T", "ws", "-gu", vm_user, "-gp", vm_password,
                "runProgramInGuest", vm_path,
                "/bin/bash", "-c", bash_command,
            ],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if result.returncode == 0:
            return True
        print(f"Warning: vmrun bash failed ({bash_command!r}): {result.stderr}")
        return False
    except Exception as e:
        print(f"Error running vmrun bash ({bash_command!r}): {e}")
        return False


def clean_vm_working_directory(vm_path: str, vm_user: str, vm_password: str,
                               target_dir: str) -> bool:
    return _vmrun_guest_bash(
        vm_path, vm_user, vm_password,
        f"rm -rf {target_dir} && mkdir -p {target_dir}",
    )


def remove_file_from_vm(vm_path: str, vm_user: str, vm_password: str,
                        target_dir: str) -> bool:
    return _vmrun_guest_bash(vm_path, vm_user, vm_password, f"rm -rf {target_dir}")


def copy_file_on_vm(vm_path: str, vm_user: str, vm_password: str,
                    original_path: str, target_path: str) -> bool:
    return _vmrun_guest_bash(
        vm_path, vm_user, vm_password,
        f"cp -r {original_path} {target_path}",
        timeout_s=120,
    )


def copy_problem_to_vm(vm_path: str, vm_user: str, vm_password: str,
                       local_problem_dir: str, vm_target_dir: str,
                       problem_name: str) -> bool:
    try:
        result = subprocess.run(
            [
                "vmrun", "-T", "ws", "-gu", vm_user, "-gp", vm_password,
                "copyFileFromHostToGuest", vm_path,
                local_problem_dir, vm_target_dir,
            ],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0:
            print(f"✓ Problem '{problem_name}' copied to VM")
            return True
        print(f"⚠ Failed to copy '{problem_name}' to VM: {result.stderr}")
        return False
    except subprocess.TimeoutExpired:
        print(f"⚠ Timeout copying problem '{problem_name}' to VM")
        return False
    except Exception as e:
        print(f"⚠ Error copying problem '{problem_name}' to VM: {e}")
        return False


def copy_file_from_vm(vm_path: str, vm_user: str, vm_password: str,
                      vm_source_path: str, host_target_path: str,
                      file_description: str = "file") -> bool:
    try:
        result = subprocess.run(
            [
                "vmrun", "-T", "ws", "-gu", vm_user, "-gp", vm_password,
                "copyFileFromGuestToHost", vm_path,
                vm_source_path, host_target_path,
            ],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0:
            print(f"✓ '{file_description}' copied to {host_target_path}")
            return True
        print(f"⚠ Failed to copy '{file_description}' from VM: {result.stderr}")
        return False
    except subprocess.TimeoutExpired:
        print(f"⚠ Timeout copying '{file_description}' from VM")
        return False
    except Exception as e:
        print(f"⚠ Error copying '{file_description}' from VM: {e}")
        return False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class OrionConfig:
    """Environment-driven configuration shared by every task."""

    host_vm_file: str
    host_input_dir: str
    vm_working_dir: str
    vm_user: str
    vm_password: str
    config_file_name: str
    config_path: Path
    results_dir: Path
    env_name: str
    resume_mode: bool
    resume_output_dir: str

    @classmethod
    def from_env(cls) -> "OrionConfig":
        load_dotenv()
        config_file_name = os.getenv("CONFIG_FILE")
        return cls(
            host_vm_file=os.getenv("HOST_VM_FILE"),
            host_input_dir=os.getenv("HOST_INPUT_DIR"),
            vm_working_dir=os.getenv("VM_WORKING_DIR"),
            vm_user=os.getenv("VM_USER"),
            vm_password=os.getenv("VM_PASSWORD"),
            config_file_name=config_file_name,
            config_path=PROJECT_ROOT / "config" / config_file_name,
            results_dir=PROJECT_ROOT.parent / "results",
            env_name=os.getenv("ENV_NAME"),
            resume_mode=(os.getenv("RESUME_MODE") or "").lower() == "true",
            resume_output_dir=os.getenv("RESUME_OUTPUT_DIR"),
        )


# ---------------------------------------------------------------------------
# Agent config loading
# ---------------------------------------------------------------------------

def load_agent_config_from_yaml(
    config_path: str | Path,
    *,
    default_model_name: str = DEFAULT_MODEL_NAME,
    default_cost_limit: float = DEFAULT_PER_INSTANCE_COST_LIMIT,
) -> AgentConfig:
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    agent_config_data = config_data.get("agent", {})

    if "model" not in agent_config_data:
        from sweagent.agent.models import GenericAPIModelConfig
        agent_config_data["model"] = GenericAPIModelConfig(
            name=default_model_name,
            per_instance_cost_limit=default_cost_limit,
            total_cost_limit=0.0,
        )

    if "type" not in agent_config_data:
        agent_config_data["type"] = "orion"

    from sweagent.agent.agents import (
        DefaultAgentConfig, OrionSWEAgentConfig, RetryAgentConfig, ShellAgentConfig,
    )

    agent_type = agent_config_data.get("type", "local")
    try:
        if agent_type == "local":
            cfg = OrionSWEAgentConfig(**agent_config_data)
            cfg.type = "local"
        elif agent_type == "orion":
            from sweagent.agent.orionagents import OrionAgentConfig
            cfg = OrionAgentConfig(**agent_config_data)
        elif agent_type == "shell":
            cfg = ShellAgentConfig(**agent_config_data)
        elif agent_type == "retry":
            cfg = RetryAgentConfig(**agent_config_data)
        else:
            cfg = DefaultAgentConfig(**agent_config_data)
        return cfg
    except ValidationError as e:
        print(f"Error validating agent config: {e}")
        print(f"Config data: {agent_config_data}")
        raise


# ---------------------------------------------------------------------------
# Per-problem infrastructure
# ---------------------------------------------------------------------------

def build_desktop_env(
    config: OrionConfig,
    *,
    screen_size: Tuple[int, int] = (1350, 900),
    headless: bool = False,
) -> DesktopEnv:
    return DesktopEnv(
        provider_name="vmware",
        path_to_vm=config.host_vm_file,
        snapshot_name="init_state",
        action_space="computer_13",
        cache_dir=str(config.results_dir / "desktop_cache"),
        screen_size=screen_size,
        headless=headless,
        require_a11y_tree=True,
        require_terminal=True,
        os_type="Ubuntu",
    )


def build_deployment(
    config: OrionConfig,
    *,
    port: int = 4000,
    timeout_s: int = 120,
) -> VMwareDeployment:
    vmware_config = VMwareDeploymentConfig(
        vm_path=config.host_vm_file,
        vm_user=config.vm_user,
        vm_password=config.vm_password,
        port=port,
        working_directory=config.vm_working_dir,
        timeout=timeout_s,
    )
    return VMwareDeployment(vmware_config)


def build_vm_env(
    config: OrionConfig,
    *,
    problem_name: str,
    source_code: str,
    deployment: Optional[VMwareDeployment] = None,
) -> VMEnv:
    """Construct (but do not start) a VMEnv for one problem.

    Pass an existing `deployment` to reuse it; otherwise a new one is built.
    Caller is responsible for `env.start()`.
    """
    if deployment is None:
        deployment = build_deployment(config)
    return VMEnv(
        deployment=deployment,
        post_startup_commands=[],
        local_dev_path=f"{config.vm_working_dir}/{problem_name}",
        source_code=source_code,
        vm_working_dir=config.vm_working_dir,
    )


def reset_desktop_for_problem(
    desktop_env: DesktopEnv,
    config: OrionConfig,
    problem_name: str,
) -> None:
    """Reset the desktop env and launch the napari server inside the VM."""
    task_config = {
        "id": problem_name,
        "instruction": f"Complete the task for problem: {problem_name}",
        "config": [
            {
                "type": "launch",
                "parameters": {
                    "command": [
                        "/bin/bash", "-c",
                        f". /home/user/miniforge3/etc/profile.d/conda.sh && "
                        f"conda activate {config.env_name} && "
                        f"cd /home/user/server/napari_server && "
                        f"bash launch_napari_loop.sh",
                    ],
                },
            }
        ],
    }
    desktop_env.reset(task_config=task_config)


def build_problem_statement(
    env: VMEnv,
    config: OrionConfig,
    problem_name: str,
    *,
    problem_filename: str = "ProblemStatement.md",
):
    vm_problem_file_path = f"{config.vm_working_dir}/{problem_name}/{problem_filename}"
    return problem_statement_from_simplified_input(
        type="remote_file",
        input=vm_problem_file_path,
        env=env,
    )


def build_agent(agent_config: AgentConfig, *,
                max_trajectory_length: Optional[int] = None):
    """Return ``(agent, desktop_agent | None)`` from a loaded AgentConfig.

    ``max_trajectory_length`` overrides the desktop_agent's value if given;
    otherwise the YAML config's value is used. (The QuPath tutorial caps it.)
    """
    agent = get_agent_from_config(agent_config)
    desktop_agent = None
    if hasattr(agent_config, "desktop_agent"):
        from sweagent.operator.mm_agents.agent import PromptAgent
        d = agent_config.desktop_agent
        kwargs = dict(
            platform=d.platform,
            model=d.model,
            max_tokens=d.max_tokens,
            top_p=d.top_p,
            temperature=d.temperature,
            action_space=d.action_space,
            observation_type=d.observation_type,
            max_trajectory_length=(
                max_trajectory_length if max_trajectory_length is not None
                else d.max_trajectory_length
            ),
            a11y_tree_max_tokens=d.a11y_tree_max_tokens,
        )
        if hasattr(d, "max_steps"):
            kwargs["max_steps"] = d.max_steps
        desktop_agent = PromptAgent(**kwargs)
    return agent, desktop_agent


# ---------------------------------------------------------------------------
# Agent run with timeout
# ---------------------------------------------------------------------------

def run_agent_with_timeout(
    agent,
    *,
    problem_statement,
    env: VMEnv,
    desktop_env: Optional[DesktopEnv],
    desktop_agent,
    output_dir: str,
    local_dev_path: str,
    human_instruction: Optional[str] = None,
    timeout_seconds: int = DEFAULT_AGENT_TIMEOUT,
) -> Any:
    """Run the agent under a SIGALRM timeout.

    On timeout, closes ``env`` and ``desktop_env`` and returns ``None``.
    Otherwise returns whatever ``agent.run`` returned.
    """
    kwargs = dict(
        problem_statement=problem_statement,
        env=env,
        desktop_env=desktop_env,
        desktop_agent=desktop_agent,
        output_dir=output_dir,
        local_dev_path=local_dev_path,
    )
    if human_instruction is not None:
        kwargs["human_instruction"] = human_instruction

    @timeout(timeout_seconds)
    def _go():
        return agent.run(**kwargs)

    try:
        return _go()
    except TimeoutError:
        print(f"Agent run timed out after {timeout_seconds} seconds")
        try:
            env.close()
        except Exception:
            pass
        if desktop_env is not None:
            try:
                desktop_env.close()
            except Exception:
                pass
        return None
