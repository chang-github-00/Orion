#!/usr/bin/env python3
"""Resume an unfinished OrionAgent run from a previous trajectory file.

Usage:
    python -m sweagent.run.run_resume \
        --previous_run_dir /path/to/results/.../JUMPDiscovery_Bio_Refined_Human_Loop_attempt_17_1

The script:
1. Finds the .traj file in the given directory
2. Extracts the problem name from the directory name
3. Reconnects to the VM (no file copying — assumes the VM working directory
   from the previous run is still intact)
4. Resumes the agent from the saved trajectory
"""

import argparse
import functools
import glob
import json
import os
import signal
import sys
import time
import yaml
from pathlib import Path

# Apply patches before importing other sweagent modules
import sweagent.patches  # noqa: F401

from dotenv import load_dotenv

from sweagent.agent import get_agent_from_config
from sweagent.agent.problem_statement import problem_statement_from_simplified_input
from sweagent.environment.vmware import VMEnv
from sweagent.utils.log import get_logger

from sweagent.deployment.vmware import VMwareDeployment, VMwareDeploymentConfig
from sweagent.operator.desktop_env.desktop_env import DesktopEnv


logger = get_logger("resume-runner")


# ---------------------------------------------------------------------------
# Timeout utility (reused from the original run script)
# ---------------------------------------------------------------------------

class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Function execution timed out")


def timeout(seconds):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(seconds)
            try:
                result = func(*args, **kwargs)
            except _TimeoutError:
                print(f"Function {func.__name__} timed out after {seconds} seconds")
                raise
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            return result
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Config loader (reused from the original run script)
# ---------------------------------------------------------------------------

def load_agent_config_from_yaml(config_path: str):
    """Load agent configuration from a YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    agent_config_data = config_data.get("agent", {})

    if "model" not in agent_config_data:
        from sweagent.agent.models import GenericAPIModelConfig
        agent_config_data["model"] = GenericAPIModelConfig(
            name="claude-opus-4-6",#"claude-sonnet-4-5-20250929",#"claude-haiku-4-5-20251001",
            per_instance_cost_limit=100.0,
            total_cost_limit=0.0,
        )

    if "type" not in agent_config_data:
        agent_config_data["type"] = "orion"

    from pydantic import ValidationError
    try:
        from sweagent.agent.agents import (
            DefaultAgentConfig,
            OrionSWEAgentConfig,
            RetryAgentConfig,
            ShellAgentConfig,
        )

        agent_type = agent_config_data.get("type", "local")
        if agent_type == "local":
            return OrionSWEAgentConfig(**agent_config_data)
        elif agent_type == "orion":
            from sweagent.agent.orionagents import OrionAgentConfig
            return OrionAgentConfig(**agent_config_data)
        elif agent_type == "shell":
            return ShellAgentConfig(**agent_config_data)
        elif agent_type == "retry":
            return RetryAgentConfig(**agent_config_data)
        else:
            return DefaultAgentConfig(**agent_config_data)
    except ValidationError as e:
        print(f"Error validating agent config: {e}")
        raise


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Resume an unfinished OrionAgent run from a previous trajectory.",
    )
    parser.add_argument(
        "--previous_run_dir",
        type=str,
        required=True,
        help="Path to the directory of the previous run, e.g. "
             "results/.../JUMPDiscovery_Bio_Refined_Human_Loop_attempt_17_1",
    )
    parser.add_argument(
        "--timeout_seconds",
        type=int,
        default=72000,
        help="Maximum wall-clock time (seconds) for the resumed run (default: 7200 = 2 h).",
    )
    args = parser.parse_args()

    load_dotenv()

    previous_run_dir = os.path.abspath(args.previous_run_dir)
    if not os.path.isdir(previous_run_dir):
        sys.exit(f"Error: previous_run_dir does not exist: {previous_run_dir}")

    # ------------------------------------------------------------------
    # 1. Locate the .traj file
    # ------------------------------------------------------------------
    traj_files = glob.glob(os.path.join(previous_run_dir, "*.traj"))
    if not traj_files:
        sys.exit(f"Error: no .traj file found in {previous_run_dir}")
    if len(traj_files) > 1:
        # Pick the most recently modified one
        traj_files.sort(key=os.path.getmtime, reverse=True)
        print(f"Multiple .traj files found, using most recent: {traj_files[0]}")
    traj_path = traj_files[0]
    print(f"Trajectory file: {traj_path}")

    # Quick sanity check: is this run actually unfinished?
    with open(traj_path, "r") as f:
        traj_data = json.load(f)
    traj_info = traj_data.get("info", {})
    n_steps = len(traj_data.get("trajectory", []))
    prev_cost = traj_info.get("model_stats", {}).get("instance_cost", 0)
    print(f"Previous run: {n_steps} steps, cost ${prev_cost:.2f}")
    if traj_info.get("exit_status") is not None:
        print(f"WARNING: trajectory has exit_status={traj_info['exit_status']} — it may already be complete.")

    # ------------------------------------------------------------------
    # 2. Derive the problem name from the folder name
    # ------------------------------------------------------------------
    problem_name = os.path.basename(os.path.normpath(previous_run_dir))
    print(f"Problem name (from folder): {problem_name}")

    # ------------------------------------------------------------------
    # 3. Read environment configuration
    # ------------------------------------------------------------------
    project_root = Path(__file__).resolve().parent.parent.parent

    HOST_VM_FILE = os.getenv("HOST_VM_FILE", "/Users/machang/Documents/research-work/os-agent/OSWorld/vmware_vm_data/UbuntuBio/Ubuntu.vmx")
    VM_WORKING_DIR = os.getenv("VM_WORKING_DIR", "/home/user/Documents/WorkingDir")
    VM_USER = os.getenv("VM_USER", "user")
    VM_PASSWORD = os.getenv("VM_PASSWORD", "password")
    CONFIG_FILE = os.getenv("CONFIG_FILE", "vmware_cell_test.yaml")
    HOST_CONFIG_PATH = os.path.join(project_root, "config", CONFIG_FILE)
    HOST_RESULTS_DIR = os.path.join(project_root.parent, "results")
    ENV_NAME = os.getenv("ENV_NAME", "python39")

    REPO_URL = os.getenv("REPO_URL", "https://github.com/chang-github-00/JUMPDiscovery")

    # ------------------------------------------------------------------
    # 4. Initialize desktop environment (reconnect to existing VM)
    # ------------------------------------------------------------------
    print("Initializing desktop environment ...")
    desktop_env = DesktopEnv(
        provider_name="vmware",
        path_to_vm=HOST_VM_FILE,
        snapshot_name="init_state",
        action_space="computer_13",
        cache_dir=os.path.join(HOST_RESULTS_DIR, "desktop_cache"),
        screen_size=(1350, 900),
        headless=False,
        require_a11y_tree=True,
        require_terminal=True,
        os_type="Ubuntu",
    )
    print("Desktop environment initialized")

    # ------------------------------------------------------------------
    # 5. Initialize VMware deployment + SWE environment
    #    No file copying — the VM working directory from the previous run
    #    should still be intact.
    # ------------------------------------------------------------------
    vmware_config = VMwareDeploymentConfig(
        vm_path=HOST_VM_FILE,
        vm_user=VM_USER,
        vm_password=VM_PASSWORD,
        port=4000,
        working_directory=VM_WORKING_DIR,
        timeout=120,
    )
    deployment = VMwareDeployment(vmware_config)
    print("VMware deployment initialized")

    env = VMEnv(
        deployment=deployment,
        post_startup_commands=[],
        local_dev_path=f"{VM_WORKING_DIR}/{problem_name}",
        source_code="",  # no new source code to copy
        vm_working_dir=VM_WORKING_DIR,
    )
    env.start()

    # ------------------------------------------------------------------
    # 6. Reset desktop env (relaunches napari etc.)
    # ------------------------------------------------------------------
    desktop_task_config = {
        "id": problem_name,
        "instruction": f"Complete the task for problem: {problem_name}",
        "config": [
            {
                "type": "launch",
                "parameters": {
                    "command": [
                        "/bin/bash",
                        "-c",
                        f". /home/user/miniforge3/etc/profile.d/conda.sh && conda activate {ENV_NAME}",
                    ]
                },
            }
        ],
    }
    desktop_env.reset(task_config=desktop_task_config)
    print(f"Desktop environment reset for problem: {problem_name}")

    # ------------------------------------------------------------------
    # 7. Load agent config + create agent and desktop agent
    # ------------------------------------------------------------------
    agent_config = load_agent_config_from_yaml(HOST_CONFIG_PATH)
    agent = get_agent_from_config(agent_config)

    desktop_agent = None
    if hasattr(agent_config, "desktop_agent"):
        from sweagent.operator.mm_agents.agent import PromptAgent
        dc = agent_config.desktop_agent
        desktop_agent = PromptAgent(
            platform=dc.platform,
            model=dc.model,
            max_tokens=dc.max_tokens,
            top_p=dc.top_p,
            temperature=dc.temperature,
            action_space=dc.action_space,
            observation_type=dc.observation_type,
            max_trajectory_length=dc.max_trajectory_length,
            a11y_tree_max_tokens=dc.a11y_tree_max_tokens,
        )

    # ------------------------------------------------------------------
    # 8. Build problem statement (reads ProblemStatement.md from the VM)
    #    Set the ID to "<original_id>_continue" so the resumed trajectory
    #    is saved as e.g. e891b1_continue.traj alongside the original file.
    # ------------------------------------------------------------------
    original_problem_id = Path(traj_path).stem  # e.g. "e891b1"
    vm_problem_file_path = f"{VM_WORKING_DIR}/{problem_name}/ProblemStatement.md"
    problem_statement = problem_statement_from_simplified_input(
        type="remote_file",
        input=vm_problem_file_path,
        env=env,
    )
    problem_statement.id = f"{original_problem_id}_continue"
    print(f"Resumed trajectory will be saved as {original_problem_id}_continue.traj")

    # ------------------------------------------------------------------
    # 9. Resume the agent run
    # ------------------------------------------------------------------
    output_dir = previous_run_dir  # save trajectory back into the same folder

    print(f"\n{'=' * 60}")
    print(f"  RESUMING: {problem_name}")
    print(f"  From step: {n_steps}")
    print(f"  Trajectory: {traj_path}")
    print(f"  Output dir: {output_dir}")
    print(f"{'=' * 60}\n")

    @timeout(args.timeout_seconds)
    def run_agent_with_timeout():
        return agent.run(
            problem_statement=problem_statement,
            env=env,
            desktop_env=desktop_env,
            desktop_agent=desktop_agent,
            output_dir=output_dir,
            local_dev_path=f"{VM_WORKING_DIR}/{problem_name}",
            resume_trajectory_path=traj_path,
        )

    try:
        run_agent_with_timeout()
    except _TimeoutError:
        print(f"Agent run timed out after {args.timeout_seconds}s for problem: {problem_name}")
        print("Cleaning up ...")
        try:
            env.close()
        except Exception:
            pass
        try:
            desktop_env.close()
        except Exception:
            pass
        return

    # ------------------------------------------------------------------
    # 10. Post-run: GitHub submission (same as original script)
    # ------------------------------------------------------------------
    from sweagent.run.run_cocoageent_jump_discovery_human_in_the_loop import copy_file_from_vm

    copy_file_from_vm(
        HOST_VM_FILE, VM_USER, VM_PASSWORD,
        f"{VM_WORKING_DIR}/{problem_name}/Verified_Hypothesis.txt",
        os.path.join(output_dir, "Verified_Hypothesis.txt"),
        "Verified_Hypothesis.txt",
    )

    # Derive the attempt folder name for GitHub submission
    # e.g. "JUMPDiscovery_Bio_Refined_Human_Loop_attempt_17_1" -> "attempt_17_1"
    attempt_folder = None
    if "_attempt_" in problem_name:
        attempt_folder = "attempt_" + problem_name.split("_attempt_")[-1]

    agent.github_auto_submission(
        repo_url=REPO_URL,
        branch_name="main",
        attempt_folder=attempt_folder,
        personal_access_token=os.getenv("GITHUB_API_KEY", ""),
        gitignore_contents=[
            "*.tiff",
            "*.tif",
            "*.npy",
            "*.pkl",
            "*_overview.jpg",
            "*.parquet",
            "Interpretable_JUMP_Features/*",
            "JUMP_Similarity_Data/*",
        ],
    )

    env.close()
    desktop_env.close()
    print("Resume run completed successfully.")


if __name__ == "__main__":
    main()
