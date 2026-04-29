import getpass
import sys
import glob
from pathlib import Path
from typing import Self
import os
import shutil
import time
import yaml
import json
import subprocess

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

from sweagent.agent import AbstractAgent, AgentConfig, get_agent_from_config
from sweagent.agent.problem_statement import (
    EmptyProblemStatement,
    ProblemStatement,
    ProblemStatementConfig,
    problem_statement_from_simplified_input
)
from sweagent.environment.swe_env import EnvironmentConfig, SWEEnv
from sweagent.environment.vmware import VMEnv
from sweagent.run.common import AutoCorrectSuggestion as ACS
from sweagent.run.common import BasicCLI, ConfigHelper, save_predictions
from sweagent.run.hooks.abstract import CombinedRunHooks, RunHook
from sweagent.run.hooks.apply_patch import SaveApplyPatchHook
from sweagent.run.hooks.open_pr import OpenPRConfig, OpenPRHook
from sweagent.utils.config import load_environment_variables
from sweagent.utils.log import add_file_handler, get_logger

from sweagent.deployment.vmware import VMwareDeployment, VMwareDeploymentConfig


def clean_vm_working_directory(vm_path: str, vm_user: str, vm_password: str, target_dir: str) -> bool:
    """Clean a specific directory in the VM."""
    try:
        result = subprocess.run([
            "vmrun", "-T", "ws", "-gu", vm_user, "-gp", vm_password,
            "runProgramInGuest", vm_path,
            "/bin/bash", "-c", f"rm -rf {target_dir} && mkdir -p {target_dir}"
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            return True
        else:
            print(f"Warning: Failed to clean VM directory {target_dir}: {result.stderr}")
            return False
    except Exception as e:
        print(f"Error cleaning VM directory {target_dir}: {e}")
        return False

def copy_problem_to_vm(vm_path: str, vm_user: str, vm_password: str, 
                      local_problem_dir: str, vm_target_dir: str, problem_name: str) -> bool:
    """Copy a single problem from host to VM."""
    try:
        # Copy the specific problem directory
        result = subprocess.run([
            "vmrun", "-T", "ws", "-gu", vm_user, "-gp", vm_password,
            "copyFileFromHostToGuest", vm_path,
            local_problem_dir, vm_target_dir
        ], capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print(f"✓ Problem '{problem_name}' copied successfully to VM")
            return True
        else:
            print(f"⚠ Warning: Failed to copy problem '{problem_name}' to VM: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f"⚠ Warning: Timeout copying problem '{problem_name}' to VM")
        return False
    except Exception as e:
        print(f"⚠ Warning: Error copying problem '{problem_name}' to VM: {e}")
        return False

def load_agent_config_from_yaml(config_path: str) -> AgentConfig:
    """Load agent configuration from a YAML file following SWE-agent patterns."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config_data = yaml.safe_load(f)
    
    # Extract the agent configuration
    agent_config_data = config_data.get('agent', {})
    
    # Ensure required fields are present
    if 'model' not in agent_config_data:
        # Add a default model configuration if missing
        from sweagent.agent.models import GenericAPIModelConfig
        agent_config_data['model'] = GenericAPIModelConfig(
            name='claude-sonnet-4-20250514',
            per_instance_cost_limit=50.0,
            total_cost_limit=0.0
        )
    
    # Set default type if not present
    if 'type' not in agent_config_data:
        agent_config_data['type'] = 'local'
    
    # Convert to AgentConfig using proper validation
    from pydantic import ValidationError
    try:
        # Import the correct config type based on type field
        from sweagent.agent.agents import DefaultAgentConfig, ShellAgentConfig, RetryAgentConfig, OrionSWEAgentConfig
        
        agent_type = agent_config_data.get('type', 'local')
        if agent_type == 'local':
            agent_config = OrionSWEAgentConfig(**agent_config_data)
            agent_config.type = 'local'  # Ensure type is set correctly
        elif agent_type == 'shell':
            agent_config = ShellAgentConfig(**agent_config_data)
        elif agent_type == 'retry':
            agent_config = RetryAgentConfig(**agent_config_data)
        else:
            # Fall back to default
            agent_config = DefaultAgentConfig(**agent_config_data)
        
        return agent_config
    except ValidationError as e:
        print(f"Error validating agent config: {e}")
        print(f"Config data: {agent_config_data}")
        raise


def main():
    # Load environment variables from .env file in current working directory
    load_dotenv()
    
    resume_mode = os.getenv("RESUME_MODE", "false").lower() == "true"
    
    resume_mode = False  # Set to True to enable resume mode
    resume_output_dir = None  # Set the directory to resume from
    
    # Path configuration - using variables for better organization
    # Host paths
    HOST_VM_FILE = "/Users/machang/Documents/research-work/os-agent/OSWorld/vmware_vm_data/UbuntuBio/Ubuntu.vmx"
    HOST_RESULTS_DIR = "/Users/machang/Documents/research-work/CellMMAgent/results"
    HOST_CONFIG_PATH = "/Users/machang/Documents/research-work/CellMMAgent/SWE-agent/config/vmware_cell.yaml"
    HOST_TRAINING_DIR = "/Users/machang/Documents/research-work/CellMMAgent/Cellprofiler-Dataset/CellProfiler-Training"
    # VM paths
    VM_WORKING_DIR = "/home/user/Documents/WorkingDir"
    VM_USER = "user"
    VM_PASSWORD = "password"
    
    # VMware deployment configuration
    vmware_config = VMwareDeploymentConfig(
        vm_path=HOST_VM_FILE,
        vm_user=VM_USER,
        vm_password=VM_PASSWORD,
        port=4000,
        working_directory=VM_WORKING_DIR,
        timeout=60
    )
    deployment = VMwareDeployment(vmware_config)
    
    # We will copy problems individually per evaluation instead of all at once
    
    if resume_mode and resume_output_dir and os.path.exists(resume_output_dir):
        output_dir = resume_output_dir
        print(f"Resuming from existing output directory: {output_dir}")
    else:
        os.makedirs(HOST_RESULTS_DIR, exist_ok=True)
        
        # use time as the working directory name
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output_dir = os.path.join(HOST_RESULTS_DIR, timestamp)
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created new output directory: {output_dir}")
    
    # Results file path - same folder as trajectories
    results_file = os.path.join(output_dir, "evaluation_results.jsonl")
    
    # Load existing results if resuming
    existing_evaluated_problems = set()
    if resume_mode and os.path.exists(results_file):
        print(f"Loading existing evaluation results from: {results_file}")
        with open(results_file, 'r') as f:
            for line in f:
                if line.strip():
                    result = json.loads(line)
                    existing_evaluated_problems.add(result['problem_name'])
        print(f"Found {len(existing_evaluated_problems)} already evaluated problems: {existing_evaluated_problems}")
    
    # Track overall results across all problems
    timestamp = time.strftime("%Y%m%d-%H%M%S") if not resume_mode else os.path.basename(output_dir)
    overall_results = {
        "run_timestamp": timestamp,
        "total_problems": 0,
        "successful_problems": 0,
        "problems": []
    }

    # Load agent config from YAML file
    agent_config = load_agent_config_from_yaml(HOST_CONFIG_PATH)
    
    # Get the training problem directories from the local filesystem first
    # to know what problems exist, then we'll work with them in the VM
    all_train_dirs = glob.glob(os.path.join(HOST_TRAINING_DIR, "*/"))
    
    # sort the dirs to make the tutorials first and exadmples next
    all_train_dirs.sort(key=lambda x: (1 if "tutorial" in x.lower() else 0, x))
    

    for d in all_train_dirs:

        problem_name = os.path.basename(os.path.normpath(d))
        
        if not os.path.exists(os.path.join(d, "ProblemStatement.md")):
            continue

        # Skip if this problem has already been evaluated (has results in jsonl file)
        if resume_mode and problem_name in existing_evaluated_problems:
            print(f"Problem {problem_name} already evaluated, skipping.")
            continue
        
        # Working directory paths for this specific problem        
        # Clean the VM working directory for this problem (different from training dir)
        
        clean_vm_working_directory(HOST_VM_FILE, VM_USER, VM_PASSWORD, f"{VM_WORKING_DIR}/{problem_name}")

        clean_vm_working_directory(HOST_VM_FILE, VM_USER, VM_PASSWORD, f"{VM_WORKING_DIR}/tools") # Clean tools dir once, avoid issues with multiple copies

        # will copy when initializing the environment
        # Copy this specific problem to VM training directory
        # if not copy_problem_to_vm(HOST_VM_FILE, VM_USER, VM_PASSWORD, 
        #                          d, f"{VM_TRAINING_DIR}/{problem_name}", problem_name):
        #     print(f"Skipping problem {problem_name} due to copy failure")
        #     continue
        
        overall_results["total_problems"] += 1
        
        # Initialize problem result tracking
        problem_result = {
            "problem_name": problem_name,
            "attempts": [],
            "highest_score": -100.0,
            "success": False,
            "total_attempts": 0
        }
    
        env = VMEnv(deployment=deployment,
                    post_startup_commands = [],
                    local_dev_path=f"{VM_WORKING_DIR}/{problem_name}",
                    source_code=d,
                    vm_working_dir=VM_WORKING_DIR
        )

        env.start()
        
        
        print(f"Start Processing Problem: {problem_name}\n ------------------------------------------------")
        
        # The problem file is now in the VM, so we need to read it from there
        vm_problem_file_path = f"{VM_WORKING_DIR}/{problem_name}/ProblemStatement.md"

        problem_statement = problem_statement_from_simplified_input(
            type="remote_file",
            input=vm_problem_file_path,
            env=env
        )
        
        
        agent = get_agent_from_config(agent_config)
        
        output_dir_problem = os.path.join(output_dir, problem_name)
        os.makedirs(output_dir_problem, exist_ok=True)

        result = agent.run(
                problem_statement=problem_statement,
                env=env,
                output_dir=output_dir_problem,
                local_dev_path=Path(f"{VM_WORKING_DIR}/{problem_name}"),
            )
        
        # Extract results and save to jsonl
        if hasattr(result, 'trajectory') and result.trajectory:
            problem_result["total_attempts"] = len(result.trajectory) if isinstance(result.trajectory, list) else 1
        
        # Check if agent has retry loop with reviews for scoring
        if hasattr(agent, '_rloop') and hasattr(agent._rloop, 'reviews'):
            for i, review in enumerate(agent._rloop.reviews):
                attempt_info = {
                    "attempt": i + 1,
                    "reviewer_score": float(review.accept) if hasattr(review, 'accept') else 0.0,
                    "unit_test_passed": False  # Default, will be updated if test info available
                }
                
                # Check if there's test result info in the submission
                if i < len(agent._rloop._submissions):
                    submission = agent._rloop._submissions[i]
                    if hasattr(submission, 'additional_info') and submission.additional_info:
                        # Check if unit tests passed based on additional info
                        if "pass" in submission.additional_info.lower() and "fail" not in submission.additional_info.lower():
                            attempt_info["unit_test_passed"] = True
                
                problem_result["attempts"].append(attempt_info)
                
                # Update highest score
                if attempt_info["reviewer_score"] > problem_result["highest_score"]:
                    problem_result["highest_score"] = attempt_info["reviewer_score"]
                
                # Check if this attempt is successful (all tests passed)
                if attempt_info["unit_test_passed"]:
                    problem_result["success"] = True
        
        # If no retry loop info, create basic entry
        if not problem_result["attempts"]:
            problem_result["attempts"].append({
                "attempt": 1,
                "reviewer_score": 0.0,
                "unit_test_passed": False
            })
        
        # Update overall success counter
        if problem_result["success"]:
            overall_results["successful_problems"] += 1
        
        # Add to overall results
        
        problem_result["summary"] = getattr(result, 'summary', '')
        
        overall_results["problems"].append(problem_result)
    
        
        # Save individual result to jsonl file
        with open(results_file, 'a') as f:
            f.write(json.dumps(problem_result) + '\n')
        
        print(f"Problem {problem_name} completed. Score: {problem_result['highest_score']}, Success: {problem_result['success']}")
        
        
        env.close()
    
    # Save final summary
    summary_file = os.path.join(output_dir, "evaluation_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(overall_results, f, indent=2)
    
    print(f"\n=== EVALUATION COMPLETE ===")
    print(f"Total problems: {overall_results['total_problems']}")
    print(f"Successful problems: {overall_results['successful_problems']}")
    print(f"Success rate: {overall_results['successful_problems']/overall_results['total_problems']*100:.1f}%" if overall_results['total_problems'] > 0 else "No problems processed")
    print(f"Results saved to: {results_file}")
    print(f"Summary saved to: {summary_file}")

if __name__ == "__main__":
    main()