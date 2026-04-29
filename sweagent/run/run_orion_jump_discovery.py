"""JUMP Discovery run, built on run_orion.

Single-problem, multi-attempt loop. Each attempt:
  1. Cleans the entire VM working directory.
  2. Stages the problem dir (HOST_INPUT_DIR) plus the cached JUMPDiscovery
     assets onto the VM.
  3. Resets the desktop env and launches napari.
  4. Runs the agent with a SIGALRM timeout.
  5. Pulls Verified_Hypothesis.txt back to the host.
  6. Pushes the attempt folder to GitHub via agent.github_auto_submission.

Required environment variables (in addition to OrionConfig's):
    HOST_INPUT_DIR   The single JUMP problem directory (also used as VMEnv
                     source_code). Its basename names the attempt folders.
    MAXIMUM_RUNS     Number of attempts to run (resume continues past the
                     highest existing attempt id).
    REPO_URL         GitHub repo to push each attempt folder to.
    GITHUB_API_KEY   Personal access token for the push (optional but
                     required in practice for github_auto_submission).
    RESUME_MODE      Must be "true"; non-resume mode is not supported.
"""

import os
import time

from sweagent.run.run_orion import (
    OrionConfig,
    build_agent,
    build_desktop_env,
    build_deployment,
    build_problem_statement,
    build_vm_env,
    clean_vm_working_directory,
    copy_file_from_vm,
    copy_file_on_vm,
    load_agent_config_from_yaml,
    reset_desktop_for_problem,
    run_agent_with_timeout,
)


JUMP_DISCOVERY_DEFAULT_MODEL = "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
JUMP_DISCOVERY_TIMEOUT_SECONDS = 7200  # 2 hours per attempt

# Files that should never be pushed to the GitHub attempt folder.
GITHUB_GITIGNORE = [
    "*.tiff",
    "*.tif",
    "*.npy",
    "*.pkl",
    "*_overview.jpg",
    "*.parquet",
    "Interpretable_JUMP_Features/*",
    "JUMP_Similarity_Data/*",
]


def _next_attempt_id(resume_output_dir: str, problem_base_name: str) -> int:
    """Find the highest existing attempt id under resume_output_dir, return next."""
    if not os.path.exists(resume_output_dir):
        os.makedirs(resume_output_dir, exist_ok=True)
        return 0

    existing = []
    prefix = f"{problem_base_name}_attempt_"
    for item in os.listdir(resume_output_dir):
        if not os.path.isdir(os.path.join(resume_output_dir, item)):
            continue
        if not item.startswith(prefix):
            continue
        try:
            existing.append(int(item[len(prefix):]))
        except ValueError:
            continue

    if existing:
        print(f"Found existing attempts: {sorted(existing)}")
        nxt = max(existing) + 1
        print(f"Starting from attempt {nxt}")
        return nxt

    print("No previous attempts found, starting from attempt 0")
    return 0


def main():
    config = OrionConfig.from_env()

    if not (config.resume_mode and config.resume_output_dir):
        raise NotImplementedError(
            "Non-resume mode is not implemented. "
            "Set RESUME_MODE=true and RESUME_OUTPUT_DIR."
        )

    maximum_runs = int(os.getenv("MAXIMUM_RUNS"))
    repo_url = os.getenv("REPO_URL")

    output_dir = config.resume_output_dir
    print(f"Resuming from existing output directory: {output_dir}")

    problem_base_name = os.path.basename(os.path.normpath(config.host_input_dir))
    start_attempt_id = _next_attempt_id(output_dir, problem_base_name)

    agent_config = load_agent_config_from_yaml(
        config.config_path,
        default_model_name=JUMP_DISCOVERY_DEFAULT_MODEL,
    )

    for attempt_id in range(start_attempt_id, maximum_runs):
        print(f"\n{'=' * 19} Attempt {attempt_id + 1} / {maximum_runs} {'=' * 19}\n")

        problem_name = f"{problem_base_name}_attempt_{attempt_id}"

        desktop_env = build_desktop_env(config)
        print("Desktop environment initialized")
        deployment = build_deployment(config)
        print("VMware deployment initialized")

        # Clean the entire working dir — attempts may share file names.
        clean_vm_working_directory(
            config.host_vm_file, config.vm_user, config.vm_password,
            config.vm_working_dir,
        )

        env = build_vm_env(
            config,
            problem_name=problem_name,
            source_code=config.host_input_dir,
            deployment=deployment,
        )
        env.start()

        # Cache the large shared JUMPDiscovery assets onto the VM.
        copy_file_on_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/../JUMPDiscovery/*",
            f"{config.vm_working_dir}/{problem_name}",
        )

        reset_desktop_for_problem(desktop_env, config, problem_name)
        print(f"Desktop environment reset for problem: {problem_name}")
        print(
            f"Start Processing Problem: {problem_name}  "
            f"Attempt: {attempt_id} " + "-" * 48
        )

        problem_statement = build_problem_statement(env, config, problem_name)
        agent, desktop_agent = build_agent(agent_config)

        output_dir_problem = os.path.join(output_dir, problem_name)
        os.makedirs(output_dir_problem, exist_ok=True)

        result = run_agent_with_timeout(
            agent,
            problem_statement=problem_statement,
            env=env,
            desktop_env=desktop_env,
            desktop_agent=desktop_agent,
            output_dir=output_dir_problem,
            local_dev_path=f"{config.vm_working_dir}/{problem_name}",
            timeout_seconds=JUMP_DISCOVERY_TIMEOUT_SECONDS,
        )

        # run_agent_with_timeout returns None on timeout (and has already
        # closed env/desktop_env). Skip post-run actions in that case.
        if result is None:
            print(
                f"Agent run timed out after {JUMP_DISCOVERY_TIMEOUT_SECONDS}s "
                f"for problem: {problem_name}. Moving to next attempt."
            )
            continue

        copy_file_from_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/{problem_name}/Verified_Hypothesis.txt",
            os.path.join(output_dir_problem, "Verified_Hypothesis.txt"),
            "Verified_Hypothesis.txt",
        )
        copy_file_from_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/{problem_name}/Verified_Hypothesis.txt",
            os.path.join(config.host_input_dir, "Verified_Hypothesis.txt"),
            "Verified_Hypothesis.txt",
        )

        agent.github_auto_submission(
            repo_url=repo_url,
            branch_name="main",
            attempt_folder=f"attempt_{attempt_id}",
            personal_access_token=os.getenv("GITHUB_API_KEY", ""),
            gitignore_contents=GITHUB_GITIGNORE,
        )

        env.close()
        desktop_env.close()


if __name__ == "__main__":
    main()
