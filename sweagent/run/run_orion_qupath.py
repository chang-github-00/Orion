"""QuPath tutorial training + pathology segmentation, built on run_orion.

Two modes selected via ``QUPATH_MODE``:

  tutorial      Single-problem flow against ``HOST_TRAINING_DIR``. Builds
                one VMEnv with the training dir as source_code, caches
                tutorial_slides onto the VM, and caps the desktop agent's
                max_trajectory_length at 5.

  segmentation  Multi-problem flow over ``HOST_TESTING_DIR/*/``. Auto-detects
                ki67_proliferation_index vs metastasis_segmentation from
                the testing dir name (handles ki67, metastasis_prediction,
                and metastasis_staging — staging falls under metastasis).
                Copies shared ProblemStatement/unit_test/reference into
                each problem dir; for metastasis, additionally hydrates from
                the metastasis_prediction_cache. Pulls per-problem
                ``<image_id>_results.txt`` and ``<image_id>_mask.png`` back
                from the VM and writes results to ``evaluation_results.jsonl``
                only on success (matching legacy behavior).

Required environment variables:
    QUPATH_MODE         "tutorial" or "segmentation"
    CONFIG_FILE         Agent YAML config under ``Orion/config/``
    HOST_TRAINING_DIR   (tutorial only)
    HOST_TESTING_DIR    (segmentation only)
    HOST_VM_FILE, VM_WORKING_DIR, VM_USER, VM_PASSWORD, ENV_NAME
                        Consumed by OrionConfig.from_env()
    RESUME_MODE         "true" to resume into RESUME_OUTPUT_DIR; otherwise
                        a fresh timestamped dir under ``results/`` is created.
"""

import glob
import json
import os
import time

from sweagent.run.run_orion import (
    OrionConfig,
    build_agent,
    build_deployment,
    build_desktop_env,
    build_problem_statement,
    build_vm_env,
    clean_vm_working_directory,
    copy_file_from_vm,
    copy_file_on_vm,
    copy_problem_to_vm,
    load_agent_config_from_yaml,
)


QUPATH_DEFAULT_MODEL = "claude-sonnet-4-5-20250929"
QUPATH_SCREEN_SIZE = (1200, 800)
TUTORIAL_PROBLEM_NAME = "Tutorial"
TUTORIAL_MAX_TRAJECTORY_LENGTH = 5

# Pathology segmentation problem ordering (lower = earlier).
PATHOLOGY_TEST_ORDER = {
    "test_027": 1,
    "test_075": 10000,
    "test_001": 10000,
}


def _empty_evaluator_task_config(problem_name: str) -> dict:
    """Desktop reset config used by both QuPath modes (no napari launch)."""
    return {
        "id": problem_name,
        "instruction": f"Complete the task for problem: {problem_name}",
        "config": [],
        "evaluator": {"func": "infeasible", "result": {}, "expected": {}},
    }


def _resolve_output_dir(config: OrionConfig) -> str:
    if config.resume_mode and config.resume_output_dir:
        os.makedirs(config.resume_output_dir, exist_ok=True)
        print(f"Resuming from existing output directory: {config.resume_output_dir}")
        return config.resume_output_dir

    os.makedirs(config.results_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = os.path.join(config.results_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created new output directory: {output_dir}")
    return output_dir


def _load_existing_problems(results_file: str) -> set:
    if not os.path.exists(results_file):
        return set()
    print(f"Loading existing evaluation results from: {results_file}")
    seen: set = set()
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                seen.add(json.loads(line)["problem_name"])
    print(f"Found {len(seen)} already evaluated problems: {seen}")
    return seen


def _summarize_attempts(agent, result, problem_result: dict) -> None:
    """Pull reviewer scores / pass status off the agent's retry loop."""
    if hasattr(result, "trajectory") and result.trajectory:
        problem_result["total_attempts"] = (
            len(result.trajectory) if isinstance(result.trajectory, list) else 1
        )
    rloop = getattr(agent, "_rloop", None)
    if rloop is not None and hasattr(rloop, "reviews"):
        for i, review in enumerate(rloop.reviews):
            attempt = {
                "attempt": i + 1,
                "reviewer_score": float(review.accept) if hasattr(review, "accept") else 0.0,
                "unit_test_passed": False,
            }
            if i < len(rloop._submissions):
                info = getattr(rloop._submissions[i], "additional_info", "") or ""
                lo = info.lower()
                if "pass" in lo and "fail" not in lo:
                    attempt["unit_test_passed"] = True
            problem_result["attempts"].append(attempt)
            if attempt["reviewer_score"] > problem_result["highest_score"]:
                problem_result["highest_score"] = attempt["reviewer_score"]
            if attempt["unit_test_passed"]:
                problem_result["success"] = True
    if not problem_result["attempts"]:
        problem_result["attempts"].append(
            {"attempt": 1, "reviewer_score": 0.0, "unit_test_passed": False}
        )
    problem_result["summary"] = getattr(result, "summary", "") if result else ""


def _detect_task(host_testing_dir: str) -> str:
    name = host_testing_dir.lower()
    if "ki67" in name:
        return "ki67_proliferation_index"
    if "metastasis" in name:
        return "metastasis_segmentation"
    return "unknown_task"


def _pathology_sort_key(path: str):
    name = os.path.basename(os.path.normpath(path)).lower()
    return (PATHOLOGY_TEST_ORDER.get(name, 1000), name)


def run_tutorial(config: OrionConfig, output_dir: str) -> None:
    host_training_dir = os.getenv("HOST_TRAINING_DIR")

    desktop_env = build_desktop_env(config, screen_size=QUPATH_SCREEN_SIZE)
    print("Desktop environment initialized")
    deployment = build_deployment(config)
    print("VMware deployment initialized")

    agent_config = load_agent_config_from_yaml(
        config.config_path, default_model_name=QUPATH_DEFAULT_MODEL,
    )

    problem_name = TUTORIAL_PROBLEM_NAME

    clean_vm_working_directory(
        config.host_vm_file, config.vm_user, config.vm_password,
        f"{config.vm_working_dir}/{problem_name}",
    )
    clean_vm_working_directory(
        config.host_vm_file, config.vm_user, config.vm_password,
        f"{config.vm_working_dir}/tools",
    )

    env = build_vm_env(
        config,
        problem_name=problem_name,
        source_code=host_training_dir,
        deployment=deployment,
    )
    env.start()

    # Cache the large tutorial_slides directory into the per-problem dir.
    copy_file_on_vm(
        config.host_vm_file, config.vm_user, config.vm_password,
        f"{config.vm_working_dir}/tutorial_slides",
        f"{config.vm_working_dir}/{problem_name}/",
    )

    desktop_env.reset(task_config=_empty_evaluator_task_config(problem_name))
    print(f"Desktop environment reset for problem: {problem_name}")
    print(f"Start Processing Problem: {problem_name}\n " + "-" * 48)

    problem_statement = build_problem_statement(env, config, problem_name)
    agent, desktop_agent = build_agent(
        agent_config, max_trajectory_length=TUTORIAL_MAX_TRAJECTORY_LENGTH,
    )

    output_dir_problem = os.path.join(output_dir, problem_name)
    os.makedirs(output_dir_problem, exist_ok=True)

    agent.run(
        problem_statement=problem_statement,
        env=env,
        desktop_env=desktop_env,
        desktop_agent=desktop_agent,
        output_dir=output_dir_problem,
        local_dev_path=f"{config.vm_working_dir}/{problem_name}",
    )

    env.close()
    desktop_env.close()


def run_segmentation(config: OrionConfig, output_dir: str) -> None:
    host_testing_dir = os.getenv("HOST_TESTING_DIR")
    task = _detect_task(host_testing_dir)
    print(f"Detected segmentation task: {task}")

    desktop_env = build_desktop_env(config, screen_size=QUPATH_SCREEN_SIZE)
    print("Desktop environment initialized")
    deployment = build_deployment(config)
    print("VMware deployment initialized")

    agent_config = load_agent_config_from_yaml(
        config.config_path, default_model_name=QUPATH_DEFAULT_MODEL,
    )

    results_file = os.path.join(output_dir, "evaluation_results.jsonl")
    existing_evaluated = (
        _load_existing_problems(results_file) if config.resume_mode else set()
    )

    overall = {
        "run_timestamp": (
            os.path.basename(output_dir) if config.resume_mode
            else time.strftime("%Y%m%d-%H%M%S")
        ),
        "total_problems": 0,
        "successful_problems": 0,
        "problems": [],
    }

    test_dirs = sorted(
        glob.glob(os.path.join(host_testing_dir, "*/")),
        key=_pathology_sort_key,
    )

    for problem_dir in test_dirs:
        problem_name = os.path.basename(os.path.normpath(problem_dir))

        if "ground_truth" in problem_name.lower() or "reference" in problem_name.lower():
            print(f"Skipping ground truth directory: {problem_name}")
            continue
        if problem_name in existing_evaluated:
            print(f"Problem {problem_name} already evaluated, skipping.")
            continue

        clean_vm_working_directory(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/{problem_name}",
        )
        clean_vm_working_directory(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/tools",
        )

        overall["total_problems"] += 1
        problem_result = {
            "problem_name": problem_name,
            "attempts": [],
            "highest_score": -100.0,
            "success": False,
            "total_attempts": 0,
        }

        # ki67: VMEnv copies the per-problem dir as source_code.
        # metastasis (incl. staging): files are too large to recopy; data is
        # hydrated from a separate prediction cache below.
        source_code = None if task == "metastasis_segmentation" else problem_dir

        env = build_vm_env(
            config, problem_name=problem_name, source_code=source_code,
            deployment=deployment,
        )
        env.start()

        if task == "metastasis_segmentation":
            copy_file_on_vm(
                config.host_vm_file, config.vm_user, config.vm_password,
                f"{config.vm_working_dir}/../metastasis_prediction_cache/{problem_name}/*",
                f"{config.vm_working_dir}/{problem_name}",
            )

        # Shared task definition lives at HOST_TESTING_DIR root and is copied
        # into every per-problem dir.
        copy_problem_to_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{host_testing_dir}/ProblemStatement.md",
            f"{config.vm_working_dir}/{problem_name}/ProblemStatement.md",
            "ProblemStatement.md",
        )
        copy_problem_to_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{host_testing_dir}/unit_test.py",
            f"{config.vm_working_dir}/{problem_name}/unit_test.py",
            "unit_test.py",
        )
        copy_problem_to_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{host_testing_dir}/reference",
            f"{config.vm_working_dir}/{problem_name}/reference",
            "reference",
        )

        desktop_env.reset(task_config=_empty_evaluator_task_config(problem_name))
        print(f"Desktop environment reset for problem: {problem_name}")
        print(f"Start Processing Problem: {problem_name}\n " + "-" * 48)

        problem_statement = build_problem_statement(env, config, problem_name)
        agent, desktop_agent = build_agent(agent_config)

        output_dir_problem = os.path.join(output_dir, problem_name)
        os.makedirs(output_dir_problem, exist_ok=True)

        result = agent.run(
            problem_statement=problem_statement,
            env=env,
            desktop_env=desktop_env,
            desktop_agent=desktop_agent,
            output_dir=output_dir_problem,
            local_dev_path=f"{config.vm_working_dir}/{problem_name}",
        )

        # Identify image prefix from the per-problem dir, then pull back the
        # agent's results.txt and mask.png for that image.
        image_paths = (
            glob.glob(os.path.join(problem_dir, "*.jpg"))
            + glob.glob(os.path.join(problem_dir, "*.tif"))
        )
        image_id = os.path.basename(image_paths[0]).split(".")[0]

        copy_file_from_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/{problem_name}/{image_id}_results.txt",
            os.path.join(output_dir_problem, f"{image_id}_results.txt"),
            f"{problem_name}/{image_id}_results.txt",
        )
        copy_file_from_vm(
            config.host_vm_file, config.vm_user, config.vm_password,
            f"{config.vm_working_dir}/{problem_name}/{image_id}_mask.png",
            os.path.join(output_dir_problem, f"{image_id}_mask.png"),
            f"{problem_name}/{image_id}_mask.png",
        )

        _summarize_attempts(agent, result, problem_result)

        if problem_result["success"]:
            overall["successful_problems"] += 1
        overall["problems"].append(problem_result)

        # Legacy behavior: only persist successful runs to jsonl.
        if problem_result["success"]:
            with open(results_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(problem_result) + "\n")
            print(
                f"Problem {problem_name} completed. "
                f"Score: {problem_result['highest_score']}, "
                f"Success: {problem_result['success']}"
            )

        env.close()

    # Note: legacy script intentionally does NOT close desktop_env at the end.

    summary_file = os.path.join(output_dir, "evaluation_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    print("\n=== EVALUATION COMPLETE ===")
    print(f"Total problems: {overall['total_problems']}")
    print(f"Successful problems: {overall['successful_problems']}")
    if overall["total_problems"] > 0:
        rate = overall["successful_problems"] / overall["total_problems"] * 100
        print(f"Success rate: {rate:.1f}%")
    else:
        print("No problems processed")
    print(f"Results saved to: {results_file}")
    print(f"Summary saved to: {summary_file}")


def main():
    mode = (os.getenv("QUPATH_MODE") or "").lower()
    if mode not in ("tutorial", "segmentation"):
        raise ValueError(
            f"QUPATH_MODE must be 'tutorial' or 'segmentation', got: {mode!r}"
        )

    config = OrionConfig.from_env()
    output_dir = _resolve_output_dir(config)

    if mode == "tutorial":
        run_tutorial(config, output_dir)
    else:
        run_segmentation(config, output_dir)


if __name__ == "__main__":
    main()
