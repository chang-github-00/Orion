"""CellProfiler train/test run, built on run_orion.

Two ``CELLPROFILER_MODE`` values cover what used to be split across
separate train/test entrypoints. The two modes differ in:

  * Source directory env var (HOST_TRAINING_DIR vs HOST_TESTING_DIR)
  * Problem ordering (curriculum vs test fixtures)
  * Desktop-env lifecycle:
      - train: a fresh DesktopEnv per problem; reset launches napari
      - test:  one shared DesktopEnv; reset uses an empty evaluator config

Required environment variables:
    CELLPROFILER_MODE   "train" or "test"
    CONFIG_FILE         Agent YAML config under ``Orion/config/``
    HOST_TRAINING_DIR   (train mode) Root dir of training problems
    HOST_TESTING_DIR    (test mode)  Root dir of testing problems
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
    load_agent_config_from_yaml,
    reset_desktop_for_problem,
    run_agent_with_timeout,
)


CELLPROFILER_DEFAULT_MODEL = "claude-sonnet-4-5-20250929"
CELLPROFILER_SCREEN_SIZE = (1200, 800)


# Lower numbers run earlier. Names match the leaf problem-dir name (lowercased).
TRAIN_PROBLEM_ORDER = {
    "examplecolocalization": 0,
    "examplepercentpositive": 1,
    "tutorialtranslocation": 2,
    "tutorial3dfish": 3,
    "tutorialbeginnersegmentation": 4,
    "tutorial3dnoisenuclei": 5,
    "tutorial3dmonolayer": 6,
    "tutorialunmix": 7,
    "exampletrackobjects": 8,
    "examplewoundhealing": 9,
    "examplecometassay": 10,
    "exampleimagingflowcytometryobjectsingrid": 11,
}

TEST_PROBLEM_ORDER = {
    "examplefly": 0,
    "examplehuman": 1,
    "examplespeckles": 2,
    "examplevitraimages": 3,
    "exampleyeastcolonies": 4,
    "exampleyeastpatches": 5,
    "challengecheckmarker": 6,
    "challengecolocalization": 7,
    "challengefungalsegmentation": 8,
    "challengemorphology": 9,
    "challengemultinucleisegmentation": 10,
    "challengespecklecounting": 11,
    "challengetwostainingcounting": 12,
    "challengeveinsegmentation": 13,
}


def _sort_key(order_map: dict[str, int]):
    def key(path: str):
        name = os.path.basename(os.path.normpath(path)).lower()
        return (order_map.get(name, 1000), name)
    return key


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


def _load_existing_problems(results_file: str) -> set[str]:
    if not os.path.exists(results_file):
        return set()
    print(f"Loading existing evaluation results from: {results_file}")
    seen: set[str] = set()
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                seen.add(json.loads(line)["problem_name"])
    print(f"Found {len(seen)} already evaluated problems: {seen}")
    return seen


def _reset_desktop_for_test(desktop_env, problem_name: str) -> None:
    """Test-mode desktop reset: empty config + infeasible evaluator (no napari)."""
    desktop_env.reset(task_config={
        "id": problem_name,
        "instruction": f"Complete the task for problem: {problem_name}",
        "config": [],
        "evaluator": {"func": "infeasible", "result": {}, "expected": {}},
    })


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


def main():
    mode = (os.getenv("CELLPROFILER_MODE") or "").lower()
    if mode not in ("train", "test"):
        raise ValueError(
            f"CELLPROFILER_MODE must be 'train' or 'test', got: {mode!r}"
        )

    config = OrionConfig.from_env()

    if mode == "train":
        problems_root = os.getenv("HOST_TRAINING_DIR")
        order_map = TRAIN_PROBLEM_ORDER
    else:
        problems_root = os.getenv("HOST_TESTING_DIR")
        order_map = TEST_PROBLEM_ORDER

    output_dir = _resolve_output_dir(config)
    results_file = os.path.join(output_dir, "evaluation_results.jsonl")

    existing_evaluated = (
        _load_existing_problems(results_file) if config.resume_mode else set()
    )

    overall = {
        "run_timestamp": (
            os.path.basename(output_dir) if config.resume_mode else time.strftime("%Y%m%d-%H%M%S")
        ),
        "total_problems": 0,
        "successful_problems": 0,
        "problems": [],
    }

    agent_config = load_agent_config_from_yaml(
        config.config_path,
        default_model_name=CELLPROFILER_DEFAULT_MODEL,
    )

    problem_dirs = sorted(
        glob.glob(os.path.join(problems_root, "*/")),
        key=_sort_key(order_map),
    )

    # Test mode shares one DesktopEnv + Deployment across problems.
    # Train mode rebuilds them per problem.
    shared_desktop_env = None
    shared_deployment = None
    if mode == "test":
        shared_desktop_env = build_desktop_env(config, screen_size=CELLPROFILER_SCREEN_SIZE)
        shared_deployment = build_deployment(config)
        print("Desktop environment + VMware deployment initialized (shared)")

    for problem_dir in problem_dirs:
        problem_name = os.path.basename(os.path.normpath(problem_dir))

        if not os.path.exists(os.path.join(problem_dir, "ProblemStatement.md")):
            continue
        if problem_name in existing_evaluated:
            print(f"Problem {problem_name} already evaluated, skipping.")
            continue

        if mode == "train":
            desktop_env = build_desktop_env(config, screen_size=CELLPROFILER_SCREEN_SIZE)
            print("Desktop environment initialized")
            deployment = None
        else:
            desktop_env = shared_desktop_env
            deployment = shared_deployment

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
            source_code=problem_dir,
            deployment=deployment,
        )
        env.start()

        if mode == "train":
            reset_desktop_for_problem(desktop_env, config, problem_name)
        else:
            _reset_desktop_for_test(desktop_env, problem_name)
        print(f"Desktop environment reset for problem: {problem_name}")
        print(f"Start Processing Problem: {problem_name}\n" + "-" * 48)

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
        )

        problem_result = {
            "problem_name": problem_name,
            "attempts": [],
            "highest_score": -100.0,
            "success": False,
            "total_attempts": 0,
        }
        _summarize_attempts(agent, result, problem_result)

        overall["total_problems"] += 1
        if problem_result["success"]:
            overall["successful_problems"] += 1
        overall["problems"].append(problem_result)

        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(problem_result) + "\n")

        print(
            f"Problem {problem_name} completed. "
            f"Score: {problem_result['highest_score']}, Success: {problem_result['success']}"
        )

        env.close()
        if mode == "train":
            desktop_env.close()

    if mode == "test" and shared_desktop_env is not None:
        shared_desktop_env.close()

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


if __name__ == "__main__":
    main()
