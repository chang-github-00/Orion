"""LabBench QA evaluation, built on run_orion.

Iterates over every question in the chosen LabBench split (``dbqa`` /
``litqa2`` / ``figqa``), routes the question through the agent, parses
the agent's answer letter, and scores it via ``LabBenchBenchmark.evaluate``.

For figqa, the question's figure is materialized as JPEG and copied into
the VM working dir alongside the problem statement.

Required environment variables (in addition to OrionConfig's):
    BENCHMARK         "dbqa", "litqa2", or "figqa"
    SCREEN_WIDTH      e.g. "1200"
    SCREEN_HEIGHT     e.g. "800"
"""

import json
import os
import re
import time

from PIL import Image

from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.benchmarks.labbench_benchmark import LabBenchBenchmark
from sweagent.utils.log import get_logger

from sweagent.run.run_orion import (
    OrionConfig,
    build_agent,
    build_deployment,
    build_desktop_env,
    build_vm_env,
    clean_vm_working_directory,
    copy_problem_to_vm,
    load_agent_config_from_yaml,
)


VALID_SPLITS = ("dbqa", "litqa2", "figqa")
LABBENCH_DEFAULT_MODEL = "claude-sonnet-4-5-20250929"
CHOICE_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def _resolve_output_dir(config: OrionConfig, benchmark_split: str, logger) -> str:
    if config.resume_mode and config.resume_output_dir:
        os.makedirs(config.resume_output_dir, exist_ok=True)
        logger.info(f"Resuming from directory: {config.resume_output_dir}")
        return config.resume_output_dir

    os.makedirs(config.results_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config.results_dir, f"labbench_{benchmark_split}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Created output directory: {output_dir}")
    return output_dir


def _load_existing_problems(results_file: str, logger) -> set:
    if not os.path.exists(results_file):
        return set()
    logger.info(f"Loading existing evaluation results from: {results_file}")
    seen: set = set()
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                seen.add(json.loads(line)["problem_id"])
    logger.info(f"Found {len(seen)} already evaluated problems: {seen}")
    return seen


def _parse_answer(agent_output) -> tuple[str, str, int]:
    """Extract (full_answer_text, choice_letter, choice_index) from agent output."""
    summary = agent_output.summary
    last_action = agent_output.trajectory[-1]["action"]
    predicted_answer = f"{summary} {last_action}"

    match = re.search(r"The answer is ([A-E])", predicted_answer)
    choice = match.group(1) if match else "N/A"
    return predicted_answer, choice, CHOICE_TO_INDEX.get(choice, -1)


def _stage_figure(problem_data: dict, output_dir_problem: str,
                  config: OrionConfig, problem_name: str, logger) -> None:
    """For figqa: persist the figure as figure.jpg and copy it into the VM."""
    if "figure" not in problem_data:
        return
    figure_data = problem_data["figure"]
    if figure_data is None:
        return

    logger.info("Copying figure data to VM working directory")

    figure_path = os.path.join(output_dir_problem, "figure.jpg")
    if hasattr(figure_data, "save"):
        figure_data.save(figure_path)
    elif isinstance(figure_data, Image.Image):
        figure_data.save(figure_path)
    else:
        logger.warning(f"Unexpected figure_data format: {type(figure_data)}")

    logger.info(f"Saved figure to {figure_path}")

    copy_problem_to_vm(
        config.host_vm_file, config.vm_user, config.vm_password,
        figure_path, f"{config.vm_working_dir}/{problem_name}/figure.jpg",
        "figure.jpg",
    )


def _log_summary(results: dict, logger) -> None:
    total = len(results)
    correct = sum(1 for r in results.values() if r.get("is_correct", False))
    accuracy = correct / total if total else 0.0

    subset_stats: dict = {}
    for r in results.values():
        s = r.get("subset", "unknown")
        bucket = subset_stats.setdefault(s, {"correct": 0, "total": 0})
        bucket["total"] += 1
        if r.get("is_correct", False):
            bucket["correct"] += 1
    for s, b in subset_stats.items():
        b["accuracy"] = b["correct"] / b["total"] if b["total"] else 0.0

    logger.info(f"Overall Accuracy: {accuracy:.3f} ({correct}/{total})")
    logger.info("\nAccuracy by subset:")
    for s, b in subset_stats.items():
        logger.info(f"  {s}: {b['accuracy']:.3f} ({b['correct']}/{b['total']})")
    logger.info(f"Evaluation completed! Overall accuracy: {accuracy:.3f}")


def main():
    config = OrionConfig.from_env()

    benchmark_split = os.getenv("BENCHMARK")
    if benchmark_split not in VALID_SPLITS:
        raise ValueError(f"BENCHMARK must be one of {VALID_SPLITS}, got: {benchmark_split!r}")

    screen_width = int(os.getenv("SCREEN_WIDTH"))
    screen_height = int(os.getenv("SCREEN_HEIGHT"))

    logger = get_logger("orion-agent.labbench", emoji="👾")

    benchmark = LabBenchBenchmark(split=benchmark_split)
    problems = benchmark.load_problems()
    logger.info(f"Loaded {len(problems)} problems from LabBench {benchmark_split} subset")

    output_dir = _resolve_output_dir(config, benchmark_split, logger)
    results_file = os.path.join(output_dir, "evaluation_results.jsonl")
    existing_evaluated = (
        _load_existing_problems(results_file, logger) if config.resume_mode else set()
    )

    agent_config = load_agent_config_from_yaml(
        config.config_path, default_model_name=LABBENCH_DEFAULT_MODEL,
    )

    results: dict = {}
    desktop_env = None

    for problem_id, problem_data in problems.items():
        print(f"\n=================== Problem {problem_id} / {len(problems)} ===================\n")

        if problem_id in existing_evaluated:
            logger.info(f"Problem {problem_id} already evaluated, skipping.")
            continue

        problem_name = f"problem_{problem_id}"

        if desktop_env is not None:
            desktop_env.close()
        desktop_env = build_desktop_env(config, screen_size=(screen_width, screen_height))
        print("Desktop environment initialized")
        deployment = build_deployment(config)
        print("VMware deployment initialized")

        clean_vm_working_directory(
            config.host_vm_file, config.vm_user, config.vm_password,
            config.vm_working_dir,
        )

        env = build_vm_env(
            config, problem_name=problem_name, source_code=None, deployment=deployment,
        )
        env.start()

        # LabBench's desktop reset uses an empty launch (no napari).
        desktop_env.reset(task_config={
            "id": problem_name,
            "instruction": f"Complete the task for problem: {problem_name}",
            "config": [
                {
                    "type": "launch",
                    "parameters": {
                        "command": ["/bin/bash", "-c", "echo 'No command provided'"],
                    },
                }
            ],
        })
        logger.info(f"Desktop environment reset for problem: {problem_name}")

        desktop_env.provider.set_guest_resolution(
            config.host_vm_file, screen_width, screen_height,
            config.vm_user, config.vm_password,
        )
        logger.info(f"VM resolution set to {screen_width}x{screen_height}")

        problem_statement = TextProblemStatement(
            text=benchmark.get_problem_statement(problem_data),
        )
        agent, desktop_agent = build_agent(agent_config)

        output_dir_problem = os.path.join(output_dir, problem_name)
        os.makedirs(output_dir_problem, exist_ok=True)

        if benchmark_split == "figqa":
            _stage_figure(problem_data, output_dir_problem, config, problem_name, logger)

        agent_output = agent.run(
            problem_statement=problem_statement,
            env=env,
            desktop_env=desktop_env,
            desktop_agent=desktop_agent,
            output_dir=output_dir_problem,
            local_dev_path=f"{config.vm_working_dir}/{problem_name}",
        )
        env.close()

        predicted_answer, choice, choice_index = _parse_answer(agent_output)
        problem_data["answer"] = predicted_answer
        problem_data["answer_index"] = choice_index

        evaluation = benchmark.evaluate(problem_id, problem_data)
        is_correct = evaluation.get("passed", False)
        score = evaluation.get("score", 0.0)

        results[problem_id] = {
            "problem_id": problem_id,
            "is_correct": is_correct,
            "original_id": problem_data.get("original_id", ""),
            "subset": problem_data.get("subtask", "unknown"),
            "question": problem_data["question"],
            "choices": problem_data["choices"],
            "correct_answer": problem_data["correct_answer"],
            "correct_index": problem_data["correct_index"],
            "predicted_answer": predicted_answer,
            "predicted_choice": choice,
            "predicted_index": choice_index,
            "score": score,
            "agent_output_summary": predicted_answer,
            "evaluation_details": evaluation.get("details", {}),
        }

        logger.info(f"Problem {problem_id} completed:")
        logger.info(f"  Question: {problem_data['question'][:100]}...")
        logger.info(f"  Predicted: {choice} - {predicted_answer}")
        logger.info(f"  Correct: {is_correct}")
        logger.info(f"  Score: {score}")

        logger.info(f"✓ Problem {problem_id} completed - {'CORRECT' if is_correct else 'INCORRECT'}")

        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(results[problem_id]) + "\n")

    logger.info("\nProcessing completed! Calculating accuracy...")
    _log_summary(results, logger)


if __name__ == "__main__":
    main()
