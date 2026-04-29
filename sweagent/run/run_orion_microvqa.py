"""MicroVQA evaluation, built on run_orion.

Iterates over every MicroVQA problem in the chosen split, stages the
problem's image(s) into the VM working dir, runs the agent against the
question text, then parses four answer letters from the trajectory and
scores them via ``MicroVQABenchmark.evaluate``.

Required environment variables (in addition to OrionConfig's):
    BENCHMARK         MicroVQA split (e.g. "test")
    SCREEN_WIDTH      e.g. "1200"
    SCREEN_HEIGHT     e.g. "800"
"""

import json
import os
import re
import time

from PIL import Image

from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.benchmarks.microvqa_benchmark import MicroVQABenchmark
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
    reset_desktop_for_problem,
)


MICROVQA_DEFAULT_MODEL = "claude-sonnet-4-5-20250929"
CHOICE_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
NUM_QUESTIONS = 4


def _resolve_output_dir(config: OrionConfig, split: str, logger) -> str:
    if config.resume_mode and config.resume_output_dir:
        os.makedirs(config.resume_output_dir, exist_ok=True)
        logger.info(f"Resuming from directory: {config.resume_output_dir}")
        return config.resume_output_dir

    os.makedirs(config.results_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config.results_dir, f"microvqa_{split}_{timestamp}")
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


def _save_image(img, path: str, logger) -> bool:
    if hasattr(img, "save") or isinstance(img, Image.Image):
        img.save(path)
        return True
    logger.warning(f"Unexpected image format: {type(img)}")
    return False


def _stage_images(problem_data: dict, output_dir_problem: str,
                  config: OrionConfig, problem_name: str, logger) -> None:
    """Materialize problem image(s) as JPEG and copy them into the VM working dir."""
    if "image" not in problem_data or problem_data["image"] is None:
        return
    image_data = problem_data["image"]
    logger.info("Copying image data to VM working directory")

    if isinstance(image_data, list):
        for i, img in enumerate(image_data):
            if img is None:
                continue
            image_path = os.path.join(output_dir_problem, f"image_{i}.jpg")
            if not _save_image(img, image_path, logger):
                continue
            logger.info(f"Saved image {i} to {image_path}")
            copy_problem_to_vm(
                config.host_vm_file, config.vm_user, config.vm_password,
                image_path,
                f"{config.vm_working_dir}/{problem_name}/image_{i}.jpg",
                f"image_{i}.jpg",
            )
    else:
        image_path = os.path.join(output_dir_problem, "image.jpg")
        _save_image(image_data, image_path, logger)
        if os.path.exists(image_path):
            logger.info(f"Saved image to {image_path}")
            copy_problem_to_vm(
                config.host_vm_file, config.vm_user, config.vm_password,
                image_path, f"{config.vm_working_dir}/{problem_name}/image.jpg",
                "image.jpg",
            )


def _parse_answers(agent_output) -> tuple[dict, dict]:
    """Pull "Question N answer: X: text" lines out of the trajectory."""
    last_action = agent_output.trajectory[-1]["action"]
    answers: dict = {}
    indices: dict = {}
    for i in range(1, NUM_QUESTIONS + 1):
        m = re.search(rf"Question {i} answer: ([A-E]): ([^\n]*)", last_action, re.IGNORECASE)
        if m:
            letter = m.group(1).upper()
            answers[i] = m.group(2).strip()
            indices[i] = CHOICE_TO_INDEX.get(letter, -1)
        else:
            answers[i] = "N/A"
            indices[i] = -1
    return answers, indices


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

    split = os.getenv("BENCHMARK")
    screen_width = int(os.getenv("SCREEN_WIDTH"))
    screen_height = int(os.getenv("SCREEN_HEIGHT"))

    logger = get_logger("orion-agent.microvqa", emoji="👾")

    benchmark = MicroVQABenchmark(split=split)
    problems = benchmark.load_problems()
    logger.info(f"Loaded {len(problems)} problems from MicroVQA {split} split")

    output_dir = _resolve_output_dir(config, split, logger)
    results_file = os.path.join(output_dir, "evaluation_results.jsonl")
    existing_evaluated = (
        _load_existing_problems(results_file, logger) if config.resume_mode else set()
    )

    agent_config = load_agent_config_from_yaml(
        config.config_path, default_model_name=MICROVQA_DEFAULT_MODEL,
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
        # MicroVQA hardcodes the DesktopEnv screen_size; SCREEN_WIDTH/HEIGHT
        # are only used for set_guest_resolution below.
        desktop_env = build_desktop_env(config, screen_size=(1350, 900))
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

        # MicroVQA: launch napari for image inspection.
        reset_desktop_for_problem(desktop_env, config, problem_name)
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

        _stage_images(problem_data, output_dir_problem, config, problem_name, logger)

        agent_output = agent.run(
            problem_statement=problem_statement,
            env=env,
            desktop_env=desktop_env,
            desktop_agent=desktop_agent,
            output_dir=output_dir_problem,
            local_dev_path=f"{config.vm_working_dir}/{problem_name}",
        )
        env.close()

        answers, indices = _parse_answers(agent_output)
        problem_data["answers"] = answers
        problem_data["answer_indices"] = indices

        evaluation = benchmark.evaluate(problem_id, problem_data)
        is_correct = evaluation.get("passed", False)
        score = evaluation.get("score", 0.0)

        results[problem_id] = {
            "problem_id": problem_id,
            "score": score,
            "is_correct": is_correct,
            "original_idx": problem_data.get("original_idx", ""),
            "subset": "microvqa",
            "questions": problem_data["questions"],
            "predicted_answers": answers,
            "predicted_indices": indices,
            "agent_output_summary": agent_output.trajectory[-1]["action"],
            "evaluation_details": evaluation.get("details", {}),
            "num_valid_questions": problem_data.get("num_valid_questions", NUM_QUESTIONS),
        }

        logger.info(f"Problem {problem_id} completed:")
        logger.info(f"  Questions: {problem_data.get('num_valid_questions', NUM_QUESTIONS)} valid questions")
        logger.info(f"  Predicted answers: {answers}")
        logger.info(f"  Correct: {is_correct}")
        logger.info(f"  Score: {score}")

        logger.info(f"✓ Problem {problem_id} completed - {'CORRECT' if is_correct else 'INCORRECT'}")

        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(results[problem_id]) + "\n")

    logger.info("\nProcessing completed! Calculating accuracy...")
    _log_summary(results, logger)


if __name__ == "__main__":
    main()
