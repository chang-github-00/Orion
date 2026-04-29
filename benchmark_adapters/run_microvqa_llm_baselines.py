#!/usr/bin/env python3
"""
MicroVQA LLM Baseline Evaluation Script

Run evaluation of MicroVQA benchmark on various LLMs:
- GPT-5 (Azure OpenAI)
- Claude 4.5 (Anthropic)
- Gemini 3 Pro (Google)

Usage:
    # Run all models
    python run_microvqa_llm_baselines.py --model all

    # Run specific model
    python run_microvqa_llm_baselines.py --model gpt-5
    python run_microvqa_llm_baselines.py --model claude-sonnet-4-5-20250929
    python run_microvqa_llm_baselines.py --model gemini-3-pro-preview

    # Run with limited problems (for testing)
    python run_microvqa_llm_baselines.py --model gpt-5 --max-problems 5

    # Run with custom output directory
    python run_microvqa_llm_baselines.py --model all --output-dir ./results/microvqa

Required Environment Variables:
    - AZURE_OPENAI_API_KEY_EUS2: For GPT-5 models
    - ANTHROPIC_API_KEY: For Claude models
    - GOOGLE_API_KEY: For Gemini models
"""

import os
import io
import re
import sys
import json
import base64
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

import numpy as np
import pandas as pd
from PIL import Image
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import the adapter
sys.path.insert(0, str(Path(__file__).parent))
from adapters.microvqa_adapter import MicroVQAAdapter, MICROVQA_FIXED_IDS
from use_llm import api_rates, AzureConfig, BedrockConfig, REASONING_MODELS

# Prompt template based on the original eval.py
PROMPT_TEMPLATE = """\
The following is a multiple choice question (with answers) about microscopy images.
Think step by step and then output the answer in the format of "The answer is (X)" at the end.

{question}

Options:
{choices}
"""

# Regex pattern to extract answers (based on original eval.py)
REGEX_PATTERN = r"answer is \*?\*?\(?([0-9A-Ea-e])\)?\*?\*?"

# Supported models
SUPPORTED_MODELS = {
    # GPT-5 family (Azure OpenAI)
    "gpt-5": {"provider": "azure", "model_id": "gpt-5"},
    "gpt-5-mini": {"provider": "azure", "model_id": "gpt-5-mini"},
    "gpt-5.1": {"provider": "azure", "model_id": "gpt-5.1"},
    "gpt-5.2": {"provider": "azure", "model_id": "gpt-5.2"},

    # Claude 4.5 family (Anthropic)
    "claude-sonnet-4-5-20250929": {"provider": "anthropic", "model_id": "claude-sonnet-4-5-20250929"},
    "claude-haiku-4-5-20251001": {"provider": "anthropic", "model_id": "claude-haiku-4-5-20251001"},
    "claude-opus-4-5-20251101": {"provider": "anthropic", "model_id": "claude-opus-4-5-20251101"},

    # Gemini 3 family (Google)
    "gemini-3-pro-preview": {"provider": "google", "model_id": "gemini-3-pro-preview"},
    "gemini-3-flash-preview": {"provider": "google", "model_id": "gemini-3-flash-preview"},
    "gemini-2.5-pro": {"provider": "google", "model_id": "gemini-2.5-pro"},
    "gemini-2.5-flash": {"provider": "google", "model_id": "gemini-2.5-flash"},
}


class LLMClient:
    """Unified LLM client supporting multiple providers."""

    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 8192):
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} not supported. Choose from: {list(SUPPORTED_MODELS.keys())}")

        self.model_name = model_name
        self.model_config = SUPPORTED_MODELS[model_name]
        self.provider = self.model_config["provider"]
        self.model_id = self.model_config["model_id"]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = None
        self._init_client()

    def _init_client(self):
        """Initialize the appropriate client based on provider."""
        if self.provider == "azure":
            self._init_azure_client()
        elif self.provider == "anthropic":
            self._init_anthropic_client()
        elif self.provider == "google":
            self._init_google_client()

    def _init_azure_client(self):
        """Initialize Azure OpenAI client."""
        from openai import AzureOpenAI

        api_key, base_url, api_version = AzureConfig.get_credentials(self.model_id)
        if not api_key:
            raise ValueError("AZURE_OPENAI_API_KEY_EUS2 or AZURE_OPENAI_API_KEY_SC not set")

        self.client = AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=base_url
        )

    def _init_anthropic_client(self):
        """Initialize Anthropic client."""
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self.client = anthropic.Anthropic(api_key=api_key)

    def _init_google_client(self):
        """Initialize Google Gemini client using litellm."""
        import litellm

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")

        # Set API key for litellm
        os.environ["GEMINI_API_KEY"] = api_key

        # Map model names to litellm format (gemini/model-name)
        # use supported models
        self.litellm_model = f"gemini/{self.model_id}"
        self.client = litellm  # Store litellm module as client

    def _resize_image_if_needed(self, image: Image.Image, max_bytes: int = 4 * 1024 * 1024) -> Image.Image:
        """
        Resize image if it exceeds the maximum byte size.

        Args:
            image: PIL Image to resize
            max_bytes: Maximum size in bytes (default 4MB, under Claude's 5MB limit)

        Returns:
            Resized PIL Image
        """
        # First check current size
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        current_size = buffer.tell()

        if current_size <= max_bytes:
            return image

        # Need to resize - calculate scale factor
        scale_factor = (max_bytes / current_size) ** 0.5 * 0.9  # 0.9 for safety margin

        new_width = int(image.width * scale_factor)
        new_height = int(image.height * scale_factor)

        # Ensure minimum dimensions
        new_width = max(new_width, 100)
        new_height = max(new_height, 100)

        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # If still too large, try JPEG with quality reduction
        buffer = io.BytesIO()
        resized.save(buffer, format="PNG")
        if buffer.tell() > max_bytes:
            # Convert to RGB if necessary for JPEG
            if resized.mode in ('RGBA', 'LA', 'P'):
                resized = resized.convert('RGB')

        return resized

    def _encode_image_base64(self, image: Image.Image, max_bytes: int = 4 * 1024 * 1024) -> str:
        """Encode PIL Image to base64, resizing if necessary."""
        image = self._resize_image_if_needed(image, max_bytes)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def call(self, prompt: str, images: List[Image.Image] = None, seed: int = 0) -> Tuple[str, float]:
        """
        Call the LLM with the given prompt and images.

        Returns:
            Tuple of (response_text, cost)
        """
        if self.provider == "azure":
            return self._call_azure(prompt, images, seed)
        elif self.provider == "anthropic":
            return self._call_anthropic(prompt, images)
        elif self.provider == "google":
            return self._call_google(prompt, images)

    def _call_azure(self, prompt: str, images: List[Image.Image], seed: int) -> Tuple[str, float]:
        """Call Azure OpenAI API."""
        messages = []
        content = []

        # Add images first
        if images:
            for img in images:
                img_b64 = self._encode_image_base64(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}",
                        "detail": "high"
                    }
                })

        # Add text prompt
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})

        # Prepare API call parameters
        params = {
            "model": self.model_id,
            "messages": messages,
        }

        # GPT-5 and reasoning models use max_completion_tokens instead of max_tokens
        is_new_model = any(self.model_id.startswith(prefix) for prefix in REASONING_MODELS)
        if is_new_model:
            params["max_completion_tokens"] = self.max_tokens
        else:
            params["max_tokens"] = self.max_tokens
            params["temperature"] = self.temperature
            params["seed"] = seed

        response = self.client.chat.completions.create(**params)

        # Calculate cost
        usage = response.usage
        rates = api_rates.get(self.model_id, {"prompt": 0.002, "completion": 0.008})
        cost = (usage.prompt_tokens * rates["prompt"] + usage.completion_tokens * rates["completion"]) / 1000

        return response.choices[0].message.content, cost

    def _call_anthropic(self, prompt: str, images: List[Image.Image]) -> Tuple[str, float]:
        """Call Anthropic Claude API."""
        content = []

        # Add images first
        if images:
            for img in images:
                img_b64 = self._encode_image_base64(img)
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    }
                })

        # Add text prompt
        content.append({"type": "text", "text": prompt})

        response = self.client.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": content}]
        )

        # Calculate cost
        usage = response.usage
        rates = api_rates.get(self.model_id, {"prompt": 0.003, "completion": 0.015})
        cost = (usage.input_tokens * rates["prompt"] + usage.output_tokens * rates["completion"]) / 1000

        return response.content[0].text, cost

    def _call_google(self, prompt: str, images: List[Image.Image]) -> Tuple[str, float]:
        """Call Google Gemini API using litellm."""
        import litellm

        # Build message content with images and text
        content = []

        # Add images as base64
        if images:
            for img in images:
                img_b64 = self._encode_image_base64(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}"
                    }
                })

        # Add text prompt
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        response = litellm.completion(
            model=self.litellm_model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # Extract response text
        response_text = response.choices[0].message.content

        # Calculate cost from usage
        usage = response.usage
        rates = api_rates.get(self.model_id, {"prompt": 0.00125, "completion": 0.01})
        prompt_tokens = getattr(usage, 'prompt_tokens', 0)
        completion_tokens = getattr(usage, 'completion_tokens', 0)
        cost = (prompt_tokens * rates["prompt"] + completion_tokens * rates["completion"]) / 1000

        return response_text, cost


def format_question_prompt(question: str, choices: List[str]) -> str:
    """Format a single question with choices into a prompt."""
    choices_str = ""
    for i, choice in enumerate(choices):
        choices_str += f" ({i+1}): {choice}\n"

    return PROMPT_TEMPLATE.format(question=question, choices=choices_str)


def extract_answer(response: str) -> int:
    """
    Extract answer from response.

    Returns:
        0-indexed answer index, or -1 if not found
    """
    # Try numeric pattern first (1-5)
    match = re.search(REGEX_PATTERN, response, re.IGNORECASE)
    if match:
        answer = match.group(1)
        if answer.isdigit():
            return int(answer) - 1  # Convert to 0-indexed
        else:
            # Letter answer (A-E)
            return ord(answer.upper()) - ord('A')

    # Try letter patterns
    letter_patterns = [
        r"[Tt]he answer is\s*\(?([A-Ea-e])\)?",
        r"[Aa]nswer:\s*\(?([A-Ea-e])\)?",
        r"[Ff]inal\s+answer[:\s]+\(?([A-Ea-e])\)?",
    ]

    for pattern in letter_patterns:
        match = re.search(pattern, response)
        if match:
            return ord(match.group(1).upper()) - ord('A')

    return -1


def run_evaluation(
    model_name: str,
    adapter: MicroVQAAdapter,
    max_problems: int = None,
    num_threads: int = 8,
    seed: int = 0,
    output_dir: Path = None
) -> pd.DataFrame:
    """
    Run evaluation on MicroVQA benchmark.

    Args:
        model_name: Name of the model to use
        adapter: MicroVQA adapter instance
        max_problems: Maximum number of problems to evaluate (None for all)
        num_threads: Number of parallel threads
        seed: Random seed for reproducibility
        output_dir: Directory to save results

    Returns:
        DataFrame with evaluation results
    """
    logger.info(f"Starting evaluation with model: {model_name}")

    # Initialize LLM client
    client = LLMClient(model_name, temperature=0.0)

    # Load problems
    problems = adapter.load_problems()
    problem_ids = list(problems.keys())

    if max_problems:
        problem_ids = problem_ids[:max_problems]

    logger.info(f"Evaluating {len(problem_ids)} problems")

    # Prepare batch data
    results = []
    total_cost = 0.0

    def process_problem(problem_id: str) -> Dict[str, Any]:
        """Process a single problem."""
        problem = problems[problem_id]
        questions = problem["questions"]
        images = problem["images"]

        problem_results = {
            "problem_id": problem_id,
            "key_question": problem.get("key_question", ""),
            "key_image": problem.get("key_image", ""),
            "questions": [],
            "total_cost": 0.0,
        }

        # Process each valid question
        for q_idx, q_data in enumerate(questions):
            if q_data["question"] is None:
                continue

            q_num = q_idx + 1
            question = q_data["question"]
            choices = q_data["choices"]
            correct_index = q_data["correct_index"]

            # Format prompt
            prompt = format_question_prompt(question, choices)

            try:
                # Call LLM
                response, cost = client.call(prompt, images, seed)

                # Extract answer
                pred_index = extract_answer(response)
                is_correct = pred_index == correct_index

                problem_results["questions"].append({
                    "question_num": q_num,
                    "question": question,
                    "choices": choices,
                    "prompt": prompt,
                    "response": response,
                    "pred_index": pred_index,
                    "correct_index": correct_index,
                    "is_correct": is_correct,
                    "cost": cost,
                })
                problem_results["total_cost"] += cost

            except Exception as e:
                logger.error(f"Error processing {problem_id} Q{q_num}: {e}")
                problem_results["questions"].append({
                    "question_num": q_num,
                    "question": question,
                    "choices": choices,
                    "pred_index": -1,
                    "correct_index": correct_index,
                    "is_correct": False,
                    "error": str(e),
                    "cost": 0.0,
                })

        return problem_results

    # Process problems (with progress bar)
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(process_problem, pid): pid for pid in problem_ids}

        for future in tqdm(as_completed(futures), total=len(problem_ids), desc=f"Evaluating {model_name}"):
            try:
                result = future.result()
                results.append(result)
                total_cost += result["total_cost"]
            except Exception as e:
                pid = futures[future]
                logger.error(f"Failed to process {pid}: {e}")

    logger.info(f"Total cost: ${total_cost:.4f}")

    # Convert to DataFrame for analysis
    rows = []
    for result in results:
        for q_result in result["questions"]:
            rows.append({
                "problem_id": result["problem_id"],
                "key_question": result["key_question"],
                "key_image": result["key_image"],
                "question_num": q_result["question_num"],
                "question": q_result["question"],
                "response": q_result.get("response", ""),
                "pred_index": q_result["pred_index"],
                "correct_index": q_result["correct_index"],
                "is_correct": q_result["is_correct"],
                "cost": q_result["cost"],
            })

    df = pd.DataFrame(rows)

    # Calculate metrics
    if len(df) > 0:
        accuracy = df["is_correct"].mean()
        bad_responses = (df["pred_index"] == -1).mean()

        logger.info(f"\n{'='*50}")
        logger.info(f"Model: {model_name}")
        logger.info(f"Total Questions: {len(df)}")
        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"Bad Responses: {bad_responses:.2%}")
        logger.info(f"Total Cost: ${total_cost:.4f}")
        logger.info(f"{'='*50}\n")

    # Save results
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save detailed results
        df.to_csv(output_dir / f"{model_name}_{timestamp}_results.csv", index=False)

        # Save summary
        summary = {
            "model": model_name,
            "timestamp": timestamp,
            "total_problems": len(problem_ids),
            "total_questions": len(df),
            "accuracy": float(df["is_correct"].mean()) if len(df) > 0 else 0.0,
            "bad_responses_pct": float((df["pred_index"] == -1).mean()) if len(df) > 0 else 0.0,
            "total_cost": total_cost,
            "seed": seed,
        }

        with open(output_dir / f"{model_name}_{timestamp}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Results saved to {output_dir}")

    return df


def main():
    parser = argparse.ArgumentParser(description="Run MicroVQA LLM baseline evaluation")
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="gemini-3-pro-preview",
        help=f"Model to use. Options: {', '.join(list(SUPPORTED_MODELS.keys()) + ['all'])}"
    )
    parser.add_argument(
        "--max-problems", "-n",
        type=int,
        default=None,
        help="Maximum number of problems to evaluate (default: all)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./results/microvqa_llm_baselines",
        help="Output directory for results"
    )
    parser.add_argument(
        "--num-threads", "-t",
        type=int,
        default=8,
        help="Number of parallel threads (default: 8)"
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=0,
        help="Random seed (default: 0)"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available models and exit"
    )

    args = parser.parse_args()

    if args.list:
        print("\nAvailable models:")
        print("-" * 50)
        for name, config in SUPPORTED_MODELS.items():
            provider = config["provider"]
            print(f"  {name:<35} ({provider})")
        print()
        return

    output_dir = Path(args.output_dir)

    # Initialize adapter
    adapter = MicroVQAAdapter(results_dir=str(output_dir))

    # Determine models to run
    if args.model.lower() == "all":
        models = list(SUPPORTED_MODELS.keys())
    else:
        if args.model not in SUPPORTED_MODELS:
            print(f"Error: Unknown model '{args.model}'")
            print(f"Available models: {', '.join(SUPPORTED_MODELS.keys())}")
            sys.exit(1)
        models = [args.model]

    # Run evaluation for each model
    all_results = {}
    for model in models:
        try:
            logger.info(f"\n{'#'*60}")
            logger.info(f"Starting evaluation for: {model}")
            logger.info(f"{'#'*60}\n")

            df = run_evaluation(
                model_name=model,
                adapter=adapter,
                max_problems=args.max_problems,
                num_threads=args.num_threads,
                seed=args.seed,
                output_dir=output_dir
            )
            all_results[model] = df

        except Exception as e:
            logger.error(f"Failed to evaluate {model}: {e}")
            import traceback
            traceback.print_exc()

    # Print final summary
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        for model, df in all_results.items():
            if len(df) > 0:
                acc = df["is_correct"].mean()
                print(f"{model:<40} Accuracy: {acc:.3f}")
        print("=" * 60)


if __name__ == "__main__":
    main()
