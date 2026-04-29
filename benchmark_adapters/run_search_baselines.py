#!/usr/bin/env python3
"""
LabBench Search Baseline Evaluation Script

Test GPT-5 and Claude Sonnet with web search tools on DbQA and LitQA2 benchmarks.

Usage:
    # Run all models on all benchmarks
    python run_search_baselines.py --model all --benchmark all

    # Run specific model on specific benchmark
    python run_search_baselines.py --model gpt-5 --benchmark dbqa
    python run_search_baselines.py --model claude-sonnet --benchmark litqa2

    # Test with limited problems
    python run_search_baselines.py --model gpt-5 --benchmark dbqa --max-problems 5

Required Environment Variables:
    - AZURE_OPENAI_API_KEY_EUS2: For GPT-5 models (Azure)
    - ANTHROPIC_API_KEY: For Claude models
"""

import os
import re
import sys
import json
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))
from adapters.labbench_adapter import LabBenchAdapter, DBQA_FIXED_IDS, LITQA2_FIXED_IDS
from use_llm import api_rates, AzureConfig, REASONING_MODELS

# Supported models with web search
SUPPORTED_MODELS = {
    "gpt-5": {"provider": "azure", "model_id": "gpt-5"},
    "claude-sonnet": {"provider": "anthropic", "model_id": "claude-sonnet-4-5-20250929"},
}

SUPPORTED_BENCHMARKS = ["dbqa", "litqa2"]


class SearchLLMClient:
    """LLM client with web search capabilities."""

    def __init__(self, model_name: str, max_tokens: int = 4096):
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} not supported. Choose from: {list(SUPPORTED_MODELS.keys())}")

        self.model_name = model_name
        self.model_config = SUPPORTED_MODELS[model_name]
        self.provider = self.model_config["provider"]
        self.model_id = self.model_config["model_id"]
        self.max_tokens = max_tokens
        self.client = None
        self._init_client()

    def _init_client(self):
        """Initialize the appropriate client based on provider."""
        if self.provider == "azure":
            self._init_azure_client()
        elif self.provider == "anthropic":
            self._init_anthropic_client()

    def _init_azure_client(self):
        """Initialize OpenAI client for deep research."""
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        # Use longer timeout for deep research (can take minutes)
        self.client = OpenAI(api_key=api_key, timeout=3600)

    def _init_anthropic_client(self):
        """Initialize Anthropic client."""
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self.client = anthropic.Anthropic(api_key=api_key)

    def call_with_search(self, question: str, choices: List[str], benchmark_type: str) -> Tuple[str, float]:
        """
        Call the LLM with web search enabled.

        Returns:
            Tuple of (response_text, cost)
        """
        if self.provider == "azure":
            return self._call_azure_with_search(question, choices, benchmark_type)
        elif self.provider == "anthropic":
            return self._call_anthropic_with_search(question, choices, benchmark_type)

    def _call_azure_with_search(self, question: str, choices: List[str], benchmark_type: str) -> Tuple[str, float]:
        """Call OpenAI with deep research using web search and code interpreter."""
        system_message = self._get_system_message(benchmark_type)
        user_message = self._format_user_message(question, choices)

        # Combine system and user message for responses API
        input_text = f"""{system_message}

{user_message}
"""

        response = self.client.responses.create(
            model=self.model_id,
            input=input_text,
            tools=[
                {"type": "web_search_preview"},
                {
                    "type": "code_interpreter",
                    "container": {"type": "auto"}
                },
            ],
            max_tool_calls=5,
        )

        # Extract text from response
        response_text = response.output_text if hasattr(response, 'output_text') else ""

        # Fallback: iterate through output if output_text not available
        if not response_text and hasattr(response, 'output'):
            for item in response.output:
                if hasattr(item, 'content'):
                    for content in item.content:
                        if hasattr(content, 'text'):
                            response_text += content.text

        # Calculate cost
        usage = response.usage if hasattr(response, 'usage') else None
        if usage:
            rates = api_rates.get(self.model_id, {"prompt": 0.02, "completion": 0.08})
            input_tokens = getattr(usage, 'input_tokens', 0)
            output_tokens = getattr(usage, 'output_tokens', 0)
            cost = (input_tokens * rates["prompt"] + output_tokens * rates["completion"]) / 1000
        else:
            cost = 0.0

        return response_text, cost

    def _call_anthropic_with_search(self, question: str, choices: List[str], benchmark_type: str) -> Tuple[str, float]:
        """Call Anthropic Claude with web search tool."""
        system_message = self._get_system_message(benchmark_type)
        user_message = self._format_user_message(question, choices)

        response = self.client.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            system=system_message,
            messages=[{"role": "user", "content": user_message}],
            tools=[{
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 5,
            }]
        )

        # Extract text from response
        response_text = ""
        for block in response.content:
            if hasattr(block, 'text'):
                response_text += block.text

        # Calculate cost
        usage = response.usage
        rates = api_rates.get(self.model_id, {"prompt": 0.003, "completion": 0.015})
        cost = (usage.input_tokens * rates["prompt"] + usage.output_tokens * rates["completion"]) / 1000

        return response_text, cost

    def _get_system_message(self, benchmark_type: str) -> str:
        """Get system message based on benchmark type."""
        if benchmark_type == "dbqa":
            return """You are a professional biomedical researcher with expertise in biomedical databases.
Your task is to answer questions that require searching biomedical databases like DisGeNet, OMIM, UniProt, GTRD, MSigDB, and others.

Do:
- Use web search to find accurate, up-to-date information from biomedical databases
- Focus on data-rich insights with specific figures, gene names, protein IDs, and database entries
- Prioritize reliable sources: NCBI, UniProt, OMIM, DisGeNet, and peer-reviewed databases
- Provide the answer in the format "The answer is (X): [answer text]"

Be analytical and ensure accuracy. Search databases as needed to verify your answer."""

        elif benchmark_type == "litqa2":
            return """You are a professional biomedical researcher with expertise in scientific literature.
Your task is to answer questions that require searching scientific literature and papers.

Do:
- Use web search to find relevant scientific papers, PubMed articles, and research findings
- Focus on evidence-based answers with citations to specific papers when possible
- Prioritize reliable sources: PubMed, peer-reviewed journals, NIH resources
- Provide the answer in the format "The answer is (X): [answer text]"

Be analytical and ensure accuracy. Search literature as needed to verify your answer."""

        return "You are a helpful research assistant. Answer the question accurately."

    def _format_user_message(self, question: str, choices: List[str]) -> str:
        """Format the user message with question and choices."""
        choices_text = "\n".join([f"({chr(65+i)}) {choice}" for i, choice in enumerate(choices)])
        return f"""Question: {question}

Choices:
{choices_text}

Search for relevant information and provide your final answer in this format:
The answer is (X): [answer text]

Where X is the letter (A, B, C, or D) of the correct choice."""


def extract_answer_letter(text: str) -> Optional[str]:
    """Extract answer letter from response."""
    patterns = [
        r"[Tt]he answer is\s*\(?([A-Da-d])\)?",
        r"[Aa]nswer:\s*\(?([A-Da-d])\)?",
        r"[Ff]inal\s+answer[:\s]+\(?([A-Da-d])\)?",
        r"\*\*([A-Da-d])\*\*",
        r"(?:^|\n)\s*\(([A-Da-d])\)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper()

    return None


def run_evaluation(
    model_name: str,
    benchmark: str,
    max_problems: int = None,
    num_threads: int = 4,
    output_dir: Path = None
) -> pd.DataFrame:
    """Run evaluation on LabBench benchmark with search."""
    logger.info(f"Starting evaluation: {model_name} on {benchmark}")

    # Initialize client and adapter
    client = SearchLLMClient(model_name)
    adapter = LabBenchAdapter(split=benchmark, results_dir=str(output_dir) if output_dir else None)

    # Load problems
    problems = adapter.load_problems()
    problem_ids = list(problems.keys())

    if max_problems:
        problem_ids = problem_ids[:max_problems]

    logger.info(f"Evaluating {len(problem_ids)} problems")

    results = []
    total_cost = 0.0

    def process_problem(problem_id: str) -> Dict[str, Any]:
        """Process a single problem."""
        problem = problems[problem_id]
        question = problem["question"]
        choices = problem["choices"]
        correct_index = problem["correct_index"]
        
        if benchmark == "litqa2":
            sources = problem.get("sources", [])
            if sources:
                source_links = "\n".join([f"- {src}" for src in sources])
            question = question + "\n\n You should refer to paper with this link:\n" + source_links

        try:
            response, cost = client.call_with_search(question, choices, benchmark)
            pred_letter = extract_answer_letter(response)
            pred_index = ord(pred_letter) - ord('A') if pred_letter else -1
            is_correct = pred_index == correct_index

            return {
                "problem_id": problem_id,
                "question": question,
                "choices": choices,
                "response": response,
                "pred_letter": pred_letter,
                "pred_index": pred_index,
                "correct_index": correct_index,
                "correct_answer": problem["correct_answer"],
                "is_correct": is_correct,
                "cost": cost,
                "error": None
            }

        except Exception as e:
            logger.error(f"Error processing {problem_id}: {e}")
            return {
                "problem_id": problem_id,
                "question": question,
                "choices": choices,
                "response": "",
                "pred_letter": None,
                "pred_index": -1,
                "correct_index": correct_index,
                "correct_answer": problem["correct_answer"],
                "is_correct": False,
                "cost": 0.0,
                "error": str(e)
            }

    # Process problems with progress bar
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(process_problem, pid): pid for pid in problem_ids}

        for future in tqdm(as_completed(futures), total=len(problem_ids), desc=f"{model_name}/{benchmark}"):
            result = future.result()
            results.append(result)
            total_cost += result["cost"]

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Calculate metrics
    if len(df) > 0:
        accuracy = df["is_correct"].mean()
        bad_responses = (df["pred_index"] == -1).mean()

        logger.info(f"\n{'='*50}")
        logger.info(f"Model: {model_name} | Benchmark: {benchmark}")
        logger.info(f"Total Problems: {len(df)}")
        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"Bad Responses: {bad_responses:.2%}")
        logger.info(f"Total Cost: ${total_cost:.4f}")
        logger.info(f"{'='*50}\n")

    # Save results
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        df.to_csv(output_dir / f"{model_name}_{benchmark}_{timestamp}_results.csv", index=False)

        summary = {
            "model": model_name,
            "benchmark": benchmark,
            "timestamp": timestamp,
            "total_problems": len(df),
            "accuracy": float(df["is_correct"].mean()) if len(df) > 0 else 0.0,
            "bad_responses_pct": float((df["pred_index"] == -1).mean()) if len(df) > 0 else 0.0,
            "total_cost": total_cost,
        }

        with open(output_dir / f"{model_name}_{benchmark}_{timestamp}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Results saved to {output_dir}")

    return df


def main():
    parser = argparse.ArgumentParser(description="Run LabBench search baseline evaluation")
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="gpt-5",
        help=f"Model to use. Options: {', '.join(list(SUPPORTED_MODELS.keys()) + ['all'])}"
    )
    parser.add_argument(
        "--benchmark", "-b",
        type=str,
        default="litqa2",
        help=f"Benchmark to run. Options: {', '.join(SUPPORTED_BENCHMARKS + ['all'])}"
    )
    parser.add_argument(
        "--max-problems", "-n",
        type=int,
        default=None,
        help="Maximum number of problems to evaluate"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./results/labbench_search_baselines",
        help="Output directory for results"
    )
    parser.add_argument(
        "--num-threads", "-t",
        type=int,
        default=4,
        help="Number of parallel threads"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available options"
    )

    args = parser.parse_args()

    if args.list:
        print("\nAvailable models:")
        for name, config in SUPPORTED_MODELS.items():
            print(f"  {name:<20} ({config['provider']})")
        print("\nAvailable benchmarks:")
        for b in SUPPORTED_BENCHMARKS:
            print(f"  {b}")
        return

    output_dir = Path(args.output_dir)

    # Determine what to run
    models = list(SUPPORTED_MODELS.keys()) if args.model.lower() == "all" else [args.model]
    benchmarks = SUPPORTED_BENCHMARKS if args.benchmark.lower() == "all" else [args.benchmark]

    # Validate inputs
    for m in models:
        if m not in SUPPORTED_MODELS:
            print(f"Error: Unknown model '{m}'")
            sys.exit(1)
    for b in benchmarks:
        if b not in SUPPORTED_BENCHMARKS:
            print(f"Error: Unknown benchmark '{b}'")
            sys.exit(1)

    # Run evaluations
    all_results = {}
    for model in models:
        for benchmark in benchmarks:
            try:
                logger.info(f"\n{'#'*60}")
                logger.info(f"Evaluating: {model} on {benchmark}")
                logger.info(f"{'#'*60}\n")

                df = run_evaluation(
                    model_name=model,
                    benchmark=benchmark,
                    max_problems=args.max_problems,
                    num_threads=args.num_threads,
                    output_dir=output_dir
                )
                all_results[(model, benchmark)] = df

            except Exception as e:
                logger.error(f"Failed: {model}/{benchmark}: {e}")
                import traceback
                traceback.print_exc()

    # Final summary
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        for (model, benchmark), df in all_results.items():
            if len(df) > 0:
                acc = df["is_correct"].mean()
                print(f"{model:<20} {benchmark:<10} Accuracy: {acc:.3f}")
        print("=" * 60)


if __name__ == "__main__":
    main()
