"""
SpatialAgent Runner for benchmark testing.
"""

import os
import sys
import json
import base64
from typing import Dict, Any, List, Optional, TYPE_CHECKING
from pathlib import Path
from datetime import datetime

# Lazy imports to avoid dependency issues across environments
if TYPE_CHECKING:
    from spatialagent.agent import SpatialAgent
    from spatialagent.agent.make_llm import make_llm

# Add paths at import time
sys.path.insert(0, "/cv/home/wangh256/hanchen/spatialagent_dev")
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from benchmark_adapters.adapters.base_adapter import BaseAdapter


class SpatialAgentRunner:
    """
    Runner to execute SpatialAgent on benchmark tasks.
    """

    def __init__(
        self,
        model: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        data_path: str = "/cv/home/wangh256/hanchen/spatialagent_dev/data",
        results_dir: str = "./results/spatialagent",
        act_timeout: int = 1800,
    ):
        """
        Initialize SpatialAgent runner.

        Args:
            model: Model ID (Bedrock format for Claude)
            data_path: Path to SpatialAgent data directory
            results_dir: Directory to save results
            act_timeout: Timeout for code execution
        """
        self.model = model
        self.data_path = data_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.act_timeout = act_timeout
        self.agent = None
        self.llm = None

    def initialize_agent(self):
        """Initialize the SpatialAgent."""
        if self.agent is None:
            print(f"Initializing SpatialAgent with model: {self.model}")
            # Lazy imports to avoid dependency issues
            from spatialagent.agent import SpatialAgent
            from spatialagent.agent.make_llm import make_llm
            self.llm = make_llm(self.model, temperature=0.5, track_cost=True)
            self.agent = SpatialAgent(
                llm=self.llm,
                data_path=self.data_path,
                save_path=str(self.results_dir),
                tool_retrieval=True,
                tool_retrieval_method="llm",
                skill_retrieval=True,  # Enable skill retrieval for database queries
                num_skills=3,  # Retrieve up to 3 relevant skills per task
                auto_interpret_figures=True,
                act_timeout=self.act_timeout,
            )
        return self.agent

    def run_single(
        self,
        adapter: BaseAdapter,
        problem_id: str,
        save_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Run SpatialAgent on a single benchmark problem.

        Args:
            adapter: Benchmark adapter instance
            problem_id: Problem ID to run
            save_results: Whether to save results to file

        Returns:
            Dictionary with response, parsed answer, and evaluation
        """
        self.initialize_agent()

        # Get problem data
        problem_data = adapter.get_problem(problem_id)
        if not problem_data:
            return {"error": f"Problem {problem_id} not found"}

        # Format prompt
        prompt = adapter.format_prompt(problem_id, problem_data)

        # Get images (if any)
        images = adapter.get_images(problem_id, problem_data)

        # For image-based tasks, save images to disk and reference them
        if images:
            prompt = self._add_images_to_prompt(prompt, images, problem_id)

        # Run the agent
        print(f"\n{'='*60}")
        print(f"Running problem: {problem_id}")
        print(f"{'='*60}")

        try:
            # SpatialAgent returns a state dict
            state = self.agent.run(prompt, config={"thread_id": problem_id, "recursion_limit": 100})

            # Extract the final response from messages
            messages = state.get("messages", [])
            if messages:
                last_ai_msg = None
                for msg in reversed(messages):
                    if hasattr(msg, 'content') and msg.__class__.__name__ == 'AIMessage':
                        last_ai_msg = msg
                        break
                response = last_ai_msg.content if last_ai_msg else ""
            else:
                response = ""

            success = True
        except Exception as e:
            import traceback
            response = f"Error: {type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            success = False

        # Parse response
        parsed = adapter.parse_response(response, problem_data)

        # Evaluate
        evaluation = adapter.evaluate(problem_id, parsed)

        result = {
            "problem_id": problem_id,
            "model": self.model,
            "agent": "spatialagent",
            "prompt": prompt,
            "response": response,
            "parsed_answer": parsed,
            "evaluation": evaluation,
            "success": success,
            "timestamp": datetime.now().isoformat(),
        }

        # Save results
        if save_results:
            result_file = self.results_dir / f"{problem_id}.json"
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2, default=str)

        return result

    def run_benchmark(
        self,
        adapter: BaseAdapter,
        problem_ids: List[str] = None,
        max_problems: int = None,
        save_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Run SpatialAgent on multiple benchmark problems.

        Args:
            adapter: Benchmark adapter instance
            problem_ids: List of problem IDs to run (None = all)
            max_problems: Maximum number of problems to run
            save_results: Whether to save results

        Returns:
            Summary of results
        """
        if problem_ids is None:
            problem_ids = adapter.problem_ids

        if max_problems:
            problem_ids = problem_ids[:max_problems]

        results = []
        total_score = 0
        total_passed = 0

        for i, problem_id in enumerate(problem_ids):
            print(f"\n[{i+1}/{len(problem_ids)}] Running {problem_id}")
            result = self.run_single(adapter, problem_id, save_results)
            results.append(result)

            if result.get("evaluation"):
                total_score += result["evaluation"].get("score", 0)
                if result["evaluation"].get("passed"):
                    total_passed += 1

            # Re-initialize agent for each problem to avoid state pollution
            self.agent = None

        # Summary
        num_problems = len(results)
        avg_score = total_score / num_problems if num_problems > 0 else 0
        pass_rate = total_passed / num_problems if num_problems > 0 else 0

        summary = {
            "agent": "spatialagent",
            "model": self.model,
            "num_problems": num_problems,
            "total_passed": total_passed,
            "avg_score": avg_score,
            "pass_rate": pass_rate,
            "timestamp": datetime.now().isoformat(),
            "results": results,
        }

        # Save summary
        if save_results:
            summary_file = self.results_dir / "summary.json"
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2, default=str)

        print(f"\n{'='*60}")
        print(f"Benchmark Complete")
        print(f"{'='*60}")
        print(f"Problems: {num_problems}")
        print(f"Passed: {total_passed}")
        print(f"Average Score: {avg_score:.2%}")
        print(f"Pass Rate: {pass_rate:.2%}")

        return summary

    def _add_images_to_prompt(self, prompt: str, images: List, problem_id: str) -> str:
        """
        Add images to prompt by saving them to disk and adding references.

        SpatialAgent can use interpret_figure tool, so we save images and reference them.
        """
        # Create temp directory for images
        img_dir = self.results_dir / "images" / problem_id
        img_dir.mkdir(parents=True, exist_ok=True)

        image_paths = []
        for filename, img_bytes in images:
            img_path = img_dir / filename
            with open(img_path, 'wb') as f:
                f.write(img_bytes)
            image_paths.append(str(img_path))

        # Add image loading instructions
        image_info = "\n".join([f"- {p}" for p in image_paths])
        image_prompt = f"""

The following image files are available for analysis:
{image_info}

IMPORTANT: Use the `interpret_figure` tool to analyze these images. Focus on visual analysis only - do NOT use PubMed search, web search, or literature tools for this task.

After analyzing, provide your answers in the EXACT format specified above."""
        return prompt + image_prompt
