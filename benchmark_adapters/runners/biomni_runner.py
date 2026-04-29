"""
Biomni Agent Runner for benchmark testing.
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
    from biomni.agent import A1

# Add paths at import time
sys.path.insert(0, "/cv/home/wangh256/hanchen/Biomni")
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from benchmark_adapters.adapters.base_adapter import BaseAdapter


class BiomniRunner:
    """
    Runner to execute Biomni agent on benchmark tasks.
    """

    def __init__(
        self,
        model: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        data_path: str = "./data",
        results_dir: str = "./results/biomni",
        timeout_seconds: int = 600,
    ):
        """
        Initialize Biomni runner.

        Args:
            model: Model ID (Bedrock format for Claude)
            data_path: Path to Biomni data directory
            results_dir: Directory to save results
            timeout_seconds: Timeout for code execution
        """
        self.model = model
        self.data_path = data_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self.agent = None

    def initialize_agent(self):
        """Initialize the Biomni agent."""
        if self.agent is None:
            print(f"Initializing Biomni agent with model: {self.model}")
            # Lazy import to avoid dependency issues
            from biomni.agent import A1
            self.agent = A1(
                path=self.data_path,
                llm=self.model,
                source="Bedrock",
                use_tool_retriever=True,
                timeout_seconds=self.timeout_seconds,
            )
        return self.agent

    def run_single(
        self,
        adapter: BaseAdapter,
        problem_id: str,
        save_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Run Biomni on a single benchmark problem.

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

        # For image-based tasks, we need to include images in the prompt
        # Biomni uses code execution, so we can save images to disk and reference them
        if images:
            prompt = self._add_images_to_prompt(prompt, images, problem_id)

        # Run the agent
        print(f"\n{'='*60}")
        print(f"Running problem: {problem_id}")
        print(f"{'='*60}")

        try:
            log, response = self.agent.go(prompt)
            success = True
        except Exception as e:
            response = f"Error: {type(e).__name__}: {str(e)}"
            log = []
            success = False

        # Parse response
        parsed = adapter.parse_response(response, problem_data)

        # Evaluate
        evaluation = adapter.evaluate(problem_id, parsed)

        result = {
            "problem_id": problem_id,
            "model": self.model,
            "agent": "biomni",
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
                # Don't save full log to keep file size manageable
                save_result = {k: v for k, v in result.items() if k != 'log'}
                json.dump(save_result, f, indent=2, default=str)

        return result

    def run_benchmark(
        self,
        adapter: BaseAdapter,
        problem_ids: List[str] = None,
        max_problems: int = None,
        save_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Run Biomni on multiple benchmark problems.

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

        # Summary
        num_problems = len(results)
        avg_score = total_score / num_problems if num_problems > 0 else 0
        pass_rate = total_passed / num_problems if num_problems > 0 else 0

        summary = {
            "agent": "biomni",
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

        Biomni uses code execution, so we save images to a temp directory
        and add instructions to load them.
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

You can load and analyze these images using Python code (e.g., PIL, matplotlib, cv2).
Example:
```python
from PIL import Image
img = Image.open("{image_paths[0]}")
# Analyze the image...
```
"""
        return prompt + image_prompt
