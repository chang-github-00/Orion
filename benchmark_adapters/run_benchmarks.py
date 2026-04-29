#!/usr/bin/env python3
"""
Main script to run Biomni and SpatialAgent on all benchmarks.

Usage:
    # Run all benchmarks with both agents
    python run_benchmarks.py --agent all --benchmark all

    # Run specific agent on specific benchmark
    python run_benchmarks.py --agent biomni --benchmark microvqa

    # Run with limited problems (for testing)
    python run_benchmarks.py --agent all --benchmark all --max-problems 2

    # List available options
    python run_benchmarks.py --list
"""

import os
import sys
import argparse
import json
from datetime import datetime
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, "/cv/home/wangh256/hanchen/Biomni")
sys.path.insert(0, "/cv/home/wangh256/hanchen/spatialagent_dev")

from benchmark_adapters.adapters.microvqa_adapter import MicroVQAAdapter
from benchmark_adapters.adapters.labbench_adapter import LabBenchAdapter


def get_biomni_runner():
    """Lazy import BiomniRunner to avoid dependency issues."""
    from benchmark_adapters.runners.biomni_runner import BiomniRunner
    return BiomniRunner


def get_spatialagent_runner():
    """Lazy import SpatialAgentRunner to avoid dependency issues."""
    from benchmark_adapters.runners.spatialagent_runner import SpatialAgentRunner
    return SpatialAgentRunner


# Model configuration
BEDROCK_SONNET_45 = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

# Available benchmarks
BENCHMARKS = {
    "microvqa": ("MicroVQA", lambda: MicroVQAAdapter()),
    "dbqa": ("LabBench DBQA", lambda: LabBenchAdapter(split="dbqa")),
    "litqa2": ("LabBench LitQA2", lambda: LabBenchAdapter(split="litqa2")),
    "figqa": ("LabBench FigQA", lambda: LabBenchAdapter(split="figqa")),
}

# Available agents (using lazy loaders to avoid cross-environment dependency issues)
AGENTS = {
    "biomni": ("Biomni", get_biomni_runner),
    "spatialagent": ("SpatialAgent", get_spatialagent_runner),
}


def run_benchmark(
    agent_name: str,
    benchmark_name: str,
    results_base_dir: str,
    model: str = BEDROCK_SONNET_45,
    max_problems: int = None,
    problem_ids: list = None,
):
    """Run a single agent on a single benchmark."""

    print(f"\n{'='*70}")
    print(f"Running {AGENTS[agent_name][0]} on {BENCHMARKS[benchmark_name][0]}")
    print(f"Model: {model}")
    print(f"{'='*70}\n")

    # Create adapter
    adapter = BENCHMARKS[benchmark_name][1]()

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(results_base_dir) / f"{agent_name}_{benchmark_name}_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create runner (call lazy loader to get the class)
    runner_getter = AGENTS[agent_name][1]
    RunnerClass = runner_getter()
    runner = RunnerClass(
        model=model,
        results_dir=str(results_dir),
    )

    # Run benchmark
    summary = runner.run_benchmark(
        adapter=adapter,
        problem_ids=problem_ids,
        max_problems=max_problems,
        save_results=True,
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run Biomni and SpatialAgent on benchmarks"
    )
    parser.add_argument(
        "--agent",
        choices=list(AGENTS.keys()) + ["all"],
        default="all",
        help="Agent to run (default: all)",
    )
    parser.add_argument(
        "--benchmark",
        choices=list(BENCHMARKS.keys()) + ["all"],
        default="all",
        help="Benchmark to run (default: all)",
    )
    parser.add_argument(
        "--model",
        default=BEDROCK_SONNET_45,
        help=f"Model to use (default: {BEDROCK_SONNET_45})",
    )
    parser.add_argument(
        "--max-problems",
        type=int,
        default=None,
        help="Maximum number of problems to run per benchmark (default: all)",
    )
    parser.add_argument(
        "--results-dir",
        default="./benchmark_adapters/results",
        help="Base directory for results (default: ./benchmark_adapters/results)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available agents and benchmarks",
    )

    args = parser.parse_args()

    if args.list:
        print("\nAvailable Agents:")
        for key, (name, _) in AGENTS.items():
            print(f"  {key}: {name}")

        print("\nAvailable Benchmarks:")
        for key, (name, _) in BENCHMARKS.items():
            adapter = BENCHMARKS[key][1]()
            num_problems = len(adapter.problem_ids)
            print(f"  {key}: {name} ({num_problems} problems)")

        return

    # Determine which agents and benchmarks to run
    agents_to_run = list(AGENTS.keys()) if args.agent == "all" else [args.agent]
    benchmarks_to_run = list(BENCHMARKS.keys()) if args.benchmark == "all" else [args.benchmark]

    # Run all combinations
    all_results = {}

    for agent in agents_to_run:
        all_results[agent] = {}
        for benchmark in benchmarks_to_run:
            try:
                summary = run_benchmark(
                    agent_name=agent,
                    benchmark_name=benchmark,
                    results_base_dir=args.results_dir,
                    model=args.model,
                    max_problems=args.max_problems,
                )
                all_results[agent][benchmark] = {
                    "avg_score": summary["avg_score"],
                    "pass_rate": summary["pass_rate"],
                    "num_problems": summary["num_problems"],
                    "total_passed": summary["total_passed"],
                }
            except Exception as e:
                import traceback
                print(f"\nError running {agent} on {benchmark}: {e}")
                traceback.print_exc()
                all_results[agent][benchmark] = {"error": str(e)}

    # Print final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    # Create summary table
    print(f"\n{'Agent':<15} {'Benchmark':<15} {'Score':<10} {'Passed':<10} {'Total':<10}")
    print("-"*60)

    for agent, benchmarks in all_results.items():
        for benchmark, result in benchmarks.items():
            if "error" in result:
                print(f"{agent:<15} {benchmark:<15} {'ERROR':<10} {'-':<10} {'-':<10}")
            else:
                score = f"{result['avg_score']:.2%}"
                passed = str(result['total_passed'])
                total = str(result['num_problems'])
                print(f"{agent:<15} {benchmark:<15} {score:<10} {passed:<10} {total:<10}")

    # Save overall summary
    summary_file = Path(args.results_dir) / f"overall_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to: {args.results_dir}")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
