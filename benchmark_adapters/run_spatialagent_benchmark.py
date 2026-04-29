#!/usr/bin/env python
"""
Run benchmark suite for SpatialAgent on all 4 benchmarks.

Usage:
    AWS_PROFILE=spatialagent /cv/home/wangh256/hanchen/miniforge3/envs/spatial_agent/bin/python run_spatialagent_benchmark.py

    # Run specific benchmarks only
    AWS_PROFILE=spatialagent /cv/home/wangh256/hanchen/miniforge3/envs/spatial_agent/bin/python run_spatialagent_benchmark.py --benchmarks DbQA LitQA2

    # Run specific number of problems
    AWS_PROFILE=spatialagent /cv/home/wangh256/hanchen/miniforge3/envs/spatial_agent/bin/python run_spatialagent_benchmark.py --max-problems 50
"""

import sys
import argparse
from datetime import datetime
from pathlib import Path

# Add paths
sys.path.insert(0, "/cv/home/wangh256/hanchen/spatialagent_dev")
sys.path.insert(0, str(Path(__file__).parent.parent))


def run_spatialagent(benchmarks, max_problems, timestamp):
    """Run SpatialAgent on specified benchmarks."""
    from benchmark_adapters.adapters.labbench_adapter import LabBenchAdapter
    from benchmark_adapters.adapters.microvqa_adapter import MicroVQAAdapter
    from benchmark_adapters.runners.spatialagent_runner import SpatialAgentRunner

    results_summary = {}

    for split in benchmarks:
        print(f'\n{"="*60}')
        print(f'Running SpatialAgent on {split}')
        print(f'{"="*60}')

        # Use appropriate adapter
        if split.lower() == 'microvqa':
            adapter = MicroVQAAdapter()
        else:
            adapter = LabBenchAdapter(split=split)

        runner = SpatialAgentRunner(
            results_dir=f'./benchmark_adapters/results/spatialagent_{split.lower()}_{timestamp}'
        )

        problem_ids = adapter.problem_ids[:max_problems] if max_problems else adapter.problem_ids
        results = runner.run_benchmark(adapter, problem_ids=problem_ids)

        results_summary[split] = {
            'passed': results['total_passed'],
            'total': results['num_problems'],
            'pass_rate': results['pass_rate']
        }

    return results_summary


def print_summary(results):
    """Print summary table."""
    print(f'\n{"="*60}')
    print('SpatialAgent Summary')
    print(f'{"="*60}')
    print(f'{"Benchmark":<12} {"Passed":<10} {"Total":<10} {"Pass Rate":<10}')
    print('-' * 42)

    total_passed = 0
    total_problems = 0

    for benchmark, data in results.items():
        print(f'{benchmark:<12} {data["passed"]:<10} {data["total"]:<10} {data["pass_rate"]*100:.1f}%')
        total_passed += data['passed']
        total_problems += data['total']

    print('-' * 42)
    overall_rate = total_passed / total_problems if total_problems > 0 else 0
    print(f'{"Overall":<12} {total_passed:<10} {total_problems:<10} {overall_rate*100:.1f}%')


def main():
    parser = argparse.ArgumentParser(description='Run benchmark suite for SpatialAgent')
    parser.add_argument('--benchmarks', nargs='+', default=['MicroVQA', 'DbQA', 'LitQA2', 'FigQA'],
                        help='Which benchmarks to run')
    parser.add_argument('--max-problems', type=int, default=50,
                        help='Maximum number of problems per benchmark (default: 50)')

    args = parser.parse_args()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f'SpatialAgent Benchmark Run: {timestamp}')
    print(f'Benchmarks: {args.benchmarks}')
    print(f'Max problems per benchmark: {args.max_problems}')

    results = run_spatialagent(args.benchmarks, args.max_problems, timestamp)
    print_summary(results)


if __name__ == '__main__':
    main()
