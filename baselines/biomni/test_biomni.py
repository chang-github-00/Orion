from biomni.agent import A1
from pathlib import Path
import jsonlines

def check_unit_test(problem_dir: str):
    """Run unit tests for a problem and check if they pass.

    This function executes unit tests located in the specified problem directory
    and determines their pass/fail status. It provides robust error handling and
    timeout management for automated testing workflows.

    Args:
        problem_dir: Path to the problem directory containing unit_test.py (use absolute paths)

    Returns:
        A tuple containing:
        - str: Output message from the test execution or error message
        - bool: True if tests passed, False if they failed or couldn't run
    """
    import subprocess
    import os
    from pathlib import Path
    
    # Convert to Path object for easier handling
    problem_path = Path(problem_dir)
    unit_test_path = problem_path / "unit_test.py"
    
    # Check if unit test file exists
    if not unit_test_path.exists():
        return "No unit test file found. Give score based on your judgement.", False
    
    try:
        # Change to the problem directory and run the unit test
        result = subprocess.run(
            ["python", "unit_test.py"],
            cwd=str(problem_path),
            capture_output=True,
            text=True,
            timeout=60  # 1 minute timeout
        )
        
        output = result.stdout + result.stderr
        
        # Simple check for pass/fail based on output content
        passed = "pass" in output.lower() and "fail" not in output.lower()
        
        return output, int(passed)
        
    except subprocess.TimeoutExpired:
        return "Unit test execution timed out after 60 seconds.", False
    except Exception as e:
        return "The unit test cannot run. Give score based on your judgement.", False

# Initialize the agent with data path, Data lake will be automatically downloaded on first run (~11GB)
agent = A1(path='./data', llm='claude-sonnet-4-5-20250929')


names =[
    'ChallengeCheckMarker',
    'ChallengeColocalization',
    'ChallengeFungalSegmentation',
    'ChallengeMorphology',
    'ChallengeMultiNucleiSegmentation',
    'ChallengeSpeckleCounting',
    'ChallengeTwoStainingCounting',
    'ChallengeVeinSegmentation',
    'ExampleFly',
    'ExampleHuman',
    'ExampleSpeckles',
    'ExampleTrackObjects',
    'ExampleVitraImages',
    'ExampleYeastColonies',
    'ExampleYeastPatches',
    'ExampleColocalization',
    'ExampleImagingFlowCytometryObjectsInGrid',
    'ExamplePercentPositive',
    'ExampleCometAssay',
    'ExampleWoundHealing',
    'Tutorial3DFISH',
    'Tutorial3DMonolayer',
    'Tutorial3DNoiseNuclei',
    'TutorialBeginnerSegmentation',
    'TutorialTranslocation',
    'TutorialUnmix'
]
result_file_path = "/home/user/Documents/Biomni/problems/results.jsonl"

def load_completed_problems(file_path: str) -> set:
    """Load names of problems that have already been completed.

    Args:
        file_path: Path to the jsonlines result file

    Returns:
        Set of problem names that have already been processed
    """
    completed = set()
    try:
        if Path(file_path).exists():
            with jsonlines.open(file_path, mode='r') as reader:
                for obj in reader:
                    if 'name' in obj:
                        completed.add(obj['name'])
            print(f"Found {len(completed)} already completed problems")
    except Exception as e:
        print(f"Warning: Could not read existing results file: {e}")
    return completed

def write_result(result_data: dict, file_path: str):
    """Write a single result to jsonlines file independently.

    Args:
        result_data: Dictionary containing result information
        file_path: Path to the jsonlines file (will append if exists)
    """
    try:
        with jsonlines.open(file_path, mode='a') as writer:
            writer.write(result_data)
        print(f"✓ Result written for {result_data.get('name', 'unknown')}")
    except Exception as e:
        print(f"✗ Failed to write result: {e}")

# Load already completed problems to skip them
completed_problems = load_completed_problems(result_file_path)

for name in names:
    # Skip if already completed
    if name in completed_problems:
        print(f"⊘ Skipping {name} (already completed)")
        continue
    try:
        problem_path = Path(f"/home/user/Documents/Biomni/problems/{name}")
        problem_statement = problem_path / "ProblemStatement.md"
        problem_unit_test = problem_path / "unit_test.py"

        instruction = problem_statement.read_text()

        instruction += f"Your working folder is {str(problem_path)}. You are strongly forbidden to check the insides of `ground truth` folder, which is cheating."

        # Execute biomedical tasks using natural language
        agent.go(instruction)

        result_details, passed = check_unit_test(str(problem_path))

        # Prepare result data
        result = {
            "name": name,
            # "problem_path": str(problem_path),
            "passed": passed,
            # "result_details": result_details
        }

        # Write result independently (won't affect main pipeline if writing fails)
        write_result(result, result_file_path)

        print(f"Completed {name}: {'PASSED' if passed else 'FAILED'}")

    except Exception as e:
        print(f"Error processing {name}: {e}")
        result_details, passed = check_unit_test(str(problem_path))
        # Still try to write the error result
        error_result = {
            "name": name,
            # "problem_path": str(problem_path) if 'problem_path' in locals() else "unknown",
            "passed": passed,
            # "result_details": f"Error: {str(e)}"
        }
        write_result(error_result, result_file_path)