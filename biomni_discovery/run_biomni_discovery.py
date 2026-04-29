#!/usr/bin/env python3
"""
Run Biomni agent on JUMP Cell Painting deep research task.
Uses AWS Bedrock Claude Sonnet 4.5. Runs 3 times with separate outputs.
"""

import os
import sys
import json
import shutil
from datetime import datetime
from pathlib import Path

class TeeOutput:
    """Write to both console and file."""
    def __init__(self, file_path, stream):
        self.file = open(file_path, 'w')
        self.stream = stream

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)
        self.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def close(self):
        self.file.close()

# Set AWS profile for Bedrock access
os.environ["AWS_PROFILE"] = "spatialagent"

# Add Biomni to path
sys.path.insert(0, "/cv/home/wangh256/hanchen/Biomni")

# Load .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Configuration
CURRENT_DIR = Path(__file__).parent.resolve()
DATA_PATH = "/cv/home/wangh256/hanchen/Biomni/biomni_data"
MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
NUM_RUNS = 2
START_RUN = 4  # Continue from run 4

# Read the prompt
with open(CURRENT_DIR / "prompt.md", 'r') as f:
    prompt = f.read()

# Add working directory info to prompt
prompt = f"""## Working Directory

JUMP data files are located at: {CURRENT_DIR}

Use these paths when loading data:
- {CURRENT_DIR}/Batch_Corrected_JUMP_Features/
- {CURRENT_DIR}/Interpretable_JUMP_Features/
- {CURRENT_DIR}/JUMP_Similarity_Data/
- {CURRENT_DIR}/hallmark_genesets.json
- {CURRENT_DIR}/Verified_Hypothesis.txt

---

{prompt}"""

# Create output directory
output_base = CURRENT_DIR / "discovery_results"
os.makedirs(output_base, exist_ok=True)

# Run 3 times
from biomni.agent import A1

original_dir = os.getcwd()

for run_id in range(START_RUN, START_RUN + NUM_RUNS):
    print(f"\n{'#'*70}")
    print(f"# RUN {run_id}")
    print(f"{'#'*70}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_base / f"run_{run_id}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    # Set up logging to file for this run
    log_file = output_dir / "run_output.log"
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    tee_stdout = TeeOutput(log_file, original_stdout)
    tee_stderr = TeeOutput(output_dir / "run_error.log", original_stderr)
    sys.stdout = tee_stdout
    sys.stderr = tee_stderr

    # Change to output directory so agent-generated files go there
    os.chdir(output_dir)
    print(f"Working directory: {output_dir}")

    # Copy Verified_Hypothesis.txt to output dir (shared across runs)
    verified_src = CURRENT_DIR / "Verified_Hypothesis.txt"
    verified_dst = output_dir / "Verified_Hypothesis.txt"
    if verified_src.exists():
        shutil.copy(verified_src, verified_dst)
        print(f"Copied Verified_Hypothesis.txt from previous runs")

    # Initialize agent
    agent = A1(
        path=DATA_PATH,
        llm=MODEL,
        source="Bedrock",
        use_tool_retriever=True,
        timeout_seconds=7200,
    )

    try:
        # Run agent
        log, response = agent.go(prompt)

        # Save full log (text)
        with open("agent_full_log.txt", 'w') as f:
            f.write(f"# Biomni Run {run_id} - {timestamp}\n")
            f.write(f"# Model: {MODEL}\n")
            f.write("="*80 + "\n\n")
            for i, entry in enumerate(log):
                f.write(f"\n{'='*80}\nSTEP {i+1}\n{'='*80}\n")
                f.write(str(entry) + "\n")

        # Save log as JSON
        with open("agent_log.json", 'w') as f:
            json.dump([{"step": i+1, "content": str(e)} for i, e in enumerate(log)], f, indent=2)

        # Save final response
        with open("final_response.md", 'w') as f:
            f.write(str(response))

        # Try to save markdown report
        try:
            if hasattr(agent, '_generate_markdown_content'):
                md = agent._generate_markdown_content(include_images=True)
                with open("conversation_history.md", 'w') as f:
                    f.write(md)
        except:
            pass

        # Copy updated Verified_Hypothesis.txt from source to output_dir for archival
        if verified_src.exists():
            shutil.copy(verified_src, verified_dst)
            print(f"Archived Verified_Hypothesis.txt to output dir")

        print(f"✓ Run {run_id} completed. Output: {output_dir}")

    except Exception as e:
        with open("error.txt", 'w') as f:
            import traceback
            f.write(f"Error: {e}\n{traceback.format_exc()}")
        print(f"✗ Run {run_id} failed: {e}")

    finally:
        # Restore stdout/stderr and close log files
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        tee_stdout.close()
        tee_stderr.close()
        os.chdir(original_dir)

print(f"\nAll runs completed. Results in: {output_base}")
