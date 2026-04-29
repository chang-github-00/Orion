from langchain.agents import AgentExecutor, create_react_agent, load_tools
from langchain_core.tools import tool
from langchain import hub
from pydantic import BaseModel, Field
from langchain.agents import AgentType, initialize_agent
from langchain.chains.conversation.memory import ConversationBufferWindowMemory



from langchain.tools import StructuredTool


import os
import glob
from langchain.chat_models import init_chat_model


os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")




# @tool("write_file_tool", parse_docstring=True)
def write_file(file_path: str, content: str) -> str:
    """Write content to a file.

    This function creates a new file at the specified path and writes the provided
    content to it. If the file already exists, it will be overwritten. The function
    provides status feedback including a preview of the written content.

    Args:
        file_path: Path to the file where content will be written (use absolute paths)
        content: Multiline string content to write to a new file (including pipeline files, answer files)

    Returns:
        Status message indicating success with a preview of the content written (first 200 characters)
        or indicating that an empty file was created
    """
    with open(file_path, "w") as f:
        f.write(content)

    if content == "":
        return f"✅ Created empty file at {file_path}"
    else:
        return f"✅ Wrote content {content[:200]}... to {file_path}"

# @tool("read_file_tool", parse_docstring=True)
def read_file(file_path: str) -> str:
    """Read content from a file.

    This function reads the entire content from a file at the specified path.
    It provides error handling for file access issues and returns the complete
    file content as a string.

    Args:
        file_path: Path to the file to read (use absolute paths)

    Returns:
        The complete content of the file as a string, or an error message
        if the file cannot be read (e.g., file not found, permission denied)
    """
    try:
        with open(file_path, "r") as f:
            content = f.read()
        return content[:2000] + "..."  # Limit to first 2000 characters to avoid excessive output
    except FileNotFoundError:
        return f"❌ Error: File not found: {file_path}"
    except PermissionError:
        return f"❌ Error: Permission denied reading file: {file_path}"
    except Exception as e:
        return f"❌ Error reading file {file_path}: {str(e)}"

@tool(parse_docstring=True)
def run_cellprofiler(
    pipeline_file: str,
    image_path: str,
    output_dir: str,
):
    """Execute a CellProfiler pipeline on a set of images.

    This function runs a CellProfiler pipeline file on images in a specified directory,
    generating analysis outputs and tracking execution status. It provides comprehensive
    error handling and timeout management for robust pipeline execution.

    Args:
        pipeline_file: Path to the CellProfiler pipeline file (.cppipe)
        image_path: Path to the directory containing input images
        output_dir: Path to the directory where output files will be saved

    Returns:
        Status message indicating success or failure with details about:
        - Number of files generated (on success)
        - Error messages (on failure)
        - Timeout information (if execution exceeds 5 minutes)
        - Execution output from CellProfiler (stdout)
    """
    import subprocess
    import os
    from pathlib import Path
    
    # Validate inputs
    if not os.path.isfile(pipeline_file):
        return f"Error: Pipeline file not found: {pipeline_file}"
    
    if not os.path.isdir(image_path):
        return f"Error: Input directory not found: {image_path}"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Record existing files before processing
    existing_files = set()
    if os.path.exists(output_dir):
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                existing_files.add(os.path.join(root, file))
    
    try:
        # Run CellProfiler command
        cmd = ["/Applications/CellProfiler.app/Contents/MacOS/cp", "-c", "-r", "-p", pipeline_file, "-i", image_path, "-o", output_dir]
        
        print("Running command:", " ".join(cmd))
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=500  # 5 minute timeout
        )
        
        # Find new files created
        new_files = []
        if os.path.exists(output_dir):
            for root, dirs, files in os.walk(output_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    if full_path not in existing_files:
                        new_files.append(full_path)
        
        if result.returncode == 0:
            file_list = "\n".join([f"   • {os.path.basename(f)}" for f in new_files]) if new_files else "   No new files generated"
            output_section = f"\n📋 Execution output:\n{result.stdout}" if result.stdout.strip() else ""
            return f"Pipeline executed\n📁 Generated {len(new_files)} new files:\n{file_list}\n{output_section}"
        else:
            output_section = f"\n📋 Execution output:\n{result.stdout}" if result.stdout.strip() else ""
            return f"❌ Pipeline failed (exit code: {result.returncode})\nError: {result.stderr}{output_section}"
            
    except subprocess.TimeoutExpired:
        return "❌ Pipeline execution timed out after 5 minutes"
    except FileNotFoundError:
        return "❌ CellProfiler not found. Please ensure CellProfiler is installed and in PATH"
    except Exception as e:
        return f"❌ Error running CellProfiler: {str(e)}"


# @tool("cellprofiler_execution_tool", parse_docstring=True)
def cellprofiler(
    pipeline_file: str,
    image_path: str,
    output_dir: str,
):
    """Execute a CellProfiler pipeline on a set of images.

    This function creates a temporary pipeline file from the provided pipeline content
    and executes it on images in the specified directory. It provides comprehensive
    status reporting and error handling for pipeline execution workflows.

    Args:
        pipeline_path: Path to the CellProfiler pipeline file (.cppipe)
        image_path: Path to the directory containing input images
        output_dir: Path to the directory where output files will be saved

    Returns:
        Status message indicating success or failure with details about:
        - Number of files generated (on success)
        - Error messages (on failure)
        - Timeout information (if execution exceeds 5 minutes)
        - Execution output from CellProfiler (stdout)
    """
    import subprocess
    import os
    from pathlib import Path
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # pipeline_file = os.path.join(output_dir, "temp_pipeline.cppipe")
    # with open(pipeline_file, "w") as f:
    #     f.write(pipeline)

    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Record existing files before processing
    existing_files = set()
    if os.path.exists(output_dir):
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                existing_files.add(os.path.join(root, file))
    
    try:
        # Run CellProfiler command
        cmd = ["/Applications/CellProfiler.app/Contents/MacOS/cp", "-c", "-r", "-p", pipeline_file, "-i", image_path, "-o", output_dir]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        # Find new files created
        new_files = []
        if os.path.exists(output_dir):
            for root, dirs, files in os.walk(output_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    if full_path not in existing_files:
                        new_files.append(full_path)
        
        # Filter function to remove LOADER lines and other noise
        def filter_cellprofiler_output(text):
            if not text:
                return text
            lines = text.split('\n')
            filtered_lines = []
            for line in lines:
                # Skip LOADER lines (pattern: [number] LOADER: ...)
                if line.startswith('[') and '] LOADER:' in line:
                    continue
                # Skip "Starting CellProfiler" line
                if line.startswith('Starting CellProfiler'):
                    continue
                filtered_lines.append(line)
            return '\n'.join(filtered_lines).strip()

        # Always include both stdout and stderr in the output with filtering
        output_details = []
        if result.stdout and result.stdout.strip():
            filtered_stdout = filter_cellprofiler_output(result.stdout)
            if filtered_stdout:
                output_details.append(f"STDOUT:\n{filtered_stdout}")
        if result.stderr and result.stderr.strip():
            filtered_stderr = filter_cellprofiler_output(result.stderr)
            if filtered_stderr:
                output_details.append(f"STDERR:\n{filtered_stderr}")
        
        execution_output = "\n\n".join(output_details) if output_details else "No output captured"
        
        if result.returncode == 0:
            file_list = "\n".join([f"   • {os.path.basename(f)}" for f in new_files]) if new_files else "   No new files generated"
            return f"✅ Pipeline completed (exit code: {result.returncode})\n📁 Generated {len(new_files)} new files:\n{file_list}\n\n📋 Execution details:\n{execution_output}"
        else:
            return f"❌ Pipeline failed (exit code: {result.returncode})\n\n📋 Execution details:\n{execution_output}"
            
    except subprocess.TimeoutExpired:
        return "❌ Pipeline execution timed out after 5 minutes"
    except FileNotFoundError:
        return "❌ CellProfiler not found. Please ensure CellProfiler is installed and in PATH"
    except Exception as e:
        return f"❌ Error running CellProfiler: {str(e)}"
    

# @tool("run_unit_test_tool", parse_docstring=True)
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
        
        return output, passed
        
    except subprocess.TimeoutExpired:
        return "Unit test execution timed out after 60 seconds.", False
    except Exception as e:
        return "The unit test cannot run. Give score based on your judgement.", False


def load_existing_results(results_file: str) -> dict:
    """Load existing results from results.txt file to track which problems have been solved.
    
    Args:
        results_file: Path to the results.txt file containing previous problem results
        
    Returns:
        Dictionary mapping problem directories to their pass/fail status
    """
    existing_results = {}
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and "Problem:" in line and "Passed:" in line:
                        # Parse line format: "Problem: /path/to/problem, Passed: True"
                        parts = line.split(", Passed: ")
                        if len(parts) == 2:
                            problem_path = parts[0].replace("Problem: ", "")
                            passed = parts[1].lower() == "true"
                            existing_results[problem_path] = passed
        except Exception as e:
            print(f"Warning: Could not load existing results from {results_file}: {e}")
    
    return existing_results


def execute_python_file(file_path: str, working_dir: str = None) -> str:
    """Execute a Python file and return its output.
    
    This function runs a Python script and captures both stdout and stderr.
    It provides comprehensive error handling and timeout management for
    script execution workflows.
    
    Args:
        file_path: Path to the Python file to execute (use absolute paths)
        working_dir: Optional working directory to run the script from (defaults to file's directory)
    
    Returns:
        Status message containing:
        - Script output (stdout and stderr combined)
        - Success/failure indication
        - Error messages if execution fails
        - Timeout information if execution exceeds 2 minutes
    """
    import subprocess
    import os
    from pathlib import Path
    
    # Convert to Path object for easier handling
    script_path = Path(file_path)
    
    # Check if file exists
    if not script_path.exists():
        return f"❌ Error: Python file not found: {file_path}"
    
    # Check if it's actually a Python file
    if not script_path.suffix == '.py':
        return f"❌ Error: File is not a Python file: {file_path}"
    
    # Set working directory - use provided one or file's directory
    if working_dir is None:
        working_dir = str(script_path.parent)
    elif not os.path.isdir(working_dir):
        return f"❌ Error: Working directory not found: {working_dir}"
    
    try:
        # Execute the Python script
        result = subprocess.run(
            ["python", str(script_path)],
            cwd=working_dir,
            capture_output=True,
            text=True,
            timeout=120  # 2 minute timeout
        )
        
        # Combine stdout and stderr
        output = ""
        if result.stdout:
            output += f"STDOUT:\n{result.stdout}\n"
        if result.stderr:
            output += f"STDERR:\n{result.stderr}\n"
        
        if result.returncode == 0:
            return f"✅ Python script executed successfully (exit code: {result.returncode})\n\n{output}" if output else f"✅ Python script executed successfully with no output"
        else:
            return f"❌ Python script failed (exit code: {result.returncode})\n\n{output}"
            
    except subprocess.TimeoutExpired:
        return "❌ Python script execution timed out after 2 minutes"
    except FileNotFoundError:
        return "❌ Python interpreter not found. Please ensure Python is installed and in PATH"
    except Exception as e:
        return f"❌ Error executing Python script: {str(e)}"



if __name__ == "__main__":
    problem_origin_dir = "/Users/machang/Documents/research-work/CellMMAgent/Cellprofiler-Dataset/CellProfiler-Testing"
    testing_problems_dir = "/Users/machang/Documents/research-work/CellMMAgent/CellProfiler-runReact"

    # copy all problems from problem_origin_dir to testing_problems_dir
    import shutil
    # shutil.rmtree(testing_problems_dir, ignore_errors=True)
    shutil.copytree(problem_origin_dir, testing_problems_dir, dirs_exist_ok=True)
    
    all_train_dirs = glob.glob(os.path.join(testing_problems_dir, "*/"))
    example_result_dir = os.path.join(testing_problems_dir, "example_results")

    results_file = os.path.join(testing_problems_dir, "results.txt")
    
    # Load existing results to track which problems have been solved
    existing_results = load_existing_results(results_file)
    print(f"Loaded {len(existing_results)} existing results from {results_file}")
    
    model = init_chat_model("claude-sonnet-4-5-20250929", model_provider="anthropic", max_tokens=5000, temperature=0.0)
    
    # agent = model.bind_tools([cellprofiler, check_unit_test])
    
    # tools = [cellprofiler, check_unit_test]
    
    class WriteFileInput(BaseModel):
        file_path: str = Field(description="Path to the file where content will be written (use absolute paths)")
        content: str = Field(description="Multiline string content to write to a new file (including pipeline files, answer files)")
        
    class CellProfilerInput(BaseModel):
        pipeline_file: str = Field(description="Path to the CellProfiler pipeline file (.cppipe)")
        image_path: str = Field(description="Path to the directory containing input images")
        output_dir: str = Field(description="Path to the directory where output files will be saved")
    
    class ExecutePythonInput(BaseModel):
        file_path: str = Field(description="Path to the Python file to execute (use absolute paths)")
        working_dir: str = Field(default=None, description="Optional working directory to run the script from (defaults to file's directory)")

    cellprofiler_tool = StructuredTool.from_function(cellprofiler,
                                                    name="cellprofiler_execution_tool",
                                                    description=" This function creates a temporary pipeline file from the provided pipeline content and executes it on images in the specified directory. It provides comprehensive status reporting and error handling for pipeline execution workflows.",
                                                    args_schema=CellProfilerInput
                                                     )
    check_unit_test_tool = StructuredTool.from_function(check_unit_test)

    write_file_tool = StructuredTool.from_function(write_file,
                                                    name="write_file_tool",
                                                    description="This function creates a new file at the specified path and writes the provided content to it. If the file already exists, it will be overwritten. The function provides status feedback including a preview of the written content.",
                                                    args_schema=WriteFileInput
                                                    )
    
    read_file_tool = StructuredTool.from_function(read_file)
    
    execute_python_tool = StructuredTool.from_function(execute_python_file,
                                                      name="execute_python_tool",
                                                      description="Execute a Python file and return its output. Runs a Python script and captures both stdout and stderr with comprehensive error handling and timeout management.",
                                                      args_schema=ExecutePythonInput
                                                      )
    
    tools = [cellprofiler_tool, write_file_tool, read_file_tool, execute_python_tool] # test scenario not given, check_unit_test_tool
    
    memory = ConversationBufferWindowMemory(k=5, return_messages=True)

    agent_chain = initialize_agent(
        tools,
        model,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        max_iterations=50,
        verbose=True,
    )

    all_results = []
    for d in all_train_dirs:
        
        if not os.path.exists(os.path.join(d, "ProblemStatement.md")):
            continue
        
        # Check if problem was already tested based on existing results
        if d in existing_results:
            status_text = "PASSED" if existing_results[d] else "FAILED"
            print(f"=== Skipping previously {status_text} problem: {d} ===")
            all_results.append({
                "problem_dir": d,
                "instruction": "Previously tested",
                "passed": existing_results[d],
            })
            continue
        
        # Also check if measurements directory exists (alternative completion indicator)
        if os.path.exists(os.path.join(d, "measurements")):
            print(f"=== Skipping problem with existing measurements: {d} ===")
            continue
        
        print(f"=== Running testing problem: {d} ===")
        
        instruction = open(os.path.join(d, "ProblemStatement.md")).read()
        
        pipeline_initial = glob.glob(os.path.join(d, "*start.cppipe"))
        
        if len(pipeline_initial) == 0:
            original_pipeline = ""
        else:
            original_pipeline= open(os.path.join(pipeline_initial[0])).read()

        # response = agent.invoke(
        #     {"messages": [{"role": "user", "content": instruction}]}
        # )
        
        
        # add the absolute paths of the files in the problem dir to the instruction
        def get_all_files(directory):
            """Get absolute paths of all files in a directory recursively.

            Args:
                directory: Path to the directory to scan for files

            Returns:
                Sorted list of absolute paths to all files found recursively
            """
            all_files = []
            for root, dirs, files in os.walk(directory):
                for file in files:
                    if "ground_truth" in os.path.abspath(os.path.join(root, file)):
                        continue
                    if "unit_test" in os.path.abspath(os.path.join(root, file)):
                        continue
                    all_files.append(os.path.abspath(os.path.join(root, file)))
            return sorted(all_files)
        
        all_files = get_all_files(d)
        file_list_text = "\n".join([f"  - {file}" for file in all_files])

        enhanced_instruction = f"{instruction}\n\nAvailable files with absolute paths:\n{file_list_text} \n\nInitial pipeline file only loading the images:\n```\n{original_pipeline}\n```Generate a new pipeline and test it using the cellprofiler tool. The pipeline is as follows:\n" #Finally, run the unit tests using the check_unit_test tool to see if your solution passes all tests.\n"

        print("=== Enhanced instruction ===")
        print(enhanced_instruction)
        
        input_message = {"role": "user", "content": enhanced_instruction}

        # for step in agent.stream({"messages": [input_message]}, stream_mode="values"):
        #     step["messages"][-1].pretty_print()
        
        # agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

        try:
            agent_chain.invoke(enhanced_instruction)
        except Exception as e:
            print(f"Error during agent execution: {e}")
            with open(results_file, "a") as f:
                f.write(f"Problem: {d}, Passed: False (Error during agent execution: {e})\n")
    
        # response = model.invoke([input_message])
        # print("=== Final response ===")
        # print(response)

        
        pass_test = check_unit_test(d)[1]
        
        all_results.append({
            "problem_dir": d,
            "instruction": instruction,
            "passed": pass_test,
        })
        with open(results_file, "a") as f:
            f.write(f"Problem: {d}, Passed: {pass_test}\n")
    print("=== Summary of all testing problems ===")
    total_problems = len(all_results)
    passed_problems = sum(1 for r in all_results if r['passed'])
    failed_problems = total_problems - passed_problems
    
    print(f"Total problems processed: {total_problems}")
    print(f"Passed: {passed_problems}")
    print(f"Failed: {failed_problems}")
    print(f"Success rate: {passed_problems/total_problems*100:.1f}%" if total_problems > 0 else "Success rate: N/A")
    print("\nDetailed results:")
    
    for r in all_results:
        status = "✅ PASSED" if r['passed'] else "❌ FAILED"
        print(f"{status} - {r['problem_dir']}")
        
    print(f"\nResults saved to: {results_file}")