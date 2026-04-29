from __future__ import annotations

import asyncio
import copy
from datetime import datetime
import json
import logging
import os
import time
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Dict, Literal, Optional
import random
import string
from jinja2 import Template
from pydantic import BaseModel, ConfigDict, Field, model_validator
from simple_parsing.helpers.fields import field
from swerex.exceptions import BashIncorrectSyntaxError, CommandTimeoutError, SwerexException
from tenacity import RetryError
import litellm
from typing_extensions import Self
from unidiff import UnidiffParseError
from types import SimpleNamespace

from sweagent import __version__, get_agent_commit_hash, get_rex_commit_hash, get_rex_version
from sweagent.agent.action_sampler import AbstractActionSampler, ActionSamplerConfig
from sweagent.agent.history_processors import DefaultHistoryProcessor, HistoryProcessor
from sweagent.agent.hooks.abstract import AbstractAgentHook, CombinedAgentHook
from sweagent.agent.models import (
    AbstractModel,
    HumanModel,
    HumanThoughtModel,
    InstanceStats,
    ModelConfig,
    get_model,
)
from sweagent.agent.problem_statement import ProblemStatement, ProblemStatementConfig
from sweagent.agent.reviewer import (
    ChooserRetryLoop,
    RetryLoopConfig,
    ReviewSubmission,
    ScoreRetryLoop,
    get_retry_loop_from_config,
)
from sweagent.environment.swe_env import SWEEnv
from sweagent.exceptions import (
    ContentPolicyViolationError,
    ContextWindowExceededError,
    CostLimitExceededError,
    FormatError,
    TotalCostLimitExceededError,
)
from sweagent.tools.parsing import (
    ActionOnlyParser,
    ThoughtActionParser,
)
from sweagent.tools.tools import ToolConfig, SubagentToolConfig, ToolHandler, LocalToolHandler, UploadRequest, get_tools
from sweagent.types import AgentInfo, AgentRunResult, StepOutput, Trajectory, TrajectoryStep
from sweagent.utils.config import _convert_paths_to_abspath, _strip_abspath_from_dict
from sweagent.utils.jinja_warnings import _warn_probably_wrong_jinja_syntax
from sweagent.utils.log import get_logger
from sweagent.utils.patch_formatter import PatchFormatter
from sweagent.agent.evaluator import get_evaluator, EvaluationConfig  
from sweagent.agent.agents import OrionSWEAgent, OrionSWEAgentConfig, TemplateConfig

from sweagent.operator.desktop_env.desktop_env import DesktopEnv
from sweagent.operator.mm_agents.agent import PromptAgent
from sweagent.utils.log import get_logger


class DesktopAgentConfig(BaseModel):
    """Configuration for the desktop agent."""
    platform: str = "ubuntu"
    model: str = "gpt-4-vision-preview"
    max_tokens: int = 1500
    top_p: float = 0.9
    temperature: float = 0.5
    action_space: str = "computer_13"
    observation_type: str = "screenshot_a11y_tree"
    max_trajectory_length: int = 3
    a11y_tree_max_tokens: int = 10000
    max_steps: int = 50


class OrionAgentConfig(OrionSWEAgentConfig):
    """Configuration object for OrionAgent that extends OrionSWEAgentConfig."""
    
    type: Literal["orion"] = "orion"

    run_mode: Literal["gui", "swe", "swe_gui"] = "swe_gui"

    
    # Override tools to use SubagentToolConfig for GUI subagent support
    tools: SubagentToolConfig = Field(default_factory=lambda: SubagentToolConfig(enable_subagents=True))
    
    # Desktop agent configuration
    desktop_agent: DesktopAgentConfig = Field(default_factory=DesktopAgentConfig)
    
    # OrionAgent-specific template for subagent summarization
    subagent_summary_template: str = ""
    
    # Add any OrionAgent-specific configuration parameters here
    # For example:
    # coco_specific_param: str = "default_value"
    model_config = ConfigDict(extra="forbid")


class OrionAgent(OrionSWEAgent):
    """OrionAgent that inherits from OrionSWEAgent with additional functionality."""
    
    def __init__(
        self,
        *,
        templates,  # TemplateConfig - avoid direct import due to circular dependency
        tools,
        history_processors: list[HistoryProcessor],
        evaluators=None,
        model,
        max_requeries: int = 3,
        name: str = "coco_main",
        max_trajectory_length: int = 1000,
        _catch_errors: bool = True,
        _always_require_zero_exit_code: bool = False,
        action_sampler_config=None,
        _rloop=None,
        config: OrionAgentConfig | None = None,
        run_mode: Literal["gui", "swe", "swe_gui"] = "swe_gui",
        use_workflow_memory: bool = True,
        update_workflow_memory: bool = True,
    ):
        """Initialize OrionAgent with same parameters as OrionSWEAgent."""
        super().__init__(
            templates=templates,
            tools=tools,
            history_processors=history_processors,
            evaluators=evaluators,
            model=model,
            max_requeries=max_requeries,
            name=name,
            max_trajectory_length=max_trajectory_length,
            _catch_errors=_catch_errors,
            _always_require_zero_exit_code=_always_require_zero_exit_code,
            action_sampler_config=action_sampler_config,
            _rloop=_rloop,
            config=config,
            use_workflow_memory=use_workflow_memory,
            update_workflow_memory=update_workflow_memory,
        )
        
        # Add any OrionAgent-specific initialization here
        
        self.run_mode = run_mode
        
        # Initialize subagent_summary_template from config or use default
        default_summary_template = "Generate a summary that includes all the files that have previously been generated and key observations from the GUI interactions."
        self.subagent_summary_template = config.subagent_summary_template if config and config.subagent_summary_template else default_summary_template
        
        # set different emoji for coco agent
        emoji_dict = {
            "gui": "🖥️",
            "swe": "🤖",
            "swe_gui": "🤖🖥️"
        }
        
        self.logger = get_logger(f"orion-agent.{self.name}", emoji=emoji_dict.get(run_mode, "🤖"))
        self.logger.info("OrionAgent initialized")
        
        # initialize desktop env and desktop agent as None, to be set up later
        self.desktop_env: DesktopEnv | None = None
        self.desktop_agent: PromptAgent | None = None
        self._rloop = None

    def load_trajectory(self, traj_path: str | Path, keep_last_n: int = 1000) -> dict:
        """Load a previous trajectory file to resume an unfinished run.

        Restores history, trajectory, info, and model stats from a saved .traj file
        so the agent can continue from where it left off.

        The saved history already contains the system prompt, workflow memory,
        demonstrations, and instance template from the original run, so those
        are NOT re-added.  This method validates their presence and warns if
        any are missing.

        To keep the context window manageable, only the initial messages
        (system_prompt, workflow_memory, instance template) plus the last
        ``keep_last_n`` assistant/observation messages are retained.

        Args:
            traj_path: Path to the .traj file to load.
            keep_last_n: Number of recent assistant + tool/observation messages
                to keep.  Earlier action/observation pairs are dropped.
                Set to 0 or negative to keep everything.

        Returns:
            The raw loaded trajectory data dict.
        """
        traj_path = Path(traj_path)
        if not traj_path.exists():
            raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

        self.logger.info("Loading trajectory from %s", traj_path)
        with open(traj_path, "r") as f:
            data = json.load(f)

        loaded_history = data.get("history", [])

        # --- Validate that essential initial messages are present ----------
        from collections import Counter
        message_type_counts = Counter(
            entry.get("message_type") for entry in loaded_history if isinstance(entry, dict)
        )
        self.logger.info("Loaded history message_type breakdown: %s", dict(message_type_counts))

        if "system_prompt" not in message_type_counts:
            self.logger.warning(
                "Loaded history has NO system_prompt entry — the agent may not behave correctly."
            )
        else:
            self.logger.info("Loaded history contains system_prompt — skipping re-initialization.")

        if "workflow_memory" in message_type_counts:
            self.logger.info("Loaded history contains workflow_memory.")
        else:
            self.logger.info("Loaded history has no workflow_memory (this may be normal).")

        # --- Truncate history to keep context window manageable ------------
        # Split into initial setup messages and action/observation messages.
        # Initial messages have message_type in {system_prompt, workflow_memory}
        # or are the first observation (instance template).
        initial_types = {"system_prompt", "workflow_memory"}
        initial_messages = []
        step_messages = []
        seen_first_observation = False

        for entry in loaded_history:
            mt = entry.get("message_type")
            if mt in initial_types:
                initial_messages.append(entry)
            elif not seen_first_observation and mt == "observation" and entry.get("role") in ("user",):
                # The first user-role observation is the instance template
                initial_messages.append(entry)
                seen_first_observation = True
            else:
                step_messages.append(entry)

        total_step_messages = len(step_messages)
        if keep_last_n > 0 and total_step_messages > keep_last_n:
            dropped = total_step_messages - keep_last_n
            step_messages = step_messages[-keep_last_n:]
            self.logger.info(
                "Truncated loaded history: kept %d initial + last %d step messages "
                "(dropped %d older step messages)",
                len(initial_messages), keep_last_n, dropped,
            )
        else:
            self.logger.info(
                "Loaded history not truncated: %d initial + %d step messages",
                len(initial_messages), total_step_messages,
            )

        # Overwrite current history with the (possibly truncated) loaded one.
        # setup() may have already appended initial messages — those are now replaced.
        self.history = initial_messages + step_messages

        # Restore trajectory
        self._trajectory = data.get("trajectory", [])

        # Restore info
        loaded_info = data.get("info", {})
        self.info = AgentInfo()
        for key, value in loaded_info.items():
            if key != "model_stats":
                self.info[key] = value

        # Restore model stats so cost tracking / limiting continues correctly
        if "model_stats" in loaded_info:
            model_stats = loaded_info["model_stats"]
            try:
                self.model.stats.instance_cost = model_stats.get("instance_cost", 0)
                self.model.stats.tokens_sent = model_stats.get("tokens_sent", 0)
                self.model.stats.tokens_received = model_stats.get("tokens_received", 0)
                self.model.stats.api_calls = model_stats.get("api_calls", 0)
            except AttributeError as e:
                self.logger.warning("Could not fully restore model stats: %s", e)

        # Warn if the trajectory appears to already be complete
        if loaded_info.get("exit_status") is not None:
            self.logger.warning(
                "The loaded trajectory has exit_status=%s — it may already be complete.",
                loaded_info["exit_status"],
            )

        self.logger.info(
            "Resumed trajectory with %d steps, %d history entries (previous cost: $%.2f)",
            len(self._trajectory),
            len(self.history),
            loaded_info.get("model_stats", {}).get("instance_cost", 0),
        )

        return data

    @classmethod
    def from_config(cls, config: OrionAgentConfig):
        # To ensure that all models stay completely independent, we deepcopy the
        # model config, because it lives on as a property in the model, tools, etc.
        config = config.model_copy()
        model = get_model(config.model, config.tools)
        evaluator = get_evaluator(config.evaluation) if hasattr(config, "evaluation") else None
        if evaluator is not None: 
            evaluators = [evaluator]
        else:
            evaluators = None
        
            
        return cls(
            templates=config.templates,
            tools=get_tools(config.tools),
            history_processors=config.history_processors,
            model=model,
            max_requeries=config.max_requeries,
            action_sampler_config=config.action_sampler,
            evaluators=evaluators,
            _rloop=None,
            config = config,
            max_trajectory_length=config.max_trajectory_length,
            run_mode=config.run_mode,
            use_workflow_memory=config.use_workflow_memory,
            update_workflow_memory=config.update_workflow_memory,
        )
        
    def setup(
        self,
        env: SWEEnv,
        problem_statement: ProblemStatement | ProblemStatementConfig,
        desktop_env: DesktopEnv | None = None,
        desktop_agent: PromptAgent | None = None,
        local_dev_path: str | None = None,
        output_dir: Path = Path("."),
        human_instruction: str | None = None,
    ) -> None:
        """Setup the agent for a new instance. This includes
        formatting the system message and adding demonstrations to the history.

        This method is called by `self.run`.
        """
        if type(output_dir) is str:
            output_dir = Path(output_dir)
            
        # if type(local_dev_path) is str:
        #     local_dev_path = PurePosixPath(local_dev_path)
            
        output_dir.mkdir(parents=True, exist_ok=True)

        # apply template configuration to multimodal problem statements
        if hasattr(problem_statement, "type") and problem_statement.type == "swe_bench_multimodal":
            from sweagent.agent.problem_statement import SWEBenchMultimodalProblemStatement

            if isinstance(problem_statement, SWEBenchMultimodalProblemStatement):
                # apply the global disable_image_processing setting if it's not explicitly set
                if not problem_statement.disable_image_processing and self.templates.disable_image_processing:
                    problem_statement.disable_image_processing = True

        self._problem_statement = problem_statement
        self._env = env
        self._human_instruction = human_instruction # store human in the loop instruction, will be automatically added to system prompt

        self.desktop_env = desktop_env
        self.desktop_agent = desktop_agent
        
        # if run_mode is gui or swe_gui, ensure desktop_env and desktop_agent are provided
        if self.run_mode in ["gui", "swe_gui"]:
            if self.desktop_env is None or self.desktop_agent is None:
                raise ValueError("desktop_env and desktop_agent must be provided in 'gui' or 'swe_gui' mode")
        
        iid = self._problem_statement.id
        self.logger.info("Setting up agent for instance %s", iid)

        # Save/reset some attributes
        self.traj_dir = output_dir
        self.traj_path = output_dir / (self._problem_statement.id + ".traj")
        self.logger.info("Trajectory will be saved to %s", self.traj_path)

        self._working_dir = local_dev_path
        
        # Initialize workflow file path
        self._workflow_file_path = output_dir.parent / "workflows.txt"
        self._per_problem_workflow_file_path = output_dir / "workflows.txt"
        
        # self._chook.on_tools_installation_started()
        
        # Initialize the sweagent environment, especially installing the tools & environment variables
        self.tools.install(self._env)
        self._chook.on_setup_attempt()
        self.info = AgentInfo()
        self.info["swe_agent_hash"] = get_agent_commit_hash()
        self.info["swe_agent_version"] = __version__
        self.info["swe_rex_version"] = get_rex_version()
        self.info["swe_rex_hash"] = get_rex_commit_hash()
        assert self._env is not None
        assert self._problem_statement is not None
        self._env.set_env_variables({"LOCAL_DEV_PATH": str(local_dev_path) or ""})
        self._env.set_env_variables({"PROBLEM_STATEMENT": self._problem_statement.get_problem_statement_for_env()})
        
        # setup for proxy if needed
        use_proxy = True
        if use_proxy:
            self._env.set_env_variables({
                "http_proxy": "http://192.168.1.3:7890",
                "https_proxy": "http://192.168.1.3:7890",
                "ftp_proxy": "http://192.168.1.3:7890",
                "no_proxy": "localhost,127.0.0.1",
            })
            # Verify proxy by checking external IP
            ip_output = self._env.communicate("curl -s --max-time 10 ifconfig.me", timeout=15)
            self.logger.info("Proxy check: external IP is %s", ip_output.strip())

        # empty cache for napari
        self._env.execute_command("clean_cache_napari", check=False)
        
        self.add_system_message_to_history()
        self.add_demonstrations_to_history()
        
        
        # Load workflows into memory
        self.load_workflows_into_agent()
        
        self.add_instance_template_to_history(state=self.tools.get_state(self._env))        
        self._chook.on_setup_done()
        
        # Setup retry loop
        if hasattr(self.config, 'retry_loop') and self.config.retry_loop is not None:
            self._rloop = get_retry_loop_from_config(self.config.retry_loop, problem_statement=problem_statement)
            
            
        # Setup subagents stuff if in gui or swe_gui mode -- subagent uses similar to tool calling by the main agent, in pattern [GUI-AGENT] <software> <task>
        

    def add_system_message_to_history(self) -> None:
        """Add system message to history"""
        assert self._problem_statement is not None
        system_msg = Template(self.templates.system_template).render(**self._get_format_dict())
        
        # for human-in-the-loop scenarios, append human instruction to system message
        if self._human_instruction is not None:
            system_msg += f"\n\nAdditional Expert Instruction for this attempt:{self._human_instruction}\n"
        
        self.logger.info(f"SYSTEM ({self.name})\n{system_msg}")
        self._append_history(
            {"role": "system", "content": system_msg, "agent": self.name, "message_type": "system_prompt"}
        )
        
    def _setup_agent(self) -> 'OrionAgent':
        """Setup the agent for the current attempt."""
        if self.config and hasattr(self.config, 'retry_loop') and self.config.retry_loop is not None:
            remaining_budget = self.config.retry_loop.cost_limit - self._total_instance_stats.instance_cost
            if remaining_budget < self.model.config.per_instance_call_limit:
                self.logger.debug("Setting agent per-attempt cost limit to remaining budget: %s", remaining_budget)
                # Update the model's cost limit for this attempt
                self.model.config.per_instance_call_limit = remaining_budget

        # Reset agent state for new attempt
        self.history = []
        self._trajectory = []
        self.add_system_message_to_history()
        self.add_demonstrations_to_history()
        
        self.load_workflows_into_agent()
        
        self.add_instance_template_to_history(state=self.tools.get_state(self._env))
        
        self.info = AgentInfo()
        self.info["swe_agent_hash"] = get_agent_commit_hash()
        self.info["swe_agent_version"] = __version__
        self.info["swe_rex_version"] = get_rex_version()
        self.info["swe_rex_hash"] = get_rex_commit_hash()
        
        return self
    
    def run(
        self,
        env: SWEEnv,
        desktop_env: DesktopEnv,
        problem_statement: ProblemStatement | ProblemStatementConfig,
        desktop_agent: PromptAgent | None = None,
        local_dev_path: str | None = None,
        output_dir: Path = Path("."),
        workflow_file: Optional[Path] = None,
        human_instruction: str | None = None,
        resume_trajectory_path: str | Path | None = None,
    ) -> AgentRunResult:
        """Run the agent on a problem instance. This method contains the
        main loop that repeatedly calls `self._step` until the problem is solved.
        If retry loop is configured, will handle multiple attempts automatically.

        Args:
            env: The environment to run the agent on.
            desktop_env: Desktop environment for GUI actions.
            problem_statement: The problem to solve.
            desktop_agent: Agent for desktop GUI interactions.
            local_dev_path: Path to local development directory.
            output_dir: Directory to save the trajectory to.
            workflow_file: Path to workflow file.
            human_instruction: Additional human instruction for the agent.
            resume_trajectory_path: Path to a .traj file from a previous
                unfinished run. When provided, the agent restores its history,
                trajectory, and model stats from that file and continues
                execution from where it left off.
        """
        if type(output_dir) is str:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.setup(env=env, 
                   problem_statement=problem_statement, 
                   desktop_env=desktop_env, 
                   desktop_agent=desktop_agent, 
                   output_dir=output_dir, 
                   local_dev_path=local_dev_path,
                   human_instruction=human_instruction
                   )

        # Initialize trajectory path for retry logic
        if self._rloop is not None:
            self._traj_path = output_dir / (problem_statement.id + ".traj")
            self._total_instance_attempt_stats = InstanceStats()

        # Run action/observation loop
        self._chook.on_run_start()
        step_output = StepOutput()

        if resume_trajectory_path is not None:
            # Resume from a previous unfinished trajectory.
            # load_trajectory() overwrites self.history, self._trajectory,
            # self.info, and self.model.stats with values from the saved file.
            # The loaded history already contains system_prompt, workflow_memory,
            # demonstrations, and instance template — so we skip _setup_agent().
            self.load_trajectory(resume_trajectory_path)
            self.logger.info(
                "Resuming run from step %d (loaded from %s)",
                len(self._trajectory),
                resume_trajectory_path,
            )
        else:
            self._setup_agent()

        while not step_output.done:
            step_output = self.step()
            self.save_trajectory()
            
            if step_output.done or len(self.trajectory) >= self.max_trajectory_length:
                self.logger.info("Agent successfully completed the task.")
                
                unit_test_result, passed = self.run_unit_tests()
                
                if self._rloop is not None:
                    self._rloop.on_submit(
                        ReviewSubmission(
                            # trajectory=self.trajectory,
                            info=self.info,
                            model_stats=self.model.stats,
                            additional_info=unit_test_result
                        )
                    )
                    if isinstance(self._rloop, ScoreRetryLoop):
                        self.info["review"] = self._rloop.reviews[-1].model_dump()
                
                self._finalize_agent_run()
                step_output.done = True
                
                if self._rloop is not None and self._rloop.retry(trajectory=self.trajectory):
                    assert self._env is not None
                    self._next_attempt()
                    step_output.done = False
                
        # self.save_trajectory(choose=True)
        
        summary = self._generate_summary(self.messages.copy())
        

        
        # Update workflow memory
        workflow = self.update_workflow(self.messages.copy())
            
        self._chook.on_run_done(trajectory=self.trajectory, info=self.info)

        self.logger.info("Trajectory saved to %s", self.traj_path or self._traj_path)

        # Return the best result if retry is configured, otherwise return current result
        if self._rloop is not None and self._attempt_data:
            data = self.get_trajectory_data_with_retry(choose=True)
            # return AgentRunResult(info=data["info"], trajectory=data["trajectory"])
            return SimpleNamespace(info=data["info"], trajectory=data["trajectory"], summary=summary, workflow=workflow)
        else:
            data = self.get_trajectory_data()
            return SimpleNamespace(info=data["info"], trajectory=data["trajectory"], summary=summary, workflow=workflow)


    def run_single_desktop_task(self, task_config: Dict[str, Any], kill_config: Optional[Dict[str, Any]] = None, additional_prompt: Optional[str] = None, max_steps: int = 20, sleep_after_execution: float = 2.0, example_result_dir: str = "./example_results", relaunch=True):
            
        if kill_config and relaunch:
            self.logger.info("Sending kill signal to the desktop environment.")
            self.desktop_env.setup_controller.setup(kill_config)
            time.sleep(2) # wait for 2 seconds to ensure the process is killed
        
        if not relaunch:
            self.logger.info("Relaunch is disabled, assuming the application is already running.")
            task_config["config"] = []  # clear launch commands if not relaunching
        
        self.desktop_env.reset(task_config)
        self.desktop_agent.reset(self.logger)

        time.sleep(3)  # Wait for the environment to be ready
        obs = self.desktop_env._get_obs()  # Get the initial observation
        done = False
        step_idx = 0
        cleanup_code = "clean_x11_connections --mode auto-clean"
        
        self.desktop_env.controller.start_recording()
        while not done and step_idx < max_steps:
            response, actions = self.desktop_agent.predict(
                task_config["instruction"],
                obs,
                additional_prompt=additional_prompt
            )

            if actions is None: # sometimes the agent does not return any action, we treat it as no-op
                actions = ["WAIT"]

            for action in actions:
                self.logger.info("Step %d: %s", step_idx + 1, action)
                try:
                    obs, reward, done, info = self.desktop_env.step(action, sleep_after_execution)
                except Exception as e:
                    self.logger.error("Error occurred while executing action: %s", e)
                    # obs = f"Error occurred while executing action: {e}" # obs needs to have a 'screenshot' key
                    done = False 
                    
                if obs is None or 'screenshot' not in obs or obs['screenshot'] is None:
                    self.logger.error("X11 connection lost or invalid observation received. stopping the task.")
                    done = True
                    break
                else:
                    self.logger.info("Done: %s", done)
                    # Save screenshot and trajectory information
                    # print timestep as a year-date-time string
                    action_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                            "wb") as _f:
                        _f.write(obs['screenshot'])
                    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                        f.write(json.dumps({
                            "step_num": step_idx + 1,
                            "action_timestamp": action_timestamp,
                            "action": action,
                            "done": done,
                            "response": response,
                            "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                        }))
                        f.write("\n")
                if done:
                    self.logger.info("The episode is done.")
                    break
            step_idx += 1
            
            # clean up X11 connections to avoid hanging processes
            if step_idx % 15 == 0:
                self._env.communicate(input=cleanup_code, timeout=300, check=False)
                
        # Stop recording
        self.desktop_env.controller.end_recording(os.path.join(example_result_dir, "session_recording.mp4"))
        
        # clean up X11 connections to avoid hanging processes
        self._env.communicate(input=cleanup_code, timeout=300, check=False)
        
        # Generate summary of observations and files using the desktop agent        
        # add when generating tutorials
        # summary_prompt += " Also include any key code snippets that were tricky to generate, so that they can be added to the workflow for future reference."
        
        summary = self.desktop_agent.generate_summary(
            instruction=getattr(self, 'current_instruction', None), 
            summary_prompt=self.subagent_summary_template
        )
        self.logger.info(f"Summary of the subagent: {summary}")
        
        history = self.desktop_agent.get_history()

        return summary, history

    def run_subagent(self, step, step_idx) -> StepOutput:
        """
        Execute a GUI-based subagent and return the observation for the main agent.
        
        Args:
            step: Step object containing the parsed action
            
        Returns:
            StepOutput with the subagent execution result
        """
        import re
        from sweagent.tools.subagents import get_subagent_manager, parse_subagent_args
        
        if True:
            # 1. Parse the GUI action to extract subagent name and command parameters
            action = step.action.strip()
            # Extract command components from GUI action format: [GUI] <subagent> <instruction> [additional_params]
            # Use DOTALL flag to handle multiline instructions
            
            # check if need to relaunch the subagent, only not relaunch -- kill previous sessions and launch new -- if "continue" is in the action
            relaunch = True
            if "continue" in action.lower(): 
                relaunch = False
            
            gui_pattern = r'\[GUI\]\s+(\w+)\s+(.+)'
            match = re.match(gui_pattern, action, re.DOTALL)
            if not match:
                raise ValueError(f"Invalid GUI action format: {action}")
            subagent_name = match.group(1).lower()
            command_kwargs = {}
            if step.tool_calls:
                command_kwargs = json.loads(step.tool_calls[0]["function"]["arguments"])
            else:
                # command_kwargs = parse_subagent_args(command_obj, remaining_args)
                raise ValueError("No tool_calls found in the step for GUI action.")

            # 2. Get the subagent manager and load the subagent environment configuration
            subagent_manager = self.tools.config.subagent_manager
            available_subagents = subagent_manager.list_subagents()
            initial_subagent_config = eval(subagent_manager.execute_command(subagent_name, **command_kwargs))
            
            # 3. Get kill configuration and prompt for this subagent if available
            kill_subagent_signal_config = eval(subagent_manager.get_kill_config(subagent_name))["config"]
            subagent_prompt = subagent_manager.get_prompt(subagent_name)

            # 4. Execute the subagent using the desktop environment and agent
            
            # setup example result directory

            # random_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=4))
            related_apps = "_".join(initial_subagent_config.get("related_apps", []))
            subagent_id =  f"subagent_step{step_idx}_{related_apps}"

            # Use string paths throughout for consistency
            example_result_dir = os.path.join(str(self.traj_dir), subagent_id)
            os.makedirs(example_result_dir, exist_ok=True)

            initial_subagent_config["id"] = subagent_id
            initial_subagent_config["output_dir"] = example_result_dir

            # write initial config to file
            with open(os.path.join(example_result_dir, "initial_config.json"), "w") as f:
                json.dump(initial_subagent_config, f, indent=2)

            # Record execution start time
            start_time = time.time()

            max_steps = self.desktop_agent.max_steps if hasattr(self.desktop_agent, 'max_steps') else 50
            
            result, history = self.run_single_desktop_task(
                task_config=initial_subagent_config,
                kill_config=kill_subagent_signal_config,
                additional_prompt=subagent_prompt,
                example_result_dir=example_result_dir,
                max_steps=max_steps,
                sleep_after_execution=2.0,
                relaunch=relaunch
            )
            
            # Calculate actual execution time
            execution_time = time.time() - start_time

            # 5. Create the step output with the subagent result as observation
            step.observation = f"Subagent '{subagent_name}' completed. Summary: {result}"
            step.done = False  # Main agent continues
            step.execution_time = execution_time
            step.state = self.tools.get_state(self._env) if self._env else {}

            return step

        # except Exception as e:
        else: # disable try-catch to see the full error, also interfering with tenacity retry
            self.logger.error(f"Error running subagent: {e}")
            error_output = StepOutput(
                action=step.action,
                observation=f"Error executing GUI subagent: {str(e)}",
                done=False,
                execution_time=0.0,
                state=self.tools.get_state(self._env) if self._env else {}
            )
            return error_output

    def handle_action(self, step, step_idx=0):
        if self.run_mode in ["gui", "swe_gui"] and "[GUI]" in step.action:
            if self.desktop_env is None or self.desktop_agent is None:
                raise ValueError("desktop_env and desktop_agent must be set for GUI actions")
            
            # Process GUI actions using the subagent system
            return self.run_subagent(step, step_idx)
        else:
            return super().handle_action(step)
        
    def run_unit_tests(self) -> Dict[str, Any]:
        """Run unit tests from {working_dir}/unit_test.py using the agent's environment"""
        assert self._env is not None, "Environment not initialized"
        assert self._problem_statement is not None, "Problem statement not set"
        
        # Get working directory from problem statement
        unit_test_path = f"{self._working_dir}/unit_test.py"

        passed = False
        if self._env.path_exists(str(unit_test_path)):
            try:
                test_command = f"cd {self._working_dir} && python unit_test.py" 
                self.logger.info(f"Running unit tests: {test_command}")
                
                # Use the environment to execute the command
                unit_test_output = self._env.communicate(input=test_command, timeout=60, check=False)
                
                # add to self.messages
                # self.messages.append({
                #     "role": "user",
                #     "content": unit_test_output,
                #     "agent": self.name,
                #     "message_type": "unit_test"
                # })
                
                if "pass" in unit_test_output.lower() and "fail" not in unit_test_output.lower():
                    passed = True
                return unit_test_output, passed

            except Exception as e:
                
                return "The unit test cannot run. Give score based on your judgement.", passed
        else:
            return "No unit test file found. Give score based on your judgement.", passed

    def github_auto_submission(self, repo_url: str, personal_access_token: str, branch_name: str = "main", attempt_folder: str = None, gitignore_contents: list = None) -> Dict[str, Any]:
        """Automatically push files from working directory to GitHub repository using VM environment.
        
        Args:
            repo_url: GitHub repository URL (e.g., "https://github.com/user/repo.git")
            personal_access_token: GitHub personal access token for authentication
            branch_name: Target branch to push to (default: "main")
            attempt_folder: Name of the folder to create for this attempt (e.g., "attempt_0")
            gitignore_contents: List of gitignore patterns to exclude certain files/patterns
            
        Returns:
            Dict containing push status and details
        """
        from urllib.parse import urlparse
        from datetime import datetime
        import re
        
        assert self._env is not None, "Environment not initialized"
        assert self._working_dir is not None, "Working directory not set"
        
        self.logger.info(f"Starting GitHub auto-submission to {repo_url}")
        
        try:
            # Parse repo URL to inject token
            parsed_url = urlparse(repo_url)
            if parsed_url.scheme not in ['http', 'https']:
                raise ValueError("Repository URL must use http or https protocol")
            
            # Create authenticated URL
            auth_repo_url = f"{parsed_url.scheme}://{personal_access_token}@{parsed_url.netloc}{parsed_url.path}"
            
            # Create temporary directory on VM for git operations
            temp_dir = f"/tmp/github_submission_{int(time.time())}"
            
            self.logger.info("Creating temporary directory on VM...")
            result = self._env.communicate(input=f"mkdir -p {temp_dir}", timeout=30)
            if "error" in result.lower() or "permission denied" in result.lower():
                raise Exception(f"Failed to create temp directory: {result}")
            
            try:
                self.logger.info("Cloning repository...")
                clone_cmd = f"cd {temp_dir} && git clone {auth_repo_url} repo"
                result = self._env.communicate(input=clone_cmd, timeout=600)
                
                if "fatal:" in result or "error:" in result:
                    raise Exception(f"Failed to clone repository: {result}")
                
                repo_dir = f"{temp_dir}/repo"
                
                # Configure git user (required for commits)
                self.logger.info("Configuring git user...")
                git_config_cmds = f"""
cd {repo_dir}
git config user.name "chang-github-00"
git config user.email "15021473236@163.com"
git config --global http.postBuffer 524288000
"""
                result = self._env.communicate(input=git_config_cmds, timeout=60)
                if "error:" in result.lower():
                    self.logger.warning(f"Git config warning: {result}")
                
                # Switch to target branch (main by default)
                self.logger.info(f"Switching to branch: {branch_name}")
                
                # Switch to target branch
                switch_branch_cmd = f"""
cd {repo_dir}
git checkout {branch_name} 2>/dev/null || git checkout -b {branch_name}
"""
                result = self._env.communicate(input=switch_branch_cmd, timeout=60)
                if "error:" in result.lower() and "switched to" not in result.lower():
                    self.logger.warning(f"Branch setup result: {result}")
                
                # Find files larger than 50MB in working directory and add to gitignore
                self.logger.info("Scanning for files larger than 50MB...")
                large_files_cmd = f"""
cd {self._working_dir}
find . -type f -size +50M -exec ls -lh {{}} \; | sed 's|^\./||' 2>/dev/null || true
"""
                large_files_result = self._env.communicate(input=large_files_cmd, timeout=60)
                large_files = [f.strip() for f in large_files_result.strip().split('\n') if f.strip()]
                
                # Create combined .gitignore content
                all_gitignore_patterns = []

                # Add default patterns that should always be ignored
                all_gitignore_patterns.extend([
                    'previous_run/',
                    'previous_run/**',
                ])

                if gitignore_contents:
                    all_gitignore_patterns.extend(gitignore_contents)

                # Add large files to gitignore
                if large_files:
                    self.logger.info(f"Found {len(large_files)} files larger than 50MB, adding to .gitignore")
                    all_gitignore_patterns.extend(large_files)
                
                # Create .gitignore file if we have any content
                if all_gitignore_patterns:
                    self.logger.info(f"Creating .gitignore with {len(all_gitignore_patterns)} patterns...")
                    gitignore_content = '\n'.join(all_gitignore_patterns)
                    # Escape quotes for shell command
                    escaped_content = gitignore_content.replace('"', '\\"')
                    gitignore_cmd = f'cd {repo_dir} && echo "{escaped_content}" > .gitignore'
                    result = self._env.communicate(input=gitignore_cmd, timeout=30)
                
                # Copy files from working directory to repo (excluding .git)
                # If attempt_folder is specified, copy to that subfolder instead of root
                if attempt_folder:
                    target_dir = f"{repo_dir}/{attempt_folder}"
                    self.logger.info(f"Creating attempt folder: {attempt_folder}")
                    mkdir_cmd = f"mkdir -p {target_dir}"
                    self._env.communicate(input=mkdir_cmd, timeout=30)
                else:
                    target_dir = repo_dir
                
                self.logger.info(f"Copying files from working directory: {self._working_dir} to {target_dir}")
                copy_cmd = f"""
cd {self._working_dir}
find . -name '.git' -prune -o -name 'previous_run' -prune -o -type f -print | while read file; do
    dir=$(dirname "$file")
    mkdir -p "{target_dir}/$dir"
    cp "$file" "{target_dir}/$file"
done
"""
                result = self._env.communicate(input=copy_cmd, timeout=300)

                # Also copy directories (but skip .git and previous_run)
                copy_dirs_cmd = f"""
cd {self._working_dir}
find . -name '.git' -prune -o -name 'previous_run' -prune -o -type d -print | while read dir; do
    if [ "$dir" != "." ]; then
        mkdir -p "{target_dir}/$dir"
    fi
done
"""
                result = self._env.communicate(input=copy_dirs_cmd, timeout=60)
                
                # Check if there are changes to commit
                self.logger.info("Checking for changes...")
                status_cmd = f"cd {repo_dir} && git status --porcelain"
                status_result = self._env.communicate(input=status_cmd, timeout=60)
                
                if not status_result.strip():
                    self.logger.info("No changes to commit")
                    # Cleanup
                    self._env.communicate(input=f"rm -rf {temp_dir}", timeout=60)
                    return {
                        "success": True,
                        "message": "No changes to commit",
                        "commit_hash": None
                    }
                
                # Add all changes
                self.logger.info("Adding changes...")
                add_cmd = f"cd {repo_dir} && git add ."
                result = self._env.communicate(input=add_cmd, timeout=300)
                
                # Create commit message with timestamp and attempt info
                if attempt_folder:
                    commit_message = f"OrionAgent auto-submission {attempt_folder} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                else:
                    commit_message = f"OrionAgent auto-submission - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                
                # Commit changes
                self.logger.info("Creating commit...")
                commit_cmd = f'cd {repo_dir} && git commit -m "{commit_message}"'
                result = self._env.communicate(input=commit_cmd, timeout=120)
                
                if "error:" in result.lower() or "fatal:" in result.lower():
                    raise Exception(f"Failed to commit: {result}")
                
                # Get commit hash
                hash_cmd = f"cd {repo_dir} && git rev-parse HEAD"
                commit_hash = self._env.communicate(input=hash_cmd, timeout=30).strip()
                
                self.logger.info(f"Created commit: {commit_hash}")
                
                # Push to remote repository with retry logic
                self.logger.info(f"Pushing to branch: {branch_name}")
                push_cmd = f"cd {repo_dir} && git push origin {branch_name}"
                
                # Retry push operation up to 3 times
                max_retries = 3
                push_result = None
                last_error = None
                
                for attempt in range(max_retries):
                    try:
                        self.logger.info(f"Push attempt {attempt + 1}/{max_retries}")
                        push_result = self._env.communicate(input=push_cmd, timeout=600)
                        
                        if "error:" in push_result.lower() or "fatal:" in push_result.lower():
                            # Check if it's just a warning about new branch
                            if "new branch" not in push_result.lower():
                                last_error = f"Failed to push to repository: {push_result}"
                                if attempt < max_retries - 1:
                                    self.logger.warning(f"Push attempt {attempt + 1} failed, retrying... Error: {last_error}")
                                    time.sleep(2)  # Wait 2 seconds before retry
                                    continue
                                else:
                                    raise Exception(last_error)
                        
                        # Push successful
                        break
                        
                    except Exception as e:
                        last_error = str(e)
                        if attempt < max_retries - 1:
                            self.logger.warning(f"Push attempt {attempt + 1} failed with exception, retrying... Error: {last_error}")
                            time.sleep(2)  # Wait 2 seconds before retry
                        else:
                            raise Exception(f"Failed to push after {max_retries} attempts: {last_error}")
                
                self.logger.info("Successfully pushed changes to GitHub")
                
                return {
                    "success": True,
                    "message": "Successfully pushed changes to GitHub",
                    "commit_hash": commit_hash,
                    "commit_message": commit_message,
                    "branch": branch_name,
                    "repository": repo_url
                }
                
            finally:
                # Cleanup temporary directory
                self.logger.info("Cleaning up temporary directory...")
                cleanup_result = self._env.communicate(input=f"rm -rf {temp_dir}", timeout=60)
                
        except Exception as e:
            error_msg = f"Failed to push to GitHub: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg
            }
        