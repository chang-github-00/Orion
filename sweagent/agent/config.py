"""Agent configuration and factory functions."""

from __future__ import annotations

from typing import Annotated, TYPE_CHECKING, Union

from pydantic import Field

if TYPE_CHECKING:
    from sweagent.agent.agents import (
        AbstractAgent,
        DefaultAgentConfig,
        OrionSWEAgentConfig,
        RetryAgentConfig,
        ShellAgentConfig,
    )
    from sweagent.agent.orionagents import OrionAgentConfig

# Union type for all agent configurations - using runtime imports to avoid circular dependencies
def _get_agent_config_union():
    from sweagent.agent.agents import DefaultAgentConfig, OrionSWEAgentConfig, RetryAgentConfig, ShellAgentConfig
    from sweagent.agent.orionagents import OrionAgentConfig
    return Annotated[
        Union[DefaultAgentConfig, RetryAgentConfig, ShellAgentConfig, OrionSWEAgentConfig, OrionAgentConfig],
        Field(union_mode="left_to_right")
    ]

# For type hinting during static analysis
if TYPE_CHECKING:
    AgentConfig = Union["DefaultAgentConfig", "RetryAgentConfig", "ShellAgentConfig", "OrionSWEAgentConfig", "OrionAgentConfig"]
else:
    AgentConfig = _get_agent_config_union()


def get_agent_from_config(config: "AgentConfig") -> "AbstractAgent":
    """Factory function to create an agent from its configuration."""
    if config.type == "default":
        from sweagent.agent.agents import DefaultAgent
        return DefaultAgent.from_config(config)
    elif config.type == "local":
        from sweagent.agent.agents import OrionSWEAgent
        return OrionSWEAgent.from_config(config)
    elif config.type == "orion":
        from sweagent.agent.orionagents import OrionAgent
        return OrionAgent.from_config(config)
    elif config.type == "retry":
        from sweagent.agent.agents import RetryAgent
        return RetryAgent.from_config(config)
    elif config.type == "shell":
        from sweagent.agent.extra.shell_agent import ShellAgent
        return ShellAgent.from_config(config)
    else:
        msg = f"Unknown agent type: {config.type}"
        raise ValueError(msg)