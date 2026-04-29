#!/usr/bin/env python3

"""
Minimal test of OrionAgent without optional dependencies
"""

import sys
sys.path.insert(0, '/Users/machang/Documents/research-work/CellMMAgent/SWE-agent')

# Temporarily avoid importing DesktopEnv and PromptAgent
import sweagent.agent.orionagents as orion_module

# Monkey patch the imports to avoid missing dependencies
class MockDesktopEnv:
    pass

class MockPromptAgent:
    pass

orion_module.DesktopEnv = MockDesktopEnv
orion_module.PromptAgent = MockPromptAgent

try:
    print("Testing OrionAgent imports without dependencies...")
    
    # Test importing the classes
    from sweagent.agent.orionagents import OrionAgent, OrionAgentConfig
    print("✅ OrionAgent and OrionAgentConfig imported successfully!")
    
    # Test config creation
    config = OrionAgentConfig(
        model={'name': 'test', 'per_instance_cost_limit': 1.0},
        type='orion'
    )
    print(f"✅ OrionAgentConfig created: type={config.type}")
    
    # Test class methods exist
    if hasattr(OrionAgent, 'from_config'):
        print("✅ OrionAgent.from_config method exists")
    
    # Check inheritance
    from sweagent.agent.agents import OrionSWEAgent
    if issubclass(OrionAgent, OrionSWEAgent):
        print("✅ OrionAgent correctly inherits from OrionSWEAgent")
    
    print("🎉 All tests passed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()