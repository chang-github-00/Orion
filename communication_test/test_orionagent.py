#!/usr/bin/env python3

"""
Simple test script to verify OrionAgent imports and basic functionality.
"""

import sys
import os

# Add the sweagent package to the path
sys.path.insert(0, '/Users/machang/Documents/research-work/CellMMAgent/SWE-agent')

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        # Test OrionAgent import
        from sweagent.agent.orionagents import OrionAgent, OrionAgentConfig
        print("✅ OrionAgent and OrionAgentConfig imported successfully")
        
        # Test DesktopEnv import
        from sweagent.operator.desktop_env.desktop_env import DesktopEnv
        print("✅ DesktopEnv imported successfully")
        
        # Test PromptAgent import
        from sweagent.operator.mm_agents.agent import PromptAgent
        print("✅ PromptAgent imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error during import: {e}")
        return False

def test_config_creation():
    """Test that OrionAgentConfig can be created."""
    print("\nTesting OrionAgentConfig creation...")
    
    try:
        from sweagent.agent.orionagents import OrionAgentConfig
        
        # Create minimal config
        config = OrionAgentConfig(
            model={'name': 'test-model', 'per_instance_cost_limit': 1.0},
            type='orion'
        )
        
        print("✅ OrionAgentConfig created successfully")
        print(f"   - Type: {config.type}")
        print(f"   - Name: {config.name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating OrionAgentConfig: {e}")
        return False

def test_agent_class():
    """Test that OrionAgent class can be imported and inspected."""
    print("\nTesting OrionAgent class...")
    
    try:
        from sweagent.agent.orionagents import OrionAgent
        
        # Check if from_config method exists
        if hasattr(OrionAgent, 'from_config'):
            print("✅ OrionAgent.from_config method exists")
        else:
            print("❌ OrionAgent.from_config method missing")
            return False
            
        # Check if it inherits from OrionSWEAgent
        from sweagent.agent.agents import OrionSWEAgent
        if issubclass(OrionAgent, OrionSWEAgent):
            print("✅ OrionAgent correctly inherits from OrionSWEAgent")
        else:
            print("❌ OrionAgent inheritance issue")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Error testing OrionAgent class: {e}")
        return False

def main():
    """Run all tests."""
    print("=== OrionAgent Simple Test ===\n")
    
    tests_passed = 0
    total_tests = 3
    
    if test_imports():
        tests_passed += 1
    
    if test_config_creation():
        tests_passed += 1
        
    if test_agent_class():
        tests_passed += 1
    
    print(f"\n=== Test Results ===")
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())