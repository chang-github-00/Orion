#!/usr/bin/env python3

"""
Test orionagents.py import without going through agents.py
"""

import sys
sys.path.insert(0, '/Users/machang/Documents/research-work/CellMMAgent/SWE-agent')

try:
    print("Testing direct import...")
    from sweagent.agent.orionagents import OrionAgent, OrionAgentConfig
    print("✅ Direct import successful!")
    
    # Test config creation
    config = OrionAgentConfig(
        model={'name': 'test', 'per_instance_cost_limit': 1.0},
        type='orion'
    )
    print(f"✅ Config created: {config.type}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()