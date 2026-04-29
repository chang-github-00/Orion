import asyncio
import aiohttp
import json

async def test_execute_endpoint():
    """Test the /execute endpoint with proper JSON payloads"""
    print("Testing /execute endpoint on port 4000:")
    print("=" * 50)

    url = "http://192.168.129.128:4000/execute"
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": "user:password",
    }

    # Test payloads to try
    test_payloads = [
        {"command": ["echo", "Hello World"]},
        {"command": ["whoami"]},
        {"command": ["pwd"]},
        {"command": ["ls", "-la"]},
    ]

    async with aiohttp.ClientSession() as session:
        for i, payload in enumerate(test_payloads, 1):
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        cmd_str = " ".join(payload["command"]) if isinstance(payload["command"], list) else payload["command"]
                        print(f"Command {i}: {cmd_str}")
                        print(f"  Output: {data.get('stdout', data.get('output', '')).strip()}")
                        print(f"  Exit code: {data.get('exit_code', data.get('returncode', 'N/A'))}")
                        if data.get('stderr'):
                            print(f"  Error: {data['stderr']}")
                        print()
                    else:
                        print(f"Command {i} failed with status {resp.status}")
            except Exception as e:
                print(f"Command {i} failed with error: {e}")

async def test_is_alive():
    """Test the /is_alive endpoint"""
    print("Testing /is_alive endpoint:")
    print("=" * 30)
    
    url = "http://192.168.129.128:4000/is_alive"
    headers = {"X-API-Key": "user:password"}
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(url, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"Status: {resp.status}")
                    print(f"Response: {json.dumps(data, indent=2)}")
                else:
                    print(f"Failed with status {resp.status}")
        except Exception as e:
            print(f"Error: {e}")
    print()

async def test_session_workflow():
    """Test the full session workflow: create_session -> run_in_session -> close_session"""
    print("Testing session workflow:")
    print("=" * 30)
    
    base_url = "http://192.168.129.128:4000"
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": "user:password",
    }
    
    async with aiohttp.ClientSession() as session:
        # Step 1: Create session
        print("1. Creating session...")
        try:
            async with session.post(f"{base_url}/create_session", json={}, headers=headers) as resp:
                if resp.status == 200:
                    session_data = await resp.json()
                    print(f"   Session created: {json.dumps(session_data, indent=2)}")
                    session_id = session_data.get('session_id', 'default')
                else:
                    print(f"   Failed to create session: {resp.status}")
                    return
        except Exception as e:
            print(f"   Error creating session: {e}")
            return
        
        # Step 2: Run commands in session (state should persist)
        print("\n2. Running commands in session:")
        # Try different payload formats to troubleshoot
        session_commands = [
            # Test 1: Basic command with session_id
            {"command": "echo 'Testing basic echo'", "session_id": session_id},
            # Test 2: Try without session_id (use default)
            {"command": "pwd"},
            # Test 3: Try with different command format
            {"command": ["echo", "test", "array", "format"], "session_id": session_id},
            # Test 4: Try a command that should definitely have output
            {"command": "date", "session_id": session_id},
            # Test 5: Test environment variable persistence
            {"command": "export TEST_VAR='session_test' && echo $TEST_VAR", "session_id": session_id},
        ]
        
        for i, cmd_payload in enumerate(session_commands, 1):
            try:
                async with session.post(f"{base_url}/run_in_session", json=cmd_payload, headers=headers) as resp:
                    print(f"   Command {i}: {cmd_payload['command']}")
                    print(f"     Status: {resp.status}")
                    
                    if resp.status == 200:
                        data = await resp.json()
                        print(f"     Raw response: {json.dumps(data, indent=6)}")
                        
                        # Handle both old nested format and new direct swerex format
                        if 'observation' in data:
                            # Old nested format
                            observation = data.get('observation', {})
                            output = observation.get('content', '').strip()
                            error = observation.get('error', '').strip()
                            exit_code = observation.get('exit_code')
                        else:
                            # New direct swerex format
                            output = data.get('output', '').strip()
                            error = data.get('failure_reason', '').strip()
                            exit_code = data.get('exit_code')
                        
                        if output:
                            print(f"     Output: {output}")
                        else:
                            print(f"     (No output found)")
                            
                        if error:
                            print(f"     Error: {error}")
                            
                        if exit_code is not None:
                            print(f"     Exit code: {exit_code}")
                    else:
                        text = await resp.text()
                        print(f"     Failed response: {text}")
                        
                    print()  # Add spacing between commands
            except Exception as e:
                print(f"   Command {i} error: {e}")
        
        # Step 3: Close session
        print("\n3. Closing session...")
        try:
            close_payload = {"session_id": session_id} if session_id != 'default' else {}
            async with session.post(f"{base_url}/close_session", json=close_payload, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"   Session closed: {json.dumps(data, indent=2)}")
                else:
                    print(f"   Failed to close session: {resp.status}")
        except Exception as e:
            print(f"   Error closing session: {e}")
    print()

async def test_runtime_close():
    """Test the /close endpoint"""
    print("Testing /close endpoint:")
    print("=" * 25)
    
    url = "http://192.168.129.128:4000/close"
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": "user:password",
    }
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(url, json={}, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"Status: {resp.status}")
                    print(f"Response: {json.dumps(data, indent=2)}")
                else:
                    print(f"Failed with status {resp.status}")
        except Exception as e:
            print(f"Error: {e}")
    print()

async def main():
    """Run all tests for the swerex API endpoints on port 4000"""
    print("SWEREX API ENDPOINT TESTING")
    print("Server: http://192.168.129.128:4000")
    print("=" * 60)
    print()
    
    # Test all endpoints
    await test_is_alive()
    await test_execute_endpoint() 
    await test_session_workflow()
    # await test_runtime_close()
    
    print("All tests completed!")

if __name__ == "__main__":
    asyncio.run(main())


















