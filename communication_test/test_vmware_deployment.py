import asyncio
import sys

from sweagent.deployment.vmware import VMwareDeployment, VMwareDeploymentConfig
from swerex.runtime.abstract import CreateBashSessionRequest, BashAction, Command

config = VMwareDeploymentConfig(
    vm_path="/Users/machang/Documents/research-work/os-agent/OSWorld/vmware_vm_data/UbuntuBio/Ubuntu.vmx",
    # vm_path="/Users/MAC54/Documents/CellMMAgent/OSWorld/vmware_vm_data/Ubuntu0/Ubuntu0.vmx",
    vm_user="user",
    vm_password="password",
    port=4000,
    working_directory="/home/user/Documents/WorkingDir",
    timeout=60
)

deployment = VMwareDeployment(config)

async def run_some_stuff(deployment):
    """Test the VMware deployment functionality."""
    print("Testing VMware Deployment:")
    print("=" * 40)
    
    # print("Starting VM and swerex service...")
    # await deployment._stop_swerex_service()  # Ensure clean state
    await deployment.start()  
    runtime = deployment.runtime
    
    print("✓ VM and service started successfully!")
    print(f"✓ Connected to runtime at {deployment._config.host}:{deployment._config.port}")
    print()

    # Issue a few one-off commands, similar to `subprocess.run()`
    print("1. One-off command execution:")
    result = await runtime.execute(Command(command=["echo", "Hello from VMware!"]))
    print(f"   Output: {result.stdout.strip()}")
    print(f"   Return code: {result.exit_code}")
    print()

    # Create a bash session
    print("2. Creating bash session...")
    await runtime.create_session(CreateBashSessionRequest(startup_source=["/home/user/.bashrc"], startup_timeout=10))
    print("   Session created successfully!")
    print()

    # Run commands in the session
    # The difference to the one-off commands is that environment state persists!
    print("3. Running commands in session (state persists):")
    result1 = await runtime.run_in_session(BashAction(command="export VMWARE_TEST='working'"))
    print(f"   Set VMWARE_TEST: {result1.output.strip() if result1.output else 'No output'}")
    
    result2 = await runtime.run_in_session(BashAction(command="echo $VMWARE_TEST"))
    print(f"   Get VMWARE_TEST: {result2.output.strip()}")
    
    result3 = await runtime.run_in_session(BashAction(command="pwd"))
    print(f"   Working dir: {result3.output.strip()}")
    print()

    # Test more complex commands
    print("4. Testing more complex commands:")
    result4 = await runtime.run_in_session(BashAction(command="ls -la | head -5"))
    print(f"   Directory listing (first 5 lines):")
    for line in result4.output.strip().split('\n')[:5]:
        print(f"     {line}")
    print()

    # Test system info
    print("5. VM system information:")
    result5 = await runtime.run_in_session(BashAction(command="uname -a"))
    print(f"   System: {result5.output.strip()}")
    
    result6 = await runtime.run_in_session(BashAction(command="hostname -I"))
    print(f"   IP addresses: {result6.output.strip()}")
    print()

    # Test CellProfiler
    print("6. Testing CellProfiler:")
    result = await runtime.run_in_session(BashAction(command="conda activate python39"))
    print(f"   Activating conda env: {result.output.strip() if result.output else 'No output'}")
    result = await runtime.run_in_session(BashAction(command="cellprofiler --version"))
    print(f"   CellProfiler version: {result.output.strip()}")
    print()
    
    print("Stopping deployment...")
    await deployment.stop()
    print("✓ Deployment stopped successfully!")

if __name__ == "__main__":
    print("Starting VMware deployment test...")
    asyncio.run(run_some_stuff(deployment))