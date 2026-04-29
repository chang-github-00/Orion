import asyncio
import platform
import socket
import subprocess
from typing import Optional

from swerex.deployment.remote import RemoteDeployment


def _detect_vmware_type() -> str:
    """Detect VMware type based on platform."""
    if platform.system() == "Darwin":
        return "fusion"
    return "ws"


class VMwareDeploymentConfig:
    def __init__(
        self,
        vm_path: str,
        vm_user: str,
        vm_password: str,
        host: Optional[str] = None,
        port: int = 4000,
        auth_token: Optional[str] = None,
        working_directory: str = "/tmp",
        timeout: int = 30,
        swerex_stop_command: str = "pkill -f swerex-remote",
        vm_type: Optional[str] = None,
        screen_width: int = 1200,
        screen_height: int = 800,
    ):
        self.vm_path = vm_path
        self.vm_user = vm_user
        self.vm_password = vm_password
        self.host = host
        self.port = port
        self.auth_token = f"{vm_user}:{vm_password}" if auth_token is None else auth_token
        self.working_directory = working_directory
        self.timeout = timeout
        self.swerex_stop_command = swerex_stop_command
        self.vm_type = vm_type or _detect_vmware_type()
        self.screen_width = screen_width
        self.screen_height = screen_height


class VMwareDeployment(RemoteDeployment):
    def __init__(self, config: VMwareDeploymentConfig):
        self.vmware_config = config
        self._vm_started = False
        # Initialize parent with dummy values, will be updated in start()
        super().__init__(
            host="localhost",  # Will be updated
            port=config.port,
            auth_token=config.auth_token
        )

    async def start(self):
        """Start the VMware VM and swerex service."""
        await self._start_vm()

        # Set screen resolution using xrandr inside VM
        # not running successfully on macOS VMware Fusion, so commenting out for now and directly change screenshot resolution
        await self._set_vm_resolution(
            self.vmware_config.screen_width,
            self.vmware_config.screen_height
        )

        await self._start_swerex_service()

        # Get VM IP and update config
        vm_ip = await self._get_vm_ip()
        self._config.host = self.vmware_config.host or f"http://{vm_ip}"

        # Wait for swerex service to be ready
        await self._wait_for_swerex_service(vm_ip)

        await super().start()

    async def stop(self):
        """Stop the swerex service and optionally the VM."""
        await super().stop()
        await self._stop_swerex_service()

    async def _start_vm(self):
        """Start the VMware VM if not already running."""
        vm_type = self.vmware_config.vm_type
        try:
            result = subprocess.run(
                ["vmrun", "-T", vm_type, "start", self.vmware_config.vm_path],
                capture_output=True,
                text=True
            )

            if result.returncode == 0 or "already running" in result.stderr:
                self._vm_started = True
                print("VM started or already running.")
            else:
                raise RuntimeError(f"Failed to start VM: {result.stderr}")
        except Exception as e:
            raise RuntimeError(f"Error starting VM: {e}")

    async def _set_vm_resolution(self, width: int, height: int, refresh: int = 60):
        """Set VM screen resolution using xrandr inside the VM.

        This creates a custom modeline using cvt and applies it to the Virtual-1 output.
        Only works on Linux VMs with xrandr and cvt available.
        """
        mode_name = f"{width}x{height}_{refresh}"

        # Use cvt inside the VM to generate accurate modeline, then apply with xrandr
        # cvt output format: Modeline "1200x800_60.00"  79.50  1200 1280 1408 1600  800 803 813 831 -hsync +vsync
        xrandr_cmds = f'''
export DISPLAY=:0

# Get the modeline parameters (strip "Modeline" and the default quoted name)
# sed regex explanation: replace everything up to the closing quote of the default name with nothing.
MODEPARAMS=$(cvt {width} {height} {refresh} | grep Modeline | sed 's/.*Modeline "[^"]*" //')

# Create the mode using the name provided in Python and the params from cvt
xrandr --newmode "{mode_name}" $MODEPARAMS 2>/dev/null || true

# Add and Set
xrandr --addmode Virtual-1 "{mode_name}" 2>/dev/null || true
xrandr --output Virtual-1 --mode "{mode_name}"
'''
        print(f"Setting VM resolution to {width}x{height}...")
        try:
            await self._run_vm_command(xrandr_cmds, timeout=30)
            # Give display time to settle
            await asyncio.sleep(2)
            print(f"VM resolution set to {width}x{height}")
        except Exception as e:
            print(f"Warning: Failed to set VM resolution: {e}")
            # Don't fail the startup, just warn

    async def _start_swerex_service(self):
        """Start the swerex-remote service in the VM."""
        swerex_cmd = self._get_swerex_start_cmd()
        print(f"Starting swerex service with command: {swerex_cmd}")
        await self._run_vm_command_background(swerex_cmd)

    async def _wait_for_swerex_service(self, vm_ip: str, max_retries: int = 60, delay: float = 2.0):
        """Wait for the swerex service to be ready by checking if the port is open."""
        port = self.vmware_config.port
        print(f"Waiting for swerex service at {vm_ip}:{port} (up to {max_retries * delay}s)...")

        for attempt in range(max_retries):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2)
                result = sock.connect_ex((vm_ip, port))
                sock.close()

                if result == 0:
                    print(f"Swerex service ready after {attempt + 1} attempts ({(attempt + 1) * delay}s)")
                    return
            except Exception:
                pass

            if attempt < max_retries - 1:
                if attempt % 10 == 9:  # Print progress every 10 attempts
                    print(f"  Still waiting... ({attempt + 1} attempts, {(attempt + 1) * delay}s)")
                await asyncio.sleep(delay)

        raise RuntimeError(f"Swerex service not ready after {max_retries} attempts ({max_retries * delay}s)")

    async def _stop_swerex_service(self):
        """Stop the swerex-remote service in the VM."""
        await self._run_vm_command(self.vmware_config.swerex_stop_command)

    def _get_swerex_start_cmd(self) -> str:
        """Generate the swerex-remote start command."""
        auth_token = self.vmware_config.auth_token
        working_dir = self.vmware_config.working_directory
        
        # Build the swerex-remote command with parameters
        swerex_args = f"--auth-token {auth_token} --port {self.vmware_config.port}"
        
        # Use the same pattern as Docker deployment with fallback
        cmd = f"cd {working_dir} && ( /home/user/.local/bin/swerex-remote {swerex_args} || (pip install swerex && swerex-remote {swerex_args})) &"
        
        return cmd

    async def _get_vm_ip(self) -> str:
        """Get the VM's IP address using vmrun."""
        vm_type = self.vmware_config.vm_type
        try:
            result = subprocess.run(
                ["vmrun", "-T", vm_type, "getGuestIPAddress", self.vmware_config.vm_path],
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                raise RuntimeError(f"Failed to get VM IP: {result.stderr}")

            ip_address = result.stdout.strip()
            if not ip_address:
                raise RuntimeError("VM IP address is empty")

            return ip_address
        except Exception as e:
            raise RuntimeError(f"Error getting VM IP: {e}")

    async def _run_vm_command(self, command: str, timeout: Optional[int] = None) -> Optional[str]:
        """Run a command inside the VM using vmrun."""
        vm_type = self.vmware_config.vm_type
        timeout = timeout or self.vmware_config.timeout
        try:
            result = subprocess.run(
                ["vmrun", "-T", vm_type, "-gu", self.vmware_config.vm_user,
                 "-gp", self.vmware_config.vm_password,
                 "runScriptInGuest", self.vmware_config.vm_path,
                 "/bin/bash", command],
                capture_output=True,
                text=True,
                timeout=timeout
            )

            if result.returncode != 0:
                raise RuntimeError(f"VM command failed: {result.stderr}")
            return result.stdout.strip()

        except subprocess.TimeoutExpired:
            raise RuntimeError(f"VM command timed out after {timeout}s")
        except Exception as e:
            raise RuntimeError(f"Error running VM command '{command}': {e}")

    async def _run_vm_command_background(self, command: str) -> None:
        """Run a background command inside the VM using vmrun without waiting for completion."""
        vm_type = self.vmware_config.vm_type
        # Strip trailing & since we'll handle backgrounding with nohup
        clean_cmd = command.rstrip(' &').strip()
        # Wrap properly so nohup applies to the whole command
        nohup_cmd = f'nohup bash -c "{clean_cmd}" > /tmp/swerex.log 2>&1 &'
        try:
            result = subprocess.run(
                ["vmrun", "-T", vm_type, "-gu", self.vmware_config.vm_user,
                 "-gp", self.vmware_config.vm_password,
                 "runScriptInGuest", self.vmware_config.vm_path,
                 "/bin/bash", nohup_cmd],
                capture_output=True,
                text=True,
                timeout=30
            )
            print(f"Background command result: {result.returncode}")
            if result.stderr:
                print(f"Stderr: {result.stderr}")

            # Give the background process time to start
            await asyncio.sleep(5)

        except Exception as e:
            raise RuntimeError(f"Error starting background VM command '{command}': {e}")