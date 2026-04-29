"""
Monkey patch for swerex to fix HTTP timeout issue.
The default aiohttp timeout (5 minutes) is too short for long-running commands.
This patch adds proper timeout handling to the remote runtime.
"""
import asyncio
import logging
import random
import uuid
from typing import Any

import aiohttp
from pydantic import BaseModel


def patch_swerex_remote():
    """Patch the RemoteRuntime._request method to add proper timeout."""
    try:
        from swerex.runtime.remote import RemoteRuntime

        original_request = RemoteRuntime._request

        async def patched_request(
            self,
            endpoint: str,
            payload: BaseModel | None,
            output_class: Any,
            num_retries: int = 0
        ):
            """Patched version with proper timeout handling."""
            request_url = f"{self._api_url}/{endpoint}"
            request_id = str(uuid.uuid4())
            headers = self._headers.copy()
            headers["X-Request-ID"] = request_id

            retry_count = 0
            last_exception: Exception | None = None
            retry_delay = 0.1
            backoff_max = 5

            # Calculate timeout based on payload
            # For BashAction, use the command timeout + buffer
            # Otherwise use a very large timeout for long-running operations
            timeout_seconds = None
            if payload and hasattr(payload, 'timeout') and payload.timeout:
                # Add 60 second buffer for network overhead
                timeout_seconds = payload.timeout + 60
            else:
                # Default to a very large timeout (24 hours) for non-timeout actions
                timeout_seconds = 86400

            while retry_count <= num_retries:
                try:
                    # Create ClientTimeout with appropriate values
                    client_timeout = aiohttp.ClientTimeout(
                        total=timeout_seconds,
                        connect=30,  # 30 seconds to establish connection
                        sock_read=timeout_seconds,  # Time to wait for data
                    )

                    async with aiohttp.ClientSession(
                        connector=aiohttp.TCPConnector(force_close=True),
                        timeout=client_timeout
                    ) as session:
                        async with session.post(
                            request_url,
                            json=payload.model_dump() if payload else None,
                            headers=headers,
                        ) as resp:
                            await self._handle_response_errors(resp)
                            return output_class(**await resp.json())

                except Exception as e:
                    last_exception = e
                    retry_count += 1
                    if retry_count <= num_retries:
                        await asyncio.sleep(retry_delay)
                        retry_delay *= 2
                        retry_delay += random.uniform(0, 0.5)
                        retry_delay = min(retry_delay, backoff_max)
                        continue
                    self.logger.error(
                        "Error making request %s after %d retries: %s",
                        request_id, num_retries, e
                    )

            raise last_exception  # type: ignore

        # Apply the patch
        RemoteRuntime._request = patched_request
        print("✓ Swerex timeout patch applied successfully")

    except ImportError as e:
        print(f"Warning: Could not patch swerex: {e}")


# Auto-apply patch when module is imported
patch_swerex_remote()
