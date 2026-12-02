"""Provider lifecycle management: on-demand startup, health checks, inactivity shutdown."""

import asyncio
import logging
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import Any

from free_claude_code.config.provider_catalog import LifecycleConfig
from free_claude_code.providers.provider_state import (
    ProviderState as PersistedProviderState,
    get_state_store,
)

log = logging.getLogger(__name__)


@dataclass
class ProviderState:
    """Runtime state for a managed provider."""

    running: bool = False
    last_activity: float = 0
    startup_task: asyncio.Task | None = None
    health_check_task: asyncio.Task | None = None


class ProviderLifecycleManager:
    """Manages on-demand startup/shutdown for a single provider.

    Adapted from the llama_lifecycle.py pattern:
    - SSH command to start remote service (Task Scheduler / direct launch)
    - Poll health endpoint until ready
    - Track activity and auto-stop after inactivity timeout
    """

    def __init__(
        self,
        provider_id: str,
        config: LifecycleConfig,
        env_overrides: dict[str, str] | None = None,
        state_store=None,
    ):
        self.provider_id = provider_id
        self.config = config
        self.env_overrides = env_overrides or {}
        self._state = ProviderState()
        self._lock = asyncio.Lock()
        self._monitor_task: asyncio.Task | None = None
        self._shutdown = False
        self._state_store = state_store or get_state_store()

        # Load persisted state
        self._load_persisted_state()

    def _load_persisted_state(self) -> None:
        """Load provider state from persistent storage."""
        persisted = self._state_store.get(self.provider_id)
        if persisted:
            self._state.running = persisted.running
            self._state.last_activity = persisted.last_activity
            log.info(
                f"[{self.provider_id}] Loaded persisted state: running={persisted.running}, "
                f"last_activity={persisted.last_activity:.0f}"
            )

    def _save_persisted_state(self) -> None:
        """Save provider state to persistent storage."""
        self._state_store.set_running(self.provider_id, self._state.running)
        self._state_store.update_activity(self.provider_id)
        self._state_store.save()

    def _resolve_command(self, template: str) -> str:
        """Resolve template variables in command using env_overrides and environment."""
        ctx = {**os.environ, **self.env_overrides}
        # Handle missing keys gracefully
        for key, value in ctx.items():
            template = template.replace(f"{{{key}}}", value)
        return template

    async def _run_command(self, command: str) -> tuple[bool, str, str]:
        """Run a shell command asynchronously."""
        resolved = self._resolve_command(command)
        log.info(f"[{self.provider_id}] Running: {resolved}")
        try:
            proc = await asyncio.create_subprocess_shell(
                resolved,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            return proc.returncode == 0, stdout.decode(), stderr.decode()
        except Exception as e:
            log.error(f"[{self.provider_id}] Command failed: {e}")
            return False, "", str(e)

    async def _check_health(self) -> bool:
        """Check provider health via HTTP endpoint."""
        if not self.config.health_check_url:
            return True  # No health check configured = assume healthy
        url = self._resolve_command(self.config.health_check_url)
        try:
            import aiohttp
            timeout = aiohttp.ClientTimeout(total=5)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    return resp.status == 200
        except Exception as e:
            log.debug(f"[{self.provider_id}] Health check failed: {e}")
            return False

    async def start(self) -> bool:
        """Start the provider and wait for health."""
        if not self.config.startup_command:
            log.info(f"[{self.provider_id}] No startup command configured")
            return True

        async with self._lock:
            if self._state.running and await self._check_health():
                return True

            # Cancel any existing startup
            if self._state.startup_task and not self._state.startup_task.done():
                self._state.startup_task.cancel()

            self._state.startup_task = asyncio.create_task(self._start_impl())
            return await self._state.startup_task

    async def _start_impl(self) -> bool:
        """Internal startup implementation."""
        log.info(f"[{self.provider_id}] Starting provider...")
        success, _, stderr = await self._run_command(self.config.startup_command)
        if not success:
            log.error(f"[{self.provider_id}] Startup command failed: {stderr}")
            return False

        log.info(f"[{self.provider_id}] Startup command sent, waiting for health...")

        # Poll for health
        start_time = time.time()
        while time.time() - start_time < self.config.health_check_timeout:
            if await self._check_health():
                log.info(
                    f"[{self.provider_id}] Provider healthy after {time.time() - start_time:.0f}s"
                )
                self._state.running = True
                self._state.last_activity = time.time()
                self._save_persisted_state()
                self._start_monitor()
                return True
            await asyncio.sleep(self.config.health_check_interval)

        log.error(
            f"[{self.provider_id}] Health check timed out after {self.config.health_check_timeout}s"
        )
        return False

    async def stop(self) -> bool:
        """Stop the provider."""
        if not self.config.shutdown_command:
            log.info(f"[{self.provider_id}] No shutdown command configured")
            self._state.running = False
            self._save_persisted_state()
            return True

        async with self._lock:
            self._stop_monitor()
            log.info(f"[{self.provider_id}] Stopping provider...")
            success, _, stderr = await self._run_command(self.config.shutdown_command)
            if not success:
                log.warning(f"[{self.provider_id}] Shutdown command failed: {stderr}")
            self._state.running = False
            self._save_persisted_state()
            return True

    async def ensure_running(self) -> bool:
        """Ensure provider is running, start if needed."""
        async with self._lock:
            if self._state.running and await self._check_health():
                self._state.last_activity = time.time()
                self._save_persisted_state()
                return True
            return await self.start()

    async def health_check(self) -> bool:
        """Check if provider is healthy."""
        healthy = await self._check_health()
        self._state_store.update_health(self.provider_id, healthy)
        self._state_store.save()
        return healthy

    def update_activity(self) -> None:
        """Update last activity timestamp."""
        self._state.last_activity = time.time()
        self._state_store.update_activity(self.provider_id)
        # Don't save on every activity update - too frequent
        # State will be saved on health checks and start/stop

    def _start_monitor(self) -> None:
        """Start inactivity monitor task."""
        if self.config.inactivity_timeout <= 0:
            return
        if self._monitor_task and not self._monitor_task.done():
            return
        self._monitor_task = asyncio.create_task(self._monitor_inactivity())

    def _stop_monitor(self) -> None:
        """Stop inactivity monitor."""
        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()

    async def _monitor_inactivity(self) -> None:
        """Background task to stop provider after inactivity timeout."""
        try:
            while not self._shutdown:
                await asyncio.sleep(30)
                if self._state.running and self._state.last_activity > 0:
                    inactive = time.time() - self._state.last_activity
                    if inactive >= self.config.inactivity_timeout:
                        log.info(
                            f"[{self.provider_id}] No activity for {inactive:.0f}s, stopping..."
                        )
                        await self.stop()
                        break
        except asyncio.CancelledError:
            pass

    async def shutdown(self) -> None:
        """Shutdown the lifecycle manager."""
        self._shutdown = True
        self._stop_monitor()
        if self._state.running:
            await self.stop()

    def get_state(self) -> dict[str, Any]:
        """Get current provider state for management agent."""
        return {
            "provider_id": self.provider_id,
            "running": self._state.running,
            "last_activity": self._state.last_activity,
            "inactivity_timeout": self.config.inactivity_timeout,
            "has_startup": bool(self.config.startup_command),
            "has_shutdown": bool(self.config.shutdown_command),
            "has_health_check": bool(self.config.health_check_url),
        }