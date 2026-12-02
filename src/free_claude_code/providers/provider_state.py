"""Provider state persistence: save/load running provider state across restarts."""

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from free_claude_code.config.provider_catalog import ProviderDescriptor

log = logging.getLogger(__name__)

# Default state file location
DEFAULT_STATE_PATH = Path.home() / ".claude" / "provider_state.json"


@dataclass
class ProviderState:
    """Persisted state for a managed provider."""

    provider_id: str
    running: bool = False
    last_activity: float = 0
    started_at: float | None = None
    last_health_check: float | None = None
    health_status: str = "unknown"  # "healthy", "unhealthy", "unknown"


class ProviderStateStore:
    """Manages persisted provider state."""

    def __init__(self, state_path: Path | None = None):
        self.state_path = state_path or DEFAULT_STATE_PATH
        self._state: dict[str, ProviderState] = {}
        self._dirty = False

    def load(self) -> dict[str, ProviderState]:
        """Load state from disk."""
        if not self.state_path.exists():
            log.debug(f"Provider state file not found: {self.state_path}")
            return {}

        try:
            with open(self.state_path, "r") as f:
                data = json.load(f)
            self._state = {
                pid: ProviderState(**state_data) for pid, state_data in data.items()
            }
            log.info(f"Loaded provider state for {len(self._state)} providers")
            return self._state
        except Exception as e:
            log.warning(f"Failed to load provider state: {e}")
            return {}

    def save(self) -> None:
        """Save state to disk."""
        if not self._dirty:
            return

        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            data = {pid: asdict(state) for pid, state in self._state.items()}
            # Atomic write
            tmp_path = self.state_path.with_suffix(".tmp")
            with open(tmp_path, "w") as f:
                json.dump(data, f, indent=2)
            tmp_path.replace(self.state_path)
            self._dirty = False
            log.debug(f"Saved provider state for {len(self._state)} providers")
        except Exception as e:
            log.error(f"Failed to save provider state: {e}")

    def get(self, provider_id: str) -> ProviderState | None:
        """Get state for a provider."""
        return self._state.get(provider_id)

    def set_running(self, provider_id: str, running: bool) -> None:
        """Update running state."""
        if provider_id not in self._state:
            self._state[provider_id] = ProviderState(provider_id=provider_id)
        state = self._state[provider_id]
        if state.running != running:
            state.running = running
            if running:
                state.started_at = time.time()
            self._dirty = True

    def update_activity(self, provider_id: str) -> None:
        """Update last activity timestamp."""
        if provider_id not in self._state:
            self._state[provider_id] = ProviderState(provider_id=provider_id)
        self._state[provider_id].last_activity = time.time()
        self._dirty = True

    def update_health(self, provider_id: str, healthy: bool) -> None:
        """Update health check status."""
        if provider_id not in self._state:
            self._state[provider_id] = ProviderState(provider_id=provider_id)
        state = self._state[provider_id]
        state.last_health_check = time.time()
        state.health_status = "healthy" if healthy else "unhealthy"
        self._dirty = True

    def get_all(self) -> dict[str, ProviderState]:
        """Get all provider states."""
        return dict(self._state)

    def mark_dirty(self) -> None:
        """Mark state as needing save."""
        self._dirty = True


# Global instance
_state_store: ProviderStateStore | None = None


def get_state_store(state_path: Path | None = None) -> ProviderStateStore:
    """Get the global provider state store."""
    global _state_store
    if _state_store is None:
        _state_store = ProviderStateStore(state_path)
    return _state_store


def init_provider_state(state_path: Path | None = None) -> ProviderStateStore:
    """Initialize and load provider state."""
    store = get_state_store(state_path)
    store.load()
    return store