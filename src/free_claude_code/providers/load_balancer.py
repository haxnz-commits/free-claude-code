"""Load balancer for distributing requests across multiple providers.

Supports round-robin, least-used, and weighted strategies.
Thread-safe counters for tracking in-flight requests.
"""

import logging
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from free_claude_code.config.provider_catalog import ProviderDescriptor

log = logging.getLogger(__name__)


class LoadBalanceStrategy(StrEnum):
    """Load balancing strategy."""

    ROUND_ROBIN = "round_robin"
    LEAST_USED = "least_used"
    WEIGHTED = "weighted"


@dataclass(frozen=True, slots=True)
class LoadBalanceConfig:
    """Load balancing configuration."""

    strategy: LoadBalanceStrategy = LoadBalanceStrategy.LEAST_USED
    weights: dict[str, float] = field(default_factory=dict)
    """Provider name -> weight (for weighted strategy)."""


@dataclass
class ProviderLoadState:
    """Runtime state for a provider in the load balancer."""

    provider_id: str
    weight: float = 1.0
    active_requests: int = 0
    total_requests: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_request_start(self) -> None:
        with self._lock:
            self.active_requests += 1
            self.total_requests += 1

    def mark_request_end(self) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)

    def get_active_requests(self) -> int:
        with self._lock:
            return self.active_requests

    def get_total_requests(self) -> int:
        with self._lock:
            return self.total_requests


class ProviderLoadBalancer:
    """Distributes requests across a list of providers using configurable strategy.

    The load balancer selects a primary provider per request. Failover is handled
    separately by the FailoverChain - this class only handles initial selection.
    """

    def __init__(
        self,
        providers: list[ProviderDescriptor],
        load_balance_config: LoadBalanceConfig | None = None,
    ):
        self._config = load_balance_config or LoadBalanceConfig()
        self._states: dict[str, ProviderLoadState] = {}
        self._round_robin_index = 0
        self._rr_lock = threading.Lock()

        # Initialize states for all providers
        for provider in providers:
            weight = self._config.weights.get(provider.provider_id, 1.0)
            self._states[provider.provider_id] = ProviderLoadState(
                provider_id=provider.provider_id, weight=weight
            )

        log.info(
            f"Initialized load balancer with strategy={self._config.strategy.value}, "
            f"providers={list(self._states.keys())}"
        )

    def select_provider(
        self, model: str | None = None, task_type: str | None = None
    ) -> str | None:
        """Select the next provider based on the configured strategy.

        Args:
            model: Optional model name for logging/context.
            task_type: Optional task type for future strategy extensions.

        Returns:
            Provider ID of selected provider, or None if no providers available.
        """
        if not self._states:
            return None

        strategy = self._config.strategy

        if strategy == LoadBalanceStrategy.ROUND_ROBIN:
            return self._select_round_robin()
        elif strategy == LoadBalanceStrategy.LEAST_USED:
            return self._select_least_used()
        elif strategy == LoadBalanceStrategy.WEIGHTED:
            return self._select_weighted()
        else:
            log.warning(f"Unknown strategy {strategy}, falling back to least_used")
            return self._select_least_used()

    def _select_round_robin(self) -> str:
        """Select next provider in round-robin order."""
        provider_ids = list(self._states.keys())
        with self._rr_lock:
            provider_id = provider_ids[self._round_robin_index % len(provider_ids)]
            self._round_robin_index += 1
        return provider_id

    def _select_least_used(self) -> str:
        """Select provider with fewest active requests."""
        min_active = float("inf")
        selected = None

        for provider_id, state in self._states.items():
            active = state.get_active_requests()
            if active < min_active:
                min_active = active
                selected = provider_id

        return selected or list(self._states.keys())[0]

    def _select_weighted(self) -> str:
        """Select provider based on weights (higher weight = more likely).

        Uses active requests as a tiebreaker - prefer less busy providers
        when weights are equal.
        """
        # Calculate effective weight = base_weight / (1 + active_requests)
        # This naturally prefers less busy providers while respecting weights
        best_score = -1.0
        selected = None

        for provider_id, state in self._states.items():
            active = state.get_active_requests()
            weight = state.weight
            score = weight / (1.0 + active)
            if score > best_score:
                best_score = score
                selected = provider_id

        return selected or list(self._states.keys())[0]

    def mark_request_start(self, provider_id: str) -> None:
        """Mark that a request has started on the given provider."""
        if provider_id in self._states:
            self._states[provider_id].mark_request_start()

    def mark_request_end(self, provider_id: str) -> None:
        """Mark that a request has ended on the given provider."""
        if provider_id in self._states:
            self._states[provider_id].mark_request_end()

    def get_provider_state(self, provider_id: str) -> ProviderLoadState | None:
        """Get the load state for a provider."""
        return self._states.get(provider_id)

    def get_all_states(self) -> dict[str, ProviderLoadState]:
        """Get load states for all providers."""
        return dict(self._states)

    def get_stats(self) -> dict[str, Any]:
        """Get load balancer statistics."""
        return {
            "strategy": self._config.strategy.value,
            "providers": {
                pid: {
                    "active_requests": state.get_active_requests(),
                    "total_requests": state.get_total_requests(),
                    "weight": state.weight,
                }
                for pid, state in self._states.items()
            },
        }

    def add_provider(self, provider: ProviderDescriptor) -> None:
        """Add a new provider to the load balancer."""
        if provider.provider_id not in self._states:
            weight = self._config.weights.get(provider.provider_id, 1.0)
            self._states[provider.provider_id] = ProviderLoadState(
                provider_id=provider.provider_id, weight=weight
            )
            log.info(f"Added provider to load balancer: {provider.provider_id}")

    def remove_provider(self, provider_id: str) -> bool:
        """Remove a provider from the load balancer.

        Returns True if provider was removed, False if not found.
        """
        if provider_id in self._states:
            del self._states[provider_id]
            log.info(f"Removed provider from load balancer: {provider_id}")
            return True
        return False

    def update_weight(self, provider_id: str, weight: float) -> bool:
        """Update the weight for a provider (weighted strategy)."""
        if provider_id in self._states:
            self._states[provider_id].weight = weight
            log.info(f"Updated weight for {provider_id}: {weight}")
            return True
        return False