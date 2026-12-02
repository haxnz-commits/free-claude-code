"""Shared provider lifecycle contracts.

Ordinary OpenAI-compatible vendors are immutable profiles. Concrete adapter
classes exist only for providers with stateful or algorithmic behavior.
"""

from .base import BaseProvider, ProviderConfig
from .load_balancer import (
    LoadBalanceConfig,
    LoadBalanceStrategy,
    ProviderLoadBalancer,
    ProviderLoadState,
)
from .provider_state import (
    ProviderState,
    ProviderStateStore,
    get_state_store,
    init_provider_state,
)

__all__ = [
    "BaseProvider",
    "ProviderConfig",
    "LoadBalanceConfig",
    "LoadBalanceStrategy",
    "ProviderLoadBalancer",
    "ProviderLoadState",
    "ProviderState",
    "ProviderStateStore",
    "get_state_store",
    "init_provider_state",
]
