"""One closable generation of lazily constructed provider clients."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from functools import partial
from typing import TYPE_CHECKING

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.config.provider_catalog import ProviderDescriptor
from free_claude_code.config.settings import Settings
from free_claude_code.core.async_tasks import run_sync_owned
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.base import BaseProvider
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.lifecycle import ProviderLifecycleManager
from free_claude_code.providers.provider_state import get_state_store

if TYPE_CHECKING:
    from .factory import ProviderFactory

type ProviderConstructor = Callable[
    [str, Settings, ProviderAdmissionRegistry, int, HistoryModeCache],
    Awaitable[BaseProvider],
]
type ProviderLoader = Callable[[], ProviderFactory]
type ProviderClientKey = tuple[str, int]


def _load_constructor(
    provider_id: str,
    provider_loaders: Mapping[str, ProviderLoader],
    settings: Settings,
    api_key_number: int,
) -> Callable[
    [Settings, ProviderAdmissionRegistry, HistoryModeCache | None], BaseProvider
]:
    from .factory import prepare_provider

    return prepare_provider(
        provider_id,
        provider_loaders,
        settings.custom_provider(provider_id)
        if provider_id.startswith("custom_")
        else None,
        api_key_number=api_key_number,
    )


async def create_provider(
    provider_id: str,
    settings: Settings,
    admission_registry: ProviderAdmissionRegistry,
    api_key_number: int = 1,
    history_cache: HistoryModeCache | None = None,
    *,
    provider_loaders: Mapping[str, ProviderLoader] | None = None,
) -> BaseProvider:
    constructor = await run_sync_owned(
        partial(
            _load_constructor,
            provider_id,
            provider_loaders or {},
            settings,
            api_key_number,
        )
    )
    return constructor(settings, admission_registry, history_cache)


class ProviderRuntime:
    """Own provider instances for one immutable settings snapshot."""

    def __init__(
        self,
        settings: Settings,
        admission_registry: ProviderAdmissionRegistry,
        history_cache: HistoryModeCache | None = None,
        providers: MutableMapping[ProviderClientKey, BaseProvider] | None = None,
        *,
        provider_constructor: ProviderConstructor = create_provider,
    ) -> None:
        self.settings = settings
        self._history_cache = (
            history_cache if history_cache is not None else HistoryModeCache()
        )
        self._admission_registry = admission_registry
        self._providers = providers if providers is not None else {}
        self._provider_constructor = provider_constructor
        self._creations: dict[ProviderClientKey, asyncio.Task[BaseProvider]] = {}
        self._closing = False
        self._lifecycle_managers: dict[str, ProviderLifecycleManager] = {}

    def _get_provider_descriptor(self, provider_id: str) -> ProviderDescriptor | None:
        """Get provider descriptor from catalog or custom providers."""
        if provider_id.startswith("custom_"):
            custom = self.settings.custom_provider(provider_id)
            if custom:
                from free_claude_code.config.provider_catalog import LifecycleConfig, FailoverConfig
                # Create a descriptor from custom provider
                return ProviderDescriptor(
                    provider_id=provider_id,
                    display_name=custom.display_name,
                    website_url="",
                    logo_filename="",
                    default_base_url=custom.base_url,
                    lifecycle=custom.lifecycle,
                    failover=custom.failover,
                )
            return None
        from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
        return PROVIDER_CATALOG.get(provider_id)

    def _get_or_create_lifecycle_manager(self, provider_id: str) -> ProviderLifecycleManager | None:
        """Get or create lifecycle manager for provider."""
        if provider_id in self._lifecycle_managers:
            return self._lifecycle_managers[provider_id]

        descriptor = self._get_provider_descriptor(provider_id)
        if not descriptor or not descriptor.lifecycle:
            return None

        lifecycle_config = descriptor.lifecycle
        if not lifecycle_config.startup_command and not lifecycle_config.shutdown_command:
            return None

        # Build env overrides from settings
        env_overrides = {}
        # Add common env vars that might be in templates
        for attr in ["WINDOWS_HOST", "WINDOWS_USER", "LLAMA_TASK_NAME", "SSH_KEY"]:
            if hasattr(self.settings, attr.lower()):
                env_overrides[attr] = getattr(self.settings, attr.lower())
        # Also add ssh_key from lifecycle config if not in settings
        if lifecycle_config.ssh_key and "SSH_KEY" not in env_overrides:
            env_overrides["SSH_KEY"] = lifecycle_config.ssh_key

        manager = ProviderLifecycleManager(provider_id, lifecycle_config, env_overrides, state_store=get_state_store())
        self._lifecycle_managers[provider_id] = manager
        return manager

    def is_cached(self, provider_id: str, api_key_number: int = 1) -> bool:
        """Return whether this provider/key client is already cached."""
        return (provider_id, api_key_number) in self._providers

    async def resolve_provider(
        self, provider_id: str, api_key_number: int = 1
    ) -> BaseProvider:
        """Return an existing provider or create it lazily, ensuring startup."""
        if self._closing:
            raise ApplicationUnavailableError("Provider runtime is shutting down.")
        key = (provider_id, api_key_number)
        if key in self._providers:
            provider = self._providers[key]
        else:
            task = self._creations.get(key)
            if task is None or task.done():
                task = asyncio.create_task(self._construct(key))
                self._creations[key] = task
                task.add_done_callback(partial(self._creation_done, key))
            provider = await asyncio.shield(task)
        # Lazy initialization: ensure provider is started on first use
        if hasattr(provider, '_started') and not provider._started:
            await provider.startup()
            provider._started = True
        return provider

    def _creation_done(
        self, key: ProviderClientKey, task: asyncio.Task[BaseProvider]
    ) -> None:
        if self._creations.get(key) is task:
            del self._creations[key]
        if not task.cancelled():
            task.exception()  # Observe failures even when every caller stopped waiting.

    async def _construct(self, key: ProviderClientKey) -> BaseProvider:
        provider_id, api_key_number = key
        provider = await self._provider_constructor(
            provider_id,
            self.settings,
            self._admission_registry,
            api_key_number,
            self._history_cache,
        )
        # Attach lifecycle manager if configured
        manager = self._get_or_create_lifecycle_manager(provider_id)
        if manager:
            provider._lifecycle_manager = manager
        self._providers[key] = provider
        return provider

    async def cleanup(self) -> None:
        """Release every provider client constructed by this generation."""
        self._closing = True
        creations = tuple(self._creations.values())
        for task in creations:
            if not task.done():
                task.cancel()
        await asyncio.gather(*creations, return_exceptions=True)
        self._creations.clear()
        # Shutdown lifecycle managers
        for manager in self._lifecycle_managers.values():
            await manager.shutdown()
        self._lifecycle_managers.clear()
        errors: list[Exception] = []
        for provider_id, provider in list(self._providers.items()):
            try:
                await provider.cleanup()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(exc)
            else:
                self._providers.pop(provider_id, None)
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            raise ExceptionGroup("One or more provider cleanups failed", errors)

    def get_lifecycle_states(self) -> dict[str, dict]:
        """Get lifecycle states for all managed providers (for management agent)."""
        return {
            pid: manager.get_state()
            for pid, manager in self._lifecycle_managers.items()
        }
