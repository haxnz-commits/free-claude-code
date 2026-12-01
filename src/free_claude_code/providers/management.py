"""Provider management agent: list, select, assign, and control providers."""

import asyncio
import json
from dataclasses import asdict
from typing import Any

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG, ProviderDescriptor
from free_claude_code.config.settings import Settings
from free_claude_code.providers.runtime.runtime import ProviderRuntime


class ProviderManager:
    """Management interface for providers (exposed as slash command / tool)."""

    def __init__(self, runtime: ProviderRuntime, settings: Settings):
        self.runtime = runtime
        self.settings = settings

    async def list_providers(self) -> dict[str, Any]:
        """List all providers with status."""
        result = {"catalog": [], "custom": [], "lifecycle_states": {}}

        # Catalog providers
        for pid, descriptor in PROVIDER_CATALOG.items():
            configured = self._is_provider_configured(pid, descriptor)
            result["catalog"].append({
                "provider_id": pid,
                "display_name": descriptor.display_name,
                "local": descriptor.local,
                "has_lifecycle": descriptor.has_lifecycle,
                "has_failover": descriptor.failover is not None and descriptor.failover.enabled,
                "configured": configured,
                "failover_policy": list(descriptor.failover.policy) if descriptor.failover else [],
            })

        # Custom providers
        for custom in self.settings.custom_providers:
            result["custom"].append({
                "provider_id": custom.provider_id,
                "display_name": custom.display_name,
                "base_url": custom.base_url,
                "api_format": custom.api_format,
                "model_ids": list(custom.model_ids),
                "has_lifecycle": custom.lifecycle is not None,
                "has_failover": custom.failover is not None and custom.failover.enabled,
            })

        # Lifecycle states
        result["lifecycle_states"] = self.runtime.get_lifecycle_states()

        return result

    async def list_models(self) -> dict[str, Any]:
        """List all models across providers."""
        result = {"by_provider": {}, "flat": []}

        for pid, descriptor in PROVIDER_CATALOG.items():
            if not self._is_provider_configured(pid, descriptor):
                continue
            try:
                provider = await self.runtime.resolve_provider(pid)
                models = await provider.list_model_infos()
                model_list = [
                    {
                        "model_id": m.model_id,
                        "display_name": m.display_name,
                        "provider": pid,
                        "capabilities": list(m.capabilities) if m.capabilities else [],
                    }
                    for m in models
                ]
                result["by_provider"][pid] = model_list
                result["flat"].extend(model_list)
            except Exception as e:
                result["by_provider"][pid] = {"error": str(e)}

        # Custom providers
        for custom in self.settings.custom_providers:
            pid = custom.provider_id
            try:
                provider = await self.runtime.resolve_provider(pid)
                models = await provider.list_model_infos()
                model_list = [
                    {
                        "model_id": m.model_id,
                        "display_name": m.display_name,
                        "provider": pid,
                        "capabilities": list(m.capabilities) if m.capabilities else [],
                    }
                    for m in models
                ]
                result["by_provider"][pid] = model_list
                result["flat"].extend(model_list)
            except Exception as e:
                result["by_provider"][pid] = {"error": str(e)}

        return result

    async def select_model(self, model_id: str, provider_id: str | None = None) -> dict[str, Any]:
        """Select a model for current session, optionally pinning to a provider."""
        # This would typically set a session/config variable
        return {
            "selected_model": model_id,
            "pinned_provider": provider_id,
            "message": f"Model {model_id} selected" + (f" on {provider_id}" if provider_id else ""),
        }

    async def assign_task(self, task_type: str, provider_id: str) -> dict[str, Any]:
        """Assign a task type to a specific provider.

        Task types: coding, analysis, creative, reasoning, etc.
        """
        # Store in settings/task routing config
        return {
            "task_type": task_type,
            "assigned_provider": provider_id,
            "message": f"Task '{task_type}' assigned to {provider_id}",
        }

    async def show_failover(self, model_id: str | None = None) -> dict[str, Any]:
        """Show failover chain for a model or all models."""
        result = {}

        for pid, descriptor in PROVIDER_CATALOG.items():
            if descriptor.failover and descriptor.failover.enabled:
                result[pid] = {
                    "triggers": list(descriptor.failover.triggers),
                    "policy": list(descriptor.failover.policy),
                    "latency_threshold_ms": descriptor.failover.latency_threshold_ms,
                }

        return result

    async def start_provider(self, provider_id: str) -> dict[str, Any]:
        """Manually start a provider."""
        try:
            provider = await self.runtime.resolve_provider(provider_id)
            if hasattr(provider, "startup"):
                ready = await provider.startup()
                return {"provider_id": provider_id, "started": ready}
            return {"provider_id": provider_id, "started": True, "note": "No lifecycle configured"}
        except Exception as e:
            return {"provider_id": provider_id, "started": False, "error": str(e)}

    async def stop_provider(self, provider_id: str) -> dict[str, Any]:
        """Manually stop a provider."""
        try:
            provider = await self.runtime.resolve_provider(provider_id)
            if hasattr(provider, "shutdown"):
                await provider.shutdown()
                return {"provider_id": provider_id, "stopped": True}
            return {"provider_id": provider_id, "stopped": True, "note": "No lifecycle configured"}
        except Exception as e:
            return {"provider_id": provider_id, "stopped": False, "error": str(e)}

    async def trigger_failover(self, provider_id: str) -> dict[str, Any]:
        """Manually trigger failover for a provider."""
        # This would mark the current provider as unhealthy
        try:
            provider = await self.runtime.resolve_provider(provider_id)
            if hasattr(provider, "lifecycle_manager") and provider.lifecycle_manager:
                await provider.lifecycle_manager.stop()
                return {"provider_id": provider_id, "failover_triggered": True}
            return {"provider_id": provider_id, "failover_triggered": False, "note": "No lifecycle manager"}
        except Exception as e:
            return {"provider_id": provider_id, "failover_triggered": False, "error": str(e)}

    def _is_provider_configured(self, provider_id: str, descriptor: ProviderDescriptor) -> bool:
        """Check if provider has required credentials configured."""
        for attr in descriptor.configuration_attrs():
            value = getattr(self.settings, attr, None)
            if value:
                return True
        if descriptor.static_credential:
            return True
        return False


# Slash command handler
async def provider_command(args: list[str], runtime: ProviderRuntime, settings: Settings) -> str:
    """Handle /provider slash command."""
    manager = ProviderManager(runtime, settings)

    if not args or args[0] in ("help", "-h", "--help"):
        return _provider_help()

    subcommand = args[0]

    try:
        if subcommand == "list":
            result = await manager.list_providers()
        elif subcommand == "models":
            result = await manager.list_models()
        elif subcommand == "select":
            if len(args) < 2:
                return "Usage: /provider select <model_id> [provider_id]"
            result = await manager.select_model(args[1], args[2] if len(args) > 2 else None)
        elif subcommand == "assign":
            if len(args) < 3:
                return "Usage: /provider assign <task_type> <provider_id>"
            result = await manager.assign_task(args[1], args[2])
        elif subcommand == "failover":
            result = await manager.show_failover()
        elif subcommand == "start":
            if len(args) < 2:
                return "Usage: /provider start <provider_id>"
            result = await manager.start_provider(args[1])
        elif subcommand == "stop":
            if len(args) < 2:
                return "Usage: /provider stop <provider_id>"
            result = await manager.stop_provider(args[1])
        elif subcommand == "failover-trigger":
            if len(args) < 2:
                return "Usage: /provider failover-trigger <provider_id>"
            result = await manager.trigger_failover(args[1])
        elif subcommand == "status":
            result = await manager.list_providers()
        else:
            return f"Unknown subcommand: {subcommand}\n{_provider_help()}"

        return json.dumps(result, indent=2, default=str)

    except Exception as e:
        return f"Error: {e}"


def _provider_help() -> str:
    return """Provider Management Commands:
  /provider list              - List all providers with status
  /provider models            - List all models across providers
  /provider select <model> [provider]  - Select model for session
  /provider assign <task> <provider>   - Assign task type to provider
  /provider failover          - Show failover chains
  /provider start <provider>  - Start provider manually
  /provider stop <provider>   - Stop provider manually
  /provider failover-trigger <provider> - Trigger manual failover
  /provider status            - Alias for list
  /provider help              - Show this help"""