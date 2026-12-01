"""Failover chain: ordered provider list with trigger evaluation."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.base import BaseProvider
from free_claude_code.providers.runtime.runtime import ProviderRuntime

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FailoverTrigger:
    """A condition that triggers failover."""

    kind: str  # "unavailable", "refusal", "error", "latency"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FailoverConfig:
    """Resolved failover configuration for a model/task."""

    enabled: bool = True
    triggers: tuple[str, ...] = ("unavailable", "refusal", "error")
    policy: tuple[str, ...] = ()  # Ordered provider_ids
    latency_threshold_ms: int | None = None
    refusal_predicate: str | None = None  # Import path to custom detector


class FailoverChain:
    """Manages failover across an ordered list of providers."""

    def __init__(
        self,
        primary_provider_id: str,
        config: FailoverConfig,
        runtime: ProviderRuntime,
        *,
        api_key_number: int = 1,
    ):
        self.primary_provider_id = primary_provider_id
        self.config = config
        self.runtime = runtime
        self.api_key_number = api_key_number
        self._refusal_detector: Callable[[str], bool] | None = None
        if config.refusal_predicate:
            self._load_refusal_predicate(config.refusal_predicate)

    def _load_refusal_predicate(self, import_path: str) -> None:
        """Load custom refusal detector from import path."""
        try:
            module_path, func_name = import_path.rsplit(".", 1)
            module = __import__(module_path, fromlist=[func_name])
            self._refusal_detector = getattr(module, func_name)
            log.info(f"Loaded custom refusal predicate: {import_path}")
        except Exception as e:
            log.warning(f"Failed to load refusal predicate {import_path}: {e}")

    def should_failover(self, trigger: FailoverTrigger) -> bool:
        """Check if a trigger should cause failover."""
        if not self.config.enabled:
            return False
        if trigger.kind not in self.config.triggers:
            return False
        if trigger.kind == "latency" and self.config.latency_threshold_ms:
            latency = trigger.metadata.get("latency_ms", 0)
            return latency > self.config.latency_threshold_ms
        return True

    def detect_refusal(self, response_text: str) -> bool:
        """Check if response contains a refusal."""
        if self._refusal_detector:
            try:
                return self._refusal_detector(response_text)
            except Exception as e:
                log.warning(f"Custom refusal detector failed: {e}")

        # Built-in refusal patterns
        refusal_patterns = [
            "i cannot",
            "i'm unable",
            "i am unable",
            "as an ai",
            "as a language model",
            "i don't have the ability",
            "i don't have access",
            "i'm not able",
            "i am not able",
            "safety guidelines",
            "content policy",
            "violates policy",
            "cannot comply",
            "unable to fulfill",
            "refuse to",
            "i must decline",
        ]
        text_lower = response_text.lower()
        return any(pattern in text_lower for pattern in refusal_patterns)

    async def get_provider_chain(self) -> list[str]:
        """Get ordered list of providers to try (primary + failover)."""
        chain = [self.primary_provider_id]
        for pid in self.config.policy:
            if pid != self.primary_provider_id:
                chain.append(pid)
        return chain

    async def execute_with_failover(
        self,
        execute_fn: Callable[[BaseProvider], AsyncIterator[StreamOutput]],
        *,
        request_text: str = "",
    ) -> AsyncIterator[StreamOutput]:
        """Execute request with failover across provider chain."""
        chain = await self.get_provider_chain()
        last_error: Exception | None = None

        for i, provider_id in enumerate(chain):
            log.info(f"Failover attempt {i+1}/{len(chain)}: {provider_id}")
            try:
                provider = await self.runtime.resolve_provider(
                    provider_id, self.api_key_number
                )

                # Ensure provider is started (lifecycle)
                if hasattr(provider, "startup"):
                    ready = await provider.startup()
                    if not ready:
                        raise RuntimeError(f"Provider {provider_id} failed to start")

                # Execute request
                response_chunks = []
                async for chunk in execute_fn(provider):
                    response_chunks.append(chunk)
                    yield chunk

                # Check for refusal in completed response
                if response_chunks:
                    full_text = "".join(
                        c.text for c in response_chunks if hasattr(c, "text")
                    )
                    if self.detect_refusal(full_text):
                        trigger = FailoverTrigger(
                            kind="refusal", metadata={"response_preview": full_text[:200]}
                        )
                        if self.should_failover(trigger) and i < len(chain) - 1:
                            log.info(
                                f"Refusal detected from {provider_id}, failing over"
                            )
                            continue  # Try next provider

                # Success - no failover needed
                return

            except Exception as e:
                last_error = e
                trigger = self._classify_error(e)
                if self.should_failover(trigger) and i < len(chain) - 1:
                    log.warning(
                        f"Provider {provider_id} failed ({trigger.kind}), trying next: {e}"
                    )
                    continue
                # No more providers or failover not triggered
                break

        # All providers exhausted
        if last_error:
            raise last_error
        raise RuntimeError("Failover chain exhausted with no error")

    def _classify_error(self, error: Exception) -> FailoverTrigger:
        """Classify an exception into a failover trigger."""
        error_str = str(error).lower()

        # Unavailable: connection errors, timeouts, 5xx
        if any(
            kw in error_str
            for kw in [
                "connection",
                "timeout",
                "unreachable",
                "refused",
                "dns",
                "502",
                "503",
                "504",
                "unavailable",
            ]
        ):
            return FailoverTrigger(kind="unavailable")

        # Latency: check for timeout indicators
        if "timeout" in error_str:
            return FailoverTrigger(kind="latency", metadata={"error": str(error)})

        # Error: anything else
        return FailoverTrigger(kind="error", metadata={"error": str(error)})


async def create_failover_chain(
    provider_id: str,
    runtime: ProviderRuntime,
    *,
    api_key_number: int = 1,
) -> FailoverChain | None:
    """Create a failover chain for a provider if configured."""
    from free_claude_code.config.provider_catalog import ProviderDescriptor, PROVIDER_CATALOG

    # Get descriptor
    if provider_id.startswith("custom_"):
        # Custom providers handled elsewhere
        return None

    descriptor = PROVIDER_CATALOG.get(provider_id)
    if not descriptor or not descriptor.failover:
        return None

    return FailoverChain(
        primary_provider_id=provider_id,
        config=descriptor.failover,
        runtime=runtime,
        api_key_number=api_key_number,
    )