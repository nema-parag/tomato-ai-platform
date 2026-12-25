from __future__ import annotations

import asyncio
import hashlib
import random
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from tomato_core.circuit_breaker import CircuitBreakerRegistry
from tomato_core.config import DEFAULT_MODEL_CATALOG, ModelSpec
from tomato_core.providers import BaseProviderAdapter, ProviderError, ProviderResult


CHAOS_RE = re.compile(r"fail-provider=([A-Za-z0-9_\-]+)")


def parse_chaos_fail_providers(chaos_header: Optional[str]) -> set[str]:
    """Supports single or comma-separated targets: 'fail-provider=gemini,groq'."""
    if not chaos_header:
        return set()
    targets: set[str] = set()
    raw_multi = re.findall(r"fail-provider=([A-Za-z0-9_,\-]+)", chaos_header.strip(), re.IGNORECASE)
    for group in raw_multi:
        for name in group.split(","):
            if name.strip():
                targets.add(name.strip().lower())
    return targets


def parse_chaos_fail_provider(chaos_header: Optional[str]) -> Optional[str]:
    targets = parse_chaos_fail_providers(chaos_header)
    return next(iter(sorted(targets)), None)


@dataclass
class RoutePlan:
    candidates: List[ModelSpec]
    policy_used: str
    ab_variant: Optional[str] = None


class PolicyRouter:
    """
    Resolves model/policy -> ordered fallback chain, supports A/B weighted sticky routing,
    live EMA latency tracking for 'fastest' policy, exponential backoff retries,
    per-provider circuit breakers, and isolated X-Tomato-Chaos failure injection.
    """

    def __init__(
        self,
        adapters: Dict[str, BaseProviderAdapter],
        catalog: Optional[Dict[str, ModelSpec]] = None,
        breakers: Optional[CircuitBreakerRegistry] = None,
        max_retries_per_provider: int = 1,
        base_backoff_sec: float = 0.05,
    ) -> None:
        self.adapters = adapters
        self.catalog = catalog or DEFAULT_MODEL_CATALOG
        self.breakers = breakers or CircuitBreakerRegistry()
        self.max_retries_per_provider = max_retries_per_provider
        self.base_backoff_sec = base_backoff_sec
        self._ema_latency_ms: Dict[str, float] = {
            key: spec.base_ttfb_ms for key, spec in self.catalog.items()
        }

    def list_providers(self) -> List[str]:
        return sorted(self.adapters.keys())

    def _active_specs(self) -> List[ModelSpec]:
        return [s for s in self.catalog.values() if s.provider in self.adapters]

    def _record_ema_latency(self, provider: str, model_id: str, latency_ms: float) -> None:
        key = f"{provider}:{model_id}"
        prev = self._ema_latency_ms.get(key, latency_ms)
        self._ema_latency_ms[key] = 0.25 * latency_ms + 0.75 * prev

    def _sort_by_policy(self, specs: List[ModelSpec], policy: str) -> List[ModelSpec]:
        if policy == "fastest":
            return sorted(
                specs,
                key=lambda s: self._ema_latency_ms.get(f"{s.provider}:{s.model_id}", s.base_ttfb_ms),
            )
        if policy == "best_quality":
            return sorted(specs, key=lambda s: (-s.quality_score, s.input_inr_per_1m))
        # Default: cheapest (blended 1:1 input+output cost)
        return sorted(specs, key=lambda s: (s.input_inr_per_1m + s.output_inr_per_1m, s.base_ttfb_ms))

    def _dedupe_by_provider_first(self, ordered: List[ModelSpec]) -> List[ModelSpec]:
        """
        Ensures fallback immediately jumps to a DIFFERENT provider before retrying a
        second model on the same failing provider.
        """
        primary_per_provider: List[ModelSpec] = []
        secondary: List[ModelSpec] = []
        seen_providers: set[str] = set()
        for spec in ordered:
            if spec.provider not in seen_providers:
                seen_providers.add(spec.provider)
                primary_per_provider.append(spec)
            else:
                secondary.append(spec)
        return primary_per_provider + secondary

    def _resolve_ab_variant(
        self, ab_config: Optional[Dict[str, Any]], session_key: str
    ) -> Tuple[Optional[str], Optional[str]]:
        if not ab_config or not ab_config.get("variants"):
            return None, None
        variants = ab_config["variants"]  # e.g. [{"name": "A", "model": "gemini:...", "weight": 70}, ...]
        total = sum(int(v.get("weight", 0)) for v in variants)
        if total <= 0:
            return None, None
        bucket = int(hashlib.sha256(session_key.encode("utf-8")).hexdigest()[:8], 16) % total
        cursor = 0
        for v in variants:
            cursor += int(v.get("weight", 0))
            if bucket < cursor:
                return str(v.get("name")), v.get("model")
        return None, None

    def plan_route(
        self,
        requested_model: str,
        team_policy: str,
        ab_config: Optional[Dict[str, Any]] = None,
        session_key: str = "default",
    ) -> RoutePlan:
        active = self._active_specs()
        if not active:
            raise ProviderError("gateway", 503, "No LLM providers configured", retryable=False)

        ab_variant: Optional[str] = None
        effective_model = requested_model

        # Optional A/B routing when model is auto
        if requested_model in ("auto", "", None) and ab_config:
            ab_variant, ab_model = self._resolve_ab_variant(ab_config, session_key)
            if ab_model:
                effective_model = ab_model

        # Direct match on "provider:model_id" or bare "model_id"
        explicit: Optional[ModelSpec] = None
        if effective_model in self.catalog and self.catalog[effective_model].provider in self.adapters:
            explicit = self.catalog[effective_model]
        else:
            for spec in active:
                if spec.model_id == effective_model:
                    explicit = spec
                    break

        ordered = self._dedupe_by_provider_first(self._sort_by_policy(active, team_policy))
        if explicit is not None:
            candidates = [explicit] + [s for s in ordered if s != explicit]
            return RoutePlan(candidates=candidates, policy_used=team_policy, ab_variant=ab_variant)

        # Unknown model name (including "auto") routes strictly by team policy
        return RoutePlan(candidates=ordered, policy_used=team_policy, ab_variant=ab_variant)

    async def execute_complete(
        self,
        plan: RoutePlan,
        payload: Dict[str, Any],
        timeout_sec: float = 20.0,
        chaos_fail_provider: Optional[str] = None,
        chaos_fail_providers: Optional[set[str]] = None,
        isolate_breaker: bool = False,
    ) -> Tuple[ProviderResult, bool, List[str]]:
        t_exec_start = time.monotonic()
        fallback_chain: List[str] = []
        last_error: Optional[Exception] = None
        chaos_set = set(chaos_fail_providers or ())
        if chaos_fail_provider:
            chaos_set.add(chaos_fail_provider.lower())

        for idx, spec in enumerate(plan.candidates):
            provider = spec.provider
            adapter = self.adapters[provider]
            breaker = self.breakers.get(provider)

            # Request-scoped chaos fault (isolated from global circuit breaker!)
            if provider.lower() in chaos_set:
                fallback_chain.append(f"{provider}:chaos_injected_503")
                last_error = ProviderError(provider, 503, f"Chaos fault injected for {provider}", retryable=True)
                continue

            if not isolate_breaker and not breaker.allow_request():
                fallback_chain.append(f"{provider}:circuit_open")
                last_error = ProviderError(provider, 503, f"Circuit breaker open for {provider}", retryable=True)
                continue

            max_tries = 1 if isolate_breaker else (self.max_retries_per_provider + 1)
            provider_failed_all_tries = True
            for attempt in range(max_tries):
                try:
                    res = await adapter.complete(spec.model_id, payload, timeout_sec=timeout_sec)
                    res.upstream_total_ms = (time.monotonic() - t_exec_start) * 1000.0
                    provider_failed_all_tries = False
                    if not isolate_breaker:
                        breaker.record_success()
                        self._record_ema_latency(provider, spec.model_id, res.provider_latency_ms)
                    fallback_triggered = idx > 0 or len(fallback_chain) > 0
                    return res, fallback_triggered, fallback_chain
                except ProviderError as exc:
                    last_error = exc
                    if not exc.retryable:
                        raise
                    fallback_chain.append(f"{provider}:{exc.status_code}:attempt{attempt+1}")
                    if attempt + 1 < max_tries:
                        delay = self.base_backoff_sec * (2 ** attempt) * (0.5 + random.random() * 0.5)
                        await asyncio.sleep(delay)
                except Exception as exc:
                    last_error = ProviderError(provider, 504, str(exc), retryable=True)
                    fallback_chain.append(f"{provider}:timeout_or_err:attempt{attempt+1}")
                    if attempt + 1 < max_tries:
                        delay = self.base_backoff_sec * (2 ** attempt) * (0.5 + random.random() * 0.5)
                        await asyncio.sleep(delay)
            if provider_failed_all_tries and not isolate_breaker:
                # Record 1 breaker failure per exhausted model call (never double-count retries)
                # Rate-limit 429s from free-tier quotas still fail over immediately, without poisoning the whole provider
                if not (isinstance(last_error, ProviderError) and last_error.status_code == 429):
                    breaker.record_failure()
            if isolate_breaker:
                break  # Shadow traffic targets ONLY the candidate model, never spills into failover providers

        if isinstance(last_error, ProviderError):
            raise last_error
        raise ProviderError("gateway", 503, "All upstream providers failed", retryable=True)

    async def execute_stream_with_first_chunk_fallback(
        self,
        plan: RoutePlan,
        payload: Dict[str, Any],
        timeout_sec: float = 20.0,
        chaos_fail_provider: Optional[str] = None,
        chaos_fail_providers: Optional[set[str]] = None,
    ) -> Tuple[ModelSpec, Dict[str, Any], AsyncIterator[Dict[str, Any]], bool, List[str]]:
        """
        Buffers ONLY the first chunk before committing HTTP SSE headers.
        If a provider fails or hits chaos before emitting its first chunk, transparently
        falls back to the next provider so streaming callers still succeed!
        """
        fallback_chain: List[str] = []
        last_error: Optional[Exception] = None
        chaos_set = set(chaos_fail_providers or ())
        if chaos_fail_provider:
            chaos_set.add(chaos_fail_provider.lower())

        for idx, spec in enumerate(plan.candidates):
            provider = spec.provider
            adapter = self.adapters[provider]
            breaker = self.breakers.get(provider)

            if provider.lower() in chaos_set:
                fallback_chain.append(f"{provider}:chaos_injected_503")
                last_error = ProviderError(provider, 503, f"Chaos fault injected for {provider}", retryable=True)
                continue

            if not breaker.allow_request():
                fallback_chain.append(f"{provider}:circuit_open")
                last_error = ProviderError(provider, 503, f"Circuit breaker open for {provider}", retryable=True)
                continue

            try:
                t_first = time.monotonic()
                agen = adapter.stream(spec.model_id, payload, timeout_sec=timeout_sec)
                first_chunk = await asyncio.wait_for(agen.__anext__(), timeout=timeout_sec)
                ttfb_ms = (time.monotonic() - t_first) * 1000.0
                breaker.record_success()
                self._record_ema_latency(provider, spec.model_id, ttfb_ms)
                fallback_triggered = idx > 0 or len(fallback_chain) > 0
                return spec, first_chunk, agen, fallback_triggered, fallback_chain
            except StopAsyncIteration:
                breaker.record_failure()
                fallback_chain.append(f"{provider}:empty_stream")
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable:
                    raise
                if exc.status_code != 429:
                    breaker.record_failure()
                fallback_chain.append(f"{provider}:{exc.status_code}")
            except Exception as exc:
                last_error = ProviderError(provider, 504, str(exc), retryable=True)
                breaker.record_failure()
                fallback_chain.append(f"{provider}:stream_init_err")

        if isinstance(last_error, ProviderError):
            raise last_error
        raise ProviderError("gateway", 503, "All upstream streaming providers failed", retryable=True)
