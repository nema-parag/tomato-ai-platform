from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import numpy as np

from tomato_core.config import DEFAULT_MODEL_CATALOG, Settings
from tomato_core.guardrails import (
    BlockedTopicGuard,
    PIIRedactor,
    build_schema_repair_messages,
    hash_embed,
    validate_json_schema_output,
)
from tomato_core.prompts import PromptRegistry
from tomato_core.providers import (
    AnthropicProviderAdapter,
    BaseProviderAdapter,
    GeminiProviderAdapter,
    GroqProviderAdapter,
    MockProviderAdapter,
    OpenAIProviderAdapter,
    ProviderError,
)
from tomato_core.rate_limit import RateLimiterAndBudgetManager
from tomato_core.router import PolicyRouter, parse_chaos_fail_provider, parse_chaos_fail_providers
from tomato_core.semantic_cache import SemanticCache
from tomato_core.storage import PlatformStore, TeamRecord
from tomato_core.tracing import AsyncTracePipeline


class GatewayHTTPError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers or {}

    def to_openai_body(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "tomato_gateway_error",
                "code": self.code,
            }
        }


@dataclass
class GatewayResponseMeta:
    trace_id: str
    headers: Dict[str, str]
    body: Optional[Dict[str, Any]] = None
    stream: Optional[AsyncIterator[str]] = None


class TomatoGatewayEngine:
    """
    Hot-path orchestrator for Tomato AI Platform:
      1. API key auth -> TeamRecord
      2. Sliding-window per-key RPM + per-team micro-INR & token budgets
      3. Prompt registry resolution (hot-promoted aliases)
      4. Input guardrails: PII redaction (pre-provider & pre-log) + Blocked topics
      5. Tenant-isolated semantic cache lookup (with anti-wrong-answer gates)
      6. Policy routing + A/B routing + Circuit breaker + Fallback + Chaos hook
      7. JSON Schema validation with 1 automatic repair retry
      8. Async non-blocking trace emission + async shadow traffic mirroring
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        store: Optional[PlatformStore] = None,
        adapters: Optional[Dict[str, BaseProviderAdapter]] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.store = store or PlatformStore(
            self.settings.database_url,
            stateless_keys=self.settings.stateless_keys,
            signing_secret=self.settings.signing_secret,
            redis_url=self.settings.redis_url,
        )
        self.rate_limiter = RateLimiterAndBudgetManager(redis_url=self.settings.redis_url)
        self.pii_redactor = PIIRedactor()
        self.topic_guard = BlockedTopicGuard()
        self._embed_lru: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self.embedder_name = "blake2b-local"
        self.cache = SemanticCache(
            default_threshold=self.settings.semantic_cache_threshold,
            default_ttl_sec=self.settings.semantic_cache_ttl_sec,
            timeout_ms=self.settings.semantic_cache_timeout_ms,
            qdrant_url=self.settings.qdrant_url,
            embed_fn=self._build_embed_fn(),
            store=self.store,
        )
        self.prompts = PromptRegistry(self.store)
        self.tracer = AsyncTracePipeline(
            store=self.store,
            max_queue_size=self.settings.trace_queue_max_size,
            redis_url=self.settings.redis_url,
            clickhouse_url=self.settings.clickhouse_url,
        )
        self.adapters = adapters if adapters is not None else self._build_default_adapters()
        self.router = PolicyRouter(adapters=self.adapters, catalog=DEFAULT_MODEL_CATALOG)
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._seeded_teams: set[str] = set()

    def _build_embed_fn(self):
        if not self.settings.use_real_embeddings:
            return None
        if self.settings.gemini_api_key:
            key = self.settings.gemini_api_key
            model = self.settings.gemini_embedding_model
            url = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"
        elif self.settings.openai_api_key:
            key = self.settings.openai_api_key
            model = self.settings.openai_embedding_model
            url = "https://api.openai.com/v1/embeddings"
        else:
            return None

        self.embedder_name = model
        import httpx

        embed_client = httpx.Client(timeout=3.0)

        def _embed(text: str) -> Optional[np.ndarray]:
            cached = self._embed_lru.get(text)
            if cached is not None:
                self._embed_lru.move_to_end(text)
                return cached
            r = embed_client.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "input": text},
            )
            if r.status_code != 200:
                return None
            vec = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
            self._embed_lru[text] = vec
            if len(self._embed_lru) > 512:
                self._embed_lru.popitem(last=False)
            return vec

        return _embed

    def _ensure_team_budget_seeded(self, team_id: str) -> None:
        if team_id in self._seeded_teams or self.rate_limiter._redis is not None:
            return
        self._seeded_teams.add(team_id)
        cur_spend, cur_toks = self.rate_limiter.get_team_usage(team_id)
        if cur_spend == 0 and cur_toks == 0:
            db_micro, db_toks = self.store.get_team_spend_totals(team_id)
            if db_micro > 0 or db_toks > 0:
                self.rate_limiter.seed_team_usage(team_id, spend_inr=db_micro / 1_000_000.0, tokens_used=db_toks)

    def _build_default_adapters(self) -> Dict[str, BaseProviderAdapter]:
        adapters: Dict[str, BaseProviderAdapter] = {}
        for name in self.settings.enabled_providers:
            if self.settings.use_mock_providers:
                adapters[name] = MockProviderAdapter(name=name, simulated_latency_ms=4.0)
            elif name == "openai" and self.settings.openai_api_key:
                adapters[name] = OpenAIProviderAdapter(api_key=self.settings.openai_api_key)
            elif name == "gemini" and self.settings.gemini_api_key:
                adapters[name] = GeminiProviderAdapter(api_key=self.settings.gemini_api_key)
            elif name == "groq" and self.settings.groq_api_key:
                adapters[name] = GroqProviderAdapter(api_key=self.settings.groq_api_key)
            elif name == "anthropic" and self.settings.anthropic_api_key:
                adapters[name] = AnthropicProviderAdapter(api_key=self.settings.anthropic_api_key)
            else:
                adapters[name] = MockProviderAdapter(name=name, simulated_latency_ms=4.0)
        return adapters

    def _spawn_bg(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _extract_bearer_token(self, auth_header: Optional[str]) -> str:
        if not auth_header or not auth_header.lower().startswith("bearer "):
            raise GatewayHTTPError(401, "invalid_api_key", "Missing or malformed Authorization: Bearer token")
        return auth_header.split(" ", 1)[1].strip()

    def _authenticate(self, auth_header: Optional[str]) -> Tuple[TeamRecord, str, str]:
        raw_key = self._extract_bearer_token(auth_header)
        resolved = self.store.resolve_api_key(raw_key)
        if not resolved:
            raise GatewayHTTPError(401, "invalid_api_key", "Invalid or inactive Tomato API key")
        return resolved

    async def _run_shadow_mirror(
        self,
        trace_id: str,
        team: TeamRecord,
        payload: Dict[str, Any],
        primary_provider: str,
        primary_model: str,
        primary_text: str,
        primary_latency_ms: float,
        primary_cost_micro_inr: int,
    ) -> None:
        if not team.shadow_model:
            return
        try:
            plan = self.router.plan_route(team.shadow_model, team_policy=team.routing_policy)
            spec = plan.candidates[0]
            if spec.provider == primary_provider and spec.model_id == primary_model:
                return  # Never waste tokens shadowing a model against itself
            shadow_payload = dict(payload)
            shadow_payload["stream"] = False
            res, _, _ = await self.router.execute_complete(
                plan,
                shadow_payload,
                timeout_sec=self.settings.provider_timeout_sec,
                isolate_breaker=True,
            )
            shadow_text = str(res.response["choices"][0]["message"].get("content") or "")
            shadow_cost = spec.compute_cost_micro_inr(res.prompt_tokens, res.completion_tokens)
            sim = float(np.dot(hash_embed(primary_text), hash_embed(shadow_text)))
            record = {
                "id": f"shd_{uuid.uuid4().hex[:10]}",
                "trace_id": trace_id,
                "team_id": team.team_id,
                "primary_provider": primary_provider,
                "primary_model": primary_model,
                "shadow_provider": res.provider,
                "shadow_model": res.model,
                "primary_latency_ms": round(primary_latency_ms, 2),
                "shadow_latency_ms": round(res.provider_latency_ms, 2),
                "primary_cost_micro_inr": primary_cost_micro_inr,
                "shadow_cost_micro_inr": shadow_cost,
                "semantic_similarity": round(sim, 4),
                "shadow_status": 200,
                "created_at": time.time(),
            }
            await asyncio.to_thread(self.store.insert_shadow_comparison, record)
        except Exception:
            pass

    async def handle_chat_completion(
        self,
        payload: Dict[str, Any],
        auth_header: Optional[str],
        chaos_header: Optional[str] = None,
        session_id: Optional[str] = None,
        prompt_header: Optional[str] = None,
        policy_header: Optional[str] = None,
        cache_control: Optional[str] = None,
    ) -> GatewayResponseMeta:
        t_start = time.monotonic()
        trace_id = f"trc_{uuid.uuid4().hex[:14]}"
        requested_model = str(payload.get("model") or "auto")
        is_stream = bool(payload.get("stream", False))

        # 1. Authenticate
        team, key_hash, key_prefix = self._authenticate(auth_header)
        self._ensure_team_budget_seeded(team.team_id)
        metadata = payload.get("metadata") or {}
        effective_policy = (policy_header or metadata.get("routing_policy") or team.routing_policy).strip().lower()
        if effective_policy not in ("cheapest", "fastest", "best_quality"):
            effective_policy = team.routing_policy

        # 2. Per-key RPM + Per-team budget checks
        rpm_dec = self.rate_limiter.check_rpm(key_hash, team.rpm)
        rate_headers = {
            "X-Tomato-Trace-Id": trace_id,
            "X-Tomato-Cache-Embedder": self.embedder_name,
            "X-RateLimit-Limit": str(rpm_dec.limit),
            "X-RateLimit-Remaining": str(rpm_dec.remaining),
            "X-RateLimit-Reset": str(int(time.time()) + 60),
        }
        if not rpm_dec.allowed:
            rate_headers["Retry-After"] = str(rpm_dec.retry_after_sec)
            self.tracer.emit(
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "team_id": team.team_id,
                    "api_key_prefix": key_prefix,
                    "route_policy": team.routing_policy,
                    "requested_model": requested_model,
                    "status_code": 429,
                    "error_code": rpm_dec.reason,
                    "latency_ms": (time.monotonic() - t_start) * 1000.0,
                    "gateway_overhead_ms": (time.monotonic() - t_start) * 1000.0,
                }
            )
            raise GatewayHTTPError(
                429,
                "rate_limit_exceeded",
                f"Per-key RPM limit ({team.rpm} req/min) exceeded. Retry after {rpm_dec.retry_after_sec}s.",
                headers=rate_headers,
            )

        budget_dec = self.rate_limiter.check_budget(team.team_id, team.budget_micro_inr, team.token_budget)
        if not budget_dec.allowed:
            rate_headers["Retry-After"] = str(budget_dec.retry_after_sec)
            self.tracer.emit(
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "team_id": team.team_id,
                    "api_key_prefix": key_prefix,
                    "route_policy": team.routing_policy,
                    "requested_model": requested_model,
                    "status_code": 429,
                    "error_code": budget_dec.reason,
                    "latency_ms": (time.monotonic() - t_start) * 1000.0,
                    "gateway_overhead_ms": (time.monotonic() - t_start) * 1000.0,
                }
            )
            raise GatewayHTTPError(
                429,
                budget_dec.reason or "budget_exceeded",
                f"Team budget exhausted ({budget_dec.reason}).",
                headers=rate_headers,
            )

        # 3. Prompt Registry injection (if X-Tomato-Prompt or prompt_ref supplied)
        messages = [dict(m) for m in payload.get("messages", [])]
        prompt_ref = prompt_header or payload.get("prompt_ref")
        prompt_version_tag = "none"
        if prompt_ref:
            try:
                resolved_p = self.prompts.resolve(team.team_id, prompt_ref)
                rendered_sys = self.prompts.render(resolved_p["template"], payload.get("prompt_variables"))
                messages = [{"role": "system", "content": rendered_sys}, *messages]
                prompt_version_tag = f"{resolved_p['slug']}@v{resolved_p['version']}"
            except KeyError as exc:
                total_ms = (time.monotonic() - t_start) * 1000.0
                self.tracer.emit(
                    {
                        "trace_id": trace_id,
                        "session_id": session_id,
                        "team_id": team.team_id,
                        "api_key_prefix": key_prefix,
                        "route_policy": team.routing_policy,
                        "requested_model": requested_model,
                        "status_code": 404,
                        "error_code": "prompt_not_found",
                        "latency_ms": total_ms,
                        "gateway_overhead_ms": total_ms,
                    }
                )
                raise GatewayHTTPError(404, "prompt_not_found", str(exc), headers=rate_headers)

        # 4. Input Guardrails: PII Redaction BEFORE provider & BEFORE logs/cache
        sanitized_messages, pii_types = self.pii_redactor.redact_messages(messages)
        # Check blocked topics on user/tool content only so system prompt rules never false-positive
        user_text = " ".join(
            m["content"]
            for m in sanitized_messages
            if m.get("role") in ("user", "tool") and isinstance(m.get("content"), str)
        )
        blocked_hit = self.topic_guard.check(user_text, team.blocked_topics)
        rate_headers["X-Tomato-Prompt-Version"] = prompt_version_tag
        if blocked_hit:
            self.tracer.emit(
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "team_id": team.team_id,
                    "api_key_prefix": key_prefix,
                    "route_policy": team.routing_policy,
                    "requested_model": requested_model,
                    "pii_redacted": pii_types,
                    "status_code": 400,
                    "error_code": f"blocked_topic:{blocked_hit}",
                    "latency_ms": (time.monotonic() - t_start) * 1000.0,
                    "gateway_overhead_ms": (time.monotonic() - t_start) * 1000.0,
                }
            )
            raise GatewayHTTPError(
                400,
                "blocked_topic",
                f"Request blocked by team policy (topic: {blocked_hit}).",
                headers=rate_headers,
            )

        clean_payload = dict(payload)
        clean_payload["messages"] = sanitized_messages

        # 5. Semantic Cache Lookup (tenant-isolated + anti-wrong-answer gates)
        # Chaos requests always bypass cache so automated chaos tests genuinely exercise failover.
        chaos_fail_set = parse_chaos_fail_providers(chaos_header)
        chaos_fail = next(iter(sorted(chaos_fail_set)), None)
        no_cache = bool((cache_control and "no-cache" in cache_control.lower()) or chaos_fail_set)
        tools = clean_payload.get("tools")
        temperature = clean_payload.get("temperature")
        response_format = clean_payload.get("response_format")
        cacheable = (not is_stream) and self.cache.is_cacheable(tools, temperature, sanitized_messages, no_cache)
        partition_key = self.cache.build_partition_key(
            f"{requested_model}:{effective_policy}",
            prompt_version_tag,
            response_format,
        )

        if cacheable:
            hit = self.cache.lookup(
                team_id=team.team_id,
                partition_key=partition_key,
                messages=sanitized_messages,
                threshold=team.cache_threshold,
            )
            if hit is not None:
                cached_resp, sim_score = hit
                total_ms = (time.monotonic() - t_start) * 1000.0
                rate_headers["X-Tomato-Cache"] = f"HIT;score={sim_score}"
                rate_headers["X-Tomato-Overhead-Ms"] = f"{total_ms:.2f}"
                self.tracer.emit(
                    {
                        "trace_id": trace_id,
                        "session_id": session_id,
                        "team_id": team.team_id,
                        "api_key_prefix": key_prefix,
                        "route_policy": effective_policy,
                        "requested_model": requested_model,
                        "resolved_provider": "semantic_cache",
                        "resolved_model": cached_resp.get("model", requested_model),
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "cost_micro_inr": 0,
                        "latency_ms": total_ms,
                        "gateway_overhead_ms": total_ms,
                        "provider_latency_ms": 0.0,
                        "cache_hit": True,
                        "pii_redacted": pii_types,
                        "status_code": 200,
                    }
                )
                return GatewayResponseMeta(trace_id=trace_id, headers=rate_headers, body=cached_resp)
        else:
            self.cache.record_bypass(team.team_id)

        # 6. Policy Routing + Chaos Header + Execution
        plan = self.router.plan_route(
            requested_model=requested_model,
            team_policy=effective_policy,
            ab_config=team.ab_config,
            session_key=session_id or trace_id,
        )

        if is_stream:
            return await self._handle_streaming(
                t_start=t_start,
                trace_id=trace_id,
                session_id=session_id,
                team=team,
                key_prefix=key_prefix,
                requested_model=requested_model,
                plan=plan,
                clean_payload=clean_payload,
                chaos_fail=chaos_fail,
                chaos_fail_set=chaos_fail_set,
                pii_types=pii_types,
                base_headers=rate_headers,
            )

        # Non-streaming execution
        try:
            res, fallback_triggered, fallback_chain = await self.router.execute_complete(
                plan=plan,
                payload=clean_payload,
                timeout_sec=self.settings.provider_timeout_sec,
                chaos_fail_providers=chaos_fail_set,
            )
        except ProviderError as exc:
            total_ms = (time.monotonic() - t_start) * 1000.0
            self.tracer.emit(
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "team_id": team.team_id,
                    "api_key_prefix": key_prefix,
                    "route_policy": plan.policy_used,
                    "requested_model": requested_model,
                    "resolved_provider": exc.provider,
                    "pii_redacted": pii_types,
                    "latency_ms": total_ms,
                    "gateway_overhead_ms": total_ms,
                    "ab_variant": plan.ab_variant,
                    "status_code": exc.status_code,
                    "error_code": "provider_error",
                }
            )
            raise GatewayHTTPError(exc.status_code, "provider_error", exc.message, headers=rate_headers)

        spec = DEFAULT_MODEL_CATALOG.get(f"{res.provider}:{res.model}") or plan.candidates[0]
        total_prompt_tokens = res.prompt_tokens
        total_completion_tokens = res.completion_tokens
        total_provider_ms = res.provider_latency_ms
        total_upstream_ms = res.upstream_total_ms or res.provider_latency_ms
        schema_repaired = False

        # 7. JSON-Schema Output Validation + 1 Auto-Repair Retry (M5)
        if response_format and response_format.get("type") == "json_schema":
            out_content = str(res.response["choices"][0]["message"].get("content") or "")
            val = validate_json_schema_output(out_content, response_format)
            if not val.valid:
                schema_wrapper = response_format.get("json_schema") or {}
                schema_obj = schema_wrapper.get("schema", schema_wrapper)
                repair_payload = dict(clean_payload)
                repair_payload["messages"] = build_schema_repair_messages(
                    sanitized_messages, out_content, schema_obj, val.error_message or "Schema mismatch"
                )
                repair_res, _, _ = await self.router.execute_complete(
                    plan=plan,
                    payload=repair_payload,
                    timeout_sec=self.settings.provider_timeout_sec,
                    chaos_fail_providers=chaos_fail_set,
                )
                total_prompt_tokens += repair_res.prompt_tokens
                total_completion_tokens += repair_res.completion_tokens
                total_provider_ms += repair_res.provider_latency_ms
                total_upstream_ms += repair_res.upstream_total_ms or repair_res.provider_latency_ms
                repaired_content = str(repair_res.response["choices"][0]["message"].get("content") or "")
                val2 = validate_json_schema_output(repaired_content, response_format)
                if not val2.valid:
                    total_ms = (time.monotonic() - t_start) * 1000.0
                    retry_wait_err = max(0.0, total_upstream_ms - total_provider_ms)
                    total_tokens_err = total_prompt_tokens + total_completion_tokens
                    cost_micro_err = spec.compute_cost_micro_inr(total_prompt_tokens, total_completion_tokens)
                    self.rate_limiter.record_usage(team.team_id, cost_micro_err, total_tokens_err)
                    self.tracer.emit(
                        {
                            "trace_id": trace_id,
                            "session_id": session_id,
                            "team_id": team.team_id,
                            "api_key_prefix": key_prefix,
                            "route_policy": plan.policy_used,
                            "requested_model": requested_model,
                            "resolved_provider": res.provider,
                            "resolved_model": res.model,
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "total_tokens": total_tokens_err,
                            "cost_micro_inr": cost_micro_err,
                            "latency_ms": total_ms,
                            "gateway_overhead_ms": max(0.0, total_ms - total_upstream_ms),
                            "provider_latency_ms": total_provider_ms,
                            "retry_wait_ms": retry_wait_err,
                            "pii_redacted": pii_types,
                            "ab_variant": plan.ab_variant,
                            "status_code": 422,
                            "error_code": "schema_validation_failed",
                        }
                    )
                    raise GatewayHTTPError(
                        422,
                        "schema_validation_failed",
                        f"Output failed JSON Schema after 1 repair retry: {val2.error_message}",
                        headers=rate_headers,
                    )
                res = repair_res
                res.response["usage"] = {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "total_tokens": total_prompt_tokens + total_completion_tokens,
                }
                schema_repaired = True

        # Exact provider token & micro-INR accounting
        total_tokens = total_prompt_tokens + total_completion_tokens
        cost_micro_inr = spec.compute_cost_micro_inr(total_prompt_tokens, total_completion_tokens)
        self.rate_limiter.record_usage(team.team_id, cost_micro_inr, total_tokens)

        # Store in semantic cache asynchronously / non-blocking if cacheable (redact any output PII first)
        if cacheable:
            safe_resp = json.loads(json.dumps(res.response))
            for ch in safe_resp.get("choices", []):
                msg_obj = ch.get("message") or {}
                if isinstance(msg_obj.get("content"), str):
                    msg_obj["content"] = self.pii_redactor.redact_text(msg_obj["content"]).redacted_text
            self.cache.store(
                team_id=team.team_id,
                partition_key=partition_key,
                messages=sanitized_messages,
                response_payload=safe_resp,
                ttl_sec=team.cache_ttl_sec,
            )

        total_ms = (time.monotonic() - t_start) * 1000.0
        retry_wait_ms = max(0.0, total_upstream_ms - total_provider_ms)
        overhead_ms = max(0.0, total_ms - total_upstream_ms)
        rate_headers.update(
            {
                "X-Tomato-Provider": res.provider,
                "X-Tomato-Model": res.model,
                "X-Tomato-Policy": plan.policy_used,
                "X-Tomato-Cache": "MISS",
                "X-Tomato-Fallback": "true" if fallback_triggered else "false",
                "X-Tomato-Overhead-Ms": f"{overhead_ms:.2f}",
                "X-Tomato-Retry-Wait-Ms": f"{retry_wait_ms:.2f}",
            }
        )
        if fallback_chain:
            rate_headers["X-Tomato-Fallback-Chain"] = ",".join(fallback_chain)
        if schema_repaired:
            rate_headers["X-Tomato-Schema-Repaired"] = "true"
        if pii_types:
            rate_headers["X-Tomato-PII-Redacted"] = ",".join(pii_types)

        self.tracer.emit(
            {
                "trace_id": trace_id,
                "session_id": session_id,
                "team_id": team.team_id,
                "api_key_prefix": key_prefix,
                "route_policy": plan.policy_used,
                "requested_model": requested_model,
                "resolved_provider": res.provider,
                "resolved_model": res.model,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_tokens,
                "cost_micro_inr": cost_micro_inr,
                "latency_ms": total_ms,
                "gateway_overhead_ms": overhead_ms,
                "provider_latency_ms": total_provider_ms,
                "retry_wait_ms": retry_wait_ms,
                "cache_hit": False,
                "fallback_triggered": fallback_triggered,
                "fallback_chain": fallback_chain,
                "pii_redacted": pii_types,
                "schema_repaired": schema_repaired,
                "ab_variant": plan.ab_variant,
                "status_code": 200,
            }
        )

        # G3: Async Shadow Traffic Mirroring (zero hot-path latency)
        if team.shadow_model and team.shadow_sample_rate > 0 and random.random() <= team.shadow_sample_rate:
            primary_text = str(res.response["choices"][0]["message"].get("content") or "")
            self._spawn_bg(
                self._run_shadow_mirror(
                    trace_id=trace_id,
                    team=team,
                    payload=clean_payload,
                    primary_provider=res.provider,
                    primary_model=res.model,
                    primary_text=primary_text,
                    primary_latency_ms=total_provider_ms,
                    primary_cost_micro_inr=cost_micro_inr,
                )
            )

        return GatewayResponseMeta(trace_id=trace_id, headers=rate_headers, body=res.response)

    async def _handle_streaming(
        self,
        t_start: float,
        trace_id: str,
        session_id: Optional[str],
        team: TeamRecord,
        key_prefix: str,
        requested_model: str,
        plan: Any,
        clean_payload: Dict[str, Any],
        chaos_fail: Optional[str],
        pii_types: List[str],
        base_headers: Dict[str, str],
        chaos_fail_set: Optional[set[str]] = None,
    ) -> GatewayResponseMeta:
        t_pre_prov = time.monotonic()
        pre_overhead_ms = (t_pre_prov - t_start) * 1000.0
        try:
            spec, first_chunk, agen, fallback_triggered, fallback_chain = (
                await self.router.execute_stream_with_first_chunk_fallback(
                    plan=plan,
                    payload=clean_payload,
                    timeout_sec=self.settings.provider_timeout_sec,
                    chaos_fail_provider=chaos_fail,
                    chaos_fail_providers=chaos_fail_set,
                )
            )
        except ProviderError as exc:
            total_ms = (time.monotonic() - t_start) * 1000.0
            self.tracer.emit(
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "team_id": team.team_id,
                    "api_key_prefix": key_prefix,
                    "route_policy": plan.policy_used,
                    "requested_model": requested_model,
                    "resolved_provider": exc.provider,
                    "pii_redacted": pii_types,
                    "latency_ms": total_ms,
                    "gateway_overhead_ms": pre_overhead_ms,
                    "status_code": exc.status_code,
                    "error_code": "provider_stream_error",
                }
            )
            raise GatewayHTTPError(exc.status_code, "provider_error", exc.message, headers=base_headers)

        base_headers.update(
            {
                "X-Tomato-Provider": spec.provider,
                "X-Tomato-Model": spec.model_id,
                "X-Tomato-Policy": plan.policy_used,
                "X-Tomato-Cache": "BYPASS_STREAM",
                "X-Tomato-Fallback": "true" if fallback_triggered else "false",
                "X-Tomato-Overhead-Ms": f"{pre_overhead_ms:.2f}",
            }
        )
        if fallback_chain:
            base_headers["X-Tomato-Fallback-Chain"] = ",".join(fallback_chain)
        if pii_types:
            base_headers["X-Tomato-PII-Redacted"] = ",".join(pii_types)

        async def sse_generator() -> AsyncIterator[str]:
            prompt_tokens = 0
            completion_tokens = 0
            chunk_proc_ms = 0.0
            t_prov_start = t_pre_prov
            stream_err_code: Optional[str] = None

            def _capture_usage(ch: Dict[str, Any]) -> None:
                nonlocal prompt_tokens, completion_tokens
                u = ch.get("usage")
                if u:
                    prompt_tokens = int(u.get("prompt_tokens", prompt_tokens))
                    completion_tokens = int(u.get("completion_tokens", completion_tokens))

            tc0 = time.monotonic()
            _capture_usage(first_chunk)
            line0 = f"data: {json.dumps(first_chunk)}\n\n"
            chunk_proc_ms += (time.monotonic() - tc0) * 1000.0
            yield line0

            try:
                async for ch in agen:
                    tc = time.monotonic()
                    _capture_usage(ch)
                    out_line = f"data: {json.dumps(ch)}\n\n"
                    chunk_proc_ms += (time.monotonic() - tc) * 1000.0
                    yield out_line
            except Exception as exc:
                stream_err_code = "mid_stream_error"
                err_frame = {"error": {"message": str(exc), "code": "mid_stream_error"}}
                yield f"data: {json.dumps(err_frame)}\n\n"
            finally:
                yield "data: [DONE]\n\n"
                total_ms = (time.monotonic() - t_start) * 1000.0
                gateway_overhead_ms = pre_overhead_ms + chunk_proc_ms
                provider_ms = max(0.0, (time.monotonic() - t_prov_start) * 1000.0 - chunk_proc_ms)
                total_tokens = prompt_tokens + completion_tokens
                cost_micro = spec.compute_cost_micro_inr(prompt_tokens, completion_tokens)
                self.rate_limiter.record_usage(team.team_id, cost_micro, total_tokens)
                self.tracer.emit(
                    {
                        "trace_id": trace_id,
                        "session_id": session_id,
                        "team_id": team.team_id,
                        "api_key_prefix": key_prefix,
                        "route_policy": plan.policy_used,
                        "requested_model": requested_model,
                        "resolved_provider": spec.provider,
                        "resolved_model": spec.model_id,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "cost_micro_inr": cost_micro,
                        "latency_ms": total_ms,
                        "gateway_overhead_ms": gateway_overhead_ms,
                        "provider_latency_ms": provider_ms,
                        "cache_hit": False,
                        "fallback_triggered": fallback_triggered,
                        "fallback_chain": fallback_chain,
                        "pii_redacted": pii_types,
                        "ab_variant": plan.ab_variant,
                        "status_code": 502 if stream_err_code else 200,
                        "error_code": stream_err_code,
                    }
                )

        return GatewayResponseMeta(trace_id=trace_id, headers=base_headers, stream=sse_generator())
