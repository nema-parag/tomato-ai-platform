from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from typing import Any, Dict, List

from scripts.load_test import run_engine_benchmark
from services.mcp_server.server import TomatoPlatformMCPTools
from services.refund_agent.agent import TomatoRefundAgent
from services.refund_agent.orders_db import MockOrdersDB
from tomato_core.circuit_breaker import BreakerState, ProviderCircuitBreaker
from tomato_core.config import Settings
from tomato_core.evals import EvalRunner
from tomato_core.gateway_engine import GatewayHTTPError, TomatoGatewayEngine
from tomato_core.guardrails import PIIRedactor, verhoeff_compute_checksum
from tomato_core.providers import BaseProviderAdapter, MockProviderAdapter, ProviderError, ProviderResult
from tomato_core.tracing import compute_observability_metrics


class FailingProviderAdapter(BaseProviderAdapter):
    def __init__(self, name: str, status_code: int = 503) -> None:
        self.name = name
        self.status_code = status_code
        self.calls = 0

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        self.calls += 1
        raise ProviderError(self.name, self.status_code, f"Injected {self.status_code}", retryable=True)

    async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0):
        self.calls += 1
        raise ProviderError(self.name, self.status_code, f"Injected stream {self.status_code}", retryable=True)
        yield {}  # pragma: no cover


class SpyProviderAdapter(MockProviderAdapter):
    """Records every sanitized message sent upstream so tests prove zero PII leakage."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name, simulated_latency_ms=1.0)
        self.received_payloads: List[Dict[str, Any]] = []

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        self.received_payloads.append(payload)
        return await super().complete(model, payload, timeout_sec)


class TomatoPlatformTestSuite(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_tomato.db")
        self.settings = Settings(use_mock_providers=True, database_url=self.db_path)
        self.spy_gemini = SpyProviderAdapter("gemini")
        self.spy_openai = SpyProviderAdapter("openai")
        self.spy_anthropic = SpyProviderAdapter("anthropic")
        self.engine = TomatoGatewayEngine(
            settings=self.settings,
            adapters={
                "gemini": self.spy_gemini,
                "openai": self.spy_openai,
                "anthropic": self.spy_anthropic,
            },
        )
        self.engine.tracer.start()
        self.team, self.api_key = self.engine.store.create_team_with_key(
            name="core-support",
            rpm=100,
            budget_inr=100.0,
            routing_policy="cheapest",
            blocked_topics=["weapons", "competitor_pricing"],
        )

    async def asyncTearDown(self) -> None:
        await self.engine.tracer.stop()
        self.engine.store.close()
        self._tmpdir.cleanup()

    async def test_m1_streaming_sse_and_tool_calls(self) -> None:
        # Streaming SSE with unknown model="auto"
        meta = await self.engine.handle_chat_completion(
            payload={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello Tomato gateway streaming test"}],
            },
            auth_header=f"Bearer {self.api_key}",
        )
        assert meta.stream is not None
        frames = [chunk async for chunk in meta.stream]
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(frames[-1], "data: [DONE]\n\n")

        # Tool calls support
        tool_res = await self.engine.handle_chat_completion(
            payload={
                "model": "auto",
                "messages": [{"role": "user", "content": "Check status of ORD-1001"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
                        },
                    }
                ],
            },
            auth_header=f"Bearer {self.api_key}",
        )
        assert tool_res.body is not None
        tcs = tool_res.body["choices"][0]["message"].get("tool_calls")
        self.assertIsNotNone(tcs)
        self.assertEqual(tcs[0]["function"]["name"], "lookup_order")

    async def test_m2_chaos_header_fallback_and_circuit_breaker(self) -> None:
        # 1. Chaos header forces primary provider to fail, request STILL succeeds via fallback
        primary = self.engine.router.plan_route("auto", "cheapest").candidates[0].provider
        res = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Chaos test request"}]},
            auth_header=f"Bearer {self.api_key}",
            chaos_header=f"fail-provider={primary}",
        )
        self.assertNotEqual(res.headers["X-Tomato-Provider"], primary)
        self.assertEqual(res.headers["X-Tomato-Fallback"], "true")
        # Crucial: Chaos must NOT poison the global circuit breaker
        self.assertEqual(self.engine.router.breakers.get(primary).snapshot().state, BreakerState.CLOSED)

        # 2. Streaming chaos failover (buffers first chunk before committing headers)
        s_meta = await self.engine.handle_chat_completion(
            payload={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Stream chaos"}]},
            auth_header=f"Bearer {self.api_key}",
            chaos_header=f"fail-provider={primary}",
        )
        self.assertNotEqual(s_meta.headers["X-Tomato-Provider"], primary)
        assert s_meta.stream is not None
        s_frames = [f async for f in s_meta.stream]
        self.assertEqual(s_frames[-1], "data: [DONE]\n\n")

        # 3. Real 3-state circuit breaker lifecycle (CLOSED -> OPEN -> HALF_OPEN -> CLOSED)
        cb = ProviderCircuitBreaker("openai", max_consecutive_failures=2, base_cooldown_sec=5.0, half_open_success_target=2)
        t = 100.0
        self.assertTrue(cb.allow_request(now=t))
        cb.record_failure(now=t)
        cb.record_failure(now=t + 1.0)
        self.assertEqual(cb.snapshot(now=t + 1.0).state, BreakerState.OPEN)
        self.assertFalse(cb.allow_request(now=t + 2.0))
        # After cooldown -> HALF_OPEN
        self.assertTrue(cb.allow_request(now=t + 7.0))
        self.assertEqual(cb.snapshot(now=t + 7.0).state, BreakerState.HALF_OPEN)
        cb.record_success(now=t + 7.1)
        cb.record_success(now=t + 7.2)
        self.assertEqual(cb.snapshot(now=t + 7.2).state, BreakerState.CLOSED)

        # 4. Automatic fallback when real provider throws 503 repeatedly
        flaky_engine = TomatoGatewayEngine(
            settings=self.settings,
            store=self.engine.store,
            adapters={"gemini": FailingProviderAdapter("gemini", 503), "openai": self.spy_openai},
        )
        res_fb = await flaky_engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Fallback after 503"}]},
            auth_header=f"Bearer {self.api_key}",
        )
        self.assertEqual(res_fb.headers["X-Tomato-Provider"], "openai")
        self.assertEqual(res_fb.headers["X-Tomato-Fallback"], "true")
        # Backoff wait during retries MUST land in retry_wait_ms, NOT inflate gateway_overhead_ms
        self.assertGreater(float(res_fb.headers["X-Tomato-Retry-Wait-Ms"]), 10.0)
        self.assertLess(float(res_fb.headers["X-Tomato-Overhead-Ms"]), 25.0)

    async def test_m3_budgets_and_rpm_429(self) -> None:
        # Tight RPM team
        _, rpm_key = self.engine.store.create_team_with_key(name="tight-rpm", rpm=2, budget_inr=100.0)
        for i in range(2):
            await self.engine.handle_chat_completion(
                payload={"model": "auto", "messages": [{"role": "user", "content": f"rpm ok {i}"}]},
                auth_header=f"Bearer {rpm_key}",
            )
        with self.assertRaises(GatewayHTTPError) as ctx:
            await self.engine.handle_chat_completion(
                payload={"model": "auto", "messages": [{"role": "user", "content": "rpm 3rd call"}]},
                auth_header=f"Bearer {rpm_key}",
            )
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("Retry-After", ctx.exception.headers)

        # Tight INR budget team
        b_team, b_key = self.engine.store.create_team_with_key(name="tiny-budget", rpm=50, budget_inr=0.0001)
        self.engine.rate_limiter.seed_team_usage(b_team.team_id, spend_inr=0.0002, tokens_used=100)
        with self.assertRaises(GatewayHTTPError) as ctx2:
            await self.engine.handle_chat_completion(
                payload={"model": "auto", "messages": [{"role": "user", "content": "over budget"}]},
                auth_header=f"Bearer {b_key}",
            )
        self.assertEqual(ctx2.exception.status_code, 429)
        self.assertEqual(ctx2.exception.code, "inr_budget_exceeded")

    async def test_m4_semantic_cache_isolation_and_anti_wrong_answer(self) -> None:
        team_a, key_a = self.engine.store.create_team_with_key(name="team-a", rpm=50, budget_inr=100.0)
        team_b, key_b = self.engine.store.create_team_with_key(name="team-b", rpm=50, budget_inr=100.0)

        # 1st call populates Team A cache
        r1 = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato standard delivery refund window?"}]},
            auth_header=f"Bearer {key_a}",
        )
        self.assertEqual(r1.headers["X-Tomato-Cache"], "MISS")

        # Similar phrasing for Team A -> HIT
        r2 = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato standard delivery refund window"}]},
            auth_header=f"Bearer {key_a}",
        )
        self.assertTrue(r2.headers["X-Tomato-Cache"].startswith("HIT"))

        # Same prompt for Team B -> MUST MISS (strict tenant isolation!)
        r3 = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato standard delivery refund window?"}]},
            auth_header=f"Bearer {key_b}",
        )
        self.assertEqual(r3.headers["X-Tomato-Cache"], "MISS")

        # Anti-wrong-answer gate: different order ID OR negation flips MUST NOT hit cache
        await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Can I cancel order ORD-1001 right now?"}]},
            auth_header=f"Bearer {key_a}",
        )
        r_diff_id = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Can I cancel order ORD-1002 right now?"}]},
            auth_header=f"Bearer {key_a}",
        )
        self.assertEqual(r_diff_id.headers["X-Tomato-Cache"], "MISS")

        r_neg = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Can I not cancel order ORD-1001 right now?"}]},
            auth_header=f"Bearer {key_a}",
        )
        self.assertEqual(r_neg.headers["X-Tomato-Cache"], "MISS")
        self.assertGreater(self.engine.cache.get_stats(team_a.team_id)["hit_rate"], 0.0)

    async def test_m5_guardrails_pii_hindi_topics_and_schema_repair(self) -> None:
        # Synthesize a Verhoeff-valid 12-digit test sequence dynamically (not a real ID)
        prefix = "23456789012"
        synth_valid_12 = prefix + verhoeff_compute_checksum(prefix)
        devanagari_map = str.maketrans("0123456789", "०१२३४५६७८९")
        synth_hindi_12 = synth_valid_12.translate(devanagari_map)

        redactor = PIIRedactor()
        # Verify ASCII & Hindi PII redaction
        sample = (
            f"Email: user@example.com, PAN: ABCPE1234F, DummyPAN: ABCDE1234F, "
            f"Phone: +91 9876543210, Phone2: 987-654-3210, "
            f"ID1: {synth_valid_12}, HindiID: {synth_hindi_12}, मेरा नाम राहुल है। मेरा पता 12 एमजी रोड पुणे। "
            f"Order tracking: 111122223333"  # starts with 1 -> NOT an Aadhaar, must stay intact!
        )
        res = redactor.redact_text(sample)
        self.assertNotIn("user@example.com", res.redacted_text)
        self.assertNotIn("ABCPE1234F", res.redacted_text)
        self.assertNotIn("ABCDE1234F", res.redacted_text)
        self.assertNotIn("9876543210", res.redacted_text)
        self.assertNotIn("987-654-3210", res.redacted_text)
        self.assertNotIn(synth_valid_12, res.redacted_text)
        self.assertNotIn(synth_hindi_12, res.redacted_text)
        self.assertNotIn("राहुल", res.redacted_text)
        self.assertNotIn("एमजी रोड", res.redacted_text)
        self.assertIn("111122223333", res.redacted_text)
        self.assertIn("AADHAAR", res.redacted_types)
        self.assertIn("PAN", res.redacted_types)
        self.assertIn("PHONE", res.redacted_types)
        self.assertIn("EMAIL", res.redacted_types)
        self.assertIn("HINDI_NAME", res.redacted_types)
        self.assertIn("HINDI_ADDRESS", res.redacted_types)

        # Verify PII is stripped BEFORE reaching the upstream provider
        self.spy_gemini.received_payloads.clear()
        gw_res = await self.engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Call 9876543210 or mail test@tomato.in"}]},
            auth_header=f"Bearer {self.api_key}",
        )
        self.assertIn("PHONE", gw_res.headers.get("X-Tomato-PII-Redacted", ""))
        upstream_str = json.dumps(self.spy_gemini.received_payloads[-1])
        self.assertNotIn("9876543210", upstream_str)
        self.assertNotIn("test@tomato.in", upstream_str)

        # Blocked topic rejection
        with self.assertRaises(GatewayHTTPError) as ctx:
            await self.engine.handle_chat_completion(
                payload={"model": "auto", "messages": [{"role": "user", "content": "Tell me competitor pricing on swiggy price"}]},
                auth_header=f"Bearer {self.api_key}",
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, "blocked_topic")

        # JSON Schema validation + 1 automatic repair retry
        schema_rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "refund_decision",
                "schema": {
                    "type": "object",
                    "properties": {
                        "decision": {"type": "string", "enum": ["approve", "escalate"]},
                        "amount_inr": {"type": "number"},
                    },
                    "required": ["decision", "amount_inr"],
                },
            },
        }
        rep_res = await self.engine.handle_chat_completion(
            payload={
                "model": "auto",
                "messages": [{"role": "user", "content": "[BAD_JSON_ONCE] Decide refund for ORD-1001"}],
                "response_format": schema_rf,
            },
            auth_header=f"Bearer {self.api_key}",
        )
        assert rep_res.body is not None
        parsed = json.loads(rep_res.body["choices"][0]["message"]["content"])
        self.assertIn(parsed["decision"], ("approve", "escalate"))
        self.assertIsInstance(parsed["amount_inr"], (int, float))

    async def test_m6_prompt_registry_evals_and_hot_promote(self) -> None:
        self.engine.prompts.create_version(self.team.team_id, "support-sys", "V1 prompt for {{brand}}", alias="prod")
        self.engine.prompts.create_version(self.team.team_id, "support-sys", "[V2_PROMPT] Concise policy: {{brand}}")

        r_v1 = await self.engine.handle_chat_completion(
            payload={
                "model": "auto",
                "messages": [{"role": "user", "content": "Help with refund"}],
                "prompt_variables": {"brand": "Tomato"},
            },
            auth_header=f"Bearer {self.api_key}",
            prompt_header="support-sys@prod",
        )
        assert r_v1.body is not None
        self.assertNotIn("APPROVED_V2", r_v1.body["choices"][0]["message"]["content"])

        runner = EvalRunner(self.engine.store, self.engine.prompts, self.engine.router)
        ds = runner.create_dataset(
            self.team.team_id,
            "v1-vs-v2",
            [{"variables": {"brand": "Tomato"}, "input": "Damaged order", "expected_contains": ["APPROVED_V2"]}],
        )
        eval_report = await runner.run_comparison(
            self.team.team_id,
            ds["dataset_id"],
            "support-sys",
            versions=[1, 2],
            models=["gemini:gemini-3.5-flash-lite", "openai:gpt-4o-mini"],
        )
        self.assertEqual(len(eval_report["matrix"]), 4)
        self.assertEqual(eval_report["recommended"]["prompt_version"], "v2")
        self.assertEqual(eval_report["recommended"]["accuracy"], 1.0)

        # Promote v2 -> prod without deploy
        self.engine.prompts.promote(self.team.team_id, "support-sys", version=2, alias="prod")
        r_v2 = await self.engine.handle_chat_completion(
            payload={
                "model": "auto",
                "messages": [{"role": "user", "content": "Help with refund"}],
                "prompt_variables": {"brand": "Tomato"},
            },
            auth_header=f"Bearer {self.api_key}",
            prompt_header="support-sys@prod",
        )
        assert r_v2.body is not None
        self.assertIn("APPROVED_V2", r_v2.body["choices"][0]["message"]["content"])

    async def test_m7_m8_shadow_ab_and_mcp_analytics(self) -> None:
        # Enable shadow traffic & A/B routing on team
        self.engine.store.update_team(
            self.team.team_id,
            {
                "shadow_model": "anthropic:claude-3-5-haiku-latest",
                "shadow_sample_rate": 1.0,
                "ab_config": {
                    "variants": [
                        {"name": "arm_a_gemini", "model": "gemini:gemini-3.5-flash-lite", "weight": 50},
                        {"name": "arm_b_openai", "model": "openai:gpt-4o-mini", "weight": 50},
                    ]
                },
            },
        )

        # Run M8 Reference Refund Agent for both auto-refund (ORD-1001) and escalation (ORD-1002 > ₹500)
        orders_db = MockOrdersDB(":memory:")

        async def _gw_call(payload: Dict[str, Any], session_id: str) -> Dict[str, Any]:
            meta = await self.engine.handle_chat_completion(payload, f"Bearer {self.api_key}", session_id=session_id)
            assert meta.body is not None
            return meta.body

        agent = TomatoRefundAgent(orders_db=orders_db, gateway_call=_gw_call)
        res_ok = await agent.resolve_ticket("My order ORD-1001 arrived damaged, please refund.")
        res_esc = await agent.resolve_ticket("My order ORD-1002 arrived damaged, please refund.")

        self.assertEqual(orders_db.lookup_order("ORD-1001")["status"], "REFUNDED")
        self.assertEqual(orders_db.lookup_order("ORD-1002")["status"], "DELIVERED")
        self.assertTrue(any(t["tool"] == "process_refund" for t in res_ok["tool_calls_executed"]))
        self.assertTrue(any(t["tool"] == "escalate_ticket" for t in res_esc["tool_calls_executed"]))

        # Allow shadow background tasks & async trace pipeline to flush
        if self.engine._bg_tasks:
            await asyncio.gather(*list(self.engine._bg_tasks))
        await self.engine.tracer.flush_now()

        # Verify M7 traces & metrics
        traces = self.engine.store.query_traces(session_id=res_ok["session_id"])
        self.assertGreaterEqual(len(traces), 3)
        metrics = compute_observability_metrics(self.engine.store)
        self.assertGreater(metrics["total_requests"], 0)
        self.assertGreater(len(metrics["spend_by_team"]), 0)
        self.assertGreater(len(metrics["ab_metrics"]), 0)

        # Verify G3 Shadow report
        shadow_rep = self.engine.store.get_shadow_report(self.team.team_id)
        self.assertGreater(shadow_rep["count"], 0)

        # Verify Bonus MCP Server tool ("which team spent the most yesterday?")
        mcp_tools = TomatoPlatformMCPTools(self.engine.store)
        top_spend = mcp_tools.top_spending_teams(window_hours=24.0)
        self.assertEqual(top_spend["top_team"]["team_id"], self.team.team_id)
        self.assertGreater(top_spend["top_team"]["spend_inr"], 0.0)

    async def test_g2_load_test_50_concurrent_streams_under_50ms(self) -> None:
        report = await run_engine_benchmark(concurrency=50, rounds=1)
        self.assertEqual(report["total_streams"], 50)
        self.assertTrue(report["target_under_50ms_pass"], f"p95 overhead too high: {report}")

    async def test_cross_process_sync_error_traces_and_mcp_server(self) -> None:
        # 1. Cross-process invalidation: a second engine instance updates team policy & promotes prompt
        other_engine = TomatoGatewayEngine(
            settings=self.settings,
            adapters={"gemini": self.spy_gemini, "openai": self.spy_openai},
        )
        try:
            self.engine.prompts.create_version(self.team.team_id, "sync-sys", "OLD", alias="prod")
            self.assertEqual(self.engine.prompts.resolve(self.team.team_id, "sync-sys@prod")["version"], 1)

            other_engine.store.update_team(self.team.team_id, {"routing_policy": "best_quality"})
            other_engine.prompts.create_version(self.team.team_id, "sync-sys", "NEW")
            other_engine.prompts.promote(self.team.team_id, "sync-sys", version=2, alias="prod")

            self.assertEqual(self.engine.store.get_team(self.team.team_id).routing_policy, "best_quality")
            self.assertEqual(self.engine.prompts.resolve(self.team.team_id, "sync-sys@prod")["version"], 2)
        finally:
            other_engine.store.close()

        # 2. Missing prompt (404) still emits a trace
        with self.assertRaises(GatewayHTTPError) as ctx:
            await self.engine.handle_chat_completion(
                payload={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                auth_header=f"Bearer {self.api_key}",
                prompt_header="nonexistent@prod",
            )
        self.assertEqual(ctx.exception.status_code, 404)
        await self.engine.tracer.flush_now()
        traces = self.engine.store.query_traces(team_id=self.team.team_id, limit=10)
        self.assertTrue(any(t["status_code"] == 404 and t["error_code"] == "prompt_not_found" for t in traces))

        # 3. MCP server builds cleanly on installed mcp version (1.x or 2.x)
        from unittest.mock import patch
        from services.mcp_server.server import build_fastmcp_server

        with patch.dict(os.environ, {"DATABASE_URL": ":memory:"}):
            srv = build_fastmcp_server()
        self.assertIsNotNone(srv)

    def test_stateless_hmac_keys_cross_instance_tamper_and_revocation(self) -> None:
        from tomato_core.storage import PlatformStore

        s1 = Settings(gemini_api_key="test-g", groq_api_key="test-q", signing_secret="")
        s2 = Settings(gemini_api_key="test-g", groq_api_key="test-q", signing_secret="")
        self.assertEqual(s1.signing_secret, s2.signing_secret)
        self.assertEqual(len(s1.signing_secret), 64)

        with tempfile.TemporaryDirectory() as td:
            store_a = PlatformStore(os.path.join(td, "a.db"), stateless_keys=True, signing_secret="shared-secret-123")
            store_b = PlatformStore(os.path.join(td, "b.db"), stateless_keys=True, signing_secret="shared-secret-123")
            store_c = PlatformStore(os.path.join(td, "c.db"), stateless_keys=True, signing_secret="wrong-secret-999")
            try:
                team, key1 = store_a.create_team_with_key(
                    name="serverless-burst",
                    rpm=45,
                    budget_inr=12.5,
                    routing_policy="fastest",
                    blocked_topics=["politics"],
                    cache_threshold=0.82,
                )
                self.assertTrue(key1.startswith("tm_s_"))

                # Fresh empty DB verifies and auto-hydrates team without shared SQLite
                resolved = store_b.resolve_api_key(key1)
                self.assertIsNotNone(resolved)
                assert resolved is not None
                b_team, _, b_prefix = resolved
                self.assertEqual(b_team.team_id, team.team_id)
                self.assertEqual(b_team.rpm, 45)
                self.assertEqual(b_team.routing_policy, "fastest")
                self.assertEqual(b_team.blocked_topics, ["politics"])
                self.assertAlmostEqual(b_team.cache_threshold, 0.82)

                # Additional issued key has unique prefix and also verifies on store_b
                extra = store_a.create_api_key(team.team_id)
                key2 = extra["api_key"]
                self.assertNotEqual(key1[:16], key2[:16])
                self.assertIsNotNone(store_b.resolve_api_key(key2))

                # Wrong signing secret rejects
                self.assertIsNone(store_c.resolve_api_key(key1))

                # Tampered signature or payload rejects
                tampered_sig = key1[:-1] + ("A" if key1[-1] != "A" else "B")
                self.assertIsNone(store_b.resolve_api_key(tampered_sig))
                head, sig = key1.rsplit(".", 1)
                tampered_body = head[:-1] + ("A" if head[-1] != "A" else "B") + "." + sig
                self.assertIsNone(store_b.resolve_api_key(tampered_body))

                # Revocation still honored even when HMAC signature is valid
                self.assertTrue(store_b.revoke_api_key(b_prefix))
                self.assertIsNone(store_b.resolve_api_key(key1))
                # Second key remains active
                self.assertIsNotNone(store_b.resolve_api_key(key2))
            finally:
                store_a.close()
                store_b.close()
                store_c.close()

    def test_optional_admin_token_guard(self) -> None:
        import importlib
        import sys
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as td:
            env = {
                "DATABASE_URL": f"sqlite:///{os.path.join(td, 'cp_auth.db')}",
                "ORDERS_DB_PATH": os.path.join(td, "orders_auth.db"),
                "USE_MOCK_PROVIDERS": "true",
                "ADMIN_TOKEN": "",
            }
            with patch.dict(os.environ, env, clear=False):
                sys.modules.pop("api.index", None)
                api_mod = importlib.import_module("api.index")
                try:
                    client = TestClient(api_mod.app)
                    # Open when ADMIN_TOKEN is unset
                    self.assertEqual(client.get("/api/teams").status_code, 200)

                    # Enforced when ADMIN_TOKEN is configured
                    with patch.object(api_mod.settings, "admin_token", "top-secret-admin"):
                        self.assertEqual(client.get("/api/teams").status_code, 401)
                        self.assertEqual(
                            client.get("/api/teams", headers={"Authorization": "Bearer wrong"}).status_code,
                            401,
                        )
                        self.assertEqual(
                            client.get("/api/teams", headers={"Authorization": "Bearer top-secret-admin"}).status_code,
                            200,
                        )
                        self.assertEqual(
                            client.get("/api/teams", headers={"X-Admin-Token": "top-secret-admin"}).status_code,
                            200,
                        )
                        # UI, health, and eval hooks stay reachable + security headers set
                        h_resp = client.get("/health")
                        self.assertEqual(h_resp.status_code, 200)
                        self.assertEqual(h_resp.headers.get("x-content-type-options"), "nosniff")
                        self.assertEqual(h_resp.headers.get("x-frame-options"), "DENY")
                        self.assertEqual(client.get("/ui").status_code, 200)
                        self.assertEqual(client.get("/api/eval/providers").status_code, 200)
                finally:
                    api_mod.engine.store.close()
                    api_mod.orders_db._conn.close()
                    sys.modules.pop("api.index", None)

    async def test_policy_cache_partition_validation_stream_ema_and_ab_fallback(self) -> None:
        from pydantic import ValidationError
        from tomato_core.schemas import ChatCompletionRequest

        # 1. Empty messages[] rejected at schema validation layer (no wasted provider call)
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(model="auto", messages=[])

        # 2. X-Tomato-Policy override MUST partition semantic cache (no cross-policy HIT)
        msg = [{"role": "user", "content": "Explain refund SLA window briefly"}]
        c_cheap = await self.engine.handle_chat_completion(
            payload={"model": "auto", "temperature": 0.0, "messages": msg},
            auth_header=f"Bearer {self.api_key}",
            policy_header="cheapest",
        )
        c_qual = await self.engine.handle_chat_completion(
            payload={"model": "auto", "temperature": 0.0, "messages": msg},
            auth_header=f"Bearer {self.api_key}",
            policy_header="best_quality",
        )
        self.assertEqual(c_cheap.headers["X-Tomato-Cache"], "MISS")
        self.assertEqual(c_qual.headers["X-Tomato-Cache"], "MISS")

        # 3. Streaming updates EMA latency for fastest policy
        before_ema = self.engine.router._ema_latency_ms.copy()
        s_meta = await self.engine.handle_chat_completion(
            payload={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "EMA stream test"}]},
            auth_header=f"Bearer {self.api_key}",
        )
        assert s_meta.stream is not None
        _ = [chunk async for chunk in s_meta.stream]
        prov_used = s_meta.headers["X-Tomato-Provider"]
        model_used = s_meta.headers["X-Tomato-Model"]
        ema_key = f"{prov_used}:{model_used}"
        self.assertNotEqual(self.engine.router._ema_latency_ms[ema_key], before_ema[ema_key])

        # 4. Mid-stream error emits status_code=502 + error_code='mid_stream_error'
        class MidStreamFailAdapter(MockProviderAdapter):
            async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0):
                yield {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "hi"}}]}
                raise RuntimeError("socket reset mid-stream")

        mid_engine = TomatoGatewayEngine(
            settings=self.settings,
            store=self.engine.store,
            adapters={"gemini": MidStreamFailAdapter("gemini")},
        )
        m_res = await mid_engine.handle_chat_completion(
            payload={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "boom"}]},
            auth_header=f"Bearer {self.api_key}",
        )
        assert m_res.stream is not None
        _ = [chunk async for chunk in m_res.stream]
        await mid_engine.tracer.flush_now()
        m_trace = next(t for t in self.engine.store.query_traces(limit=20) if t["trace_id"] == m_res.trace_id)
        self.assertEqual(m_trace["status_code"], 502)
        self.assertEqual(m_trace["error_code"], "mid_stream_error")

        # 5. ab_metrics exposes fallback_count and fallback_rate
        self.engine.store.insert_traces_batch([
            {
                "trace_id": "trc_ab_fb_1", "session_id": "s1", "team_id": self.team.team_id,
                "api_key_prefix": "tm_test", "route_policy": "cheapest", "requested_model": "auto",
                "resolved_provider": "gemini", "resolved_model": "gemini-3.5-flash-lite",
                "prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10, "cost_micro_inr": 100,
                "latency_ms": 100.0, "gateway_overhead_ms": 1.0, "provider_latency_ms": 99.0, "retry_wait_ms": 0.0,
                "cache_hit": 0, "fallback_triggered": 1, "fallback_chain_json": '["groq:429"]',
                "pii_redacted_json": "[]", "schema_repaired": 0, "ab_variant": "arm_groq",
                "status_code": 200, "error_code": None, "created_at": 1e10,
            }
        ])
        ab = compute_observability_metrics(self.engine.store)["ab_metrics"]["arm_groq"]
        self.assertEqual(ab["fallback_count"], 1)
        self.assertEqual(ab["fallback_rate"], 1.0)

    def test_shared_redis_store_eliminates_split_brain(self) -> None:
        from tomato_core.storage import PlatformStore

        class FakeRedis:
            def __init__(self) -> None:
                self.kv: Dict[str, Any] = {}
                self.hashes: Dict[str, Dict[str, str]] = {}
                self.lists: Dict[str, List[str]] = {}

            def ping(self) -> bool:
                return True

            def get(self, k: str):
                return self.kv.get(k)

            def incr(self, k: str) -> int:
                self.kv[k] = int(self.kv.get(k, 0)) + 1
                return self.kv[k]

            def hset(self, name: str, key: str, val: str) -> None:
                self.hashes.setdefault(name, {})[key] = val

            def hget(self, name: str, key: str):
                return self.hashes.get(name, {}).get(key)

            def hvals(self, name: str) -> List[str]:
                return list(self.hashes.get(name, {}).values())

            def lpush(self, name: str, val: str) -> None:
                self.lists.setdefault(name, []).insert(0, val)

            def ltrim(self, name: str, start: int, end: int) -> None:
                self.lists[name] = self.lists.get(name, [])[start : end + 1]

            def lrange(self, name: str, start: int, end: int) -> List[str]:
                return list(self.lists.get(name, [])[start : end + 1])

        shared = FakeRedis()
        with tempfile.TemporaryDirectory() as td:
            store_a = PlatformStore(os.path.join(td, "a.db"), redis_client=shared)
            store_b = PlatformStore(os.path.join(td, "b.db"), redis_client=shared)
            try:
                team, key1 = store_a.create_team_with_key(name="redis-synced", rpm=40, budget_inr=25.0)
                # Instance B sees team, key, and policy updates created on A immediately
                self.assertEqual(len(store_b.list_teams()), 1)
                self.assertEqual(store_b.get_team(team.team_id).name, "redis-synced")
                self.assertIsNotNone(store_b.resolve_api_key(key1))

                store_a.update_team(team.team_id, {"routing_policy": "best_quality"})
                self.assertEqual(store_b.get_team(team.team_id).routing_policy, "best_quality")

                # Trace written on A is visible in B's traces, usage totals, and observability metrics
                store_a.insert_traces_batch([
                    {
                        "trace_id": "trc_r_1", "session_id": "sr1", "team_id": team.team_id,
                        "api_key_prefix": key1[:16], "route_policy": "best_quality", "requested_model": "auto",
                        "resolved_provider": "gemini", "resolved_model": "gemini-3.5-flash-lite",
                        "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost_micro_inr": 2500,
                        "latency_ms": 200.0, "gateway_overhead_ms": 1.2, "provider_latency_ms": 198.8, "retry_wait_ms": 0.0,
                        "cache_hit": 0, "fallback_triggered": 0, "fallback_chain_json": "[]",
                        "pii_redacted_json": "[]", "schema_repaired": 0, "ab_variant": "arm_a",
                        "status_code": 200, "error_code": None, "created_at": 1e10,
                    }
                ])
                self.assertEqual(len(store_b.query_traces(team_id=team.team_id)), 1)
                self.assertEqual(store_b.get_team_spend_totals(team.team_id), (2500, 30))
                self.assertEqual(compute_observability_metrics(store_b)["total_requests"], 1)

                # Shadow written on A is visible on B
                store_a.insert_shadow_comparison({
                    "id": "shd_r1", "trace_id": "trc_r_1", "team_id": team.team_id,
                    "primary_provider": "gemini", "primary_model": "gemini-3.5-flash-lite",
                    "shadow_provider": "groq", "shadow_model": "openai/gpt-oss-120b",
                    "primary_latency_ms": 200.0, "shadow_latency_ms": 180.0,
                    "primary_cost_micro_inr": 2500, "shadow_cost_micro_inr": 2100,
                    "semantic_similarity": 0.91, "shadow_status": 200, "created_at": 1e10,
                })
                self.assertEqual(store_b.get_shadow_report(team.team_id)["count"], 1)

                # Global revocation: revoke on B immediately blocks key1 on A too
                self.assertTrue(store_b.revoke_api_key(key1[:16]))
                self.assertIsNone(store_a.resolve_api_key(key1))
            finally:
                store_a.close()
                store_b.close()


if __name__ == "__main__":
    unittest.main()
