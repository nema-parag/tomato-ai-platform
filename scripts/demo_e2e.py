"""End-to-end walkthrough demo exercising M1-M8, G3 shadow traffic, and Bonus MCP tools."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile

from services.mcp_server.server import TomatoPlatformMCPTools
from services.refund_agent.agent import TomatoRefundAgent
from services.refund_agent.orders_db import MockOrdersDB
from tomato_core.config import Settings
from tomato_core.evals import EvalRunner
from tomato_core.gateway_engine import TomatoGatewayEngine


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(use_mock_providers=True, database_url=os.path.join(tmp, "demo.db"))
        engine = TomatoGatewayEngine(settings=settings)
        engine.tracer.start()

        # 1. Create team & API key
        team, api_key = engine.store.create_team_with_key(
            name="refunds-prod", rpm=120, budget_inr=250.0, routing_policy="cheapest", blocked_topics=["politics"]
        )
        print(f"Created team={team.team_id} policy={team.routing_policy}")

        # 2. Chaos failover test (force primary provider to fail)
        primary = engine.router.plan_route("auto", team.routing_policy).candidates[0].provider
        chaos_res = await engine.handle_chat_completion(
            payload={"model": "auto", "messages": [{"role": "user", "content": "Where is my order?"}]},
            auth_header=f"Bearer {api_key}",
            chaos_header=f"fail-provider={primary}",
        )
        print(f"Chaos failover: primary={primary} -> served_by={chaos_res.headers['X-Tomato-Provider']}")

        # 3. Prompt registry v1 vs v2 eval + hot promote
        engine.prompts.create_version(team.team_id, "refund-sys", "Basic support prompt for {{brand}}.", alias="prod")
        engine.prompts.create_version(team.team_id, "refund-sys", "[V2_PROMPT] Concise policy: assist {{brand}} refunds accurately.")
        runner = EvalRunner(engine.store, engine.prompts, engine.router)
        ds = runner.create_dataset(
            team.team_id,
            "refund-golden",
            [
                {"variables": {"brand": "Tomato"}, "input": "Item arrived damaged", "expected_contains": ["APPROVED_V2"]},
                {"variables": {"brand": "Tomato"}, "input": "Missing garlic naan", "expected_contains": ["APPROVED_V2"]},
            ],
        )
        eval_res = await runner.run_comparison(
            team.team_id, ds["dataset_id"], "refund-sys", [1, 2], ["gemini:gemini-3.5-flash-lite", "openai:gpt-4o-mini"]
        )
        print("Eval recommended:", json.dumps(eval_res["recommended"]))
        engine.prompts.promote(team.team_id, "refund-sys", version=2, alias="prod")

        # 4. Run M8 Reference Refund Agent end-to-end through gateway
        orders_db = MockOrdersDB(":memory:")

        async def _gw_call(payload, session_id):
            meta = await engine.handle_chat_completion(payload, f"Bearer {api_key}", session_id=session_id)
            return meta.body

        agent = TomatoRefundAgent(orders_db=orders_db, gateway_call=_gw_call)
        ticket = await agent.resolve_ticket("My order ORD-1001 arrived damaged! Call me on 9876543210.")
        print("Agent result:", json.dumps(ticket, indent=2))

        await engine.tracer.flush_now()
        # 5. Bonus MCP analytics query
        mcp_tools = TomatoPlatformMCPTools(engine.store)
        print("MCP Top Spend:", json.dumps(mcp_tools.top_spending_teams(window_hours=24), indent=2))
        await engine.tracer.stop()
        engine.store.close()


if __name__ == "__main__":
    asyncio.run(main())
