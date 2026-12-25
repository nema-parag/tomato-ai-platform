from __future__ import annotations

import json
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional

from services.refund_agent.orders_db import MockOrdersDB


REFUND_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up a Tomato order by order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_policy",
            "description": "Check whether an order qualifies for instant refund under Tomato policy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "process_refund",
            "description": "Process an approved refund for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_inr": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_inr", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_ticket",
            "description": "Escalate an ineligible refund request to a human supervisor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]


class TomatoRefundAgent:
    """
    Reference Refund-Resolution Agent (M8).
    Talks exclusively to LLMs through the Tomato Gateway (/v1/chat/completions)
    using model='auto', per-team API key, and X-Session-Id trace correlation.
    """

    def __init__(
        self,
        orders_db: MockOrdersDB,
        gateway_call: Callable[[Dict[str, Any], str], Awaitable[Dict[str, Any]]],
    ) -> None:
        self.orders_db = orders_db
        self.gateway_call = gateway_call

    def _execute_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "lookup_order":
            return self.orders_db.lookup_order(args["order_id"])
        if name == "check_refund_policy":
            return self.orders_db.check_refund_policy(args["order_id"], args.get("reason", "customer_issue"))
        if name == "process_refund":
            return self.orders_db.process_refund(
                args["order_id"], float(args["amount_inr"]), args.get("reason", "policy_approved")
            )
        if name == "escalate_ticket":
            return self.orders_db.escalate_ticket(args["order_id"], args.get("summary", "Needs review"))
        return {"error": f"Unknown tool: {name}"}

    async def resolve_ticket(self, customer_message: str, max_steps: int = 6) -> Dict[str, Any]:
        session_id = f"refund_sess_{uuid.uuid4().hex[:10]}"
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are Tomato's Refund Resolution Agent. Always call lookup_order, then "
                    "check_refund_policy, then either process_refund (if eligible) or escalate_ticket."
                ),
            },
            {"role": "user", "content": customer_message},
        ]
        tool_trace: List[Dict[str, Any]] = []

        for _step in range(max_steps):
            payload = {
                "model": "auto",
                "messages": messages,
                "tools": REFUND_TOOLS,
                "temperature": 0.0,
            }
            resp = await self.gateway_call(payload, session_id)
            msg = resp["choices"][0]["message"]
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return {
                    "session_id": session_id,
                    "final_response": msg.get("content", ""),
                    "tool_calls_executed": tool_trace,
                }

            for tc in tool_calls:
                fn = tc["function"]
                fn_name = fn["name"]
                try:
                    fn_args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                result = self._execute_tool(fn_name, fn_args)
                tool_trace.append({"tool": fn_name, "args": fn_args, "result": result})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": json.dumps(result),
                    }
                )

        return {
            "session_id": session_id,
            "final_response": "Max tool steps reached.",
            "tool_calls_executed": tool_trace,
        }


def make_http_gateway_caller(gateway_base_url: str, api_key: str):
    async def _call(payload: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        import httpx

        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{gateway_base_url.rstrip('/')}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "X-Session-Id": session_id,
                },
                json=payload,
            )
            r.raise_for_status()
            return r.json()

    return _call
