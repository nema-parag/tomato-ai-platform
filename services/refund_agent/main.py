from __future__ import annotations

import os
from typing import Any, Dict, List

from fastapi import FastAPI
from pydantic import BaseModel

from services.refund_agent.agent import TomatoRefundAgent, make_http_gateway_caller
from services.refund_agent.orders_db import MockOrdersDB


app = FastAPI(title="Tomato Refund-Resolution Agent (M8)", version="1.0.0")
orders_db = MockOrdersDB(os.getenv("ORDERS_DB_PATH", "./orders.db"))


class RefundTicketRequest(BaseModel):
    customer_message: str
    api_key: str


@app.get("/orders")
async def list_orders() -> Dict[str, Any]:
    with orders_db._lock:
        rows = orders_db._conn.execute("SELECT * FROM orders ORDER BY order_id ASC").fetchall()
    return {"orders": [dict(r) for r in rows]}


@app.get("/escalations")
async def list_escalations() -> Dict[str, Any]:
    with orders_db._lock:
        rows = orders_db._conn.execute("SELECT * FROM escalations ORDER BY created_at DESC").fetchall()
    return {"escalations": [dict(r) for r in rows]}


@app.post("/resolve")
async def resolve_refund(req: RefundTicketRequest) -> Dict[str, Any]:
    gateway_url = os.getenv("GATEWAY_BASE_URL", "http://gateway:8000")
    agent = TomatoRefundAgent(
        orders_db=orders_db,
        gateway_call=make_http_gateway_caller(gateway_url, req.api_key),
    )
    res = await agent.resolve_ticket(req.customer_message)
    res["gateway_url"] = gateway_url
    return res
