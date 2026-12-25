"""
Unified single-URL ASGI entrypoint for Vercel deployment.

Serves ALL three services under one public URL with a single shared TomatoGatewayEngine
and PlatformStore (zero self-HTTP deadlocks, writable /tmp SQLite on serverless):
  - / , /ui                    -> Admin Console UI
  - /health , /metrics         -> Health & Prometheus metrics
  - /v1/models                 -> OpenAI-compatible model list
  - /v1/chat/completions       -> Gateway data plane (SSE, tools, chaos, policies, cache, guardrails)
  - /api/eval/team , /api/eval/providers -> Exact required automated evaluation hooks
  - /api/teams* , /api/keys* , /api/prompts* , /api/evals* , /api/metrics , /api/traces -> Control Plane
  - /resolve , /orders , /escalations    -> M8 Refund-Resolution Agent (routes through gateway engine)
  - /api/mcp/*                 -> Bonus MCP analytics tools over HTTP
"""
from __future__ import annotations

import hmac
import os
import pathlib
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

# Ensure writable /tmp SQLite defaults on Vercel serverless before importing Settings
if os.getenv("VERCEL") or not os.access(".", os.W_OK):
    os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/tomato_platform.db")
    os.environ.setdefault("ORDERS_DB_PATH", "/tmp/orders.db")

from services.mcp_server.server import TomatoPlatformMCPTools
from services.refund_agent.agent import TomatoRefundAgent
from services.refund_agent.orders_db import MockOrdersDB
from tomato_core.config import DEFAULT_MODEL_CATALOG, Settings
from tomato_core.evals import EvalRunner
from tomato_core.gateway_engine import GatewayHTTPError, TomatoGatewayEngine
from tomato_core.schemas import (
    ChatCompletionRequest,
    EvalDatasetCreateRequest,
    EvalRunCreateRequest,
    EvalTeamCreateRequest,
    PromptCreateRequest,
    PromptPromoteRequest,
)
from tomato_core.tracing import compute_observability_metrics


settings = Settings()
engine = TomatoGatewayEngine(settings=settings)
eval_runner = EvalRunner(store=engine.store, prompts=engine.prompts, router=engine.router)
orders_db = MockOrdersDB(os.getenv("ORDERS_DB_PATH", "/tmp/orders.db" if os.getenv("VERCEL") else "./data/orders.db"))
mcp_tools = TomatoPlatformMCPTools(engine.store)

IS_SERVERLESS = bool(os.getenv("VERCEL"))
STATIC_INDEX = pathlib.Path(__file__).resolve().parent.parent / "services" / "control_plane" / "static" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.tracer.start()
    yield
    await engine.tracer.stop()


app = FastAPI(
    title="Tomato AI Platform — Unified Gateway, Control Plane & Refund Agent",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


async def _ensure_flushed() -> None:
    await engine.tracer.flush_now()


class RefundTicketRequest(BaseModel):
    customer_message: str
    api_key: str


# --- Root & Admin Console UI ---
@app.get("/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
async def admin_ui():
    return STATIC_INDEX.read_text(encoding="utf-8")


# --- Gateway Data Plane ---
@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "deployment": "vercel-unified" if IS_SERVERLESS else "unified",
        "providers": engine.router.list_providers(),
        "circuit_breakers": engine.router.breakers.snapshots(),
        "cache": engine.cache.get_stats(),
        "embedder": engine.embedder_name,
    }


@app.get("/v1/models")
async def list_v1_models() -> Dict[str, Any]:
    active_providers = set(engine.router.list_providers())
    data = [
        {"id": "auto", "object": "model", "owned_by": "tomato-policy-router"},
        *[
            {"id": key, "object": "model", "owned_by": spec.provider}
            for key, spec in DEFAULT_MODEL_CATALOG.items()
            if spec.provider in active_providers
        ],
    ]
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    authorization: Optional[str] = Header(default=None),
    x_tomato_chaos: Optional[str] = Header(default=None),
    x_session_id: Optional[str] = Header(default=None),
    x_tomato_prompt: Optional[str] = Header(default=None),
    x_tomato_policy: Optional[str] = Header(default=None),
    cache_control: Optional[str] = Header(default=None),
):
    payload = req.model_dump(exclude_none=True)
    try:
        res = await engine.handle_chat_completion(
            payload=payload,
            auth_header=authorization,
            chaos_header=x_tomato_chaos,
            session_id=x_session_id,
            prompt_header=x_tomato_prompt,
            policy_header=x_tomato_policy,
            cache_control=cache_control,
        )
    except GatewayHTTPError as exc:
        if IS_SERVERLESS:
            await _ensure_flushed()
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_openai_body(),
            headers=exc.headers,
        )

    if res.stream is not None:
        async def _stream_and_flush():
            try:
                async for chunk in res.stream:
                    yield chunk
            finally:
                if IS_SERVERLESS:
                    await _ensure_flushed()

        return StreamingResponse(
            _stream_and_flush(),
            media_type="text/event-stream",
            headers={
                **res.headers,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    if IS_SERVERLESS:
        await _ensure_flushed()
    return JSONResponse(status_code=200, content=res.body, headers=res.headers)


# --- Required Automated Eval Hooks ---
@app.post("/api/eval/team")
async def eval_create_team(request: Request):
    if not settings.enable_eval_hooks:
        raise HTTPException(status_code=404, detail="Eval hooks disabled")
    try:
        raw = await request.json()
    except Exception:
        raw = {}
    body = EvalTeamCreateRequest(**(raw or {}))
    team, api_key = engine.store.create_team_with_key(
        name=body.name,
        rpm=body.rpm,
        budget_inr=body.budget_inr,
        token_budget=body.token_budget,
        routing_policy=body.routing_policy,
        blocked_topics=body.blocked_topics,
        cache_threshold=body.cache_threshold or settings.semantic_cache_threshold,
        cache_ttl_sec=body.cache_ttl_sec or settings.semantic_cache_ttl_sec,
    )
    engine.rate_limiter.seed_team_usage(team.team_id, spend_inr=0.0, tokens_used=0)
    return {
        "api_key": api_key,
        "team_id": team.team_id,
        "rpm": team.rpm,
        "budget_inr": body.budget_inr,
        "blocked_topics": team.blocked_topics,
        "routing_policy": team.routing_policy,
    }


@app.get("/api/eval/providers")
async def eval_providers():
    if not settings.enable_eval_hooks:
        raise HTTPException(status_code=404, detail="Eval hooks disabled")
    return {"providers": engine.router.list_providers()}


# --- Control Plane API ---
@app.get("/api/models")
async def list_catalog_models():
    return {
        "models": [
            {
                "key": key,
                "provider": spec.provider,
                "model_id": spec.model_id,
                "input_inr_per_1m": spec.input_inr_per_1m,
                "output_inr_per_1m": spec.output_inr_per_1m,
                "quality_score": spec.quality_score,
            }
            for key, spec in DEFAULT_MODEL_CATALOG.items()
        ]
    }


def _require_admin(
    authorization: Optional[str] = Header(default=None),
    x_admin_token: Optional[str] = Header(default=None),
) -> None:
    """Optional ADMIN_TOKEN guard for admin write/config endpoints (open when unset for zero-login demo)."""
    expected = settings.admin_token
    if not expected:
        return
    provided = x_admin_token or ""
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization.split(" ", 1)[1].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Admin authentication required (Authorization: Bearer <ADMIN_TOKEN> or X-Admin-Token).",
        )


@app.get("/api/teams", dependencies=[Depends(_require_admin)])
async def list_teams():
    return {"teams": engine.store.list_teams()}


@app.post("/api/teams", dependencies=[Depends(_require_admin)])
async def create_team(body: EvalTeamCreateRequest):
    team, api_key = engine.store.create_team_with_key(
        name=body.name,
        rpm=body.rpm,
        budget_inr=body.budget_inr,
        token_budget=body.token_budget,
        routing_policy=body.routing_policy,
        blocked_topics=body.blocked_topics,
        cache_threshold=body.cache_threshold or settings.semantic_cache_threshold,
        cache_ttl_sec=body.cache_ttl_sec or settings.semantic_cache_ttl_sec,
    )
    return {"team_id": team.team_id, "name": team.name, "api_key": api_key}


@app.patch("/api/teams/{team_id}", dependencies=[Depends(_require_admin)])
async def update_team(team_id: str, updates: Dict[str, Any]):
    team = engine.store.update_team(team_id, updates)
    if not team:
        raise HTTPException(status_code=404, detail="Team not found")
    return {
        "team_id": team.team_id,
        "name": team.name,
        "rpm": team.rpm,
        "budget_inr": round(team.budget_micro_inr / 1_000_000, 4),
        "token_budget": team.token_budget,
        "routing_policy": team.routing_policy,
        "blocked_topics": team.blocked_topics,
        "cache_threshold": team.cache_threshold,
        "cache_ttl_sec": team.cache_ttl_sec,
        "shadow_model": team.shadow_model,
        "shadow_sample_rate": team.shadow_sample_rate,
        "ab_config": team.ab_config,
    }


@app.get("/api/teams/{team_id}/keys", dependencies=[Depends(_require_admin)])
async def list_team_keys(team_id: str):
    return {"keys": engine.store.list_api_keys(team_id)}


@app.post("/api/teams/{team_id}/keys", dependencies=[Depends(_require_admin)])
async def issue_team_key(team_id: str):
    try:
        return engine.store.create_api_key(team_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/keys/{key_prefix}/revoke", dependencies=[Depends(_require_admin)])
async def revoke_key(key_prefix: str):
    ok = engine.store.revoke_api_key(key_prefix)
    if not ok:
        raise HTTPException(status_code=404, detail="Key prefix not found")
    return {"key_prefix": key_prefix, "active": False}


@app.get("/api/teams/{team_id}/usage", dependencies=[Depends(_require_admin)])
async def get_team_usage(team_id: str):
    await _ensure_flushed()
    team = engine.store.get_team(team_id)
    if not team:
        raise HTTPException(status_code=404, detail="Team not found")
    spend_micro, tokens_used = engine.store.get_team_spend_totals(team_id)
    budget_inr = team.budget_micro_inr / 1_000_000.0
    spend_inr = spend_micro / 1_000_000.0
    return {
        "team_id": team_id,
        "spend_inr": round(spend_inr, 6),
        "budget_inr": round(budget_inr, 4),
        "budget_pct": round((spend_inr / budget_inr) * 100.0, 2) if budget_inr > 0 else 100.0,
        "tokens_used": tokens_used,
        "token_budget": team.token_budget,
        "token_pct": round((tokens_used / team.token_budget) * 100.0, 2) if team.token_budget > 0 else 0.0,
    }


@app.get("/api/prompts", dependencies=[Depends(_require_admin)])
async def list_prompts(team_id: Optional[str] = None):
    return {"prompts": engine.prompts.list_prompts(team_id=team_id)}


@app.post("/api/prompts", dependencies=[Depends(_require_admin)])
async def create_prompt(body: PromptCreateRequest):
    return engine.prompts.create_version(
        team_id=body.team_id,
        slug=body.slug,
        template=body.template,
        variables=body.variables,
        alias=body.alias,
    )


@app.post("/api/prompts/{team_id}/{slug}/promote", dependencies=[Depends(_require_admin)])
async def promote_prompt(team_id: str, slug: str, body: PromptPromoteRequest):
    try:
        res = engine.prompts.promote(team_id=team_id, slug=slug, version=body.version, alias=body.alias)
        engine.cache.invalidate_team(team_id)
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/evals/datasets", dependencies=[Depends(_require_admin)])
async def list_eval_datasets(team_id: Optional[str] = None):
    with engine.store._lock:
        if team_id:
            rows = engine.store._conn.execute(
                "SELECT dataset_id, team_id, name, items_json, created_at FROM eval_datasets WHERE team_id = ? ORDER BY created_at DESC",
                (team_id,),
            ).fetchall()
        else:
            rows = engine.store._conn.execute(
                "SELECT dataset_id, team_id, name, items_json, created_at FROM eval_datasets ORDER BY created_at DESC"
            ).fetchall()
    return {
        "datasets": [
            {
                "dataset_id": r["dataset_id"],
                "team_id": r["team_id"],
                "name": r["name"],
                "count": len(__import__("json").loads(r["items_json"] or "[]")),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    }


@app.post("/api/evals/datasets", dependencies=[Depends(_require_admin)])
async def create_eval_dataset(body: EvalDatasetCreateRequest):
    return eval_runner.create_dataset(body.team_id, body.name, body.items)


@app.post("/api/evals/runs", dependencies=[Depends(_require_admin)])
async def create_eval_run(body: EvalRunCreateRequest):
    try:
        return await eval_runner.run_comparison(
            team_id=body.team_id,
            dataset_id=body.dataset_id,
            prompt_slug=body.prompt_slug,
            versions=body.versions,
            models=body.models,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/evals/runs", dependencies=[Depends(_require_admin)])
async def list_eval_runs(team_id: Optional[str] = None):
    return {"runs": eval_runner.list_runs(team_id=team_id)}


@app.get("/api/metrics")
async def metrics(window_hours: Optional[float] = None):
    await _ensure_flushed()
    return {
        "observability": compute_observability_metrics(engine.store, window_hours=window_hours),
        "cache": engine.cache.get_stats(),
        "circuit_breakers": engine.router.breakers.snapshots(),
        "providers": engine.router.list_providers(),
        "shadow": engine.store.get_shadow_report(),
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    await _ensure_flushed()
    obs = compute_observability_metrics(engine.store)
    cache = engine.cache.get_stats()
    cbs = engine.router.breakers.snapshots()
    lines = [
        "# HELP tomato_requests_total Total gateway requests processed.",
        "# TYPE tomato_requests_total counter",
        f"tomato_requests_total {obs['total_requests']}",
        "# HELP tomato_error_rate Overall fraction of requests returning HTTP >= 400.",
        "# TYPE tomato_error_rate gauge",
        f"tomato_error_rate {obs['error_rate']}",
        "# HELP tomato_cache_hits_total Total semantic cache hits.",
        "# TYPE tomato_cache_hits_total counter",
        f"tomato_cache_hits_total {cache['hits']}",
        "# HELP tomato_fallback_rate Fraction of requests triggering provider failover.",
        "# TYPE tomato_fallback_rate gauge",
        f"tomato_fallback_rate {obs['fallback_rate']}",
        "# HELP tomato_spend_inr_total Total platform spend in INR.",
        "# TYPE tomato_spend_inr_total counter",
        f"tomato_spend_inr_total {obs['total_spend_inr']}",
        "# HELP tomato_gateway_overhead_ms_p95 95th percentile gateway overhead in ms.",
        "# TYPE tomato_gateway_overhead_ms_p95 gauge",
        f"tomato_gateway_overhead_ms_p95 {obs['p95_gateway_overhead_ms']}",
        "# HELP tomato_retry_wait_ms_p95 95th percentile upstream retry/fallback wait in ms.",
        "# TYPE tomato_retry_wait_ms_p95 gauge",
        f"tomato_retry_wait_ms_p95 {obs['p95_retry_wait_ms']}",
    ]
    state_map = {"closed": 0, "half_open": 1, "open": 2}
    for prov, snap in cbs.items():
        lines.append(f'tomato_circuit_breaker_state{{provider="{prov}"}} {state_map.get(snap["state"], 0)}')
    return "\n".join(lines) + "\n"


@app.get("/api/traces")
async def traces(team_id: Optional[str] = None, session_id: Optional[str] = None, limit: int = 100):
    await _ensure_flushed()
    return {"traces": engine.store.query_traces(team_id=team_id, session_id=session_id, limit=limit)}


# --- M8 Reference Refund-Resolution Agent (routes strictly through gateway engine) ---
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
    async def _in_process_gateway_call(payload: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        meta = await engine.handle_chat_completion(
            payload=payload,
            auth_header=f"Bearer {req.api_key}",
            session_id=session_id,
        )
        if meta.body is None:
            raise HTTPException(status_code=500, detail="Unexpected empty gateway response")
        return meta.body

    agent = TomatoRefundAgent(orders_db=orders_db, gateway_call=_in_process_gateway_call)
    try:
        res = await agent.resolve_ticket(req.customer_message)
    except GatewayHTTPError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    finally:
        await _ensure_flushed()
    return res


# --- Bonus MCP Analytics HTTP Facade ---
@app.get("/api/mcp/top-spend")
async def mcp_top_spend(window_hours: float = 24.0, limit: int = 5):
    await _ensure_flushed()
    return mcp_tools.top_spending_teams(window_hours=window_hours, limit=limit)


@app.get("/api/mcp/provider-health")
async def mcp_provider_health(window_hours: float = 24.0):
    await _ensure_flushed()
    return mcp_tools.provider_health(window_hours=window_hours)


@app.get("/api/mcp/fallbacks")
async def mcp_recent_fallbacks(limit: int = 20):
    await _ensure_flushed()
    return {"fallbacks": mcp_tools.recent_fallbacks(limit=limit)}


@app.get("/api/mcp/evals")
async def mcp_eval_summary(team_id: Optional[str] = None):
    return {"runs": mcp_tools.eval_summary(team_id=team_id)}
