from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from tomato_core.config import DEFAULT_MODEL_CATALOG, Settings
from tomato_core.evals import EvalRunner
from tomato_core.gateway_engine import GatewayHTTPError, TomatoGatewayEngine
from tomato_core.schemas import ChatCompletionRequest, EvalTeamCreateRequest
from tomato_core.tracing import compute_observability_metrics


settings = Settings()
engine = TomatoGatewayEngine(settings=settings)
eval_runner = EvalRunner(store=engine.store, prompts=engine.prompts, router=engine.router)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.tracer.start()
    yield
    await engine.tracer.stop()


app = FastAPI(
    title="Tomato AI Platform — Gateway Data Plane",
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


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "providers": engine.router.list_providers(),
        "circuit_breakers": engine.router.breakers.snapshots(),
        "cache": engine.cache.get_stats(),
        "embedder": engine.embedder_name,
    }


@app.get("/v1/models")
async def list_models() -> Dict[str, Any]:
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
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_openai_body(),
            headers=exc.headers,
        )

    if res.stream is not None:
        return StreamingResponse(
            res.stream,
            media_type="text/event-stream",
            headers={
                **res.headers,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return JSONResponse(status_code=200, content=res.body, headers=res.headers)


# --- Required Automated Eval Hooks (gated by ENABLE_EVAL_HOOKS=true) ---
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


@app.get("/api/metrics")
async def gateway_metrics(window_hours: Optional[float] = None):
    await engine.tracer.flush_now()
    return {
        "observability": compute_observability_metrics(engine.store, window_hours=window_hours),
        "cache": engine.cache.get_stats(),
        "circuit_breakers": engine.router.breakers.snapshots(),
        "shadow": engine.store.get_shadow_report(),
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    await engine.tracer.flush_now()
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
        "# HELP tomato_cache_misses_total Total semantic cache misses.",
        "# TYPE tomato_cache_misses_total counter",
        f"tomato_cache_misses_total {cache['misses']}",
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
        "# HELP tomato_circuit_breaker_state 0=closed, 1=half_open, 2=open.",
        "# TYPE tomato_circuit_breaker_state gauge",
    ]
    state_map = {"closed": 0, "half_open": 1, "open": 2}
    for prov, snap in cbs.items():
        lines.append(f'tomato_circuit_breaker_state{{provider="{prov}"}} {state_map.get(snap["state"], 0)}')
    return "\n".join(lines) + "\n"


@app.get("/api/traces")
async def gateway_traces(team_id: Optional[str] = None, session_id: Optional[str] = None, limit: int = 100):
    await engine.tracer.flush_now()
    return {"traces": engine.store.query_traces(team_id=team_id, session_id=session_id, limit=limit)}
