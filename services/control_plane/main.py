from __future__ import annotations

import hmac
import json
import pathlib
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from tomato_core.config import DEFAULT_MODEL_CATALOG, Settings
from tomato_core.evals import EvalRunner
from tomato_core.gateway_engine import TomatoGatewayEngine
from tomato_core.schemas import (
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

app = FastAPI(title="Tomato AI Platform — Control Plane & Admin UI", version="1.0.0")


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response
STATIC_DIR = pathlib.Path(__file__).parent / "static"


@app.get("/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
async def admin_ui():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/models")
async def list_models():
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
                "count": len(json.loads(r["items_json"] or "[]")),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    }


@app.post("/api/evals/datasets", dependencies=[Depends(_require_admin)])
async def create_eval_dataset(body: EvalDatasetCreateRequest):
    return eval_runner.create_dataset(body.team_id, body.name, body.items)


@app.post("/api/evals/runs", dependencies=[Depends(_require_admin)])
async def create_eval_run(body: EvalRunCreateRequest, async_job: bool = False):
    if async_job and settings.redis_url:
        try:
            import redis  # type: ignore

            r = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=0.5)
            r.rpush("tomato:eval_jobs", json.dumps(body.model_dump()))
            return {"status": "queued", "queue": "tomato:eval_jobs", "request": body.model_dump()}
        except Exception:
            pass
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


async def _fetch_gateway_health() -> Dict[str, Any]:
    try:
        import httpx

        async with httpx.AsyncClient(timeout=0.6) as client:
            r = await client.get(f"{settings.gateway_base_url.rstrip('/')}/health")
            if r.status_code == 200:
                return r.json()
    except Exception:
        pass
    return {}


@app.get("/api/metrics")
async def metrics(window_hours: Optional[float] = None):
    gw_health = await _fetch_gateway_health()
    return {
        "observability": compute_observability_metrics(engine.store, window_hours=window_hours),
        "cache": gw_health.get("cache") or engine.cache.get_stats(),
        "circuit_breakers": gw_health.get("circuit_breakers") or engine.router.breakers.snapshots(),
        "providers": gw_health.get("providers") or engine.router.list_providers(),
        "shadow": engine.store.get_shadow_report(),
    }


@app.get("/api/traces")
async def traces(team_id: Optional[str] = None, session_id: Optional[str] = None, limit: int = 100):
    return {"traces": engine.store.query_traces(team_id=team_id, session_id=session_id, limit=limit)}
