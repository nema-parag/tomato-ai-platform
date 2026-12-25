from __future__ import annotations

import asyncio
import json

from tomato_core.config import Settings
from tomato_core.evals import EvalRunner
from tomato_core.gateway_engine import TomatoGatewayEngine


async def run_eval_worker() -> None:
    """Background eval runner consuming queued eval jobs from Redis list 'tomato:eval_jobs'."""
    import redis

    settings = Settings()
    engine = TomatoGatewayEngine(settings=settings)
    runner = EvalRunner(store=engine.store, prompts=engine.prompts, router=engine.router)
    r = redis.Redis.from_url(settings.redis_url or "redis://redis:6379/0", decode_responses=True)
    print("[eval-worker] Ready for eval jobs on 'tomato:eval_jobs'")
    while True:
        item = r.blpop("tomato:eval_jobs", timeout=5)
        if not item:
            await asyncio.sleep(0.2)
            continue
        job = json.loads(item[1])
        await runner.run_comparison(
            team_id=job["team_id"],
            dataset_id=job["dataset_id"],
            prompt_slug=job["prompt_slug"],
            versions=job.get("versions", [1, 2]),
            models=job.get("models", ["gemini:gemini-3.5-flash-lite", "openai:gpt-4o-mini"]),
        )


if __name__ == "__main__":
    asyncio.run(run_eval_worker())
