"""
G2 Load Test: 50 concurrent SSE streams measuring gateway overhead p50/p95 (< 50 ms target,
excluding upstream provider time).

Usage:
  # Direct in-process engine benchmark (no external server required):
  python -m scripts.load_test --mode engine --concurrency 50 --rounds 2

  # Live HTTP benchmark against running gateway:
  python -m scripts.load_test --mode http --url http://localhost:8000 --concurrency 50
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from typing import Dict, List

import numpy as np

from tomato_core.config import Settings
from tomato_core.gateway_engine import TomatoGatewayEngine
from tomato_core.providers import MockProviderAdapter


async def run_engine_benchmark(concurrency: int = 50, rounds: int = 2) -> Dict[str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "bench.db")
        settings = Settings(use_mock_providers=True, database_url=db_path)
        adapters = {
            "gemini": MockProviderAdapter("gemini", simulated_latency_ms=10.0),
            "openai": MockProviderAdapter("openai", simulated_latency_ms=12.0),
        }
        engine = TomatoGatewayEngine(settings=settings, adapters=adapters)
        engine.tracer.start()

        team, api_key = engine.store.create_team_with_key(
            name="load-test-team", rpm=5000, budget_inr=10_000.0
        )

        async def one_stream(i: int) -> float:
            payload = {
                "model": "auto",
                "stream": True,
                "messages": [
                    {"role": "user", "content": f"Stream benchmark request #{i} for order status check."}
                ],
            }
            meta = await engine.handle_chat_completion(
                payload=payload,
                auth_header=f"Bearer {api_key}",
                session_id=f"bench_{i}",
            )
            assert meta.stream is not None
            chunks = 0
            async for chunk in meta.stream:
                chunks += 1
            assert chunks >= 2
            return float(meta.headers["X-Tomato-Overhead-Ms"])

        # Warm-up
        await one_stream(0)

        t0 = time.monotonic()
        overheads: List[float] = []
        for r in range(rounds):
            batch_res = await asyncio.gather(
                *(one_stream(r * concurrency + idx + 1) for idx in range(concurrency))
            )
            overheads.extend(batch_res)
        wall_sec = time.monotonic() - t0

        await engine.tracer.stop()
        traces = engine.store.query_traces(team_id=team.team_id, limit=concurrency * rounds + 10)
        engine.store.close()
        trace_overheads = [t["gateway_overhead_ms"] for t in traces if t["status_code"] == 200]

        arr = np.array(trace_overheads, dtype=np.float64)
        return {
            "concurrency": concurrency,
            "total_streams": len(overheads),
            "wall_time_sec": round(wall_sec, 3),
            "p50_gateway_overhead_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_gateway_overhead_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_gateway_overhead_ms": round(float(np.percentile(arr, 99)), 2),
            "max_gateway_overhead_ms": round(float(np.max(arr)), 2),
            "target_under_50ms_pass": bool(float(np.percentile(arr, 95)) < 50.0),
        }


async def run_http_benchmark(base_url: str, concurrency: int = 50) -> Dict[str, float]:
    import httpx

    async with httpx.AsyncClient(timeout=30.0) as client:
        team_resp = await client.post(
            f"{base_url.rstrip('/')}/api/eval/team",
            json={"name": "http-load-test", "rpm": 5000, "budget_inr": 5000.0},
        )
        team_resp.raise_for_status()
        api_key = team_resp.json()["api_key"]

        async def one_stream(i: int) -> float:
            async with client.stream(
                "POST",
                f"{base_url.rstrip('/')}/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": f"Load test stream #{i}"}],
                },
            ) as resp:
                resp.raise_for_status()
                overhead = float(resp.headers.get("X-Tomato-Overhead-Ms", "0"))
                async for _line in resp.aiter_lines():
                    pass
                return overhead

        t0 = time.monotonic()
        overheads = await asyncio.gather(*(one_stream(i) for i in range(concurrency)))
        wall_sec = time.monotonic() - t0
        arr = np.array(overheads, dtype=np.float64)
        return {
            "concurrency": concurrency,
            "total_streams": len(overheads),
            "wall_time_sec": round(wall_sec, 3),
            "p50_gateway_overhead_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_gateway_overhead_ms": round(float(np.percentile(arr, 95)), 2),
            "max_gateway_overhead_ms": round(float(np.max(arr)), 2),
            "target_under_50ms_pass": bool(float(np.percentile(arr, 95)) < 50.0),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["engine", "http"], default="engine")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    if args.mode == "http":
        report = asyncio.run(run_http_benchmark(args.url, args.concurrency))
    else:
        report = asyncio.run(run_engine_benchmark(args.concurrency, args.rounds))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
