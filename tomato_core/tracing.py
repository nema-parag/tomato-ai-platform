from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from tomato_core.config import MICRO_INR_PER_INR
from tomato_core.storage import PlatformStore


class AsyncTracePipeline:
    """
    Non-blocking trace ingestion pipeline:
      Gateway -> bounded in-memory asyncio.Queue (and optional Redis Streams XADD)
              -> background batch flusher -> Trace Store (ClickHouse / SQLite).

    Hot-path `emit()` NEVER awaits I/O and drops gracefully if queue is full,
    guaranteeing zero latency impact on chat completions.
    """

    def __init__(
        self,
        store: PlatformStore,
        max_queue_size: int = 10_000,
        batch_size: int = 50,
        flush_interval_sec: float = 0.1,
        redis_url: str = "",
        clickhouse_url: str = "",
    ) -> None:
        self.store = store
        self.batch_size = batch_size
        self.flush_interval_sec = flush_interval_sec
        self.clickhouse_url = clickhouse_url.rstrip("/") if clickhouse_url else ""
        self._ch_table_ready = False
        self._queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self.dropped_count = 0
        self._redis = None
        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=0.5)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._flush_loop())

    async def stop(self) -> None:
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        await self.flush_now()

    def emit(self, trace: Dict[str, Any]) -> None:
        """Strict O(1) non-blocking enqueue on hot path."""
        normalized = {
            "trace_id": trace["trace_id"],
            "session_id": trace.get("session_id"),
            "team_id": trace["team_id"],
            "api_key_prefix": trace.get("api_key_prefix", ""),
            "route_policy": trace.get("route_policy", "cheapest"),
            "requested_model": trace.get("requested_model", "auto"),
            "resolved_provider": trace.get("resolved_provider", "none"),
            "resolved_model": trace.get("resolved_model", "none"),
            "prompt_tokens": int(trace.get("prompt_tokens", 0)),
            "completion_tokens": int(trace.get("completion_tokens", 0)),
            "total_tokens": int(trace.get("total_tokens", 0)),
            "cost_micro_inr": int(trace.get("cost_micro_inr", 0)),
            "latency_ms": float(trace.get("latency_ms", 0.0)),
            "gateway_overhead_ms": float(trace.get("gateway_overhead_ms", 0.0)),
            "provider_latency_ms": float(trace.get("provider_latency_ms", 0.0)),
            "retry_wait_ms": float(trace.get("retry_wait_ms", 0.0)),
            "cache_hit": 1 if trace.get("cache_hit") else 0,
            "fallback_triggered": 1 if trace.get("fallback_triggered") else 0,
            "fallback_chain_json": json.dumps(trace.get("fallback_chain", [])),
            "pii_redacted_json": json.dumps(trace.get("pii_redacted", [])),
            "schema_repaired": 1 if trace.get("schema_repaired") else 0,
            "ab_variant": trace.get("ab_variant"),
            "status_code": int(trace.get("status_code", 200)),
            "error_code": trace.get("error_code"),
            "created_at": float(trace.get("created_at", time.time())),
        }
        try:
            self._queue.put_nowait(normalized)
        except asyncio.QueueFull:
            self.dropped_count += 1

    async def flush_now(self) -> int:
        batch: List[Dict[str, Any]] = []
        while not self._queue.empty():
            batch.append(self._queue.get_nowait())
        if not batch:
            return 0
        await self._persist_batch(batch)
        return len(batch)

    def _sink_clickhouse(self, batch: List[Dict[str, Any]]) -> None:
        if not self.clickhouse_url or not batch:
            return
        try:
            import httpx

            with httpx.Client(timeout=1.0) as client:
                if not self._ch_table_ready:
                    ddl = (
                        "CREATE TABLE IF NOT EXISTS tomato_traces ("
                        "trace_id String, session_id String, team_id String, api_key_prefix String, "
                        "route_policy String, requested_model String, resolved_provider String, resolved_model String, "
                        "prompt_tokens Int64, completion_tokens Int64, total_tokens Int64, cost_micro_inr Int64, "
                        "latency_ms Float64, gateway_overhead_ms Float64, provider_latency_ms Float64, retry_wait_ms Float64, "
                        "cache_hit UInt8, fallback_triggered UInt8, status_code Int32, error_code String, created_at Float64"
                        ") ENGINE = MergeTree() ORDER BY (team_id, created_at)"
                    )
                    client.post(f"{self.clickhouse_url}/", content=ddl)
                    self._ch_table_ready = True
                ndjson = "\n".join(
                    json.dumps(
                        {
                            "trace_id": b["trace_id"],
                            "session_id": b.get("session_id") or "",
                            "team_id": b["team_id"],
                            "api_key_prefix": b.get("api_key_prefix") or "",
                            "route_policy": b.get("route_policy") or "",
                            "requested_model": b.get("requested_model") or "",
                            "resolved_provider": b.get("resolved_provider") or "",
                            "resolved_model": b.get("resolved_model") or "",
                            "prompt_tokens": int(b.get("prompt_tokens", 0)),
                            "completion_tokens": int(b.get("completion_tokens", 0)),
                            "total_tokens": int(b.get("total_tokens", 0)),
                            "cost_micro_inr": int(b.get("cost_micro_inr", 0)),
                            "latency_ms": float(b.get("latency_ms", 0.0)),
                            "gateway_overhead_ms": float(b.get("gateway_overhead_ms", 0.0)),
                            "provider_latency_ms": float(b.get("provider_latency_ms", 0.0)),
                            "retry_wait_ms": float(b.get("retry_wait_ms", 0.0)),
                            "cache_hit": int(b.get("cache_hit", 0)),
                            "fallback_triggered": int(b.get("fallback_triggered", 0)),
                            "status_code": int(b.get("status_code", 200)),
                            "error_code": b.get("error_code") or "",
                            "created_at": float(b.get("created_at", time.time())),
                        }
                    )
                    for b in batch
                )
                client.post(
                    f"{self.clickhouse_url}/",
                    params={"query": "INSERT INTO tomato_traces FORMAT JSONEachRow"},
                    content=ndjson,
                )
        except Exception:
            pass

    async def _persist_batch(self, batch: List[Dict[str, Any]]) -> None:
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                for item in batch:
                    pipe.xadd("tomato:traces", {"payload": json.dumps(item)}, maxlen=100_000)
                pipe.execute()
            except Exception:
                pass
        if self.clickhouse_url:
            await asyncio.to_thread(self._sink_clickhouse, batch)
        await asyncio.to_thread(self.store.insert_traces_batch, batch)

    async def _flush_loop(self) -> None:
        while self._running:
            batch: List[Dict[str, Any]] = []
            try:
                first = await asyncio.wait_for(self._queue.get(), timeout=self.flush_interval_sec)
                batch.append(first)
                while len(batch) < self.batch_size and not self._queue.empty():
                    batch.append(self._queue.get_nowait())
            except asyncio.TimeoutError:
                continue
            if batch:
                await self._persist_batch(batch)


def compute_observability_metrics(
    store: PlatformStore,
    window_hours: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes p50/p95 total & gateway latency, error rate, cache hit rate, spend by team, and A/B metrics."""
    now = time.time()
    cutoff = (now - window_hours * 3600.0) if window_hours else 0.0
    with store._lock:
        rows = store._conn.execute(
            "SELECT * FROM traces WHERE created_at >= ? ORDER BY created_at DESC",
            (cutoff,),
        ).fetchall()

    if not rows:
        return {
            "total_requests": 0,
            "error_rate": 0.0,
            "cache_hit_rate": 0.0,
            "fallback_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p50_gateway_overhead_ms": 0.0,
            "p95_gateway_overhead_ms": 0.0,
            "p95_retry_wait_ms": 0.0,
            "total_spend_inr": 0.0,
            "spend_by_team": [],
            "provider_breakdown": {},
            "ab_metrics": {},
        }

    latencies = np.array([float(r["latency_ms"]) for r in rows], dtype=np.float64)
    overheads = np.array([float(r["gateway_overhead_ms"]) for r in rows], dtype=np.float64)
    retry_waits = np.array(
        [float(r["retry_wait_ms"]) if "retry_wait_ms" in r.keys() else 0.0 for r in rows],
        dtype=np.float64,
    )
    errors = sum(1 for r in rows if int(r["status_code"]) >= 400)
    cache_hits = sum(1 for r in rows if int(r["cache_hit"]) == 1)
    fallbacks = sum(1 for r in rows if int(r["fallback_triggered"]) == 1)
    total_micro = sum(int(r["cost_micro_inr"]) for r in rows)

    team_agg: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"requests": 0, "errors": 0, "tokens": 0, "cost_micro_inr": 0, "cache_hits": 0}
    )
    prov_agg: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"requests": 0, "errors": 0, "latencies": []}
    )
    ab_agg: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"requests": 0, "errors": 0, "fallbacks": 0, "cost_micro_inr": 0, "latencies": []}
    )

    for r in rows:
        tid = r["team_id"]
        ta = team_agg[tid]
        ta["requests"] += 1
        ta["errors"] += 1 if int(r["status_code"]) >= 400 else 0
        ta["tokens"] += int(r["total_tokens"])
        ta["cost_micro_inr"] += int(r["cost_micro_inr"])
        ta["cache_hits"] += int(r["cache_hit"])

        prov = r["resolved_provider"]
        if prov and prov not in ("none", "semantic_cache"):
            pa = prov_agg[prov]
            pa["requests"] += 1
            pa["errors"] += 1 if int(r["status_code"]) >= 400 else 0
            pa["latencies"].append(float(r["provider_latency_ms"]))

        if r["ab_variant"]:
            aba = ab_agg[r["ab_variant"]]
            aba["requests"] += 1
            aba["errors"] += 1 if int(r["status_code"]) >= 400 else 0
            aba["fallbacks"] += 1 if int(r["fallback_triggered"]) == 1 else 0
            aba["cost_micro_inr"] += int(r["cost_micro_inr"])
            aba["latencies"].append(float(r["latency_ms"]))

    spend_by_team = sorted(
        [
            {
                "team_id": tid,
                "requests": v["requests"],
                "errors": v["errors"],
                "tokens": v["tokens"],
                "spend_inr": round(v["cost_micro_inr"] / MICRO_INR_PER_INR, 6),
                "cache_hit_rate": round(v["cache_hits"] / v["requests"], 4) if v["requests"] else 0.0,
            }
            for tid, v in team_agg.items()
        ],
        key=lambda x: -x["spend_inr"],
    )

    provider_breakdown = {
        prov: {
            "requests": v["requests"],
            "error_rate": round(v["errors"] / v["requests"], 4) if v["requests"] else 0.0,
            "p95_provider_latency_ms": round(float(np.percentile(v["latencies"], 95)), 2) if v["latencies"] else 0.0,
        }
        for prov, v in prov_agg.items()
    }

    ab_metrics = {
        var: {
            "requests": v["requests"],
            "error_rate": round(v["errors"] / v["requests"], 4) if v["requests"] else 0.0,
            "fallback_count": v["fallbacks"],
            "fallback_rate": round(v["fallbacks"] / v["requests"], 4) if v["requests"] else 0.0,
            "avg_latency_ms": round(float(np.mean(v["latencies"])), 2) if v["latencies"] else 0.0,
            "total_cost_inr": round(v["cost_micro_inr"] / MICRO_INR_PER_INR, 6),
        }
        for var, v in ab_agg.items()
    }

    return {
        "total_requests": len(rows),
        "error_rate": round(errors / len(rows), 4),
        "cache_hit_rate": round(cache_hits / len(rows), 4),
        "fallback_rate": round(fallbacks / len(rows), 4),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "p50_gateway_overhead_ms": round(float(np.percentile(overheads, 50)), 2),
        "p95_gateway_overhead_ms": round(float(np.percentile(overheads, 95)), 2),
        "p95_retry_wait_ms": round(float(np.percentile(retry_waits, 95)), 2),
        "total_spend_inr": round(total_micro / MICRO_INR_PER_INR, 6),
        "spend_by_team": spend_by_team,
        "provider_breakdown": provider_breakdown,
        "ab_metrics": ab_metrics,
    }
