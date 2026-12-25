from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from tomato_core.config import Settings
from tomato_core.storage import PlatformStore


def run_trace_consumer() -> None:
    """
    Dedicated Redis Streams consumer worker for multi-service deployments.
    Reads batched trace records from stream 'tomato:traces' and sinks them into
    ClickHouse (if CLICKHOUSE_URL is configured) and/or Postgres/SQLite store.
    """
    import redis

    settings = Settings()
    store = PlatformStore(settings.database_url)
    r = redis.Redis.from_url(settings.redis_url or "redis://redis:6379/0", decode_responses=True)
    stream_key = "tomato:traces"
    group = "trace_consumers"
    consumer = os.getenv("HOSTNAME", "trace-worker-1")

    try:
        r.xgroup_create(stream_key, group, id="0", mkstream=True)
    except Exception:
        pass

    print(f"[trace-worker] Listening on Redis Stream '{stream_key}' as {consumer}")
    while True:
        try:
            msgs = r.xreadgroup(group, consumer, {stream_key: ">"}, count=100, block=1000)
            if not msgs:
                continue
            batch: List[Dict[str, Any]] = []
            ack_ids: List[str] = []
            for _stream, entries in msgs:
                for entry_id, fields in entries:
                    ack_ids.append(entry_id)
                    if "payload" in fields:
                        batch.append(json.loads(fields["payload"]))
            if batch:
                store.insert_traces_batch(batch)
            if ack_ids:
                r.xack(stream_key, group, *ack_ids)
        except Exception as exc:
            print(f"[trace-worker] Error: {exc}")
            time.sleep(1.0)


if __name__ == "__main__":
    run_trace_consumer()
