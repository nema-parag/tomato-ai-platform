# Tomato AI Platform — Architecture & Walkthrough Guide

## System Architecture

```mermaid
flowchart LR
    C["40 Product Teams / Refund Agent"] -->|"POST /v1/chat/completions (Bearer key, SSE, tools)"| G["Gateway Data Plane (:8000)"]

    subgraph HOT["Hot Path (ends on socket flush)"]
        G --> A["1. SHA-256 Key Auth + state_versions Sync"]
        A --> R["2. RPM (Redis Lua) + Micro-INR & Token Budget"]
        R --> P["3. Prompt Registry Hot Alias Resolution"]
        P --> GR["4. PII Redaction (EN + HI) + Blocked Topics (user/tool only)"]
        GR --> SC["5. Tenant-Isolated Semantic Cache (5 Safety Gates)"]
        SC --> RT["6. Policy Router (cheapest/fastest/best_quality + A/B + Chaos)"]
        RT --> CB["3-State Circuit Breaker + Backoff Retries"]
        CB --> PR["Gemini / Groq / OpenAI / Anthropic"]
        PR --> JS["7. JSON Schema Validation + 1 Auto-Repair Retry"]
    end

    JS -.->|"O(1) put_nowait (non-blocking)"| Q["Async Trace Queue / Redis Streams"]
    JS -.->|"asyncio.create_task"| SH["Shadow Traffic Mirror"]
    Q --> TW["trace_worker"]
    TW --> TS["SQLite WAL / ClickHouse HTTP"]
    CP["Control Plane & Admin UI (:8001/ui)"] --> DB["PlatformStore (state_versions sync)"]
    CP -.-> EW["eval_worker (tomato:eval_jobs)"]
    MCP["MCP Analytics Server (mcp 1.x / 2.x)"] --> TS
    RA["Refund Agent (:8002)"] -->|"gateway only + X-Session-Id"| G
```

## Walkthrough Answers

### 1. Where the hot path ends
Immediately after the final HTTP response byte (or `data: [DONE]\n\n` SSE frame) flushes to the client socket. Trace persistence (`asyncio.Queue.put_nowait`), Redis Streams `XADD`, ClickHouse HTTP batching, shadow traffic mirroring, and eval runs execute **strictly off the hot path**. If the bounded trace queue fills up (`TRACE_QUEUE_MAX_SIZE`), traces drop cleanly and increment `dropped_count` instead of adding latency.

### 2. How the circuit breaker opens and closes

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: consecutive_failures >= 3 OR (samples >= 5 and error_rate >= 50%)
    OPEN --> HALF_OPEN: monotonic() - opened_at >= cooldown_sec
    HALF_OPEN --> CLOSED: 2 consecutive probe successes (resets cooldown)
    HALF_OPEN --> OPEN: any probe failure (exponential backoff up to 120s)
```

- **Isolation:** Request-scoped `X-Tomato-Chaos: fail-provider=<name>` (single or comma-separated) skips the targeted provider **without** calling `breaker.record_failure()`, so chaos tests never poison global traffic.
- **Provider-first fallback:** `_dedupe_by_provider_first()` guarantees fallback immediately hops to a **different provider** before trying a second model on the same failing provider.
- **Streaming failover:** `execute_stream_with_first_chunk_fallback()` buffers **only the first chunk** before committing SSE headers, so pre-TTFB failures transparently switch providers.

### 3. How we stop the semantic cache from serving a wrong answer (5 gates)
1. **Hard bypass:** Skips cache whenever `tools` exist, `temperature > 0.2`, `stream: true`, `Cache-Control: no-cache`, or tool history appears.
2. **Strict multi-tenant partitioning:** Partition key hashes `(team_id, model/policy, prompt_version, response_format)` — Team A never sees Team B's answers, and `v1` never collides with `v2`.
3. **Entity / number invariance:** `extract_safety_signature()` requires exact equality of order IDs (`ORD-1001` ≠ `ORD-1002`), numbers, and redaction placeholders. Live verified: `gemini-embedding-001` scores `ORD-1001` vs `ORD-1002` at `0.9555`, which this gate **blocks**.
4. **Polarity & temporal invariance:** Exact equality of negation and time tokens (`not`, `never`, `don't`, `नहीं`, `मत`, `ना`, `today`, `yesterday`, `tomorrow`). Live verified: `Can I cancel` vs `Can I not cancel` scores `0.9772`, which this gate **blocks**.
5. **TTL + instant invalidation + output PII scrub:** Per-team TTL, automatic cross-process invalidation on prompt promotion via `state_versions`, and PII redaction applied to cached outputs.

### 4. What breaks first at 10× traffic (and fixes)
1. **Upstream provider RPM/TPM limits & HTTP connection pools** → Fix with multi-key org pooling, persistent HTTP/2 `AsyncClient` pools per provider (instead of per-request client creation), and token-bucket pre-admission.
2. **Semantic cache embedding latency / linear vector scan** → Fix with Redis L1 exact hash, batched local ONNX embedder (replacing 500 ms remote embedding API calls), and sharded Qdrant HNSW indexes.
3. **Single-node SQLite WAL write lock & shared Redis hot keys** → Fix by switching `PlatformStore` to Postgres (pooled via PgBouncer), separating Redis rate-limit and Redis Streams clusters, and scaling `trace_worker` consumers horizontally.
4. **Long-lived SSE socket FDs & memory** → Fix with horizontal pod autoscaling keyed on active SSE connections, proxy keep-alive tuning, and backpressure-aware streaming.
