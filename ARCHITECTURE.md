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

## Data Model

### Control Plane & Trace Tables (SQLite WAL; mirrored to Redis on Vercel)

| Table | Primary Key | Key Columns & Purpose |
| :--- | :--- | :--- |
| `teams` | `team_id` | `name`, `rpm`, `budget_micro_inr` (integer micro-INR, ₹1 = 10⁶), `token_budget`, `routing_policy`, `blocked_topics_json`, `cache_threshold`, `cache_ttl_sec`, `shadow_model`, `shadow_sample_rate`, `ab_config_json`, `created_at` |
| `api_keys` | `key_hash` | `key_prefix` (16-char unique prefix for revocation), `team_id` (FK), `active` (`1`/`0`), `created_at` |
| `prompts` | `prompt_id` | `team_id`, `slug` (`UNIQUE(team_id, slug)`), `created_at` |
| `prompt_versions` | `version_id` | `prompt_id`, `version_num` (`UNIQUE(prompt_id, version_num)`), immutable `template`, `variables_json`, `sha256`, `created_at` |
| `prompt_aliases` | `(prompt_id, alias)` | `version_num` (e.g., `prod` → `2`), `updated_at` — enables zero-deploy promotion & rollback |
| `eval_datasets` | `dataset_id` | `team_id`, `name`, `items_json`, `created_at` |
| `eval_runs` | `run_id` | `team_id`, `dataset_id`, `prompt_slug`, `status`, `results_json` (matrix + winner), `created_at`, `completed_at` |
| `traces` | `trace_id` | `session_id`, `team_id`, `api_key_prefix`, `route_policy`, `requested_model`, `resolved_provider`, `resolved_model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_micro_inr`, `latency_ms`, `gateway_overhead_ms`, `provider_latency_ms`, `retry_wait_ms`, `cache_hit`, `fallback_triggered`, `fallback_chain_json`, `pii_redacted_json`, `schema_repaired`, `ab_variant`, `status_code`, `error_code`, `created_at` (indexed on `(team_id, created_at)`) |
| `shadow_comparisons` | `id` | `trace_id`, `team_id`, `primary_provider`/`model`, `shadow_provider`/`model`, latencies, micro-INR costs, `semantic_similarity`, `shadow_status`, `created_at` |
| `state_versions` | `scope` | Monotonic `version` counter (`teams`, `prompts`, `cache:<team_id>`) for cross-process cache invalidation |

### Shared Redis Keyspace (Upstash Redis / Docker Compose)

- `tomato:state:teams` (Hash: `team_id → JSON`), `tomato:state:teams_ver` (monotonic invalidation counter)
- `tomato:state:api_keys` (Hash: `key_hash → JSON`), `tomato:state:key_prefix` (Hash: `key_prefix → key_hash`)
- `tomato:state:traces` (capped List, latest 2,000), `tomato:state:shadows` (capped List, latest 500)
- `tomato:rpm:<key_hash>` (Sorted Set sliding window via atomic Lua script)
- `tomato:budget:inr:<team_id>`, `tomato:budget:tok:<team_id>` (atomic `INCRBY` counters)
- `tomato:traces` (Redis Stream via `XADD` for async `trace_worker`), `tomato:eval_jobs` (Queue for `eval_worker`)

### Reference Refund Agent DB (`orders.db`)

- `orders`: `order_id`, `customer_id`, `status`, `amount_inr`, `delivered_hours_ago`, `issue` (pre-seeded `ORD-1001`, `ORD-1002`, etc.)
- `escalations`: `escalation_id`, `order_id`, `reason`, `created_at`

## Key Design Trade-offs

| Decision | Trade-off Chosen | Why / When to Revisit |
| :--- | :--- | :--- |
| **SQLite WAL + optional Redis sync vs Postgres-required** | Zero-setup local dev & serverless cold-start simplicity; Upstash Redis eliminates split-brain for teams, keys/revocations, traces, metrics, shadows, RPM, and budgets on Vercel. | Prompts & eval tables remain per-instance SQLite on serverless until a Postgres backend (`profiles: ["optional"]` in `docker-compose.yml`) is wired. |
| **Stateless HMAC-SHA256 keys (`tm_s_...`) on serverless** | Embeds compact team config signed with server secret so cold `/tmp` Lambdas authenticate instantly with zero DB round-trip, while Redis/SQLite revocations still override and block revoked keys. | Payload changes (e.g., team policy edits) rely on Redis/DB sync rather than re-issuing existing keys. |
| **Remote `gemini-embedding-001` vs local `blake2b` vectors** | Real embeddings (`USE_REAL_EMBEDDINGS=true`, threshold `0.82`) catch true paraphrases (`0.95–0.97` cosine similarity) on non-streaming requests; streaming bypasses cache so SSE TTFB stays unaffected. | Adds ~300–500 ms on non-streaming cache misses; at high QPS, move to a local ONNX embedder + sharded Qdrant. |
| **First-chunk buffering for streaming failover** | Buffers only the first SSE chunk before committing HTTP headers so pre-TTFB failures and chaos faults switch providers transparently. | Cannot transparently switch providers mid-stream after bytes reach the client; mid-stream failures emit an error frame + `status_code=502` trace. |
| **Integer micro-INR accounting (`1 ₹ = 10⁶`)** | Eliminates floating-point rounding drift across millions of token charges. | Pricing catalog is static INR approximations (`DEFAULT_MODEL_CATALOG`); production should refresh provider prices from billing APIs. |
| **`ADMIN_TOKEN` optional & unset on public demo** | Lets evaluators open `/ui` and inspect all 5 tabs directly with zero login barrier, while keeping constant-time auth enforcement implemented and unit-tested (`401` when set). | Always set `ADMIN_TOKEN` (and disable `ENABLE_EVAL_HOOKS`) on real internal deployments. |
| **Integer-bucketed A/B + `FB %` visibility** | Deterministic sticky routing by `session_id` with fallback-rate attribution (`fallback_count` / `fallback_rate`) so free-tier `429` failovers never silently masquerade as native arm performance. | Revisit with strict arm-pinning (fail instead of fallback) when running statistically pure offline experiments. |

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
