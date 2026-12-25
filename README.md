# Tomato AI Platform — Production LLM Gateway

**Live Demo (Vercel):** [https://tomato-ai-platform-gamma.vercel.app](https://tomato-ai-platform-gamma.vercel.app)  
**GitHub Repository:** [https://github.com/nema-parag/tomato-ai-platform](https://github.com/nema-parag/tomato-ai-platform)  
[![CI](https://github.com/nema-parag/tomato-ai-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/nema-parag/tomato-ai-platform/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Internal multi-provider LLM platform built for 40 product teams: an OpenAI-compatible gateway (`POST /v1/chat/completions`, `GET /v1/models`) with policy routing (`cheapest` / `fastest` / `best_quality` + per-route `X-Tomato-Policy`), circuit-breaker fallbacks (shadow-isolated & 429-aware), micro-INR budgets & key rotation, stateless HMAC-SHA256 signed API keys for serverless horizontal scaling, tenant-isolated semantic caching (live `gemini-embedding-001` embeddings + Qdrant REST support), PII/topic/schema guardrails (English + Hindi), a zero-deploy prompt registry with cross-process hot reload, offline evals, non-blocking async tracing (Redis Streams / ClickHouse HTTP / SQLite WAL), Prometheus `/metrics`, a reference refund-resolution agent, shadow traffic, A/B routing, and an MCP analytics server (`mcp 1.x` & `2.x`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for Mermaid architecture & circuit-breaker diagrams and full walkthrough answers.

## Architecture

```text
Client / Refund Agent
  └─ POST /v1/chat/completions (Bearer key, stream=true, tools, X-Tomato-Chaos)
       ▼
[Gateway Data Plane — services/gateway/main.py]  <-- HOT PATH ENDS ON SOCKET FLUSH
  1. Key Auth (SHA-256 hash + in-memory cache)
  2. Per-Key Sliding-Window RPM (Redis Lua) + Per-Team Micro-INR/Token Budget Gate
  3. Prompt Registry Resolution (hot-promoted aliases, zero deploy)
  4. Input Guardrails: PII Redaction (Email, PAN, Phone, Verhoeff Aadhaar + Hindi) + Blocked Topics
  5. Tenant-Isolated Semantic Cache (hard latency budget + entity/negation safety gates)
  6. Policy Router (cheapest / fastest / best_quality + A/B sticky routing + Chaos hook)
     └─ Provider Adapters: Gemini, OpenAI, Anthropic (+ deterministic Mock for CI)
     └─ Retries + Exponential Backoff + 3-State Circuit Breaker
  7. Output Guardrail: JSON Schema Validation + 1 Automatic Repair Retry
  8. Non-Blocking Enqueue ──► [Async Trace Pipeline (asyncio Queue / Redis Streams)]
                          ──► [Async Shadow Traffic Mirror]
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼                                                       ▼
[Control Plane & Admin UI — :8001/ui]                   [Async Workers & Tools]
- Teams, Keys, Budgets, Policies                        - trace_worker (Redis Streams -> Store)
- Prompt Registry + Hot Promotion                       - eval_worker (v1 vs v2 x 2 models)
- Traces, p50/p95 Latency & Spend by Team               - refund_agent (:8002, M8 reference app)
- Shadow Comparison Reports                             - mcp_server (Analytics MCP tools)
```

## Quick Start

### 1. Run Full Multi-Service Stack (Docker Compose)
```bash
cp .env.example .env
# Add at least 2 provider API keys (GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY)
# Or set USE_MOCK_PROVIDERS=true for zero-key local evaluation
docker compose up --build
```
- **Gateway Data Plane:** `http://localhost:8000` (`POST /v1/chat/completions`, `GET /health`)
- **Control Plane & Admin UI:** `http://localhost:8001/ui`
- **Reference Refund Agent:** `http://localhost:8002/resolve`

### 2. Deploy Live on Vercel (Single Public URL)
**Live production deployment:** `https://tomato-ai-platform-gamma.vercel.app` (Python `3.12` pinned via [.python-version](.python-version)).

The repository includes [vercel.json](vercel.json) and a unified FastAPI entrypoint at [api/index.py](api/index.py) that serves the Gateway, Admin Console UI, Control Plane API, M8 Refund Agent, and MCP analytics endpoints under one URL:
- Import this GitHub repo in **Vercel → Add New Project**.
- Set Environment Variables in Vercel:
  - `ENABLE_EVAL_HOOKS=true`
  - `USE_MOCK_PROVIDERS=false`
  - `USE_REAL_EMBEDDINGS=true` and `SEMANTIC_CACHE_THRESHOLD=0.82` (live `gemini-embedding-001` semantic cache paraphrase matching)
  - `GEMINI_API_KEY` and `GROQ_API_KEY` (at least 2 real provider keys)
  - Optional security & scaling flags:
    - `ADMIN_TOKEN=<secret>` — protects `/api/teams*`, `/api/keys*`, `/api/prompts*`, and `/api/evals*` via `Authorization: Bearer <secret>` or `X-Admin-Token` (intentionally left unset on the public evaluator demo so `/ui` opens directly with zero login).
    - `STATELESS_KEYS=true` (auto-enabled on Vercel) + optional `TOMATO_SIGNING_SECRET` — issues HMAC-SHA256 signed API keys (`tm_s_...`) so concurrent serverless instances verify and auto-hydrate teams cleanly without `401` errors on cold `/tmp` SQLite instances.
    - Optional durable shared backends: `REDIS_URL` (auto-reads `KV_URL` / `UPSTASH_REDIS_URL` too — e.g. Upstash Redis Free Tier in Vercel Storage automatically eliminates cross-container split-brain for teams, keys/revocations, traces, spend totals, metrics, shadow comparisons, RPM limits, and budgets with zero code changes), `QDRANT_URL`, `CLICKHOUSE_URL`
- Vercel routes `/` and `/ui` → Admin UI, `/v1/chat/completions` & `/v1/models` → Gateway, `/api/eval/*` → Eval hooks, `/api/*` → Control Plane, `/resolve` / `/orders` / `/escalations` → Refund Agent, `/metrics` → Prometheus, and `/api/mcp/*` → MCP analytics.
- *(Note: without external Redis/Postgres/Qdrant/ClickHouse, Vercel uses writable `/tmp/tomato_platform.db` with stateless HMAC keys for reliable cross-instance auth and automatic post-request trace flushing; trace totals, budgets, and key revocations are scoped to warm instances until Redis/Postgres/ClickHouse are attached.)*

### 3. Run Tests & Load Benchmark Locally (Zero External Services Needed)
```bash
python -m unittest -v tests/test_platform.py   # 13 tests (M1–M8, G2, sync, HMAC keys, ADMIN_TOKEN, policy cache, stream EMA, Redis sync)
python -m scripts.load_test --mode engine --concurrency 50 --rounds 2
python -m scripts.demo_e2e
python -m scripts.verify_live   # full 15-check live acceptance suite against running services
```

## Automated Evaluation Hooks (`ENABLE_EVAL_HOOKS=true`)

| Endpoint / Header | Description |
| :--- | :--- |
| `POST /api/eval/team` | Accepts optional `{"rpm", "budget_inr", "blocked_topics", "routing_policy"}` and returns `{"api_key", "team_id", ...}`. |
| `GET /api/eval/providers` | Returns active provider names accepted by the chaos header (e.g. `{"providers": ["gemini", "groq"]}` on the live Vercel deployment). |
| `X-Tomato-Chaos: fail-provider=<name>` | Forces `<name>` to fail synthetically for that request only (isolated from global circuit breaker); gateway fails over transparently. |
| `"model": "auto"` / unknown model | Routes dynamically via the team's active policy (`cheapest`, `fastest`, `best_quality`). |

## Load Test Results (G2: 50 Concurrent SSE Streams)

Target: **p95 gateway overhead < 50 ms** (excluding upstream provider latency).

Measured via `python -m scripts.load_test --mode engine --concurrency 50 --rounds 2` (100 total concurrent SSE streams):

| Metric | Measured Value |
| :--- | :--- |
| Concurrency | 50 simultaneous SSE streams |
| Total Streams Completed | 100 |
| **p50 Gateway Overhead** | **0.25 ms** |
| **p95 Gateway Overhead** | **0.36 ms** (< 50 ms target) |
| p99 Gateway Overhead | 0.41 ms |
| Max Gateway Overhead | 1.66 ms |
| Total Wall Time (incl. simulated upstream) | 0.078 s |

- **Live HTTP Load Test (`python -m scripts.load_test --mode http --url http://127.0.0.1:8000 --concurrency 50`):**
  - 50 simultaneous SSE streams completed in `0.11 s`
  - **p50 Gateway Overhead:** **`0.08 ms`**
  - **p95 Gateway Overhead:** **`0.52 ms`** (`< 50 ms` target)
  - Max Gateway Overhead: `1.29 ms`

Run against a live HTTP gateway with:
```bash
python -m scripts.load_test --mode http --url http://localhost:8000 --concurrency 50
```

## Feature Checklist

- **M1 Gateway:** OpenAI-compatible `POST /v1/chat/completions`, SSE streaming (`stream: true`), tool calling across Gemini, OpenAI, and Anthropic, per-team hashed API keys.
- **M2 Routing & Resilience:** `cheapest`, `fastest` (live EMA latency), `best_quality` policies; automatic fallback on `429`/`5xx`/timeouts with exponential backoff + jitter; 3-state circuit breaker; streaming first-chunk buffering for pre-TTFB failover; request-scoped `X-Tomato-Chaos` hook.
- **M3 Budgets & Rate Limits:** Redis Lua sliding-window RPM per key; integer micro-INR ($1\text{ ₹} = 10^6\text{ micro-INR}$) & token budgets per team; OpenAI-formatted `429` responses with `Retry-After` & `X-RateLimit-*` headers.
- **M4 Semantic Cache:** Tenant-isolated per `team_id` and partitioned by `(model/policy, prompt_version, schema_hash)`; configurable similarity threshold & TTL; optional real embeddings (`USE_REAL_EMBEDDINGS=true`, e.g. `gemini-embedding-001` / `text-embedding-3-small`) with cross-process deterministic `blake2b` fallback for `< 50 ms` hot paths; optional Qdrant HTTP REST backend (`QDRANT_URL`); bypasses tools and `temperature > 0.2`; literal/order-ID and negation invariance checks prevent false hits; hit-rate metrics per team; cross-process invalidation on prompt promotion.
- **M5 Guardrails:** Pre-provider & pre-log PII redaction (Email, PAN including synthetic test PANs, Phone incl. `5-5`/`3-3-4`/Devanagari formats, Verhoeff-validated Aadhaar, plus Hindi Devanagari numeral normalization & Hindi name/address patterns); two-tier blocked-topics policy; JSON Schema output validation with 1 automatic repair retry (including prompt-injected schema enforcement for Anthropic).
- **M6 Prompt Registry & Evals:** Immutable versioned prompts with `{{variables}}`; zero-deploy alias promotion (`prod`/`staging`) with cross-process invalidation via `state_versions`; eval runner comparing `v1` vs `v2` across 2 models on accuracy, p50/p95 latency, and ₹ cost (default Gemini model: `gemini:gemini-3.5-flash-lite`).
- **M7 Observability:** Non-blocking async trace queue (`asyncio.Queue` -> Redis Streams -> Trace Store) covering both `200` and error responses (`400`/`404`/`422`/`429`/`5xx`); metrics endpoint & tabbed Admin UI with `p50`/`p95` latency, error rate, cache hit rate, fallback rate, circuit breakers, A/B metrics, shadow reports, and spend by team.
- **M8 Reference Agent:** Refund-resolution agent (`services/refund_agent/`) with 4 tools over a mock orders SQLite DB, routing exclusively through `/v1/chat/completions` with `X-Session-Id` trace stitching (preserves Gemini 3.x `thought_signature` on multi-turn tool calls).
- **G1–G3 & Bonus:** Full tabbed Admin UI (`/ui` — teams/budgets/policies editor, prompt create & promote, eval datasets & matrix runner, shadow & A/B dashboards, circuit breakers), 50-stream load test, async shadow traffic with comparison report, MCP analytics server (`services/mcp_server/server.py`, compatible with both `mcp 1.x` and `mcp 2.x`), A/B sticky weighted routing with online metrics, and Hindi PII detection.
- **Zero-dependency `.env` loader:** `tomato_core/config.py` automatically reads `.env` without overriding explicit env vars.

## Test Logins & Access (Demo Deployment)

| Surface | Access / Credentials |
| :--- | :--- |
| **Admin Console UI** (`/`, `/ui`) | **No login required** on the live public demo (`ADMIN_TOKEN` intentionally left unset so evaluators can inspect all 5 tabs directly; when `ADMIN_TOKEN` is configured, `/api/teams*`, `/api/keys*`, `/api/prompts*`, and `/api/evals*` require `Authorization: Bearer <ADMIN_TOKEN>` or `X-Admin-Token`). |
| **Gateway API Key** (`POST /v1/chat/completions`) | Mint a fresh isolated team & key anytime via `POST /api/eval/team` (or the **Teams** tab → *Create Team*). On Vercel, keys are HMAC-SHA256 signed (`tm_s_...`) and persisted in shared Upstash Redis. |
| **Demo Prompt & Eval Seed** | Click **Load Sample Prompts & Dataset** in the **Prompt Registry** tab to create `refund-policy` (`v1` prod, `v2` draft) and `refund-golden` in one click. |
| **Mock Orders DB** (M8 Agent) | Pre-seeded orders include `ORD-1001` (auto-refund eligible, under ₹500) and `ORD-1002` (escalation > ₹500); inspect via `GET /orders` and `GET /escalations`. |

## Feature Status Matrix

| ID | Feature | Status | Notes |
| :--- | :--- | :--- | :--- |
| **M1** | OpenAI-compatible gateway (SSE + tools, ≥2 providers, per-team keys) | **Live & Verified** | Real `gemini` (`gemini-3.5-flash-lite`, `gemini-3-flash-preview`) + `groq` (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`); OpenAI & Anthropic adapters also included. |
| **M2** | Routing policies, retries, circuit breaker, chaos failover | **Live & Verified** | `cheapest` / `fastest` (sync + stream EMA TTFB) / `best_quality`, `X-Tomato-Policy`, `429`-aware breaker, isolated `X-Tomato-Chaos`. |
| **M3** | RPM limits, token & ₹ budgets, exact accounting | **Live & Verified** | Integer micro-INR math, Redis Lua sliding-window RPM, `429` + `Retry-After`. |
| **M4** | Tenant-isolated semantic cache + safety gates | **Live & Verified** | Live `gemini-embedding-001` (`threshold=0.82`), exact + paraphrase hits, policy/team/prompt/schema partition, entity/negation checks; optional Qdrant backend. |
| **M5** | PII redaction, blocked topics, JSON Schema + 1 repair retry | **Live & Verified** | Email/PAN/Phone/Verhoeff Aadhaar + Hindi; repair retry mock-tested in CI (`13/13`). |
| **M6** | Versioned prompt registry, evals (`v1` vs `v2` × 2 models), hot promote | **Live & Verified** | Zero-deploy alias rollout + live 4-cell eval matrix verified. |
| **M7** | Async trace pipeline & observability dashboard | **Live & Verified** | Non-blocking queue → Upstash Redis / SQLite WAL / optional ClickHouse HTTP; Prometheus `/metrics`; zero split-brain live on Vercel. |
| **M8** | Refund-resolution agent through gateway | **Live & Verified** | 4 tools (`lookup_order`, `check_refund_policy`, `process_refund`, `escalate_ticket`) over mock orders DB with `X-Session-Id` trace stitching. |
| **G1** | Admin UI for teams, keys, budgets, policies | **Live & Verified** | 5-tab console with Trace Inspector, Keys/Usage & Prompt Preview modals. |
| **G2** | 50-stream concurrent SSE load test (`p95 < 50 ms` OH) | **Verified (Local + CI)** | `p95 = 0.36 ms` engine / `0.52 ms` live HTTP; runs on every CI push. |
| **G3** | Shadow traffic + comparison report | **Live & Verified** | Breaker-isolated async mirroring; persisted in Upstash Redis. |
| **Bonus** | MCP analytics server, A/B routing, Hindi PII | **Live & Verified** | `mcp 1.x`/`2.x` + HTTP `/api/mcp/*`; A/B sticky routing w/ `FB %`; Devanagari phone/Aadhaar/name/address redaction. |

## AI Usage Log

- **Tools used:** Antigravity coding agent (with Gemini models) for iterative implementation, code review, live API/browser auditing, and documentation.
- **What AI helped with:**
  - Reviewing and hardening the extracted starter architecture (`tomato_core`, `services`, `api/index.py`, `docker-compose.yml`, `.github/workflows/ci.yml`).
  - Updating provider adapters for real free-tier APIs (`groq` OpenAI-compatible adapter, Gemini 3.x `thought_signature` preservation and foreign-tool-call sanitization, `gemini-embedding-001` calibration).
  - Adding serverless reliability fixes (stateless HMAC-SHA256 `tm_s_` keys, shared Upstash Redis sync in `PlatformStore`, optional `ADMIN_TOKEN` guard, security headers, `.python-version`, `mcp` CI dependency, Docker build validation in CI).
  - Running repeated strict evaluator passes (local `unittest`, live HTTP probes, edge-case audit, and headless browser inspection) and fixing surfaced defects (`X-Tomato-Policy` cache partition leak, empty `messages[]` Pydantic validation, mid-stream `502` trace code, streaming EMA TTFB, and Admin UI overflow/alignment bugs).
- **What was manually configured & verified by the author:**
  - Provisioning real `GEMINI_API_KEY` and `GROQ_API_KEY` credentials in local `.env` and Vercel project settings (never committed).
  - Creating the public GitHub repository, connecting Vercel GitHub integration, attaching Upstash Redis from Vercel Marketplace, and filling repository metadata.
  - Reviewing all changes, commits, CI runs, and live production endpoints.

## Walkthrough Notes

1. **Where the hot path ends:** Immediately after the last response byte (or `data: [DONE]\n\n`) flushes to the client socket. Trace persistence, shadow traffic mirroring, and evals run strictly asynchronously off the hot path.
2. **Circuit breaker lifecycle:** `CLOSED -> OPEN` after consecutive retryable failures or >=50% rolling-window error rate; `OPEN -> HALF_OPEN` after exponential cooldown allowing bounded probe requests; `HALF_OPEN -> CLOSED` after consecutive probe successes (or back to `OPEN` on failure). Chaos faults are request-scoped and do not trip the shared breaker.
3. **Preventing wrong semantic cache answers:** Five gates: (a) bypass when `tools` exist or `temperature > 0.2`, (b) strict `(team_id, model/policy, prompt_version, schema_hash)` partitioning, (c) exact entity/number/order-ID set equality, (d) polarity/negation token set equality, and (e) per-team TTL + instant invalidation on prompt promotion.
4. **What breaks first at 10x traffic:** (1) Upstream provider TPM/RPM limits & connection pools -> fix via multi-key org pooling & HTTP/2; (2) semantic cache embedding/vector scan IOPS -> fix via exact-hash Redis L1 + batched local ONNX embedder + sharded Qdrant; (3) single Redis hot keys & trace stream contention -> fix via dedicated rate-limit vs trace stream clusters; (4) SSE long-lived socket FDs/memory -> fix via horizontal autoscaling on active connections and L7 proxy tuning.
