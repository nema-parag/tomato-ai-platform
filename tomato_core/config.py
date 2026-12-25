from __future__ import annotations

import hashlib
import os
import pathlib
import secrets
from dataclasses import dataclass, field
from typing import Dict, List


MICRO_INR_PER_INR = 1_000_000


def _load_dotenv() -> None:
    """Zero-dependency .env loader. Never overrides explicitly set environment variables."""
    project_root = pathlib.Path(__file__).resolve().parent.parent
    for candidate in (pathlib.Path.cwd() / ".env", project_root / ".env"):
        if not candidate.is_file():
            continue
        try:
            for raw_line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            pass
        break


_load_dotenv()

if os.getenv("VERCEL"):
    os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/tomato_platform.db")
    os.environ.setdefault("ORDERS_DB_PATH", "/tmp/orders.db")


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    input_inr_per_1m: float
    output_inr_per_1m: float
    quality_score: float  # 0-100 static quality tier
    base_ttfb_ms: float   # initial prior for fastest policy before live EMA warms up

    def compute_cost_micro_inr(self, prompt_tokens: int, completion_tokens: int) -> int:
        in_cost = (prompt_tokens * self.input_inr_per_1m) / 1_000_000.0
        out_cost = (completion_tokens * self.output_inr_per_1m) / 1_000_000.0
        return int(round((in_cost + out_cost) * MICRO_INR_PER_INR))


# Default provider-model catalog (INR pricing approx @ 85 INR/USD)
DEFAULT_MODEL_CATALOG: Dict[str, ModelSpec] = {
    "groq:qwen/qwen3.8-27b": ModelSpec(
        provider="groq",
        model_id="qwen/qwen3.8-27b",
        input_inr_per_1m=8.50,
        output_inr_per_1m=25.50,
        quality_score=85.0,
        base_ttfb_ms=140.0,
    ),
    "groq:openai/gpt-oss-120b": ModelSpec(
        provider="groq",
        model_id="openai/gpt-oss-120b",
        input_inr_per_1m=12.75,
        output_inr_per_1m=51.00,
        quality_score=91.0,
        base_ttfb_ms=260.0,
    ),
    "gemini:gemini-3.5-flash-lite": ModelSpec(
        provider="gemini",
        model_id="gemini-3.5-flash-lite",
        input_inr_per_1m=12.75,
        output_inr_per_1m=51.00,
        quality_score=86.0,
        base_ttfb_ms=190.0,
    ),
    "gemini:gemini-3-flash-preview": ModelSpec(
        provider="gemini",
        model_id="gemini-3-flash-preview",
        input_inr_per_1m=42.50,
        output_inr_per_1m=255.00,
        quality_score=93.0,
        base_ttfb_ms=320.0,
    ),
    "openai:gpt-4o-mini": ModelSpec(
        provider="openai",
        model_id="gpt-4o-mini",
        input_inr_per_1m=12.75,
        output_inr_per_1m=51.00,
        quality_score=84.0,
        base_ttfb_ms=220.0,
    ),
    "openai:gpt-4o": ModelSpec(
        provider="openai",
        model_id="gpt-4o",
        input_inr_per_1m=212.50,
        output_inr_per_1m=850.00,
        quality_score=94.0,
        base_ttfb_ms=360.0,
    ),
    "anthropic:claude-3-5-haiku-latest": ModelSpec(
        provider="anthropic",
        model_id="claude-3-5-haiku-latest",
        input_inr_per_1m=68.00,
        output_inr_per_1m=340.00,
        quality_score=85.0,
        base_ttfb_ms=240.0,
    ),
    "anthropic:claude-3-7-sonnet-latest": ModelSpec(
        provider="anthropic",
        model_id="claude-3-7-sonnet-latest",
        input_inr_per_1m=255.00,
        output_inr_per_1m=1275.00,
        quality_score=95.0,
        base_ttfb_ms=390.0,
    ),
}


@dataclass
class Settings:
    enable_eval_hooks: bool = field(
        default_factory=lambda: os.getenv("ENABLE_EVAL_HOOKS", "true").lower() == "true"
    )
    use_mock_providers: bool = field(
        default_factory=lambda: os.getenv("USE_MOCK_PROVIDERS", "false").lower() == "true"
    )
    use_real_embeddings: bool = field(
        default_factory=lambda: os.getenv("USE_REAL_EMBEDDINGS", "false").lower() == "true"
    )
    gemini_embedding_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    )
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./tomato_platform.db")
    )
    redis_url: str = field(
        default_factory=lambda: (
            os.getenv("REDIS_URL")
            or os.getenv("KV_URL")
            or os.getenv("UPSTASH_REDIS_URL")
            or ""
        )
    )
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", ""))
    clickhouse_url: str = field(default_factory=lambda: os.getenv("CLICKHOUSE_URL", ""))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    provider_timeout_sec: float = field(
        default_factory=lambda: float(os.getenv("PROVIDER_TIMEOUT_SEC", "20.0"))
    )
    semantic_cache_threshold: float = field(
        default_factory=lambda: float(
            os.getenv(
                "SEMANTIC_CACHE_THRESHOLD",
                "0.82" if os.getenv("USE_REAL_EMBEDDINGS", "false").lower() == "true" else "0.94",
            )
        )
    )
    semantic_cache_ttl_sec: int = field(
        default_factory=lambda: int(os.getenv("SEMANTIC_CACHE_TTL_SEC", "1800"))
    )
    semantic_cache_timeout_ms: float = field(
        default_factory=lambda: float(os.getenv("SEMANTIC_CACHE_TIMEOUT_MS", "20.0"))
    )
    trace_queue_max_size: int = field(
        default_factory=lambda: int(os.getenv("TRACE_QUEUE_MAX_SIZE", "10000"))
    )
    gateway_base_url: str = field(
        default_factory=lambda: os.getenv("GATEWAY_BASE_URL", "http://localhost:8000")
    )
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN", ""))
    stateless_keys: bool = field(
        default_factory=lambda: (
            os.getenv("STATELESS_KEYS", "").lower() == "true"
            or (os.getenv("STATELESS_KEYS", "") == "" and bool(os.getenv("VERCEL")))
        )
    )
    signing_secret: str = field(default_factory=lambda: os.getenv("TOMATO_SIGNING_SECRET", ""))
    enabled_providers: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.signing_secret:
            seed_parts = [
                self.gemini_api_key,
                self.groq_api_key,
                self.openai_api_key,
                self.anthropic_api_key,
            ]
            if any(seed_parts):
                material = "tomato-key-signing-v1|" + "|".join(seed_parts)
                self.signing_secret = hashlib.sha256(material.encode("utf-8")).hexdigest()
            else:
                self.signing_secret = secrets.token_hex(32)
        if not self.enabled_providers:
            raw = os.getenv("ENABLED_PROVIDERS", "")
            if raw.strip():
                self.enabled_providers = [p.strip() for p in raw.split(",") if p.strip()]
            elif self.use_mock_providers:
                self.enabled_providers = ["gemini", "openai", "anthropic"]
            else:
                active = []
                if self.gemini_api_key:
                    active.append("gemini")
                if self.groq_api_key:
                    active.append("groq")
                if self.openai_api_key:
                    active.append("openai")
                if self.anthropic_api_key:
                    active.append("anthropic")
                # Fallback to mock-capable defaults if no keys set in local dev
                self.enabled_providers = active or ["gemini", "openai"]
