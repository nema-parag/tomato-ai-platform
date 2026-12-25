from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from tomato_core.config import MICRO_INR_PER_INR


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def encode_stateless_key(team: "TeamRecord", signing_secret: str, nonce: Optional[str] = None) -> Optional[str]:
    """
    Encode a compact HMAC-SHA256 signed API key carrying TeamRecord metadata so
    ephemeral serverless instances (e.g. Vercel /tmp SQLite) verify and auto-hydrate
    the team on first sight with zero shared DB round-trips.
    Format: tm_s_<8-hex-nonce>_<b64url-json>.<b64url-hmac24>
    """
    if not signing_secret:
        return None
    key_nonce = (nonce or secrets.token_hex(4))[:8]
    payload = {
        "v": 1,
        "tid": team.team_id,
        "n": team.name[:64],
        "rpm": int(team.rpm),
        "b": int(team.budget_micro_inr),
        "tb": int(team.token_budget),
        "rp": team.routing_policy,
        "bt": list(team.blocked_topics[:16]),
        "ct": float(team.cache_threshold),
        "ttl": int(team.cache_ttl_sec),
    }
    raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(raw_json) > 1536:
        return None
    payload_b64 = _b64url_encode(raw_json)
    signing_input = f"{key_nonce}.{payload_b64}".encode("ascii")
    mac = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()[:24]
    sig_b64 = _b64url_encode(mac)
    return f"tm_s_{key_nonce}_{payload_b64}.{sig_b64}"


def decode_stateless_key(raw_key: str, signing_secret: str) -> Optional[Tuple["TeamRecord", str]]:
    """Verify HMAC signature and reconstruct (TeamRecord, key_prefix), or return None."""
    if not signing_secret or not raw_key.startswith("tm_s_") or "." not in raw_key:
        return None
    body_part, sig_b64 = raw_key[5:].rsplit(".", 1)
    if "_" not in body_part:
        return None
    key_nonce, payload_b64 = body_part.split("_", 1)
    if len(key_nonce) != 8 or not payload_b64 or not sig_b64:
        return None
    signing_input = f"{key_nonce}.{payload_b64}".encode("ascii")
    expected_mac = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()[:24]
    expected_sig = _b64url_encode(expected_mac)
    if not hmac.compare_digest(sig_b64, expected_sig):
        return None
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("ascii"))
        if payload.get("v") != 1 or not payload.get("tid"):
            return None
        team = TeamRecord(
            team_id=str(payload["tid"]),
            name=str(payload.get("n") or payload["tid"]),
            rpm=int(payload["rpm"]),
            budget_micro_inr=int(payload["b"]),
            token_budget=int(payload["tb"]),
            routing_policy=str(payload.get("rp") or "cheapest"),
            blocked_topics=[str(x) for x in payload.get("bt", [])],
            cache_threshold=float(payload.get("ct", 0.94)),
            cache_ttl_sec=int(payload.get("ttl", 1800)),
        )
        return team, raw_key[:16]
    except Exception:
        return None


@dataclass
class TeamRecord:
    team_id: str
    name: str
    rpm: int
    budget_micro_inr: int
    token_budget: int
    routing_policy: str
    blocked_topics: List[str]
    cache_threshold: float
    cache_ttl_sec: int
    shadow_model: Optional[str] = None
    shadow_sample_rate: float = 0.0
    ab_config: Optional[Dict[str, Any]] = None


class PlatformStore:
    """
    Control Plane + Trace Store persistence layer.
    Uses SQLite WAL mode out-of-the-box with zero external setup, and schema-compatible
    SQL for Postgres (Control Plane) & ClickHouse (Traces) in Docker Compose deployments.
    """

    def __init__(
        self,
        db_path: str = "./tomato_platform.db",
        stateless_keys: bool = False,
        signing_secret: str = "",
        redis_url: str = "",
        redis_client: Any = None,
    ) -> None:
        if db_path.startswith("sqlite:///"):
            db_path = db_path.replace("sqlite:///", "", 1)
        self.db_path = db_path
        self.stateless_keys = stateless_keys
        self._signing_secret = signing_secret
        self._redis: Any = None
        if redis_client is not None:
            self._redis = redis_client
        elif redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=30000;")
        for attempt in range(5):
            try:
                self._conn.execute("PRAGMA journal_mode=WAL;")
                break
            except sqlite3.OperationalError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self._key_cache: Dict[str, Tuple[str, str]] = {}  # key_hash -> (team_id, key_prefix)
        self._team_cache: Dict[str, TeamRecord] = {}
        self._teams_version: int = self.get_state_version("teams")
        self._redis_teams_version: int = 0

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS teams (
                    team_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    rpm INTEGER NOT NULL DEFAULT 60,
                    budget_micro_inr INTEGER NOT NULL DEFAULT 500000000,
                    token_budget INTEGER NOT NULL DEFAULT 5000000,
                    routing_policy TEXT NOT NULL DEFAULT 'cheapest',
                    blocked_topics_json TEXT NOT NULL DEFAULT '[]',
                    cache_threshold REAL NOT NULL DEFAULT 0.94,
                    cache_ttl_sec INTEGER NOT NULL DEFAULT 1800,
                    shadow_model TEXT,
                    shadow_sample_rate REAL NOT NULL DEFAULT 0.0,
                    ab_config_json TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS api_keys (
                    key_hash TEXT PRIMARY KEY,
                    key_prefix TEXT NOT NULL,
                    team_id TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(team_id) REFERENCES teams(team_id)
                );

                CREATE TABLE IF NOT EXISTS prompts (
                    prompt_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    slug TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(team_id, slug)
                );

                CREATE TABLE IF NOT EXISTS prompt_versions (
                    version_id TEXT PRIMARY KEY,
                    prompt_id TEXT NOT NULL,
                    version_num INTEGER NOT NULL,
                    template TEXT NOT NULL,
                    variables_json TEXT NOT NULL DEFAULT '[]',
                    sha256 TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(prompt_id, version_num)
                );

                CREATE TABLE IF NOT EXISTS prompt_aliases (
                    prompt_id TEXT NOT NULL,
                    alias TEXT NOT NULL,
                    version_num INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(prompt_id, alias)
                );

                CREATE TABLE IF NOT EXISTS eval_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    prompt_slug TEXT NOT NULL,
                    status TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    completed_at REAL
                );

                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    team_id TEXT NOT NULL,
                    api_key_prefix TEXT NOT NULL,
                    route_policy TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    resolved_provider TEXT NOT NULL,
                    resolved_model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_micro_inr INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    gateway_overhead_ms REAL NOT NULL DEFAULT 0.0,
                    provider_latency_ms REAL NOT NULL DEFAULT 0.0,
                    retry_wait_ms REAL NOT NULL DEFAULT 0.0,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    fallback_triggered INTEGER NOT NULL DEFAULT 0,
                    fallback_chain_json TEXT NOT NULL DEFAULT '[]',
                    pii_redacted_json TEXT NOT NULL DEFAULT '[]',
                    schema_repaired INTEGER NOT NULL DEFAULT 0,
                    ab_variant TEXT,
                    status_code INTEGER NOT NULL DEFAULT 200,
                    error_code TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_traces_team_time ON traces(team_id, created_at);

                CREATE TABLE IF NOT EXISTS shadow_comparisons (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    team_id TEXT NOT NULL,
                    primary_provider TEXT NOT NULL,
                    primary_model TEXT NOT NULL,
                    shadow_provider TEXT NOT NULL,
                    shadow_model TEXT NOT NULL,
                    primary_latency_ms REAL NOT NULL,
                    shadow_latency_ms REAL NOT NULL,
                    primary_cost_micro_inr INTEGER NOT NULL,
                    shadow_cost_micro_inr INTEGER NOT NULL,
                    semantic_similarity REAL NOT NULL,
                    shadow_status INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS state_versions (
                    scope TEXT PRIMARY KEY,
                    version INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                """
            )
            # Safe idempotent migration for pre-existing SQLite databases
            cols = {r["name"] for r in cur.execute("PRAGMA table_info(traces)").fetchall()}
            if "retry_wait_ms" not in cols:
                cur.execute("ALTER TABLE traces ADD COLUMN retry_wait_ms REAL NOT NULL DEFAULT 0.0")
            self._conn.commit()

    def get_state_version(self, scope: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT version FROM state_versions WHERE scope = ?", (scope,)
            ).fetchone()
            return int(row["version"]) if row else 0

    def bump_state_version(self, scope: str) -> int:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO state_versions (scope, version, updated_at)
                VALUES (?, 1, ?)
                ON CONFLICT(scope) DO UPDATE SET version = version + 1, updated_at = excluded.updated_at
                """,
                (scope, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT version FROM state_versions WHERE scope = ?", (scope,)
            ).fetchone()
            return int(row["version"]) if row else 1

    def _team_to_dict(self, t: TeamRecord, created_at: Optional[float] = None) -> Dict[str, Any]:
        return {
            "team_id": t.team_id,
            "name": t.name,
            "rpm": t.rpm,
            "budget_micro_inr": t.budget_micro_inr,
            "token_budget": t.token_budget,
            "routing_policy": t.routing_policy,
            "blocked_topics": t.blocked_topics,
            "cache_threshold": t.cache_threshold,
            "cache_ttl_sec": t.cache_ttl_sec,
            "shadow_model": t.shadow_model,
            "shadow_sample_rate": t.shadow_sample_rate,
            "ab_config": t.ab_config,
            "created_at": created_at if created_at is not None else time.time(),
        }

    def _dict_to_team(self, d: Dict[str, Any]) -> TeamRecord:
        return TeamRecord(
            team_id=str(d["team_id"]),
            name=str(d["name"]),
            rpm=int(d["rpm"]),
            budget_micro_inr=int(d["budget_micro_inr"]),
            token_budget=int(d["token_budget"]),
            routing_policy=str(d.get("routing_policy") or "cheapest"),
            blocked_topics=list(d.get("blocked_topics") or []),
            cache_threshold=float(d.get("cache_threshold", 0.94)),
            cache_ttl_sec=int(d.get("cache_ttl_sec", 1800)),
            shadow_model=d.get("shadow_model"),
            shadow_sample_rate=float(d.get("shadow_sample_rate", 0.0)),
            ab_config=d.get("ab_config"),
        )

    def _redis_bump_teams(self) -> None:
        if self._redis is None:
            return
        try:
            self._redis_teams_version = int(self._redis.incr("tomato:state:teams_ver"))
        except Exception:
            pass

    def _sync_team_cache_unlocked(self) -> None:
        row = self._conn.execute(
            "SELECT version FROM state_versions WHERE scope = 'teams'"
        ).fetchone()
        cur_ver = int(row["version"]) if row else 0
        if cur_ver != self._teams_version:
            self._team_cache.clear()
            self._key_cache.clear()
            self._teams_version = cur_ver
        if self._redis is not None:
            try:
                rv = int(self._redis.get("tomato:state:teams_ver") or 0)
                if rv != self._redis_teams_version:
                    self._team_cache.clear()
                    self._key_cache.clear()
                    self._redis_teams_version = rv
            except Exception:
                pass

    def _row_to_team(self, row: sqlite3.Row) -> TeamRecord:
        return TeamRecord(
            team_id=row["team_id"],
            name=row["name"],
            rpm=int(row["rpm"]),
            budget_micro_inr=int(row["budget_micro_inr"]),
            token_budget=int(row["token_budget"]),
            routing_policy=row["routing_policy"],
            blocked_topics=json.loads(row["blocked_topics_json"] or "[]"),
            cache_threshold=float(row["cache_threshold"]),
            cache_ttl_sec=int(row["cache_ttl_sec"]),
            shadow_model=row["shadow_model"],
            shadow_sample_rate=float(row["shadow_sample_rate"]),
            ab_config=json.loads(row["ab_config_json"]) if row["ab_config_json"] else None,
        )

    def create_team_with_key(
        self,
        name: Optional[str] = None,
        rpm: int = 60,
        budget_inr: float = 500.0,
        token_budget: int = 5_000_000,
        routing_policy: str = "cheapest",
        blocked_topics: Optional[List[str]] = None,
        cache_threshold: float = 0.94,
        cache_ttl_sec: int = 1800,
    ) -> Tuple[TeamRecord, str]:
        team_id = f"team_{uuid.uuid4().hex[:10]}"
        team_name = name or team_id
        budget_micro = int(round(budget_inr * MICRO_INR_PER_INR))
        provisional = TeamRecord(
            team_id=team_id,
            name=team_name,
            rpm=rpm,
            budget_micro_inr=budget_micro,
            token_budget=token_budget,
            routing_policy=routing_policy,
            blocked_topics=list(blocked_topics or []),
            cache_threshold=cache_threshold,
            cache_ttl_sec=cache_ttl_sec,
        )
        raw_key = None
        if self.stateless_keys and self._signing_secret:
            raw_key = encode_stateless_key(provisional, self._signing_secret)
        if not raw_key:
            raw_key = f"tm_live_{secrets.token_hex(4)}_{secrets.token_hex(16)}"
        key_prefix = raw_key[:16]
        key_hash = hash_api_key(raw_key)
        now = time.time()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO teams (
                    team_id, name, rpm, budget_micro_inr, token_budget, routing_policy,
                    blocked_topics_json, cache_threshold, cache_ttl_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    team_id,
                    team_name,
                    rpm,
                    budget_micro,
                    token_budget,
                    routing_policy,
                    json.dumps(blocked_topics or []),
                    cache_threshold,
                    cache_ttl_sec,
                    now,
                ),
            )
            self._conn.execute(
                "INSERT INTO api_keys (key_hash, key_prefix, team_id, active, created_at) VALUES (?, ?, ?, 1, ?)",
                (key_hash, key_prefix, team_id, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            team = self._row_to_team(row)
            self._team_cache[team_id] = team
            self._key_cache[key_hash] = (team_id, key_prefix)
        if self._redis is not None:
            try:
                self._redis.hset("tomato:state:teams", team_id, json.dumps(self._team_to_dict(team, now)))
                self._redis.hset(
                    "tomato:state:api_keys",
                    key_hash,
                    json.dumps({"key_hash": key_hash, "key_prefix": key_prefix, "team_id": team_id, "active": True, "created_at": now}),
                )
                self._redis.hset("tomato:state:key_prefix", key_prefix, key_hash)
                self._redis_bump_teams()
            except Exception:
                pass
        return team, raw_key

    def resolve_api_key(self, raw_key: str) -> Optional[Tuple[TeamRecord, str, str]]:
        """Returns (TeamRecord, key_hash, key_prefix) or None."""
        key_hash = hash_api_key(raw_key)
        with self._lock:
            self._sync_team_cache_unlocked()
            cached = self._key_cache.get(key_hash)
            if cached and cached[0] in self._team_cache:
                return self._team_cache[cached[0]], key_hash, cached[1]
            if self._redis is not None:
                try:
                    kraw = self._redis.hget("tomato:state:api_keys", key_hash)
                    if kraw:
                        kd = json.loads(kraw)
                        if not kd.get("active", True):
                            return None
                        traw = self._redis.hget("tomato:state:teams", kd["team_id"])
                        if traw:
                            team = self._dict_to_team(json.loads(traw))
                            self._team_cache[team.team_id] = team
                            self._key_cache[key_hash] = (team.team_id, kd["key_prefix"])
                            return team, key_hash, kd["key_prefix"]
                except Exception:
                    pass
            row = self._conn.execute(
                "SELECT team_id, key_prefix, active FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
            if row:
                if not row["active"]:
                    return None
                team_row = self._conn.execute(
                    "SELECT * FROM teams WHERE team_id = ?", (row["team_id"],)
                ).fetchone()
                if not team_row:
                    return None
                team = self._row_to_team(team_row)
                self._team_cache[team.team_id] = team
                self._key_cache[key_hash] = (team.team_id, row["key_prefix"])
                return team, key_hash, row["key_prefix"]

            if self.stateless_keys and self._signing_secret:
                decoded = decode_stateless_key(raw_key, self._signing_secret)
                if decoded is not None:
                    sig_team, key_prefix = decoded
                    now = time.time()
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO teams (
                            team_id, name, rpm, budget_micro_inr, token_budget, routing_policy,
                            blocked_topics_json, cache_threshold, cache_ttl_sec, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sig_team.team_id,
                            sig_team.name,
                            sig_team.rpm,
                            sig_team.budget_micro_inr,
                            sig_team.token_budget,
                            sig_team.routing_policy,
                            json.dumps(sig_team.blocked_topics),
                            sig_team.cache_threshold,
                            sig_team.cache_ttl_sec,
                            now,
                        ),
                    )
                    self._conn.execute(
                        "INSERT OR IGNORE INTO api_keys (key_hash, key_prefix, team_id, active, created_at) VALUES (?, ?, ?, 1, ?)",
                        (key_hash, key_prefix, sig_team.team_id, now),
                    )
                    self._conn.commit()
                    krow = self._conn.execute(
                        "SELECT team_id, key_prefix, active FROM api_keys WHERE key_hash = ?",
                        (key_hash,),
                    ).fetchone()
                    if not krow or not krow["active"]:
                        return None
                    team_row = self._conn.execute(
                        "SELECT * FROM teams WHERE team_id = ?", (krow["team_id"],)
                    ).fetchone()
                    team = self._row_to_team(team_row) if team_row else sig_team
                    self._team_cache[team.team_id] = team
                    self._key_cache[key_hash] = (team.team_id, krow["key_prefix"])
                    return team, key_hash, krow["key_prefix"]
            return None

    def get_team(self, team_id: str) -> Optional[TeamRecord]:
        with self._lock:
            self._sync_team_cache_unlocked()
            if team_id in self._team_cache:
                return self._team_cache[team_id]
            if self._redis is not None:
                try:
                    traw = self._redis.hget("tomato:state:teams", team_id)
                    if traw:
                        team = self._dict_to_team(json.loads(traw))
                        self._team_cache[team_id] = team
                        return team
                except Exception:
                    pass
            row = self._conn.execute("SELECT * FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            if not row:
                return None
            team = self._row_to_team(row)
            self._team_cache[team_id] = team
            return team

    def list_teams(self) -> List[Dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_vals = self._redis.hvals("tomato:state:teams")
                if raw_vals:
                    dicts = [json.loads(v) for v in raw_vals]
                    dicts.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
                    return [
                        {
                            "team_id": t.team_id,
                            "name": t.name,
                            "rpm": t.rpm,
                            "budget_inr": round(t.budget_micro_inr / MICRO_INR_PER_INR, 4),
                            "token_budget": t.token_budget,
                            "routing_policy": t.routing_policy,
                            "blocked_topics": t.blocked_topics,
                            "cache_threshold": t.cache_threshold,
                            "cache_ttl_sec": t.cache_ttl_sec,
                            "shadow_model": t.shadow_model,
                            "shadow_sample_rate": t.shadow_sample_rate,
                            "ab_config": t.ab_config,
                        }
                        for t in (self._dict_to_team(d) for d in dicts)
                    ]
            except Exception:
                pass
        with self._lock:
            rows = self._conn.execute("SELECT * FROM teams ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                t = self._row_to_team(r)
                out.append(
                    {
                        "team_id": t.team_id,
                        "name": t.name,
                        "rpm": t.rpm,
                        "budget_inr": round(t.budget_micro_inr / MICRO_INR_PER_INR, 4),
                        "token_budget": t.token_budget,
                        "routing_policy": t.routing_policy,
                        "blocked_topics": t.blocked_topics,
                        "cache_threshold": t.cache_threshold,
                        "cache_ttl_sec": t.cache_ttl_sec,
                        "shadow_model": t.shadow_model,
                        "shadow_sample_rate": t.shadow_sample_rate,
                        "ab_config": t.ab_config,
                    }
                )
            return out

    def update_team(self, team_id: str, updates: Dict[str, Any]) -> Optional[TeamRecord]:
        allowed_fields = {
            "name": "name",
            "rpm": "rpm",
            "token_budget": "token_budget",
            "routing_policy": "routing_policy",
            "cache_threshold": "cache_threshold",
            "cache_ttl_sec": "cache_ttl_sec",
            "shadow_model": "shadow_model",
            "shadow_sample_rate": "shadow_sample_rate",
        }
        sets = []
        vals: List[Any] = []
        for k, col in allowed_fields.items():
            if k in updates and updates[k] is not None:
                sets.append(f"{col} = ?")
                vals.append(updates[k])
        if "budget_inr" in updates and updates["budget_inr"] is not None:
            sets.append("budget_micro_inr = ?")
            vals.append(int(round(float(updates["budget_inr"]) * MICRO_INR_PER_INR)))
        if "blocked_topics" in updates and updates["blocked_topics"] is not None:
            sets.append("blocked_topics_json = ?")
            vals.append(json.dumps(updates["blocked_topics"]))
        if "ab_config" in updates:
            sets.append("ab_config_json = ?")
            vals.append(json.dumps(updates["ab_config"]) if updates["ab_config"] else None)

        if not sets:
            return self.get_team(team_id)

        vals.append(team_id)
        with self._lock:
            self._conn.execute(f"UPDATE teams SET {', '.join(sets)} WHERE team_id = ?", vals)
            self._conn.execute(
                """
                INSERT INTO state_versions (scope, version, updated_at)
                VALUES ('teams', 1, ?)
                ON CONFLICT(scope) DO UPDATE SET version = version + 1, updated_at = excluded.updated_at
                """,
                (time.time(),),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            if not row:
                if self._redis is not None:
                    try:
                        traw = self._redis.hget("tomato:state:teams", team_id)
                        if traw:
                            td = json.loads(traw)
                            for k in ("name", "rpm", "token_budget", "routing_policy", "cache_threshold", "cache_ttl_sec", "shadow_model", "shadow_sample_rate", "blocked_topics", "ab_config"):
                                if k in updates and (k == "ab_config" or updates[k] is not None):
                                    td[k] = updates[k]
                            if "budget_inr" in updates and updates["budget_inr"] is not None:
                                td["budget_micro_inr"] = int(round(float(updates["budget_inr"]) * MICRO_INR_PER_INR))
                            team = self._dict_to_team(td)
                            self._redis.hset("tomato:state:teams", team_id, json.dumps(td))
                            self._redis_bump_teams()
                            self._team_cache[team_id] = team
                            return team
                    except Exception:
                        pass
                return None
            team = self._row_to_team(row)
            created_at = float(row["created_at"])
            self._team_cache[team_id] = team
            vrow = self._conn.execute("SELECT version FROM state_versions WHERE scope = 'teams'").fetchone()
            self._teams_version = int(vrow["version"]) if vrow else self._teams_version
        if self._redis is not None:
            try:
                self._redis.hset("tomato:state:teams", team_id, json.dumps(self._team_to_dict(team, created_at)))
                self._redis_bump_teams()
            except Exception:
                pass
        return team

    def insert_traces_batch(self, traces: List[Dict[str, Any]]) -> None:
        if not traces:
            return
        if self._redis is not None:
            try:
                for t in traces:
                    self._redis.lpush("tomato:state:traces", json.dumps(t))
                self._redis.ltrim("tomato:state:traces", 0, 1999)
            except Exception:
                pass
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO traces (
                    trace_id, session_id, team_id, api_key_prefix, route_policy,
                    requested_model, resolved_provider, resolved_model,
                    prompt_tokens, completion_tokens, total_tokens, cost_micro_inr,
                    latency_ms, gateway_overhead_ms, provider_latency_ms, retry_wait_ms,
                    cache_hit, fallback_triggered, fallback_chain_json,
                    pii_redacted_json, schema_repaired, ab_variant,
                    status_code, error_code, created_at
                ) VALUES (
                    :trace_id, :session_id, :team_id, :api_key_prefix, :route_policy,
                    :requested_model, :resolved_provider, :resolved_model,
                    :prompt_tokens, :completion_tokens, :total_tokens, :cost_micro_inr,
                    :latency_ms, :gateway_overhead_ms, :provider_latency_ms, :retry_wait_ms,
                    :cache_hit, :fallback_triggered, :fallback_chain_json,
                    :pii_redacted_json, :schema_repaired, :ab_variant,
                    :status_code, :error_code, :created_at
                )
                """,
                traces,
            )
            self._conn.commit()

    def get_trace_rows(self, cutoff: float = 0.0) -> List[Dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_items = self._redis.lrange("tomato:state:traces", 0, 1999)
                rows = [json.loads(item) for item in raw_items]
                return [r for r in rows if float(r.get("created_at", 0.0)) >= cutoff]
            except Exception:
                pass
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM traces WHERE created_at >= ? ORDER BY created_at DESC",
                (cutoff,),
            ).fetchall()
            return [dict(r) for r in rows]

    def query_traces(
        self,
        team_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_items = self._redis.lrange("tomato:state:traces", 0, 1999)
                out = []
                for item in raw_items:
                    d = json.loads(item)
                    if team_id and d.get("team_id") != team_id:
                        continue
                    if session_id and d.get("session_id") != session_id:
                        continue
                    d["cost_inr"] = round(int(d.get("cost_micro_inr", 0)) / MICRO_INR_PER_INR, 6)
                    d["fallback_chain"] = json.loads(d.pop("fallback_chain_json", "[]")) if isinstance(d.get("fallback_chain_json"), str) else d.get("fallback_chain", [])
                    d["pii_redacted"] = json.loads(d.pop("pii_redacted_json", "[]")) if isinstance(d.get("pii_redacted_json"), str) else d.get("pii_redacted", [])
                    d["cache_hit"] = bool(d.get("cache_hit"))
                    d["fallback_triggered"] = bool(d.get("fallback_triggered"))
                    d["schema_repaired"] = bool(d.get("schema_repaired"))
                    out.append(d)
                    if len(out) >= limit:
                        break
                return out
            except Exception:
                pass
        clauses = []
        params: List[Any] = []
        if team_id:
            clauses.append("team_id = ?")
            params.append(team_id)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM traces {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["cost_inr"] = round(d["cost_micro_inr"] / MICRO_INR_PER_INR, 6)
                d["fallback_chain"] = json.loads(d.pop("fallback_chain_json", "[]"))
                d["pii_redacted"] = json.loads(d.pop("pii_redacted_json", "[]"))
                d["cache_hit"] = bool(d["cache_hit"])
                d["fallback_triggered"] = bool(d["fallback_triggered"])
                d["schema_repaired"] = bool(d["schema_repaired"])
                out.append(d)
            return out

    def insert_shadow_comparison(self, record: Dict[str, Any]) -> None:
        if self._redis is not None:
            try:
                self._redis.lpush("tomato:state:shadows", json.dumps(record))
                self._redis.ltrim("tomato:state:shadows", 0, 499)
            except Exception:
                pass
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO shadow_comparisons (
                    id, trace_id, team_id, primary_provider, primary_model,
                    shadow_provider, shadow_model, primary_latency_ms, shadow_latency_ms,
                    primary_cost_micro_inr, shadow_cost_micro_inr, semantic_similarity,
                    shadow_status, created_at
                ) VALUES (
                    :id, :trace_id, :team_id, :primary_provider, :primary_model,
                    :shadow_provider, :shadow_model, :primary_latency_ms, :shadow_latency_ms,
                    :primary_cost_micro_inr, :shadow_cost_micro_inr, :semantic_similarity,
                    :shadow_status, :created_at
                )
                """,
                record,
            )
            self._conn.commit()

    def get_shadow_report(self, team_id: Optional[str] = None) -> Dict[str, Any]:
        rows: List[Any] = []
        used_redis = False
        if self._redis is not None:
            try:
                raw_items = self._redis.lrange("tomato:state:shadows", 0, 199)
                parsed = [json.loads(x) for x in raw_items]
                rows = [r for r in parsed if (not team_id or r.get("team_id") == team_id)]
                used_redis = True
            except Exception:
                rows = []
        if not used_redis:
            with self._lock:
                if team_id:
                    rows = self._conn.execute(
                        "SELECT * FROM shadow_comparisons WHERE team_id = ? ORDER BY created_at DESC LIMIT 200",
                        (team_id,),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT * FROM shadow_comparisons ORDER BY created_at DESC LIMIT 200"
                    ).fetchall()
        if not rows:
            return {"count": 0, "comparisons": []}
        avg_sim = sum(r["semantic_similarity"] for r in rows) / len(rows)
        avg_prim_lat = sum(r["primary_latency_ms"] for r in rows) / len(rows)
        avg_shad_lat = sum(r["shadow_latency_ms"] for r in rows) / len(rows)
        tot_prim_inr = sum(r["primary_cost_micro_inr"] for r in rows) / MICRO_INR_PER_INR
        tot_shad_inr = sum(r["shadow_cost_micro_inr"] for r in rows) / MICRO_INR_PER_INR
        return {
            "count": len(rows),
            "avg_semantic_similarity": round(avg_sim, 4),
            "avg_primary_latency_ms": round(avg_prim_lat, 2),
            "avg_shadow_latency_ms": round(avg_shad_lat, 2),
            "total_primary_cost_inr": round(tot_prim_inr, 6),
            "total_shadow_cost_inr": round(tot_shad_inr, 6),
            "comparisons": [dict(r) for r in rows[:25]],
        }

    def create_api_key(self, team_id: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            trow = self._conn.execute("SELECT * FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            team: Optional[TeamRecord] = self._row_to_team(trow) if trow else None
            if team is None and self._redis is not None:
                try:
                    traw = self._redis.hget("tomato:state:teams", team_id)
                    if traw:
                        team = self._dict_to_team(json.loads(traw))
                except Exception:
                    pass
            if team is None:
                raise KeyError(f"Team '{team_id}' not found")
            raw_key = None
            if self.stateless_keys and self._signing_secret:
                raw_key = encode_stateless_key(team, self._signing_secret)
            if not raw_key:
                raw_key = f"tm_live_{secrets.token_hex(4)}_{secrets.token_hex(16)}"
            key_prefix = raw_key[:16]
            key_hash = hash_api_key(raw_key)
            if trow:
                self._conn.execute(
                    "INSERT INTO api_keys (key_hash, key_prefix, team_id, active, created_at) VALUES (?, ?, ?, 1, ?)",
                    (key_hash, key_prefix, team_id, now),
                )
                self._conn.commit()
            self._key_cache[key_hash] = (team_id, key_prefix)
        if self._redis is not None:
            try:
                self._redis.hset(
                    "tomato:state:api_keys",
                    key_hash,
                    json.dumps({"key_hash": key_hash, "key_prefix": key_prefix, "team_id": team_id, "active": True, "created_at": now}),
                )
                self._redis.hset("tomato:state:key_prefix", key_prefix, key_hash)
                self._redis_bump_teams()
            except Exception:
                pass
        return {"team_id": team_id, "key_prefix": key_prefix, "api_key": raw_key, "active": True, "created_at": now}

    def list_api_keys(self, team_id: str) -> List[Dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_vals = self._redis.hvals("tomato:state:api_keys")
                if raw_vals:
                    items = [json.loads(v) for v in raw_vals]
                    mine = [k for k in items if k.get("team_id") == team_id]
                    mine.sort(key=lambda k: float(k.get("created_at", 0.0)), reverse=True)
                    return [
                        {
                            "key_prefix": k["key_prefix"],
                            "team_id": k["team_id"],
                            "active": bool(k.get("active", True)),
                            "created_at": k.get("created_at", 0.0),
                        }
                        for k in mine
                    ]
            except Exception:
                pass
        with self._lock:
            rows = self._conn.execute(
                "SELECT key_prefix, team_id, active, created_at FROM api_keys WHERE team_id = ? ORDER BY created_at DESC",
                (team_id,),
            ).fetchall()
        return [
            {
                "key_prefix": r["key_prefix"],
                "team_id": r["team_id"],
                "active": bool(r["active"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def revoke_api_key(self, key_prefix: str) -> bool:
        updated = False
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET active = 0 WHERE key_prefix = ?", (key_prefix,)
            )
            if cur.rowcount > 0:
                updated = True
                self._conn.execute(
                    """
                    INSERT INTO state_versions (scope, version, updated_at)
                    VALUES ('teams', 1, ?)
                    ON CONFLICT(scope) DO UPDATE SET version = version + 1, updated_at = excluded.updated_at
                    """,
                    (time.time(),),
                )
                self._conn.commit()
                self._key_cache.clear()
                vrow = self._conn.execute("SELECT version FROM state_versions WHERE scope = 'teams'").fetchone()
                self._teams_version = int(vrow["version"]) if vrow else self._teams_version
        if self._redis is not None:
            try:
                key_hash = self._redis.hget("tomato:state:key_prefix", key_prefix)
                if key_hash:
                    kraw = self._redis.hget("tomato:state:api_keys", key_hash)
                    if kraw:
                        kd = json.loads(kraw)
                        kd["active"] = False
                        self._redis.hset("tomato:state:api_keys", key_hash, json.dumps(kd))
                        self._redis_bump_teams()
                        with self._lock:
                            self._key_cache.clear()
                        updated = True
            except Exception:
                pass
        return updated

    def get_team_spend_totals(self, team_id: str) -> Tuple[int, int]:
        """Returns persisted (cost_micro_inr, total_tokens) from traces."""
        if self._redis is not None:
            try:
                raw_items = self._redis.lrange("tomato:state:traces", 0, 1999)
                cost = 0
                toks = 0
                for item in raw_items:
                    d = json.loads(item)
                    if d.get("team_id") == team_id:
                        cost += int(d.get("cost_micro_inr", 0))
                        toks += int(d.get("total_tokens", 0))
                return cost, toks
            except Exception:
                pass
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_micro_inr), 0) AS c, COALESCE(SUM(total_tokens), 0) AS t FROM traces WHERE team_id = ?",
                (team_id,),
            ).fetchone()
        return int(row["c"]), int(row["t"])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
