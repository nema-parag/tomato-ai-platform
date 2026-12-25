from __future__ import annotations

import hashlib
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

    def __init__(self, db_path: str = "./tomato_platform.db") -> None:
        if db_path.startswith("sqlite:///"):
            db_path = db_path.replace("sqlite:///", "", 1)
        self.db_path = db_path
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

    def _sync_team_cache_unlocked(self) -> None:
        row = self._conn.execute(
            "SELECT version FROM state_versions WHERE scope = 'teams'"
        ).fetchone()
        cur_ver = int(row["version"]) if row else 0
        if cur_ver != self._teams_version:
            self._team_cache.clear()
            self._key_cache.clear()
            self._teams_version = cur_ver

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
            return team, raw_key

    def resolve_api_key(self, raw_key: str) -> Optional[Tuple[TeamRecord, str, str]]:
        """Returns (TeamRecord, key_hash, key_prefix) or None."""
        key_hash = hash_api_key(raw_key)
        with self._lock:
            self._sync_team_cache_unlocked()
            cached = self._key_cache.get(key_hash)
            if cached and cached[0] in self._team_cache:
                return self._team_cache[cached[0]], key_hash, cached[1]
            row = self._conn.execute(
                "SELECT team_id, key_prefix FROM api_keys WHERE key_hash = ? AND active = 1",
                (key_hash,),
            ).fetchone()
            if not row:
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

    def get_team(self, team_id: str) -> Optional[TeamRecord]:
        with self._lock:
            self._sync_team_cache_unlocked()
            if team_id in self._team_cache:
                return self._team_cache[team_id]
            row = self._conn.execute("SELECT * FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            if not row:
                return None
            team = self._row_to_team(row)
            self._team_cache[team_id] = team
            return team

    def list_teams(self) -> List[Dict[str, Any]]:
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
                return None
            team = self._row_to_team(row)
            self._team_cache[team_id] = team
            vrow = self._conn.execute("SELECT version FROM state_versions WHERE scope = 'teams'").fetchone()
            self._teams_version = int(vrow["version"]) if vrow else self._teams_version
            return team

    def insert_traces_batch(self, traces: List[Dict[str, Any]]) -> None:
        if not traces:
            return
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

    def query_traces(
        self,
        team_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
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
        raw_key = f"tm_live_{secrets.token_hex(4)}_{secrets.token_hex(16)}"
        key_prefix = raw_key[:16]
        key_hash = hash_api_key(raw_key)
        now = time.time()
        with self._lock:
            trow = self._conn.execute("SELECT team_id FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            if not trow:
                raise KeyError(f"Team '{team_id}' not found")
            self._conn.execute(
                "INSERT INTO api_keys (key_hash, key_prefix, team_id, active, created_at) VALUES (?, ?, ?, 1, ?)",
                (key_hash, key_prefix, team_id, now),
            )
            self._conn.commit()
            self._key_cache[key_hash] = (team_id, key_prefix)
        return {"team_id": team_id, "key_prefix": key_prefix, "api_key": raw_key, "active": True, "created_at": now}

    def list_api_keys(self, team_id: str) -> List[Dict[str, Any]]:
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
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET active = 0 WHERE key_prefix = ?", (key_prefix,)
            )
            if cur.rowcount == 0:
                return False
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
        return True

    def get_team_spend_totals(self, team_id: str) -> Tuple[int, int]:
        """Returns persisted (cost_micro_inr, total_tokens) from traces."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_micro_inr), 0) AS c, COALESCE(SUM(total_tokens), 0) AS t FROM traces WHERE team_id = ?",
                (team_id,),
            ).fetchone()
        return int(row["c"]), int(row["t"])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
