from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from tomato_core.config import MICRO_INR_PER_INR


# Atomic Redis Lua script for sliding-window RPM limiting
REDIS_RPM_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now_ms - window_ms)
local current = redis.call('ZCARD', key)
if current >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest[2] then
        retry_ms = math.max(1000, window_ms - (now_ms - tonumber(oldest[2])))
    end
    return {0, current, retry_ms}
end
redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms + 5000)
return {1, current + 1, 0}
"""


@dataclass
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_sec: int = 0
    reason: Optional[str] = None


class RateLimiterAndBudgetManager:
    """
    Per-key sliding-window RPM + Per-team exact micro-INR & token budget enforcement.
    Uses Redis Lua when redis_url is configured; falls back cleanly to a thread-safe
    in-memory store for single-node / test deployments.
    """

    def __init__(self, redis_url: str = "") -> None:
        self._redis = None
        self._rpm_script = None
        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=0.5)
                client.ping()
                self._redis = client
                self._rpm_script = client.register_script(REDIS_RPM_LUA)
            except Exception:
                self._redis = None

        self._lock = threading.Lock()
        self._rpm_windows: Dict[str, Deque[float]] = {}
        self._team_spend_micro_inr: Dict[str, int] = {}
        self._team_tokens_used: Dict[str, int] = {}

    def check_rpm(self, api_key_hash: str, rpm_limit: int) -> RateLimitDecision:
        if rpm_limit <= 0:
            return RateLimitDecision(allowed=True, limit=rpm_limit, remaining=0)

        now_ms = int(time.time() * 1000)
        if self._redis is not None and self._rpm_script is not None:
            try:
                key = f"tomato:rpm:{api_key_hash}"
                member = f"{now_ms}-{time.monotonic_ns()}"
                allowed, count, retry_ms = self._rpm_script(
                    keys=[key], args=[now_ms, 60_000, rpm_limit, member]
                )
                if int(allowed) == 1:
                    return RateLimitDecision(
                        allowed=True,
                        limit=rpm_limit,
                        remaining=max(0, rpm_limit - int(count)),
                    )
                return RateLimitDecision(
                    allowed=False,
                    limit=rpm_limit,
                    remaining=0,
                    retry_after_sec=max(1, int((int(retry_ms) + 999) // 1000)),
                    reason="rate_limit_exceeded",
                )
            except Exception:
                pass  # Fail over to in-memory limiter if Redis hiccups

        now = time.monotonic()
        with self._lock:
            dq = self._rpm_windows.setdefault(api_key_hash, deque())
            cutoff = now - 60.0
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= rpm_limit:
                retry_sec = max(1, int(60.0 - (now - dq[0]) + 0.999))
                return RateLimitDecision(
                    allowed=False,
                    limit=rpm_limit,
                    remaining=0,
                    retry_after_sec=retry_sec,
                    reason="rate_limit_exceeded",
                )
            dq.append(now)
            return RateLimitDecision(
                allowed=True,
                limit=rpm_limit,
                remaining=max(0, rpm_limit - len(dq)),
            )

    def get_team_usage(self, team_id: str) -> Tuple[int, int]:
        """Returns (spend_micro_inr, tokens_used)."""
        if self._redis is not None:
            try:
                spend = int(self._redis.get(f"tomato:budget:inr:{team_id}") or 0)
                toks = int(self._redis.get(f"tomato:budget:tok:{team_id}") or 0)
                return spend, toks
            except Exception:
                pass
        with self._lock:
            return (
                self._team_spend_micro_inr.get(team_id, 0),
                self._team_tokens_used.get(team_id, 0),
            )

    def check_budget(
        self,
        team_id: str,
        budget_micro_inr: int,
        token_budget: int,
    ) -> RateLimitDecision:
        spend_micro_inr, tokens_used = self.get_team_usage(team_id)
        if budget_micro_inr >= 0 and spend_micro_inr >= budget_micro_inr:
            return RateLimitDecision(
                allowed=False,
                limit=budget_micro_inr,
                remaining=0,
                retry_after_sec=60,
                reason="inr_budget_exceeded",
            )
        if token_budget > 0 and tokens_used >= token_budget:
            return RateLimitDecision(
                allowed=False,
                limit=token_budget,
                remaining=0,
                retry_after_sec=60,
                reason="token_budget_exceeded",
            )
        return RateLimitDecision(
            allowed=True,
            limit=budget_micro_inr,
            remaining=max(0, budget_micro_inr - spend_micro_inr),
        )

    def record_usage(self, team_id: str, cost_micro_inr: int, total_tokens: int) -> Tuple[int, int]:
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.incrby(f"tomato:budget:inr:{team_id}", int(cost_micro_inr))
                pipe.incrby(f"tomato:budget:tok:{team_id}", int(total_tokens))
                new_spend, new_toks = pipe.execute()
                return int(new_spend), int(new_toks)
            except Exception:
                pass
        with self._lock:
            new_spend = self._team_spend_micro_inr.get(team_id, 0) + int(cost_micro_inr)
            new_toks = self._team_tokens_used.get(team_id, 0) + int(total_tokens)
            self._team_spend_micro_inr[team_id] = new_spend
            self._team_tokens_used[team_id] = new_toks
            return new_spend, new_toks

    def seed_team_usage(self, team_id: str, spend_inr: float = 0.0, tokens_used: int = 0) -> None:
        micro = int(round(spend_inr * MICRO_INR_PER_INR))
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.set(f"tomato:budget:inr:{team_id}", micro)
                pipe.set(f"tomato:budget:tok:{team_id}", int(tokens_used))
                pipe.execute()
                return
            except Exception:
                pass
        with self._lock:
            self._team_spend_micro_inr[team_id] = micro
            self._team_tokens_used[team_id] = int(tokens_used)
