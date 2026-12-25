from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Tuple


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerSnapshot:
    provider: str
    state: BreakerState
    failure_rate: float
    recent_samples: int
    consecutive_failures: int
    opened_at: float
    cooldown_sec: float


class ProviderCircuitBreaker:
    """
    Per-provider 3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED).

    - Rolling window error rate >= error_threshold (with >= min_samples) OR
      consecutive_failures >= max_consecutive_failures trips CLOSED -> OPEN.
    - After cooldown_sec, transitions OPEN -> HALF_OPEN allowing bounded concurrent
      probe requests (prevents thundering herd).
    - Successful probes (half_open_success_target) close the breaker; any failure re-opens
      with exponential cooldown up to max_cooldown_sec.
    """

    def __init__(
        self,
        provider: str,
        window_sec: float = 30.0,
        min_samples: int = 5,
        error_threshold: float = 0.5,
        max_consecutive_failures: int = 3,
        base_cooldown_sec: float = 15.0,
        max_cooldown_sec: float = 120.0,
        half_open_max_probes: int = 2,
        half_open_success_target: int = 2,
    ) -> None:
        self.provider = provider
        self.window_sec = window_sec
        self.min_samples = min_samples
        self.error_threshold = error_threshold
        self.max_consecutive_failures = max_consecutive_failures
        self.base_cooldown_sec = base_cooldown_sec
        self.max_cooldown_sec = max_cooldown_sec
        self.half_open_max_probes = half_open_max_probes
        self.half_open_success_target = half_open_success_target

        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._samples: Deque[Tuple[float, bool]] = deque()
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._trip_count = 0
        self._current_cooldown = base_cooldown_sec
        self._active_probes = 0
        self._half_open_successes = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def allow_request(self, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        with self._lock:
            if self._state == BreakerState.CLOSED:
                return True
            if self._state == BreakerState.OPEN:
                if (now - self._opened_at) >= self._current_cooldown:
                    self._state = BreakerState.HALF_OPEN
                    self._active_probes = 1
                    self._half_open_successes = 0
                    return True
                return False
            # HALF_OPEN
            if self._active_probes < self.half_open_max_probes:
                self._active_probes += 1
                return True
            return False

    def record_success(self, now: float | None = None) -> None:
        now = now if now is not None else time.monotonic()
        with self._lock:
            self._prune(now)
            self._samples.append((now, True))
            self._consecutive_failures = 0
            if self._state == BreakerState.HALF_OPEN:
                self._active_probes = max(0, self._active_probes - 1)
                self._half_open_successes += 1
                if self._half_open_successes >= self.half_open_success_target:
                    self._state = BreakerState.CLOSED
                    self._trip_count = 0
                    self._current_cooldown = self.base_cooldown_sec
                    self._samples.clear()

    def record_failure(self, now: float | None = None) -> None:
        now = now if now is not None else time.monotonic()
        with self._lock:
            self._prune(now)
            self._samples.append((now, False))
            self._consecutive_failures += 1

            if self._state == BreakerState.HALF_OPEN:
                self._active_probes = max(0, self._active_probes - 1)
                self._trip(now)
                return

            if self._state == BreakerState.CLOSED:
                total = len(self._samples)
                failures = sum(1 for _, ok in self._samples if not ok)
                err_rate = failures / total if total else 0.0
                if self._consecutive_failures >= self.max_consecutive_failures or (
                    total >= self.min_samples and err_rate >= self.error_threshold
                ):
                    self._trip(now)

    def _trip(self, now: float) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = now
        self._trip_count += 1
        self._current_cooldown = min(
            self.max_cooldown_sec, self.base_cooldown_sec * (2 ** (self._trip_count - 1))
        )
        self._half_open_successes = 0

    def snapshot(self, now: float | None = None) -> BreakerSnapshot:
        now = now if now is not None else time.monotonic()
        with self._lock:
            self._prune(now)
            total = len(self._samples)
            failures = sum(1 for _, ok in self._samples if not ok)
            return BreakerSnapshot(
                provider=self.provider,
                state=self._state,
                failure_rate=round(failures / total, 4) if total else 0.0,
                recent_samples=total,
                consecutive_failures=self._consecutive_failures,
                opened_at=self._opened_at,
                cooldown_sec=self._current_cooldown,
            )


class CircuitBreakerRegistry:
    def __init__(self, **breaker_kwargs) -> None:
        self._breakers: Dict[str, ProviderCircuitBreaker] = {}
        self._kwargs = breaker_kwargs
        self._lock = threading.Lock()

    def get(self, provider: str) -> ProviderCircuitBreaker:
        with self._lock:
            if provider not in self._breakers:
                self._breakers[provider] = ProviderCircuitBreaker(provider, **self._kwargs)
            return self._breakers[provider]

    def snapshots(self) -> Dict[str, Dict[str, object]]:
        with self._lock:
            items = list(self._breakers.items())
        return {
            name: {
                "state": snap.state.value,
                "failure_rate": snap.failure_rate,
                "recent_samples": snap.recent_samples,
                "consecutive_failures": snap.consecutive_failures,
                "cooldown_sec": snap.cooldown_sec,
            }
            for name, br in items
            for snap in [br.snapshot()]
        }
