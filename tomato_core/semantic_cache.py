from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from tomato_core.guardrails import hash_embed


_NEGATION_WORDS = {
    "no", "not", "never", "none", "nothing", "neither", "nor", "without",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot",
    "shouldn't", "isn't", "aren't", "wasn't", "weren't", "today", "yesterday",
    "tomorrow", "refund", "cancel", "नहीं", "मत", "बिना", "ना",
}
_ENTITY_LITERAL_RE = re.compile(
    r"(?:ORD[-_]?\d+|#[A-Za-z0-9\-]+|\b\d+(?:\.\d+)?\b|\[REDACTED_[A-Z_]+_\d+\])",
    re.IGNORECASE,
)


def extract_safety_signature(text: str) -> Tuple[Set[str], Set[str]]:
    """
    Extracts (literals_and_numbers, negation_tokens) to guarantee semantic cache
    never serves a cached answer when order IDs, amounts, dates, or polarity differ.
    """
    literals = {m.group(0).lower() for m in _ENTITY_LITERAL_RE.finditer(text)}
    words = set(re.findall(r"[a-zA-Z'\u0900-\u097f]+", text.lower()))
    negations = words.intersection(_NEGATION_WORDS)
    return literals, negations


@dataclass
class CacheEntry:
    team_id: str
    partition_key: str
    exact_hash: str
    prompt_text: str
    vector: np.ndarray
    literals: Set[str]
    negations: Set[str]
    response_payload: Dict[str, Any]
    expires_at: float


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    bypasses: int = 0

    @property
    def hit_rate(self) -> float:
        denom = self.hits + self.misses
        return round(self.hits / denom, 4) if denom else 0.0


class SemanticCache:
    """
    Tenant-isolated semantic cache with:
      1. Exact-match O(1) hash fast-path.
      2. Cosine vector search strictly partitioned by (team_id, model/policy, prompt_version, schema_hash).
      3. Anti-wrong-answer gates: bypasses tool calls & high temperature, enforces literal & negation invariance.
      4. Hard per-lookup latency budget (never slows the hot path).
      5. Optional Qdrant backing store when QDRANT_URL is configured.
    """

    def __init__(
        self,
        default_threshold: float = 0.94,
        default_ttl_sec: int = 1800,
        timeout_ms: float = 20.0,
        qdrant_url: str = "",
        embed_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        store: Any = None,
    ) -> None:
        self.default_threshold = default_threshold
        self.default_ttl_sec = default_ttl_sec
        self.timeout_ms = timeout_ms
        self.qdrant_url = qdrant_url.rstrip("/") if qdrant_url else ""
        self._embed_fn = embed_fn
        self._store = store
        self._qdrant_collection = "tomato_semantic_cache"
        self._qdrant_ready_dim: Optional[int] = None
        self._team_versions: Dict[str, int] = {}

        self._lock = threading.Lock()
        self._entries_by_team: Dict[str, List[CacheEntry]] = {}
        self._exact_index: Dict[Tuple[str, str, str], CacheEntry] = {}
        self._stats: Dict[str, CacheStats] = {}

    def _compute_embedding(self, text: str) -> np.ndarray:
        if self._embed_fn is not None:
            try:
                vec = self._embed_fn(text)
                if vec is not None and vec.size > 0:
                    norm = float(np.linalg.norm(vec))
                    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)
            except Exception:
                pass
        return hash_embed(text)

    def _sync_team_invalidation(self, team_id: str) -> None:
        if self._store is None:
            return
        cur_ver = self._store.get_state_version(f"cache:{team_id}")
        prev = self._team_versions.get(team_id, 0)
        if cur_ver != prev:
            self._team_versions[team_id] = cur_ver
            self.invalidate_team(team_id, bump_store=False)

    def _qdrant_ensure_collection(self, dim: int) -> bool:
        if not self.qdrant_url:
            return False
        if self._qdrant_ready_dim == dim:
            return True
        try:
            import httpx

            with httpx.Client(timeout=max(0.1, self.timeout_ms / 1000.0)) as client:
                r = client.get(f"{self.qdrant_url}/collections/{self._qdrant_collection}")
                if r.status_code == 200:
                    self._qdrant_ready_dim = dim
                    return True
                cr = client.put(
                    f"{self.qdrant_url}/collections/{self._qdrant_collection}",
                    json={"vectors": {"size": dim, "distance": "Cosine"}},
                )
                if cr.status_code < 300:
                    self._qdrant_ready_dim = dim
                    return True
        except Exception:
            return False
        return False

    def _qdrant_search(
        self,
        team_id: str,
        partition_key: str,
        query_vec: np.ndarray,
        threshold: float,
    ) -> Optional[Tuple[Dict[str, Any], float, Set[str], Set[str]]]:
        if not self.qdrant_url or not self._qdrant_ensure_collection(int(query_vec.shape[0])):
            return None
        try:
            import httpx

            now = time.time()
            with httpx.Client(timeout=max(0.05, self.timeout_ms / 1000.0)) as client:
                r = client.post(
                    f"{self.qdrant_url}/collections/{self._qdrant_collection}/points/search",
                    json={
                        "vector": query_vec.tolist(),
                        "limit": 3,
                        "score_threshold": threshold,
                        "with_payload": True,
                        "filter": {
                            "must": [
                                {"key": "team_id", "match": {"value": team_id}},
                                {"key": "partition_key", "match": {"value": partition_key}},
                            ]
                        },
                    },
                )
                if r.status_code != 200:
                    return None
                for hit in r.json().get("result", []):
                    p = hit.get("payload") or {}
                    if float(p.get("expires_at", 0)) <= now:
                        continue
                    return (
                        p["response_payload"],
                        float(hit.get("score", 0.0)),
                        set(p.get("literals", [])),
                        set(p.get("negations", [])),
                    )
        except Exception:
            return None
        return None

    def _qdrant_upsert(self, entry: CacheEntry) -> None:
        if not self.qdrant_url or not self._qdrant_ensure_collection(int(entry.vector.shape[0])):
            return
        try:
            import httpx

            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{entry.team_id}:{entry.partition_key}:{entry.exact_hash}"))
            with httpx.Client(timeout=0.5) as client:
                client.put(
                    f"{self.qdrant_url}/collections/{self._qdrant_collection}/points",
                    json={
                        "points": [
                            {
                                "id": point_id,
                                "vector": entry.vector.tolist(),
                                "payload": {
                                    "team_id": entry.team_id,
                                    "partition_key": entry.partition_key,
                                    "exact_hash": entry.exact_hash,
                                    "literals": sorted(entry.literals),
                                    "negations": sorted(entry.negations),
                                    "response_payload": entry.response_payload,
                                    "expires_at": entry.expires_at,
                                },
                            }
                        ]
                    },
                )
        except Exception:
            pass

    @staticmethod
    def is_cacheable(
        tools: Optional[List[Any]],
        temperature: Optional[float],
        messages: List[Dict[str, Any]],
        no_cache: bool = False,
    ) -> bool:
        if no_cache:
            return False
        if tools:
            return False
        if temperature is not None and temperature > 0.2:
            return False
        if any(m.get("role") == "tool" or m.get("tool_calls") for m in messages):
            return False
        return True

    @staticmethod
    def build_partition_key(
        model_or_policy: str,
        prompt_version: str,
        response_format: Optional[Dict[str, Any]],
    ) -> str:
        rf_str = json.dumps(response_format or {}, sort_keys=True)
        raw = f"{model_or_policy}|{prompt_version}|{rf_str}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def canonicalize_messages(messages: List[Dict[str, Any]]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, sort_keys=True)
            parts.append(f"{role}:{content.strip()}")
        return "\n".join(parts)

    def record_bypass(self, team_id: str) -> None:
        with self._lock:
            self._stats.setdefault(team_id, CacheStats()).bypasses += 1

    def lookup(
        self,
        team_id: str,
        partition_key: str,
        messages: List[Dict[str, Any]],
        threshold: Optional[float] = None,
    ) -> Optional[Tuple[Dict[str, Any], float]]:
        self._sync_team_invalidation(team_id)
        start = time.monotonic()
        sim_threshold = threshold if threshold is not None else self.default_threshold
        canonical = self.canonicalize_messages(messages)
        exact_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        now = time.time()

        with self._lock:
            stats = self._stats.setdefault(team_id, CacheStats())
            # 1. Exact O(1) hit inside team partition
            exact_entry = self._exact_index.get((team_id, partition_key, exact_hash))
            if exact_entry is not None and exact_entry.expires_at > now:
                stats.hits += 1
                return exact_entry.response_payload, 1.0

        # 2. Vector similarity lookup (outside lock for embedding / optional Qdrant call)
        query_vec = self._compute_embedding(canonical)
        query_literals, query_negations = extract_safety_signature(canonical)

        if self.qdrant_url:
            q_hit = self._qdrant_search(team_id, partition_key, query_vec, sim_threshold)
            if q_hit is not None:
                resp_payload, q_score, q_lits, q_negs = q_hit
                if q_lits == query_literals and q_negs == query_negations:
                    with self._lock:
                        self._stats.setdefault(team_id, CacheStats()).hits += 1
                    return resp_payload, round(q_score, 4)

        best_entry: Optional[CacheEntry] = None
        best_score = -1.0
        scan_start = time.monotonic()

        with self._lock:
            stats = self._stats.setdefault(team_id, CacheStats())
            entries = self._entries_by_team.get(team_id, [])
            active_entries: List[CacheEntry] = []
            for entry in entries:
                if entry.expires_at <= now:
                    self._exact_index.pop((team_id, entry.partition_key, entry.exact_hash), None)
                    continue
                active_entries.append(entry)
                if entry.partition_key != partition_key:
                    continue
                if ((time.monotonic() - scan_start) * 1000.0) > self.timeout_ms:
                    break
                if entry.vector.shape != query_vec.shape:
                    continue
                score = float(np.dot(query_vec, entry.vector))
                if score >= sim_threshold and score > best_score:
                    # Anti-wrong-answer invariance gate: numbers/IDs and polarity MUST match
                    if entry.literals == query_literals and entry.negations == query_negations:
                        best_score = score
                        best_entry = entry
            self._entries_by_team[team_id] = active_entries

            if best_entry is not None:
                stats.hits += 1
                return best_entry.response_payload, round(best_score, 4)

            stats.misses += 1
            return None

    def store(
        self,
        team_id: str,
        partition_key: str,
        messages: List[Dict[str, Any]],
        response_payload: Dict[str, Any],
        ttl_sec: Optional[int] = None,
    ) -> None:
        canonical = self.canonicalize_messages(messages)
        exact_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        vec = self._compute_embedding(canonical)
        literals, negations = extract_safety_signature(canonical)
        ttl = ttl_sec if ttl_sec is not None else self.default_ttl_sec
        entry = CacheEntry(
            team_id=team_id,
            partition_key=partition_key,
            exact_hash=exact_hash,
            prompt_text=canonical,
            vector=vec,
            literals=literals,
            negations=negations,
            response_payload=response_payload,
            expires_at=time.time() + ttl,
        )
        with self._lock:
            self._exact_index[(team_id, partition_key, exact_hash)] = entry
            team_entries = self._entries_by_team.setdefault(team_id, [])
            team_entries.append(entry)
            # Bound per-team in-memory cache size to prevent unbounded growth
            if len(team_entries) > 2000:
                removed = team_entries.pop(0)
                self._exact_index.pop((team_id, removed.partition_key, removed.exact_hash), None)
        if self.qdrant_url:
            self._qdrant_upsert(entry)

    def invalidate_team(self, team_id: str, bump_store: bool = True) -> int:
        with self._lock:
            removed = self._entries_by_team.pop(team_id, [])
            for entry in removed:
                self._exact_index.pop((team_id, entry.partition_key, entry.exact_hash), None)
        if bump_store and self._store is not None:
            self._team_versions[team_id] = self._store.bump_state_version(f"cache:{team_id}")
        if self.qdrant_url and self._qdrant_ready_dim:
            try:
                import httpx

                with httpx.Client(timeout=0.5) as client:
                    client.post(
                        f"{self.qdrant_url}/collections/{self._qdrant_collection}/points/delete",
                        json={"filter": {"must": [{"key": "team_id", "match": {"value": team_id}}]}},
                    )
            except Exception:
                pass
        return len(removed)

    def get_stats(self, team_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if team_id:
                s = self._stats.get(team_id, CacheStats())
                return {
                    "team_id": team_id,
                    "hits": s.hits,
                    "misses": s.misses,
                    "bypasses": s.bypasses,
                    "hit_rate": s.hit_rate,
                }
            total_hits = sum(s.hits for s in self._stats.values())
            total_misses = sum(s.misses for s in self._stats.values())
            total_bypasses = sum(s.bypasses for s in self._stats.values())
            denom = total_hits + total_misses
            return {
                "hits": total_hits,
                "misses": total_misses,
                "bypasses": total_bypasses,
                "hit_rate": round(total_hits / denom, 4) if denom else 0.0,
                "by_team": {
                    tid: {
                        "hits": s.hits,
                        "misses": s.misses,
                        "bypasses": s.bypasses,
                        "hit_rate": s.hit_rate,
                    }
                    for tid, s in self._stats.items()
                },
            }
