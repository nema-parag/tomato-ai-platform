from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from tomato_core.config import MICRO_INR_PER_INR
from tomato_core.prompts import PromptRegistry
from tomato_core.router import PolicyRouter
from tomato_core.storage import PlatformStore


class EvalRunner:
    """
    Runs offline evaluation matrices comparing prompt versions (e.g. v1 vs v2) across
    multiple models on accuracy, p50/p95 latency, and total INR cost.
    """

    def __init__(self, store: PlatformStore, prompts: PromptRegistry, router: PolicyRouter) -> None:
        self.store = store
        self.prompts = prompts
        self.router = router

    def create_dataset(self, team_id: str, name: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self.store._lock:
            self.store._conn.execute(
                "INSERT INTO eval_datasets (dataset_id, team_id, name, items_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (dataset_id, team_id, name, json.dumps(items), now),
            )
            self.store._conn.commit()
        return {"dataset_id": dataset_id, "team_id": team_id, "name": name, "count": len(items)}

    @staticmethod
    def _score_item(output: str, expected_contains: List[str]) -> float:
        if not expected_contains:
            return 1.0 if output.strip() else 0.0
        lowered = output.lower()
        hits = sum(1 for needle in expected_contains if needle.lower() in lowered)
        return hits / len(expected_contains)

    async def run_comparison(
        self,
        team_id: str,
        dataset_id: str,
        prompt_slug: str,
        versions: List[int],
        models: List[str],
    ) -> Dict[str, Any]:
        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT * FROM eval_datasets WHERE dataset_id = ?", (dataset_id,)
            ).fetchone()
        if not row:
            raise KeyError(f"Dataset '{dataset_id}' not found")
        items = json.loads(row["items_json"])

        run_id = f"eval_{uuid.uuid4().hex[:10]}"
        created_at = time.time()
        matrix: List[Dict[str, Any]] = []

        for ver in versions:
            resolved_prompt = self.prompts.resolve(team_id, f"{prompt_slug}@v{ver}")
            for model_name in models:
                scores: List[float] = []
                latencies: List[float] = []
                total_cost_micro = 0
                total_tokens = 0

                plan = self.router.plan_route(model_name, team_policy="cheapest")
                spec = plan.candidates[0]

                for item in items:
                    rendered = self.prompts.render(resolved_prompt["template"], item.get("variables", {}))
                    payload = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": rendered},
                            {"role": "user", "content": item.get("input", "")},
                        ],
                        "temperature": 0.0,
                    }
                    t0 = time.monotonic()
                    res, _, _ = await self.router.execute_complete(plan, payload)
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    content = (res.response["choices"][0]["message"].get("content") or "")
                    score = self._score_item(content, item.get("expected_contains", []))
                    cost_micro = spec.compute_cost_micro_inr(res.prompt_tokens, res.completion_tokens)

                    scores.append(score)
                    latencies.append(lat_ms)
                    total_cost_micro += cost_micro
                    total_tokens += res.prompt_tokens + res.completion_tokens

                matrix.append(
                    {
                        "prompt_slug": prompt_slug,
                        "prompt_version": f"v{ver}",
                        "model": f"{spec.provider}:{spec.model_id}",
                        "samples": len(items),
                        "accuracy": round(float(np.mean(scores)), 4) if scores else 0.0,
                        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
                        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                        "total_tokens": total_tokens,
                        "total_cost_inr": round(total_cost_micro / MICRO_INR_PER_INR, 6),
                    }
                )

        # Rank winner by accuracy desc, then cost asc
        ranked = sorted(matrix, key=lambda r: (-r["accuracy"], r["total_cost_inr"], r["p95_latency_ms"]))
        result = {
            "run_id": run_id,
            "team_id": team_id,
            "dataset_id": dataset_id,
            "prompt_slug": prompt_slug,
            "status": "completed",
            "recommended": ranked[0] if ranked else None,
            "matrix": matrix,
            "completed_at": time.time(),
        }

        with self.store._lock:
            self.store._conn.execute(
                """
                INSERT INTO eval_runs (run_id, team_id, dataset_id, prompt_slug, status, results_json, created_at, completed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, team_id, dataset_id, prompt_slug, "completed", json.dumps(result), created_at, result["completed_at"]),
            )
            self.store._conn.commit()

        return result

    def list_runs(self, team_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.store._lock:
            if team_id:
                rows = self.store._conn.execute(
                    "SELECT results_json FROM eval_runs WHERE team_id = ? ORDER BY created_at DESC LIMIT 50",
                    (team_id,),
                ).fetchall()
            else:
                rows = self.store._conn.execute(
                    "SELECT results_json FROM eval_runs ORDER BY created_at DESC LIMIT 50"
                ).fetchall()
        return [json.loads(r["results_json"]) for r in rows]
