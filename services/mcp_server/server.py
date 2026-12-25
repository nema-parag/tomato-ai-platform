from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from tomato_core.config import MICRO_INR_PER_INR, Settings
from tomato_core.evals import EvalRunner
from tomato_core.prompts import PromptRegistry
from tomato_core.storage import PlatformStore
from tomato_core.tracing import compute_observability_metrics


class TomatoPlatformMCPTools:
    """
    Bonus: MCP Analytics Server tools over the Tomato AI Platform.
    Answers operational questions like 'which team spent the most yesterday?'
    using strictly parameterized SQL over the trace & eval store.
    """

    def __init__(self, store: PlatformStore) -> None:
        self.store = store

    def top_spending_teams(self, window_hours: float = 24.0, limit: int = 5) -> Dict[str, Any]:
        metrics = compute_observability_metrics(self.store, window_hours=window_hours)
        teams = metrics["spend_by_team"][:limit]
        leader = teams[0] if teams else None
        return {
            "window_hours": window_hours,
            "top_team": leader,
            "leaderboard": teams,
            "total_platform_spend_inr": metrics["total_spend_inr"],
        }

    def provider_health(self, window_hours: float = 24.0) -> Dict[str, Any]:
        metrics = compute_observability_metrics(self.store, window_hours=window_hours)
        return {
            "window_hours": window_hours,
            "overall_error_rate": metrics["error_rate"],
            "fallback_rate": metrics["fallback_rate"],
            "p95_latency_ms": metrics["p95_latency_ms"],
            "p95_gateway_overhead_ms": metrics["p95_gateway_overhead_ms"],
            "providers": metrics["provider_breakdown"],
        }

    def recent_fallbacks(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.store._lock:
            rows = self.store._conn.execute(
                "SELECT trace_id, team_id, resolved_provider, resolved_model, fallback_chain_json, latency_ms, created_at "
                "FROM traces WHERE fallback_triggered = 1 ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "trace_id": r["trace_id"],
                "team_id": r["team_id"],
                "resolved_provider": r["resolved_provider"],
                "resolved_model": r["resolved_model"],
                "fallback_chain": json.loads(r["fallback_chain_json"] or "[]"),
                "latency_ms": r["latency_ms"],
            }
            for r in rows
        ]

    def eval_summary(self, team_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.store._lock:
            if team_id:
                rows = self.store._conn.execute(
                    "SELECT results_json FROM eval_runs WHERE team_id = ? ORDER BY created_at DESC LIMIT 10",
                    (team_id,),
                ).fetchall()
            else:
                rows = self.store._conn.execute(
                    "SELECT results_json FROM eval_runs ORDER BY created_at DESC LIMIT 10"
                ).fetchall()
        return [json.loads(r["results_json"]) for r in rows]


def build_fastmcp_server():
    """Builds an MCP server supporting both mcp 2.x (MCPServer) and mcp 1.x (FastMCP)."""
    try:
        from mcp.server.mcpserver import MCPServer as ServerCls  # mcp >= 2.0
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerCls  # type: ignore  # mcp 1.x

    settings = Settings()
    store = PlatformStore(settings.database_url)
    tools = TomatoPlatformMCPTools(store)
    mcp = ServerCls("tomato-ai-platform-analytics")

    @mcp.tool()
    def which_team_spent_most(window_hours: float = 24.0) -> Dict[str, Any]:
        """Returns the highest-spending teams in INR over the requested lookback window."""
        return tools.top_spending_teams(window_hours=window_hours)

    @mcp.tool()
    def get_provider_health(window_hours: float = 24.0) -> Dict[str, Any]:
        """Returns provider error rates, fallback rate, and p95 latency metrics."""
        return tools.provider_health(window_hours=window_hours)

    @mcp.tool()
    def list_recent_fallbacks(limit: int = 20) -> List[Dict[str, Any]]:
        """Lists recent requests that triggered provider failover."""
        return tools.recent_fallbacks(limit=limit)

    @mcp.tool()
    def get_eval_runs(team_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns recent prompt v1 vs v2 evaluation matrices."""
        return tools.eval_summary(team_id=team_id)

    return mcp


if __name__ == "__main__":
    server = build_fastmcp_server()
    server.run()
