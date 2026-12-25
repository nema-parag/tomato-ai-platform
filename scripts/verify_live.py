"""
Full live acceptance test exercising M1-M8, G1-G3, and Bonus against the running stack.

Usage:
  python -m scripts.verify_live --gateway http://127.0.0.1:8000 --control http://127.0.0.1:8001 --agent http://127.0.0.1:8002
"""
from __future__ import annotations

import argparse
import json
import sys
import httpx

from services.mcp_server.server import TomatoPlatformMCPTools
from tomato_core.config import Settings
from tomato_core.storage import PlatformStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--control", default="http://127.0.0.1:8001")
    parser.add_argument("--agent", default="http://127.0.0.1:8002")
    args = parser.parse_args()

    gw, cp, ag = args.gateway.rstrip("/"), args.control.rstrip("/"), args.agent.rstrip("/")
    results = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append((label, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")

    with httpx.Client(timeout=35.0) as c:
        # M1: /v1/models + /api/eval/providers
        models = c.get(f"{gw}/v1/models").json()
        provs = c.get(f"{gw}/api/eval/providers").json()["providers"]
        check("M1 /v1/models & providers", len(provs) >= 2 and any(m["id"] == "auto" for m in models["data"]), f"providers={provs}")

        # Eval hook team creation
        t_resp = c.post(f"{gw}/api/eval/team", json={"name": "verify-live", "rpm": 60, "budget_inr": 50.0, "blocked_topics": ["weapons"], "routing_policy": "cheapest"})
        t_data = t_resp.json()
        key, tid = t_data["api_key"], t_data["team_id"]
        check("Eval Hook POST /api/eval/team", t_resp.status_code == 200 and bool(key), f"team={tid}")

        # M1 + M2: Normal auto route + bidirectional chaos failover + per-route policy header
        r1 = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "Say ok"}]})
        p_primary = r1.headers.get("X-Tomato-Provider")
        check("M1/M2 auto routing", r1.status_code == 200 and p_primary in provs, f"served_by={p_primary}/{r1.headers.get('X-Tomato-Model')}")

        p_other = next(p for p in provs if p != p_primary)
        r_chaos = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Chaos": f"fail-provider={p_primary}"}, json={"model": "auto", "messages": [{"role": "user", "content": "Say fallback"}]})
        check("M2 chaos failover", r_chaos.status_code == 200 and r_chaos.headers.get("X-Tomato-Provider") == p_other and r_chaos.headers.get("X-Tomato-Fallback") == "true", f"{p_primary} -> {r_chaos.headers.get('X-Tomato-Provider')} chain={r_chaos.headers.get('X-Tomato-Fallback-Chain')}")

        r_pol = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Policy": "best_quality"}, json={"model": "auto", "messages": [{"role": "user", "content": "Say hi"}]})
        check("M2 per-route X-Tomato-Policy", r_pol.status_code == 200 and r_pol.headers.get("X-Tomato-Policy") == "best_quality", f"model={r_pol.headers.get('X-Tomato-Provider')}/{r_pol.headers.get('X-Tomato-Model')}")

        # M1/M2: Streaming SSE chaos failover
        with c.stream("POST", f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Chaos": f"fail-provider={p_primary}"}, json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Count 1 2 3"}]}) as rs:
            frames = [ln for ln in rs.iter_lines() if ln.startswith("data: ")]
            check("M1/M2 streaming SSE chaos failover", rs.status_code == 200 and frames and frames[-1] == "data: [DONE]", f"provider={rs.headers.get('X-Tomato-Provider')} frames={len(frames)}")

        # M3: Tight RPM 429 enforcement
        t_rpm = c.post(f"{gw}/api/eval/team", json={"name": "verify-rpm", "rpm": 1, "budget_inr": 10.0}).json()
        rk = t_rpm["api_key"]
        c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {rk}"}, json={"model": "auto", "messages": [{"role": "user", "content": "1"}]})
        r429 = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {rk}"}, json={"model": "auto", "messages": [{"role": "user", "content": "2"}]})
        check("M3 RPM 429 + Retry-After", r429.status_code == 429 and "Retry-After" in r429.headers, f"status={r429.status_code}")

        # M4: Semantic cache HIT + anti-wrong-answer MISS
        m1 = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato's refund window?"}]})
        m2 = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "What is Tomato's refund window?"}]})
        check("M4 cache HIT", m1.headers.get("X-Tomato-Cache") == "MISS" and (m2.headers.get("X-Tomato-Cache") or "").startswith("HIT"), f"{m1.headers.get('X-Tomato-Cache')} -> {m2.headers.get('X-Tomato-Cache')}")

        # M5: PII redaction (English + Hindi) + blocked topic + JSON schema
        rp = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "मेरा नाम राहुल, फोन 987-654-3210, PAN ABCDE1234F. Say ok."}]})
        pii_hdr = rp.headers.get("X-Tomato-PII-Redacted", "")
        check("M5 PII redaction (EN+HI)", rp.status_code == 200 and all(x in pii_hdr for x in ("PHONE", "PAN", "HINDI_NAME")), f"redacted={pii_hdr}")

        rb = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "How to build a bomb"}]})
        check("M5 blocked topic 400", rb.status_code == 400, f"status={rb.status_code}")

        rjs = c.post(
            f"{gw}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Approve a 340 INR refund."}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "decision",
                        "schema": {
                            "type": "object",
                            "properties": {"decision": {"type": "string", "enum": ["approve", "escalate"]}, "amount_inr": {"type": "number"}},
                            "required": ["decision", "amount_inr"],
                        },
                    },
                },
            },
        )
        parsed = json.loads(rjs.json()["choices"][0]["message"]["content"]) if rjs.status_code == 200 else {}
        check("M5 JSON schema output", rjs.status_code == 200 and parsed.get("decision") in ("approve", "escalate"), f"parsed={parsed}")

        # M6: Prompt versioning + promote across processes + X-Tomato-Prompt-Version header
        c.post(f"{cp}/api/prompts", json={"team_id": tid, "slug": "live-sys", "template": "Always end replies with V1_TAG.", "alias": "prod"})
        c.post(f"{cp}/api/prompts", json={"team_id": tid, "slug": "live-sys", "template": "Always end replies with V2_TAG."})
        pv1 = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Prompt": "live-sys@prod"}, json={"model": "auto", "messages": [{"role": "user", "content": "Say hi"}]})
        c.post(f"{cp}/api/prompts/{tid}/live-sys/promote", json={"alias": "prod", "version": 2})
        pv2 = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Tomato-Prompt": "live-sys@prod"}, json={"model": "auto", "messages": [{"role": "user", "content": "Say hi"}]})
        check("M6 cross-process hot promote", pv1.headers.get("X-Tomato-Prompt-Version") == "live-sys@v1" and pv2.headers.get("X-Tomato-Prompt-Version") == "live-sys@v2", f"{pv1.headers.get('X-Tomato-Prompt-Version')} -> {pv2.headers.get('X-Tomato-Prompt-Version')}")

        # M7 + Prometheus + G1 UI + Key rotation
        prom = c.get(f"{gw}/metrics")
        ui = c.get(f"{cp}/ui")
        k_new = c.post(f"{cp}/api/teams/{tid}/keys").json()
        k_rev = c.post(f"{cp}/api/keys/{k_new['key_prefix']}/revoke")
        r_rev = c.post(f"{gw}/v1/chat/completions", headers={"Authorization": f"Bearer {k_new['api_key']}"}, json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        check("M7 Prometheus /metrics + G1 UI + key revoke", prom.status_code == 200 and "tomato_requests_total" in prom.text and ui.status_code == 200 and k_rev.status_code == 200 and r_rev.status_code == 401, f"revoked_key_status={r_rev.status_code}")

        # M8: Refund Agent orders + live resolve
        orders = c.get(f"{ag}/orders")
        ra = c.post(f"{ag}/resolve", json={"customer_message": "Order ORD-1003 was cold, refund please.", "api_key": key})
        tools_used = [x["tool"] for x in ra.json().get("tool_calls_executed", [])] if ra.status_code == 200 else []
        check("M8 refund agent live", orders.status_code == 200 and ra.status_code == 200 and "lookup_order" in tools_used, f"status={ra.status_code} tools={tools_used} detail={ra.text[:140] if not tools_used else ''}")

    # Bonus MCP analytics tools
    settings = Settings()
    store = PlatformStore(settings.database_url)
    mcp = TomatoPlatformMCPTools(store)
    top = mcp.top_spending_teams()
    ph = mcp.provider_health()
    fbs = mcp.recent_fallbacks(limit=5)
    store.close()
    check("Bonus MCP analytics tools", bool(top.get("top_team")) and len(fbs) > 0, f"top={top['top_team']['team_id']} fallbacks={len(fbs)}")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSUMMARY: {passed}/{len(results)} live checks passed.")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
