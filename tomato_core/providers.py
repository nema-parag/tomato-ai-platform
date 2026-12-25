from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional


class ProviderError(Exception):
    def __init__(self, provider: str, status_code: int, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.message = message
        self.retryable = retryable


@dataclass
class ProviderResult:
    provider: str
    model: str
    response: Dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    provider_latency_ms: float
    upstream_total_ms: float = 0.0


class BaseProviderAdapter:
    name: str = "base"

    async def complete(
        self,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float = 20.0,
    ) -> ProviderResult:
        raise NotImplementedError

    async def stream(
        self,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float = 20.0,
    ) -> AsyncIterator[Dict[str, Any]]:
        raise NotImplementedError
        yield {}  # pragma: no cover


class OpenAIProviderAdapter(BaseProviderAdapter):
    """Real OpenAI REST adapter using httpx.AsyncClient with SSE + forced include_usage."""

    name = "openai"
    base_url = "https://api.openai.com/v1"

    def __init__(self, api_key: str, base_url: Optional[str] = None) -> None:
        self.api_key = api_key
        if base_url:
            self.base_url = base_url.rstrip("/")

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        import httpx

        body = dict(payload)
        body["model"] = model
        body["stream"] = False
        body.pop("stream_options", None)
        body.pop("prompt_ref", None)
        body.pop("prompt_variables", None)
        body.pop("metadata", None)

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            )
        lat_ms = (time.monotonic() - t0) * 1000.0
        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 429) or resp.status_code >= 500
            raise ProviderError(self.name, resp.status_code, resp.text[:400], retryable=retryable)
        data = resp.json()
        usage = data.get("usage") or {}
        return ProviderResult(
            provider=self.name,
            model=model,
            response=data,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            provider_latency_ms=lat_ms,
        )

    async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> AsyncIterator[Dict[str, Any]]:
        import httpx

        body = dict(payload)
        body["model"] = model
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        body.pop("prompt_ref", None)
        body.pop("prompt_variables", None)
        body.pop("metadata", None)

        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode("utf-8", errors="ignore")
                    retryable = resp.status_code in (408, 429) or resp.status_code >= 500
                    raise ProviderError(self.name, resp.status_code, text[:400], retryable=retryable)
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError:
                        continue


def _sanitize_messages_for_gemini(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Gemini 3.x requires `extra_content.google.thought_signature` on historical assistant
    tool_calls. When failing over mid-conversation from another provider (e.g. Groq/OpenAI),
    rewrite unsigned tool_calls and their matching tool results into plain text turns so
    Gemini never rejects cross-provider failover with HTTP 400.
    """
    unsigned_ids: set[str] = set()
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        tcs = m.get("tool_calls") or []
        if role == "assistant" and tcs:
            all_signed = all(
                bool(((tc.get("extra_content") or {}).get("google") or {}).get("thought_signature"))
                for tc in tcs
            )
            if not all_signed:
                summary_parts = []
                if m.get("content"):
                    summary_parts.append(str(m["content"]))
                for tc in tcs:
                    if tc.get("id"):
                        unsigned_ids.add(str(tc["id"]))
                    fn = tc.get("function") or {}
                    summary_parts.append(f"[Prior tool call {fn.get('name')}({fn.get('arguments', '{}')})]")
                out.append({"role": "assistant", "content": "\n".join(summary_parts)})
                continue
        if role == "tool" and str(m.get("tool_call_id") or "") in unsigned_ids:
            out.append(
                {
                    "role": "user",
                    "content": f"[Tool result {m.get('name', 'tool')}]: {m.get('content', '')}",
                }
            )
            continue
        out.append(m)
    return out


def _strip_provider_extras(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip Gemini-specific `extra_content` before sending messages to Groq/OpenAI."""
    cleaned: List[Dict[str, Any]] = []
    for m in messages:
        mc = dict(m)
        mc.pop("extra_content", None)
        if mc.get("tool_calls"):
            new_tcs = []
            for tc in mc["tool_calls"]:
                tcc = dict(tc)
                tcc.pop("extra_content", None)
                new_tcs.append(tcc)
            mc["tool_calls"] = new_tcs
        cleaned.append(mc)
    return cleaned


class GeminiProviderAdapter(BaseProviderAdapter):
    """
    Real Google Gemini adapter via Gemini's OpenAI-compatible endpoint
    (supports streaming, tool_calls, structured outputs, usage metadata,
    and seamless mid-conversation tool-call failover from Groq/OpenAI).
    """

    name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(self, api_key: str) -> None:
        self._delegate = OpenAIProviderAdapter(api_key=api_key, base_url=self.base_url)
        self._delegate.name = self.name

    def _prep(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        p = dict(payload)
        p["messages"] = _sanitize_messages_for_gemini(payload.get("messages", []))
        return p

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        res = await self._delegate.complete(model, self._prep(payload), timeout_sec=timeout_sec)
        res.provider = self.name
        return res

    async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> AsyncIterator[Dict[str, Any]]:
        async for chunk in self._delegate.stream(model, self._prep(payload), timeout_sec=timeout_sec):
            yield chunk


class GroqProviderAdapter(BaseProviderAdapter):
    """Real Groq adapter via Groq's OpenAI-compatible endpoint (fast streaming & tool calling)."""

    name = "groq"
    base_url = "https://api.groq.com/openai/v1"

    def __init__(self, api_key: str) -> None:
        self._delegate = OpenAIProviderAdapter(api_key=api_key, base_url=self.base_url)
        self._delegate.name = self.name

    def _prep(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        p = dict(payload)
        p["messages"] = _strip_provider_extras(payload.get("messages", []))
        return p

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        res = await self._delegate.complete(model, self._prep(payload), timeout_sec=timeout_sec)
        res.provider = self.name
        return res

    async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> AsyncIterator[Dict[str, Any]]:
        async for chunk in self._delegate.stream(model, self._prep(payload), timeout_sec=timeout_sec):
            yield chunk


class AnthropicProviderAdapter(BaseProviderAdapter):
    """Real Anthropic Messages API adapter translated to strict OpenAI Chat Completions & SSE format."""

    name = "anthropic"
    base_url = "https://api.anthropic.com/v1"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    @staticmethod
    def _to_anthropic_body(model: str, payload: Dict[str, Any], stream: bool) -> Dict[str, Any]:
        system_parts: List[str] = []
        messages: List[Dict[str, Any]] = []
        for m in payload.get("messages", []):
            role = m.get("role")
            content = m.get("content") or ""
            if role in ("system", "developer"):
                system_parts.append(content if isinstance(content, str) else json.dumps(content))
            elif role == "tool":
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id", "tool_1"),
                                "content": content if isinstance(content, str) else json.dumps(content),
                            }
                        ],
                    }
                )
            elif role == "assistant" and m.get("tool_calls"):
                blocks = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments", "{}"))
                    except Exception:
                        args = {}
                    blocks.append(
                        {"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": args}
                    )
                messages.append({"role": "assistant", "content": blocks})
            else:
                messages.append({"role": role, "content": content})

        rf = payload.get("response_format") or {}
        if rf.get("type") == "json_schema":
            schema_obj = (rf.get("json_schema") or {}).get("schema", rf.get("json_schema") or {})
            system_parts.append(
                "Return ONLY a single valid JSON object strictly matching this JSON Schema "
                "(no markdown fences or commentary):\n" + json.dumps(schema_obj, ensure_ascii=False)
            )
        elif rf.get("type") == "json_object":
            system_parts.append("Return ONLY a single valid JSON object with no markdown fences or extra text.")

        body: Dict[str, Any] = {
            "model": model,
            "max_tokens": payload.get("max_tokens") or 1024,
            "messages": messages,
            "stream": stream,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if payload.get("temperature") is not None:
            body["temperature"] = payload["temperature"]
        if payload.get("tools"):
            body["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in payload["tools"]
            ]
        return body

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        import httpx

        body = self._to_anthropic_body(model, payload, stream=False)
        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(
                f"{self.base_url}/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json=body,
            )
        lat_ms = (time.monotonic() - t0) * 1000.0
        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 429) or resp.status_code >= 500
            raise ProviderError(self.name, resp.status_code, resp.text[:400], retryable=retryable)

        raw = resp.json()
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for block in raw.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    }
                )
        usage = raw.get("usage") or {}
        pt = int(usage.get("input_tokens", 0))
        ct = int(usage.get("output_tokens", 0))
        msg: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        oai_resp = {
            "id": f"chatcmpl-{raw.get('id', uuid.uuid4().hex[:12])}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        }
        return ProviderResult(
            provider=self.name,
            model=model,
            response=oai_resp,
            prompt_tokens=pt,
            completion_tokens=ct,
            provider_latency_ms=lat_ms,
        )

    async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> AsyncIterator[Dict[str, Any]]:
        import httpx

        body = self._to_anthropic_body(model, payload, stream=True)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        input_tokens = 0
        output_tokens = 0
        tool_index = -1

        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json=body,
            ) as resp:
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode("utf-8", errors="ignore")
                    retryable = resp.status_code in (408, 429) or resp.status_code >= 500
                    raise ProviderError(self.name, resp.status_code, text[:400], retryable=retryable)
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    try:
                        ev = json.loads(line[6:].strip())
                    except json.JSONDecodeError:
                        continue
                    etype = ev.get("type")
                    if etype == "message_start":
                        input_tokens = int((ev.get("message", {}).get("usage") or {}).get("input_tokens", 0))
                    elif etype == "content_block_start":
                        cb = ev.get("content_block", {})
                        if cb.get("type") == "tool_use":
                            tool_index += 1
                            yield {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "tool_calls": [
                                                {
                                                    "index": tool_index,
                                                    "id": cb["id"],
                                                    "type": "function",
                                                    "function": {"name": cb["name"], "arguments": ""},
                                                }
                                            ],
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                    elif etype == "content_block_delta":
                        delta = ev.get("delta", {})
                        if delta.get("type") == "text_delta":
                            yield {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": delta.get("text", "")},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        elif delta.get("type") == "input_json_delta":
                            yield {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": max(0, tool_index),
                                                    "function": {"arguments": delta.get("partial_json", "")},
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                    elif etype == "message_delta":
                        output_tokens = int((ev.get("usage") or {}).get("output_tokens", output_tokens))
                    elif etype == "message_stop":
                        yield {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": input_tokens,
                                "completion_tokens": output_tokens,
                                "total_tokens": input_tokens + output_tokens,
                            },
                        }


class MockProviderAdapter(BaseProviderAdapter):
    """
    Deterministic mock provider supporting tool calls, SSE streaming, JSON Schema
    (including intentional first-attempt schema failure trigger '[BAD_JSON_ONCE]' to prove
    M5 auto-repair), and refund-agent multi-turn orchestration for local CI & load tests.
    """

    def __init__(self, name: str, simulated_latency_ms: float = 8.0) -> None:
        self.name = name
        self.simulated_latency_ms = simulated_latency_ms
        self._bad_json_seen: set[str] = set()

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(4, len(text.split()) + len(text) // 6)

    def _build_mock_reply(self, model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = payload.get("messages", [])
        tools = payload.get("tools") or []
        rf = payload.get("response_format") or {}
        joined = " ".join(str(m.get("content") or "") for m in messages)
        last_msg = messages[-1] if messages else {}
        last_content = str(last_msg.get("content") or "")

        # 1. Multi-step Refund Agent tool orchestration when tools are supplied
        if tools:
            tool_names = {t["function"]["name"] for t in tools}
            tool_history = [m for m in messages if m.get("role") == "tool"]
            order_match = re.search(r"ORD-\d+", joined, re.IGNORECASE)
            order_id = order_match.group(0).upper() if order_match else "ORD-1001"

            if not tool_history and "lookup_order" in tool_names:
                return {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {
                                "name": "lookup_order",
                                "arguments": json.dumps({"order_id": order_id}),
                            },
                        }
                    ],
                    "finish_reason": "tool_calls",
                }
            if len(tool_history) == 1 and "check_refund_policy" in tool_names:
                reason = "damaged_item" if "damag" in joined.lower() or "cold" in joined.lower() else "missing_item"
                return {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {
                                "name": "check_refund_policy",
                                "arguments": json.dumps({"order_id": order_id, "reason": reason}),
                            },
                        }
                    ],
                    "finish_reason": "tool_calls",
                }
            if len(tool_history) == 2:
                try:
                    policy_res = json.loads(str(tool_history[-1].get("content") or "{}"))
                except Exception:
                    policy_res = {}
                if policy_res.get("eligible") and "process_refund" in tool_names:
                    return {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": "process_refund",
                                    "arguments": json.dumps(
                                        {
                                            "order_id": order_id,
                                            "amount_inr": policy_res.get("refund_amount_inr", 0),
                                            "reason": policy_res.get("reason", "policy_approved"),
                                        }
                                    ),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                    }
                if not policy_res.get("eligible") and "escalate_ticket" in tool_names:
                    return {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": "escalate_ticket",
                                    "arguments": json.dumps(
                                        {
                                            "order_id": order_id,
                                            "summary": policy_res.get("explanation", "Requires supervisor review"),
                                        }
                                    ),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                    }
            # Final resolution after action tool completes
            return {
                "content": f"Resolution completed for {order_id} via {self.name}/{model}. Last tool output: {last_content}",
                "tool_calls": None,
                "finish_reason": "stop",
            }

        # 2. JSON Schema support (and auto-repair test hook)
        if rf.get("type") == "json_schema":
            is_repair_turn = "failed strict JSON Schema validation" in last_content
            if "[BAD_JSON_ONCE]" in joined and not is_repair_turn:
                return {
                    "content": '{"decision": "approve", "amount_inr": "not_a_number"}',
                    "tool_calls": None,
                    "finish_reason": "stop",
                }
            schema = (rf.get("json_schema") or {}).get("schema", rf.get("json_schema") or {})
            props = schema.get("properties", {})
            obj: Dict[str, Any] = {}
            for k, spec in props.items():
                t = spec.get("type", "string")
                if t in ("number", "integer"):
                    obj[k] = 250 if "amount" in k else 1
                elif t == "boolean":
                    obj[k] = True
                elif t == "array":
                    obj[k] = []
                else:
                    if "enum" in spec and spec["enum"]:
                        obj[k] = spec["enum"][0]
                    elif k == "decision":
                        obj[k] = "approve" if "refund" in joined.lower() else "review"
                    else:
                        obj[k] = f"ok_{self.name}"
            return {"content": json.dumps(obj), "tool_calls": None, "finish_reason": "stop"}

        # 3. Standard chat response (v2 prompts produce richer/more accurate phrasing for eval demo)
        if "[V2_PROMPT]" in joined or "concise policy:" in joined.lower():
            reply = f"APPROVED_V2: Processed request cleanly via {self.name}/{model}. Input summary: {last_content[:120]}"
        else:
            reply = f"Response from {self.name}/{model}: {last_content[:140]}"
        return {"content": reply, "tool_calls": None, "finish_reason": "stop"}

    async def complete(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> ProviderResult:
        t0 = time.monotonic()
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)
        built = self._build_mock_reply(model, payload)
        prompt_text = json.dumps(payload.get("messages", []))
        pt = self._estimate_tokens(prompt_text)
        ct = self._estimate_tokens(built["content"] or json.dumps(built["tool_calls"] or ""))
        msg: Dict[str, Any] = {"role": "assistant", "content": built["content"]}
        if built["tool_calls"]:
            msg["tool_calls"] = built["tool_calls"]
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": built["finish_reason"]}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        }
        return ProviderResult(
            provider=self.name,
            model=model,
            response=resp,
            prompt_tokens=pt,
            completion_tokens=ct,
            provider_latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    async def stream(self, model: str, payload: Dict[str, Any], timeout_sec: float = 20.0) -> AsyncIterator[Dict[str, Any]]:
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)
        built = self._build_mock_reply(model, payload)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        prompt_text = json.dumps(payload.get("messages", []))
        pt = self._estimate_tokens(prompt_text)

        if built["tool_calls"]:
            tc = built["tool_calls"][0]
            ct = self._estimate_tokens(json.dumps(tc))
            yield {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": tc["function"],
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            }
            return

        text = built["content"] or ""
        words = text.split(" ")
        for idx, word in enumerate(words):
            token = word if idx == 0 else f" {word}"
            yield {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
            }
        ct = self._estimate_tokens(text)
        yield {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        }
