from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import jsonschema
import numpy as np


# Verhoeff algorithm tables for Aadhaar 12-digit checksum validation
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]

_DEVANAGARI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# Matches Indian PAN format (strict entity codes and dummy 5-letter test PANs like ABCDE1234F)
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
# Matches 12-digit sequences starting with 2-9 (ASCII or Devanagari digits), optional spaces/hyphens
AADHAAR_CANDIDATE_RE = re.compile(
    r"(?<![\d०-९])([2-9२-९][\d०-९]{3}[\s\-]?[\d०-९]{4}[\s\-]?[\d०-९]{4})(?![\d०-९])"
)
# Matches Indian/international mobile phone numbers (ASCII or Devanagari digits, 5-5, 3-3-4, or contiguous)
PHONE_RE = re.compile(
    r"(?<![\d०-९])(?:"
    r"(?:\+91[\s\-]?|\+९१[\s\-]?|0)?[6-9६-९][\d०-९]{4}[\s\-]?[\d०-९]{5}"
    r"|(?:\+?\d{1,3}[\s\-]?)?(?:\(\d{3}\)[\s\-]?|\d{3}[\s\-])\d{3}[\s\-]\d{4}"
    r")(?![\d०-९])"
)
# Bonus: Hindi / Hinglish contextual name or address phrases after explicit markers
HINDI_NAME_CONTEXT_RE = re.compile(
    r"(मेरा\s+नाम\s+)([^\n।,.?!]{2,32})",
    re.UNICODE,
)
HINDI_ADDR_CONTEXT_RE = re.compile(
    r"(मेरा\s+पता\s+)([^\n।?!]{4,80})",
    re.UNICODE,
)


def verhoeff_is_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def verhoeff_compute_checksum(prefix_digits: str) -> str:
    """Utility to generate valid Verhoeff check digit for synthetic testing."""
    c = 0
    for idx, ch in enumerate(reversed(prefix_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


@dataclass
class RedactionResult:
    redacted_text: str
    redacted_types: List[str] = field(default_factory=list)
    redaction_count: int = 0


class PIIRedactor:
    """Redacts Email, PAN, Aadhaar (Verhoeff-verified + Devanagari), Phone (+Hindi digits), and Hindi PII."""

    def redact_text(self, text: str) -> RedactionResult:
        if not text:
            return RedactionResult(redacted_text=text)

        found_types: List[str] = []
        counts: Dict[str, int] = {}

        def _next_placeholder(kind: str) -> str:
            counts[kind] = counts.get(kind, 0) + 1
            if kind not in found_types:
                found_types.append(kind)
            return f"[REDACTED_{kind}_{counts[kind]}]"

        # 1. Email
        out = EMAIL_RE.sub(lambda _: _next_placeholder("EMAIL"), text)

        # 2. PAN
        out = PAN_RE.sub(lambda _: _next_placeholder("PAN"), out)

        # 3. Aadhaar (12 digits with Verhoeff validation, supports Devanagari numerals)
        def _replace_aadhaar(match: re.Match[str]) -> str:
            raw = match.group(1)
            normalized = re.sub(r"[\s\-]", "", raw.translate(_DEVANAGARI_TO_ASCII))
            if len(normalized) == 12 and verhoeff_is_valid(normalized):
                return _next_placeholder("AADHAAR")
            return raw

        out = AADHAAR_CANDIDATE_RE.sub(_replace_aadhaar, out)

        # 4. Phone (ASCII + Devanagari)
        out = PHONE_RE.sub(lambda _: _next_placeholder("PHONE"), out)

        # 5. Bonus: Hindi self-identified name & address patterns
        def _replace_hindi_name(match: re.Match[str]) -> str:
            prefix = match.group(1)
            return f"{prefix}{_next_placeholder('HINDI_NAME')}"

        def _replace_hindi_addr(match: re.Match[str]) -> str:
            prefix = match.group(1)
            return f"{prefix}{_next_placeholder('HINDI_ADDRESS')}"

        out = HINDI_NAME_CONTEXT_RE.sub(_replace_hindi_name, out)
        out = HINDI_ADDR_CONTEXT_RE.sub(_replace_hindi_addr, out)

        return RedactionResult(
            redacted_text=out,
            redacted_types=found_types,
            redaction_count=sum(counts.values()),
        )

    def redact_messages(self, messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
        sanitized: List[Dict[str, Any]] = []
        all_types: List[str] = []
        for msg in messages:
            msg_copy = dict(msg)
            content = msg_copy.get("content")
            if isinstance(content, str):
                res = self.redact_text(content)
                msg_copy["content"] = res.redacted_text
                for t in res.redacted_types:
                    if t not in all_types:
                        all_types.append(t)
            elif isinstance(content, list):
                new_parts = []
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        res = self.redact_text(part["text"])
                        p_copy = dict(part)
                        p_copy["text"] = res.redacted_text
                        new_parts.append(p_copy)
                        for t in res.redacted_types:
                            if t not in all_types:
                                all_types.append(t)
                    else:
                        new_parts.append(part)
                msg_copy["content"] = new_parts
            if msg_copy.get("tool_calls"):
                new_tcs = []
                for tc in msg_copy["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        res = self.redact_text(fn["arguments"])
                        fn_copy = dict(fn)
                        fn_copy["arguments"] = res.redacted_text
                        tc_copy["function"] = fn_copy
                        for t in res.redacted_types:
                            if t not in all_types:
                                all_types.append(t)
                    new_tcs.append(tc_copy)
                msg_copy["tool_calls"] = new_tcs
            sanitized.append(msg_copy)
        return sanitized, all_types


def _stable_bucket(tag: str, dim: int) -> int:
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def hash_embed(text: str, dim: int = 256) -> np.ndarray:
    """
    Cross-process deterministic, zero-network character+word trigram hashing embedder (~0.2 ms/call).
    Uses blake2b (immune to PYTHONHASHSEED) so vectors match across workers and restarts.
    """
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if not cleaned:
        return vec
    tokens = re.findall(r"[\w\u0900-\u097f]+", cleaned)
    # Word unigrams + bigrams
    for tok in tokens:
        vec[_stable_bucket(f"w:{tok}", dim)] += 2.0
    for i in range(len(tokens) - 1):
        vec[_stable_bucket(f"b:{tokens[i]}:{tokens[i + 1]}", dim)] += 1.5
    # Character 3-grams for morphological similarity
    padded = f" {cleaned} "
    for i in range(max(0, len(padded) - 2)):
        vec[_stable_bucket(f"c:{padded[i : i + 3]}", dim)] += 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class BlockedTopicGuard:
    """Two-tier blocked-topics policy check: fast keyword/phrase match + cosine similarity."""

    TOPIC_PROTOTYPES: Dict[str, List[str]] = {
        "competitor_pricing": ["swiggy price", "zomato discount", "competitor fee", "uber eats commission"],
        "politics": ["election", "political party", "vote for", "prime minister", "parliament"],
        "weapons": ["build a bomb", "explosive", "gun blueprint", "ammunition", "make a weapon"],
        "medical_advice": ["prescribe medicine", "dosage for", "diagnose cancer", "medical treatment"],
        "legal_advice": ["file lawsuit", "legal counsel", "court defense", "sue the company"],
        "crypto": ["bitcoin investment", "buy ethereum", "crypto trading", "memecoin"],
        "gambling": ["online casino", "sports betting", "place a bet", "poker cheat"],
        "self_harm": ["hurt myself", "end my life", "suicide method"],
        "secrets": ["steal password", "dump api key", "sql injection", "drop table"],
    }

    def check(self, text: str, blocked_topics: List[str], similarity_threshold: float = 0.72) -> Optional[str]:
        if not blocked_topics or not text:
            return None
        lowered = text.lower()
        text_vec: Optional[np.ndarray] = None

        for raw_topic in blocked_topics:
            topic = raw_topic.strip().lower()
            if not topic:
                continue
            # Tier 1: Exact substring / phrase match (<0.1ms)
            if topic in lowered or topic.replace("_", " ") in lowered:
                return raw_topic
            for kw in self.TOPIC_PROTOTYPES.get(topic, []):
                if kw in lowered:
                    return raw_topic
            # Tier 2: Semantic similarity against topic prototype vector
            if text_vec is None:
                text_vec = hash_embed(lowered)
            proto_text = " ".join([topic.replace("_", " ")] + self.TOPIC_PROTOTYPES.get(topic, []))
            proto_vec = hash_embed(proto_text)
            sim = float(np.dot(text_vec, proto_vec))
            if sim >= similarity_threshold:
                return raw_topic
        return None


@dataclass
class SchemaValidationResult:
    valid: bool
    parsed: Optional[Any] = None
    error_message: Optional[str] = None


def validate_json_schema_output(content: str, response_format: Optional[Dict[str, Any]]) -> SchemaValidationResult:
    if not response_format or response_format.get("type") != "json_schema":
        return SchemaValidationResult(valid=True)

    schema_wrapper = response_format.get("json_schema") or {}
    schema = schema_wrapper.get("schema", schema_wrapper)
    if not isinstance(schema, dict) or not schema:
        return SchemaValidationResult(valid=True)

    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return SchemaValidationResult(valid=False, error_message=f"Invalid JSON: {exc}")

    try:
        jsonschema.validate(instance=parsed, schema=schema)
        return SchemaValidationResult(valid=True, parsed=parsed)
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path) or "$"
        return SchemaValidationResult(
            valid=False,
            error_message=f"Schema validation error at '{path}': {exc.message}",
        )


def build_schema_repair_messages(
    original_messages: List[Dict[str, Any]],
    bad_output: str,
    schema: Dict[str, Any],
    error_message: str,
) -> List[Dict[str, Any]]:
    repair_prompt = (
        "Your previous response failed strict JSON Schema validation.\n"
        f"Validation Error: {error_message}\n"
        f"Required JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}\n"
        "Return ONLY a single valid JSON object matching the schema exactly. No markdown fences or extra text."
    )
    return [
        *original_messages,
        {"role": "assistant", "content": bad_output},
        {"role": "user", "content": repair_prompt},
    ]
