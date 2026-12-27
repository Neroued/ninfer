"""Deterministic output quality, format, repetition, prefix-hit, and token accounting checks."""

from __future__ import annotations

import json
import re
from typing import Any

from .http_client import ChatStreamResult


def detect_repetitive_suffix(text: str, window: int = 64, min_repeats: int = 6) -> bool:
    """Detects pathological tail repetition loops without false-positives on structured data."""
    if len(text) < window * min_repeats:
        return False
    tail = text[-window * (min_repeats + 2) :]
    probe = tail[-window:]
    if not probe.strip():
        return False
    return tail.count(probe) >= min_repeats


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines)
    return stripped


def check_jsonl(text: str) -> dict[str, Any]:
    cleaned = strip_code_fences(text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return {"valid": False, "total_lines": 0, "bad_lines": 0}
    to_check = lines[:-1] if len(lines) > 1 else lines
    bad = 0
    for ln in to_check:
        try:
            obj = json.loads(ln)
            if not isinstance(obj, dict):
                bad += 1
        except Exception:
            bad += 1
    return {"valid": bad == 0 and len(to_check) > 0, "total_lines": len(lines), "bad_lines": bad}


def check_json_object(text: str) -> dict[str, Any]:
    cleaned = strip_code_fences(text).strip()
    candidate = cleaned
    if not candidate.startswith("{"):
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            candidate = m.group(0)
    try:
        parsed = json.loads(candidate)
        return {"valid": isinstance(parsed, dict)}
    except Exception:
        return {"valid": False}


def audit_stream_result(
    result: ChatStreamResult,
    *,
    check_kind: str = "general",
    expected_needle: str | None = None,
    expect_reasoning: bool = False,
    expect_cache_hit: bool | None = None,
    expect_cold_prefill: bool = False,
    expected_hit_ratio_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Produces a structured, non-destructive audit record for one request."""
    flags: list[str] = []
    if result.error:
        flags.append("request_error")
    if result.http_status != 200:
        flags.append(f"http_{result.http_status}")

    metrics = result.ninfer_metrics or {}
    tokens = metrics.get("tokens") or {}
    sched = metrics.get("scheduling") or {}
    prompt_toks = int(tokens.get("prompt", 0))
    cached_toks = int(tokens.get("cached_prompt", 0))
    computed_toks = int(tokens.get("computed_prefill", 0))
    completion_toks = int(tokens.get("completion", 0))
    reasoning_toks = int(tokens.get("reasoning", 0))
    preemptions = int(sched.get("preemptions", 0))

    token_conservation_ok = True
    if metrics:
        if preemptions == 0:
            if prompt_toks != cached_toks + computed_toks:
                token_conservation_ok = False
                flags.append("token_conservation_mismatch")
        elif cached_toks + computed_toks < prompt_toks:
            token_conservation_ok = False
            flags.append("token_conservation_mismatch")
        if completion_toks <= 0:
            flags.append("zero_completion_tokens")
    else:
        flags.append("missing_ninfer_metrics")

    if expect_cold_prefill and cached_toks > 0:
        flags.append("unexpected_cache_hit")
    if expect_cache_hit is True and cached_toks <= 0:
        flags.append("expected_cache_hit_missed")
    if expect_reasoning and reasoning_toks <= 0:
        flags.append("zero_reasoning_tokens")

    detail: dict[str, Any] = {}
    if expected_hit_ratio_range is not None and prompt_toks > 0:
        lo_hit, hi_hit = expected_hit_ratio_range
        actual_hit = cached_toks / prompt_toks
        detail["prefix_hit_ratio"] = round(actual_hit, 4)
        detail["expected_hit_ratio_range"] = [lo_hit, hi_hit]
        if actual_hit < lo_hit or actual_hit > hi_hit:
            flags.append("hit_ratio_mismatch")

    full_text = (result.reasoning or "") + "\n" + (result.content or "")
    rep_content = detect_repetitive_suffix(result.content or "")
    rep_reasoning = detect_repetitive_suffix(result.reasoning or "")
    if rep_content or rep_reasoning:
        flags.append("repetitive_suffix")

    if check_kind == "jsonl":
        jinfo = check_jsonl(result.content)
        detail["jsonl"] = jinfo
        if not jinfo["valid"]:
            flags.append("invalid_jsonl")
    elif check_kind == "json_object":
        jinfo = check_json_object(result.content)
        detail["json_object"] = jinfo
        if not jinfo["valid"]:
            flags.append("invalid_json")
    elif check_kind == "tool_or_text":
        if not result.content.strip() and not result.tool_calls:
            flags.append("empty_output")
        for tc in result.tool_calls:
            args_str = (tc.get("function") or {}).get("arguments", "")
            if args_str:
                try:
                    json.loads(args_str)
                except Exception:
                    flags.append("invalid_tool_call_json")
    elif check_kind == "config_transcode":
        content = result.content or ""
        if not content.strip():
            flags.append("empty_output")
        elif "[workers.worker-" not in content or "kv_quant" not in content:
            flags.append("missing_expected_transform")
        lower = content.lower()
        if any(
            marker in lower
            for marker in ("rest unchanged", "omitted for brevity", "remaining entries", "... and so on")
        ):
            flags.append("abbreviated_output")

    if expected_needle is not None:
        hit = expected_needle in full_text
        detail["needle_hit"] = hit
        if not hit:
            flags.append("needle_missed")

    return {
        "ok": len(flags) == 0,
        "flags": flags,
        "finish_reason": result.finish_reason,
        "token_conservation_ok": token_conservation_ok,
        "repetitive_suffix": rep_content or rep_reasoning,
        "detail": detail,
    }
