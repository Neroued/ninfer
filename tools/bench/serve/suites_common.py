"""Shared statistical helpers, record normalization, quality aggregation, and anomaly collection."""

from __future__ import annotations

import math
import statistics
import sys
from typing import Any

from .http_client import ChatStreamResult
from .quality import audit_stream_result
from .server import stage_engines
from .workloads import build_chat_template_kwargs


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _stddev(values: list[float]) -> float | None:
    """Sample standard deviation requires at least two observations."""
    return statistics.stdev(values) if len(values) >= 2 else None


def _display(value: float | None, fmt: str = ".1f") -> str:
    return format(value, fmt) if value is not None else "-"


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _log(msg: str) -> None:
    print(f"[bench] {msg}", file=sys.stderr, flush=True)


def _topology_dims(boot_info: dict[str, Any], stage: str = "decode") -> tuple[int, int, int]:
    """Sum ranks and replicas in the stage pool. Use its deepest pipeline for warmup."""
    topologies = [engine["topology"] for engine in stage_engines(boot_info, stage)]
    if not topologies:
        raise RuntimeError(f"No {stage}-capable engine in /obs/info")
    return (
        sum(int(t["world_size"]) for t in topologies),
        sum(int(t["dp"]) for t in topologies),
        max(int(t["pp"]) for t in topologies),
    )


def _capacity_limits(boot_info: dict[str, Any], stage: str = "decode") -> tuple[int, int, int]:
    """Per-request context and total KV and batch capacity for this stage."""
    engines = stage_engines(boot_info, stage)
    return (
        min(int(e["model"]["limits"]["max_context_tokens"]) for e in engines),
        sum(int(e["capacity"]["kv_tokens_total_peak"]) for e in engines),
        sum(int(e["model"]["limits"]["max_batch_size_total"]) for e in engines),
    )


def _build_record(
    result: ChatStreamResult,
    *,
    suite: str,
    sample_id: str,
    category: str = "",
    scenario_id: str = "",
    seed: int = 0,
    concurrency: int = 1,
    turn_index: int | None = None,
    check_kind: str = "general",
    expected_needle: str | None = None,
    expect_reasoning: bool = False,
    expect_cache_hit: bool | None = None,
    expect_cold_prefill: bool = False,
    expected_hit_ratio_range: tuple[float, float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    audit = audit_stream_result(
        result,
        check_kind=check_kind,
        expected_needle=expected_needle,
        expect_reasoning=expect_reasoning,
        expect_cache_hit=expect_cache_hit,
        expect_cold_prefill=expect_cold_prefill,
        expected_hit_ratio_range=expected_hit_ratio_range,
    )
    m = result.ninfer_metrics or {}
    usage = result.usage or {}
    prompt_toks = int(m.get("prompt_tokens", usage.get("prompt_tokens", 0)))
    cached_toks = int(m.get("cached_prompt_tokens", 0))
    computed_prefill = int(m.get("computed_prefill_tokens", 0))
    completion_toks = int(m.get("completion_tokens", usage.get("completion_tokens", 0)))
    reasoning_toks = int(m.get("reasoning_tokens", 0))
    committed_decode = int(m.get("committed_decode_tokens", 0))
    # RequestRecord counters are flat. The wire codec groups durations by unit.
    durations = m.get("timings_ms") or {}
    timings = {
        name: float(m.get(f"{name}_ms", durations.get(name, 0.0)))
        for name in ("preprocess", "queue", "pd_transfer", "prefill", "ttft", "decode", "e2e", "tpot")
    }

    def rate(phase: str, tokens: int) -> float:
        ms = timings[phase]
        return float(m.get(f"{phase}_tokens_per_second", tokens * 1000.0 / ms if ms > 0 else 0.0))

    drafted = int(m.get("drafted_tokens", 0))
    accepted = int(m.get("accepted_tokens", 0))
    rec: dict[str, Any] = {
        "suite": suite,
        "sample_id": sample_id,
        "category": category,
        "scenario_id": scenario_id,
        "seed": seed,
        "concurrency": concurrency,
        "turn_index": turn_index,
        "http_status": result.http_status,
        "error": result.error,
        "finish_reason": result.finish_reason,
        "sse_chunks": result.sse_chunks,
        "client_ttft_ms": result.client_ttft_ms,
        "client_e2e_ms": result.client_e2e_ms,
        "chunk_itl_ms_p50": _percentile(result.chunk_itl_ms, 50.0),
        "chunk_itl_ms_p95": _percentile(result.chunk_itl_ms, 95.0),
        "request_id": m.get("request_id"),
        "route_mode": m.get("route_mode"),
        "prefill_instance_id": m.get("prefill_instance_id"),
        "decode_instance_id": m.get("decode_instance_id"),
        "timings_ms": timings,
        "tokens": {
            "prompt": prompt_toks,
            "cached_prompt": cached_toks,
            "computed_prefill": computed_prefill,
            "completion": completion_toks,
            "reasoning": reasoning_toks,
            "committed_decode": committed_decode,
        },
        "rates": {
            "prefill_tokens_per_second": rate("prefill", computed_prefill),
            "decode_tokens_per_second": rate("decode", committed_decode),
        },
        "speculative": {
            "decode_rounds": int(m.get("decode_rounds", 0)),
            "speculative_rounds": int(m.get("speculative_rounds", 0)),
            "drafted_tokens": drafted,
            "accepted_tokens": accepted,
            "fallback_steps": int(m.get("fallback_steps", 0)),
            "acceptance_rate": float(m["acceptance_rate"]) if drafted else None,
            "tokens_per_round": float(m.get("tokens_per_round", 0.0)),
        },
        "scheduling": {
            "preemptions": int(m.get("preemptions", 0)),
            "host_restores": int(m.get("host_restores", 0)),
        },
        "tool_call_count": len(result.tool_calls),
        "output_chars": len(result.content),
        "reasoning_chars": len(result.reasoning),
        "audit": audit,
    }
    return rec, list(result.chunk_itl_ms)


def _apply_thinking_budget(
    payload: dict[str, Any], thinking_budget: int | None, max_tokens: int
) -> None:
    """Attach bounded thinking_budget when requested, keeping enable_thinking compatible."""
    if thinking_budget is None or int(thinking_budget) <= 0:
        return
    cap = (max_tokens - 16) if max_tokens > 16 else max(1, max_tokens // 2)
    eff = max(1, min(int(thinking_budget), cap))
    payload["thinking_budget"] = eff
    payload["chat_template_kwargs"] = build_chat_template_kwargs(True)


def _summarize_records_group(recs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in recs if r["http_status"] == 200 and not r["error"]]
    tot_prompt = sum(r["tokens"]["prompt"] for r in valid)
    tot_cached = sum(r["tokens"]["cached_prompt"] for r in valid)
    tot_comp = sum(r["tokens"]["completion"] for r in valid)
    tot_reas = sum(r["tokens"]["reasoning"] for r in valid)
    pf_rates = [r["rates"]["prefill_tokens_per_second"] for r in valid if r["rates"]["prefill_tokens_per_second"] > 0]
    dec_rates = [r["rates"]["decode_tokens_per_second"] for r in valid if r["rates"]["decode_tokens_per_second"] > 0]
    s_ttft = [r["timings_ms"]["ttft"] for r in valid if r["timings_ms"]["ttft"] > 0]
    c_ttft = [r["client_ttft_ms"] for r in valid if r["client_ttft_ms"] is not None]
    tpots = [r["timings_ms"]["tpot"] for r in valid if r["timings_ms"]["tpot"] > 0]
    prompts = [float(r["tokens"]["prompt"]) for r in valid]
    accs = [
        r["speculative"]["acceptance_rate"]
        for r in valid
        if r["speculative"]["drafted_tokens"] > 0
    ]
    tprs = [
        r["speculative"]["tokens_per_round"]
        for r in valid
        if r["speculative"]["speculative_rounds"] > 0
    ]
    return {
        "requests": len(recs),
        "valid_requests": len(valid),
        "prompt_tokens_mean": _mean(prompts),
        "prefix_cache_hit_rate": (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0,
        "prefill_tokens_per_second_mean": _mean(pf_rates),
        "prefill_tokens_per_second_stddev": _stddev(pf_rates),
        "server_ttft_ms_mean": _mean(s_ttft),
        "server_ttft_ms_stddev": _stddev(s_ttft),
        "client_ttft_ms_mean": _mean(c_ttft),
        "client_ttft_ms_stddev": _stddev(c_ttft),
        "decode_tokens_per_second_mean": _mean(dec_rates),
        "decode_tokens_per_second_stddev": _stddev(dec_rates),
        "tpot_ms_mean": _mean(tpots),
        "speculative_acceptance_rate_mean": _mean(accs),
        "tokens_per_round_mean": _mean(tprs),
        "reasoning_share": (tot_reas / tot_comp) if tot_comp > 0 else 0.0,
    }


def aggregate_quality_outcomes(suites_data: dict[str, Any]) -> dict[str, Any]:
    """Collects non-destructive completion & quality audit totals across workstation and SLA suites."""
    all_recs: list[dict[str, Any]] = []

    for mode_data in (suites_data.get("context") or {}).values():
        for pt in mode_data.get("points") or []:
            all_recs.extend(pt.get("samples") or [])

    agentic = suites_data.get("agentic")
    if isinstance(agentic, dict):
        for cr in agentic.get("concurrency_runs") or []:
            all_recs.extend(cr.get("samples") or [])

    step_data = suites_data.get("step")
    if isinstance(step_data, dict):
        for mode_entry in step_data.values():
            if not isinstance(mode_entry, dict):
                continue
            for cl_run in (mode_entry.get("by_context") or {}).values():
                for w in cl_run.get("waves") or []:
                    all_recs.extend(w.get("samples") or [])

    sat = suites_data.get("saturation")
    if isinstance(sat, dict):
        for w in sat.get("waves") or []:
            all_recs.extend(w.get("samples") or [])

    sla_pf = suites_data.get("sla_prefill")
    if isinstance(sla_pf, dict):
        for pt in sla_pf.get("points") or []:
            all_recs.extend(pt.get("samples") or [])

    sla_dec = suites_data.get("sla_decode")
    if isinstance(sla_dec, dict):
        for w in sla_dec.get("waves") or []:
            all_recs.extend(w.get("samples") or [])

    sla_dr = suites_data.get("sla_drift")
    if isinstance(sla_dr, dict):
        for st in sla_dr.get("stages") or []:
            all_recs.extend(st.get("samples") or [])

    finish_counts: dict[str, int] = {}
    flag_counts: dict[str, int] = {}
    flagged: list[dict[str, Any]] = []
    clean = 0

    for rec in all_recs:
        fr = rec.get("finish_reason") or ("error" if rec.get("error") else "unknown")
        finish_counts[fr] = finish_counts.get(fr, 0) + 1
        audit = rec.get("audit") or {}
        flags = list(audit.get("flags") or [])
        if not flags:
            clean += 1
        else:
            for fl in flags:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1
            flagged.append(
                {
                    "suite": rec.get("suite"),
                    "sample_id": rec.get("sample_id"),
                    "finish_reason": fr,
                    "prompt_tokens": (rec.get("tokens") or {}).get("prompt", 0),
                    "completion_tokens": (rec.get("tokens") or {}).get("completion", 0),
                    "flags": flags,
                    "error": rec.get("error"),
                }
            )

    return {
        "total_requests": len(all_recs),
        "clean_requests": clean,
        "flagged_requests": len(flagged),
        "finish_reasons": finish_counts,
        "flag_counts": flag_counts,
        "flagged_samples": flagged,
    }


def _missing_batch_bucket(wave: dict[str, Any]) -> bool:
    # Independent engines have no shared global batch bucket.
    steps = (wave.get("stats_delta") or {}).get("steps") or {}
    return (
        wave.get("status") == "ok"
        and (wave.get("summary") or {}).get("bucket_match_kind") == "missing"
        and steps.get("decode_engine_count", 1) <= 1
    )


def collect_anomalies(*, manifest: dict[str, Any], suites_data: dict[str, Any]) -> list[dict[str, str]]:
    """Surfaces structural benchmark anomalies (adaptive K, hit mismatch, missing buckets, throttling)."""
    anomalies: list[dict[str, str]] = []

    gpu_tel = manifest.get("gpu_telemetry") or {}
    if isinstance(gpu_tel, dict) and gpu_tel.get("clock_throttle_warning"):
        sm = gpu_tel.get("sm_clock_mhz") or {}
        anomalies.append(
            {
                "code": "CLOCK_THROTTLE_DETECTED",
                "scope": "hardware",
                "detail": f"Loaded SM clock dropped >15%: min={sm.get('min')} vs max={sm.get('max')} MHz",
            }
        )

    for grp, vc in (manifest.get("vram_checks") or {}).items():
        if isinstance(vc, dict) and vc.get("low_vram_headroom"):
            anomalies.append(
                {
                    "code": "LOW_VRAM_HEADROOM",
                    "scope": f"server:{grp}",
                    "detail": f"Post-boot free VRAM {vc.get('device_free_post_boot_mib')} MiB (<512 MiB guard overridden)",
                }
            )

    step_data = suites_data.get("step") or {}
    spec_step = step_data.get("spec")
    if isinstance(spec_step, dict):
        if spec_step.get("adaptive_warning"):
            anomalies.append(
                {
                    "code": "ADAPTIVE_ENABLED_IN_STEP_RULER",
                    "scope": "step[spec]",
                    "detail": "Server reported model.speculative.adaptive=true during fixed-K step ruler; "
                    "pass --spec-adaptive 0 for uncontaminated verify+draft step timing.",
                }
            )
        for cl_key, cl_run in (spec_step.get("by_context") or {}).items():
            for w in cl_run.get("waves") or []:
                s = w.get("summary") or {}
                if _missing_batch_bucket(w):
                    anomalies.append(
                        {
                            "code": "BATCH_BUCKET_MISSING",
                            "scope": f"step[spec]@{cl_key}/B={w.get('concurrency')}",
                            "detail": "No matching /obs/snapshot decode_by_batch bucket for requested concurrency.",
                        }
                    )
                if w.get("status") == "ok" and int(s.get("preemptions") or 0) > 0:
                    anomalies.append(
                        {
                            "code": "PREEMPTIONS_DETECTED",
                            "scope": f"step[spec]@{cl_key}/B={w.get('concurrency')}",
                            "detail": f"preemptions={s.get('preemptions')}",
                        }
                    )

    sat = suites_data.get("saturation") or {}
    if isinstance(sat, dict):
        for w in sat.get("waves") or []:
            s = w.get("summary") or {}
            if w.get("status") == "ok" and int(s.get("early_stop_count") or 0) > 0:
                anomalies.append(
                    {
                        "code": "EARLY_STOP_DETECTED",
                        "scope": f"saturation/B={w.get('concurrency')}",
                        "detail": f"early_stops={s.get('early_stop_count')}/{w.get('concurrency')}",
                    }
                )

    sla_pf = suites_data.get("sla_prefill") or {}
    if isinstance(sla_pf, dict):
        for pt in sla_pf.get("points") or []:
            s = pt.get("summary") or {}
            if pt.get("status") == "ok" and s.get("hit_ratio_ok") is False:
                anomalies.append(
                    {
                        "code": "HIT_RATIO_MISMATCH",
                        "scope": f"sla_prefill/ISL={pt.get('target_isl')}/hit={pt.get('target_hit_ratio')}/C={pt.get('concurrency')}",
                        "detail": f"Measured prefix hit {s.get('actual_prefix_hit_rate', 0.0)*100:.2f}% "
                        f"outside target {pt.get('target_hit_ratio', 0.0)*100:.1f}% tolerance.",
                    }
                )

    sla_dec = suites_data.get("sla_decode") or {}
    if isinstance(sla_dec, dict):
        if sla_dec.get("adaptive_warning"):
            anomalies.append(
                {
                    "code": "ADAPTIVE_ENABLED_IN_SLA_DECODE",
                    "scope": "sla_decode",
                    "detail": "Server reported model.speculative.adaptive=true during fixed-K SLA decode.",
                }
            )
        for w in sla_dec.get("waves") or []:
            s = w.get("summary") or {}
            if _missing_batch_bucket(w):
                anomalies.append(
                    {
                        "code": "BATCH_BUCKET_MISSING",
                        "scope": f"sla_decode/CC={w.get('concurrency')}",
                        "detail": "No matching global decode_by_batch[CC] bucket in /obs/snapshot.",
                    }
                )
            if w.get("status") == "ok" and int(s.get("preemptions") or 0) > 0:
                anomalies.append(
                    {
                        "code": "PREEMPTIONS_DETECTED",
                        "scope": f"sla_decode/CC={w.get('concurrency')}",
                        "detail": f"preemptions={s.get('preemptions')}",
                    }
                )

    return anomalies
