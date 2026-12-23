"""Execution orchestrators for the four orthogonal v2 serving benchmark suites."""

from __future__ import annotations

import asyncio
import math
import random
import statistics
import sys
import time
from typing import Any

from .http_client import AsyncHttpClient, ChatStreamResult
from .quality import audit_stream_result
from .server import compute_stats_delta, wait_server_drained
from .workloads import (
    DEFAULT_NEEDLE_VALUE,
    ContextPromptCalibrator,
    build_chat_template_kwargs,
    build_context_pad,
    build_sampling_params,
    build_saturation_transcode_messages,
    count_input_tokens,
    load_agentic_fixtures,
    load_config_transcode_jsonl,
)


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


def _capacity_limits(boot_info: dict[str, Any]) -> tuple[int, int, int]:
    model = boot_info.get("model") or {}
    mem = boot_info.get("memory") or {}
    max_ctx = int(model.get("max_context_tokens") or 0)
    kv_peak = int(mem.get("kv_capacity_tokens_peak") or 0)
    max_batch = int(model.get("max_batch_size") or 0)
    return max_ctx, kv_peak, max_batch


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
) -> tuple[dict[str, Any], list[float]]:
    audit = audit_stream_result(
        result,
        check_kind=check_kind,
        expected_needle=expected_needle,
        expect_reasoning=expect_reasoning,
        expect_cache_hit=expect_cache_hit,
        expect_cold_prefill=expect_cold_prefill,
    )
    m = result.ninfer_metrics or {}
    timings = m.get("timings_ms") or {}
    tokens = m.get("tokens") or {}
    rates = m.get("rates") or {}
    spec = m.get("speculative") or {}
    sched = m.get("scheduling") or {}
    usage = result.usage or {}

    prompt_toks = int(tokens.get("prompt", usage.get("prompt_tokens", 0)))
    cached_toks = int(tokens.get("cached_prompt", 0))
    computed_prefill = int(tokens.get("computed_prefill", max(0, prompt_toks - cached_toks)))
    completion_toks = int(tokens.get("completion", usage.get("completion_tokens", 0)))
    reasoning_toks = int(tokens.get("reasoning", 0))
    committed_decode = int(tokens.get("committed_decode", max(0, completion_toks - 1)))

    prefill_ms = float(timings.get("prefill", 0.0))
    decode_ms = float(timings.get("decode", 0.0))
    prefill_tokens_per_second = float(
        rates.get(
            "prefill_tokens_per_second",
            (computed_prefill * 1000.0 / prefill_ms) if prefill_ms > 0.0 else 0.0,
        )
    )
    decode_tokens_per_second = float(
        rates.get(
            "decode_tokens_per_second",
            (committed_decode * 1000.0 / decode_ms) if decode_ms > 0.0 else 0.0,
        )
    )

    drafted = int(spec.get("drafted_tokens", 0))
    accepted = int(spec.get("accepted_tokens", 0))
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
        "timings_ms": {
            "preprocess": float(timings.get("preprocess", 0.0)),
            "queue": float(timings.get("queue", 0.0)),
            "pd_transfer": float(timings.get("pd_transfer", 0.0)),
            "prefill": prefill_ms,
            "ttft": float(timings.get("ttft", 0.0)),
            "decode": decode_ms,
            "e2e": float(timings.get("e2e", 0.0)),
            "tpot": float(timings.get("tpot", 0.0)),
        },
        "tokens": {
            "prompt": prompt_toks,
            "cached_prompt": cached_toks,
            "computed_prefill": computed_prefill,
            "completion": completion_toks,
            "reasoning": reasoning_toks,
            "committed_decode": committed_decode,
        },
        "rates": {
            "prefill_tokens_per_second": prefill_tokens_per_second,
            "decode_tokens_per_second": decode_tokens_per_second,
        },
        "speculative": {
            "decode_rounds": int(spec.get("decode_rounds", 0)),
            "speculative_rounds": int(spec.get("speculative_rounds", 0)),
            "drafted_tokens": drafted,
            "accepted_tokens": accepted,
            "fallback_steps": int(spec.get("fallback_steps", 0)),
            "acceptance_rate": accepted / drafted if drafted else None,
            "tokens_per_round": float(spec.get("tokens_per_round", 1.0)),
        },
        "scheduling": {
            "preemptions": int(sched.get("preemptions", 0)),
            "host_restores": int(sched.get("host_restores", 0)),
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


async def run_context_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    mode_label: str,
    context_lengths: list[int],
    seeds: list[int],
    max_tokens: int,
    sampling_mode: str,
    thinking_budget: int | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Suite A: Long-context sweep (`none` ignore_eos=true, or Spec ignore_eos=false + needle)."""
    max_ctx, kv_peak, _ = _capacity_limits(boot_info)
    positive_caps = [c for c in (max_ctx, kv_peak) if c > 0]
    effective_cap = min(positive_caps) if positive_caps else 0

    calibrator = ContextPromptCalibrator(client, model_id)
    is_spec = mode_label == "spec"
    points: list[dict[str, Any]] = []

    for target_len in context_lengths:
        if effective_cap > 0 and target_len + max_tokens + 64 > effective_cap:
            reason = f"target+decode ({target_len + max_tokens}) > capacity ({effective_cap})"
            _log(f"context[{mode_label}] {target_len}: skipped_capacity ({reason})")
            points.append(
                {
                    "target_tokens": target_len,
                    "status": "skipped_capacity",
                    "reason": reason,
                    "samples": [],
                }
            )
            continue

        _log(f"context[{mode_label}] {target_len} tokens × {len(seeds)} seed(s)...")
        stats_before = await wait_server_drained(client)
        samples: list[dict[str, Any]] = []
        cal_method = "unknown"

        for seed in seeds:
            nonce = f"{run_id}-ctx-{mode_label}-{target_len}-s{seed}"
            msgs, cal_toks, cal_method = await calibrator.build_calibrated_messages(
                target_tokens=target_len,
                seed=seed,
                nonce=nonce,
                with_needle_instruction=is_spec,
            )
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": msgs,
                "max_tokens": max_tokens,
                "ignore_eos": (not is_spec),
                "chat_template_kwargs": build_chat_template_kwargs(False),
                **build_sampling_params(sampling_mode, seed=seed),
            }
            _apply_thinking_budget(payload, thinking_budget, max_tokens)
            res = await client.stream_chat_completion(payload, timeout_s=timeout_s)
            rec, _ = _build_record(
                res,
                suite=f"context_{mode_label}",
                sample_id=f"ctx_{mode_label}_{target_len}_s{seed}",
                category="long_context",
                scenario_id=f"ctx_{target_len}",
                seed=seed,
                concurrency=1,
                check_kind="general",
                expected_needle=DEFAULT_NEEDLE_VALUE if is_spec else None,
                expect_cold_prefill=True,
            )
            rec["calibrated_input_tokens"] = cal_toks
            samples.append(rec)

        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        valid = [s for s in samples if s["http_status"] == 200 and not s["error"]]
        pf_rates = [s["rates"]["prefill_tokens_per_second"] for s in valid if s["rates"]["prefill_tokens_per_second"] > 0]
        dec_rates = [s["rates"]["decode_tokens_per_second"] for s in valid if s["rates"]["decode_tokens_per_second"] > 0]
        s_ttft = [s["timings_ms"]["ttft"] for s in valid if s["timings_ms"]["ttft"] > 0]
        c_ttft = [s["client_ttft_ms"] for s in valid if s["client_ttft_ms"] is not None]
        tpots = [s["timings_ms"]["tpot"] for s in valid if s["timings_ms"]["tpot"] > 0]
        prompts = [float(s["tokens"]["prompt"]) for s in valid]
        accs = [
            s["speculative"]["acceptance_rate"]
            for s in valid
            if s["speculative"]["drafted_tokens"] > 0
        ]
        tprs = [
            s["speculative"]["tokens_per_round"]
            for s in valid
            if s["speculative"]["speculative_rounds"] > 0
        ]
        needle_hits = sum(1 for s in valid if s["audit"].get("detail", {}).get("needle_hit") is True)
        all_cold = all(s["tokens"]["cached_prompt"] == 0 for s in valid) if valid else False

        summary = {
            "samples": len(samples),
            "valid_samples": len(valid),
            "calibration_method": cal_method,
            "prompt_tokens_mean": _mean(prompts),
            "prefill_tokens_per_second_mean": _mean(pf_rates),
            "prefill_tokens_per_second_stddev": _stddev(pf_rates),
            "server_ttft_ms_mean": _mean(s_ttft),
            "server_ttft_ms_stddev": _stddev(s_ttft),
            "client_ttft_ms_mean": _mean(c_ttft),
            "client_ttft_ms_stddev": _stddev(c_ttft),
            "decode_tokens_per_second_mean": _mean(dec_rates),
            "decode_tokens_per_second_stddev": _stddev(dec_rates),
            "tpot_ms_mean": _mean(tpots),
            "tpot_ms_p50": _percentile(tpots, 50.0),
            "tpot_ms_p95": _percentile(tpots, 95.0),
            "speculative_acceptance_rate_mean": _mean(accs),
            "tokens_per_round_mean": _mean(tprs),
            "needle_hits": needle_hits,
            "all_cold_prefill": all_cold,
        }
        points.append(
            {
                "target_tokens": target_len,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": samples,
            }
        )
        _log(
            f"context[{mode_label}] {target_len}: prefill={_display(summary['prefill_tokens_per_second_mean'])} tok/s, "
            f"decode={_display(summary['decode_tokens_per_second_mean'])} tok/s, ttft={_display(summary['server_ttft_ms_mean'])} ms"
        )

    return {
        "mode": mode_label,
        "max_tokens": max_tokens,
        "ignore_eos": (not is_spec),
        "points": points,
    }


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


async def run_agentic_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    profile: str,
    seeds: list[int],
    concurrencies: list[int],
    sampling_mode: str,
    reasoning_max_tokens: int | None = None,
    thinking_budget: int | None = None,
    tool_think_delay_ms: int = 0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Suite B: Modern Agentic closed-loop benchmark across 4 categories & concurrency levels."""
    fixtures = load_agentic_fixtures()
    all_scenarios = fixtures["scenarios"]
    scenarios = (
        [sc for sc in all_scenarios if sc.get("dev_representative")]
        if profile == "dev"
        else list(all_scenarios)
    )
    # External routers may not publish a BootReport. Preserve an unknown cache policy.
    prefix_cache = (boot_info.get("model") or {}).get("prefix_cache")
    _, _, max_batch = _capacity_limits(boot_info)

    # Fixed shuffle order across all concurrency points for fair comparison.
    base_units: list[tuple[dict[str, Any], int]] = []
    for seed in seeds:
        for sc in scenarios:
            base_units.append((sc, seed))
    random.Random(20261214).shuffle(base_units)

    concurrency_runs: list[dict[str, Any]] = []
    c1_records: list[dict[str, Any]] = []

    for conc in concurrencies:
        if max_batch > 0 and conc > max_batch:
            _log(f"agentic C={conc}: skipped_capacity (exceeds max_batch={max_batch})")
            concurrency_runs.append(
                {
                    "concurrency": conc,
                    "status": "skipped_capacity",
                    "reason": f"C={conc} > max_batch={max_batch}",
                    "samples": [],
                }
            )
            continue

        _log(f"agentic C={conc} ({len(base_units)} work units)...")
        stats_before = await wait_server_drained(client)

        queue: asyncio.Queue[tuple[int, dict[str, Any], int]] = asyncio.Queue()
        for idx, (sc, seed) in enumerate(base_units):
            queue.put_nowait((idx, sc, seed))

        wave_records: list[dict[str, Any]] = []
        wave_itls: list[float] = []
        rec_lock = asyncio.Lock()

        async def _execute_unit(unit_idx: int, sc: dict[str, Any], seed: int) -> None:
            sc_id = sc["id"]
            cat = sc["category"]
            thinking = bool(sc.get("thinking", False))
            check_kind = sc.get("check_kind", "general")
            tools = fixtures.get(sc["tools_ref"]) if sc.get("tools_ref") else None
            session_tag = f"Session-ID: {run_id}-{sc_id}-u{unit_idx}-s{seed}-C{conc}\n"

            if sc["kind"] == "single_turn":
                max_tok = int(
                    sc["max_tokens_dev"] if profile == "dev" else sc["max_tokens_release"]
                )
                if thinking and reasoning_max_tokens is not None:
                    max_tok = int(reasoning_max_tokens)
                pad_blocks = int(sc.get("context_pad_blocks", 0))
                pad = build_context_pad(pad_blocks, seed, label=sc_id)
                user_text = session_tag + sc["prompt"]
                if pad:
                    user_text += "\n\n" + pad
                payload: dict[str, Any] = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": user_text}],
                    "max_tokens": max_tok,
                    "ignore_eos": False,
                    "chat_template_kwargs": build_chat_template_kwargs(thinking),
                    **build_sampling_params(sampling_mode, seed=seed),
                }
                _apply_thinking_budget(payload, thinking_budget, max_tok)
                res = await client.stream_chat_completion(payload, timeout_s=timeout_s)
                rec, itls = _build_record(
                    res,
                    suite="agentic",
                    sample_id=f"{sc_id}_C{conc}_s{seed}",
                    category=cat,
                    scenario_id=sc_id,
                    seed=seed,
                    concurrency=conc,
                    turn_index=1,
                    check_kind=check_kind,
                    expect_reasoning=thinking,
                    expect_cold_prefill=(prefix_cache is False),
                )
                async with rec_lock:
                    wave_records.append(rec)
                    wave_itls.extend(itls)
                return

            # Multi-turn closed-loop session.
            # Put Session-ID at the start of the system prompt (block 0) so separate
            # sessions and concurrency sweeps never alias prefix cache while Turns 1..4
            # within the same session share the full growing prefix.
            messages: list[dict[str, Any]] = []
            if sc.get("system"):
                messages.append({"role": "system", "content": session_tag + sc["system"]})

            turns = sc["turns"]
            for t_idx, turn in enumerate(turns):
                max_tok = int(
                    turn["max_tokens_dev"] if profile == "dev" else turn["max_tokens_release"]
                )
                pad_blocks = int(turn.get("context_pad_blocks", 0))
                pad = build_context_pad(pad_blocks, seed + t_idx, label=f"{sc_id}_t{t_idx + 1}")
                turn_text = turn["prompt"] + (("\n\n" + pad) if pad else "")

                if t_idx == 0:
                    first_user = turn_text if sc.get("system") else (session_tag + turn_text)
                    messages.append({"role": "user", "content": first_user})

                payload = {
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": max_tok,
                    "ignore_eos": False,
                    "chat_template_kwargs": build_chat_template_kwargs(thinking),
                    **build_sampling_params(sampling_mode, seed=seed + t_idx),
                }
                _apply_thinking_budget(payload, thinking_budget, max_tok)
                if tools:
                    payload["tools"] = tools
                    payload["tool_choice"] = "auto"

                res = await client.stream_chat_completion(payload, timeout_s=timeout_s)
                rec, itls = _build_record(
                    res,
                    suite="agentic",
                    sample_id=f"{sc_id}_C{conc}_s{seed}_t{t_idx + 1}",
                    category=cat,
                    scenario_id=sc_id,
                    seed=seed,
                    concurrency=conc,
                    turn_index=t_idx + 1,
                    check_kind=check_kind,
                    expect_reasoning=thinking,
                    expect_cache_hit=(True if (t_idx > 0 and prefix_cache) else None),
                    expect_cold_prefill=(t_idx == 0 and prefix_cache is False),
                )
                async with rec_lock:
                    wave_records.append(rec)
                    wave_itls.extend(itls)

                if res.http_status != 200 or res.error or t_idx + 1 >= len(turns):
                    break

                if tool_think_delay_ms > 0:
                    await asyncio.sleep(tool_think_delay_ms / 1000.0)

                next_turn = turns[t_idx + 1]
                next_pad = build_context_pad(
                    int(next_turn.get("context_pad_blocks", 0)),
                    seed + t_idx + 1,
                    label=f"{sc_id}_t{t_idx + 2}",
                )
                next_text = next_turn["prompt"] + (("\n\n" + next_pad) if next_pad else "")
                is_final_turn = (t_idx + 1) == (len(turns) - 1)

                if res.tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": res.content or "",
                            "tool_calls": res.tool_calls,
                        }
                    )
                    for tc_i, tc in enumerate(res.tool_calls):
                        tc_id = tc.get("id") or f"call_{t_idx}_{tc_i}"
                        fn_name = (tc.get("function") or {}).get("name") or "tool"
                        if is_final_turn:
                            tool_body = '{"status":"ok","note":"Diagnostic step completed."}'
                        elif tc_i == 0:
                            tool_body = next_text
                        else:
                            tool_body = '{"status":"ok","note":"Merged into primary tool response."}'
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name,
                                "content": tool_body,
                            }
                        )
                    if is_final_turn:
                        messages.append({"role": "user", "content": next_text})
                else:
                    messages.append(
                        {"role": "assistant", "content": res.content or "(acknowledged)"}
                    )
                    messages.append({"role": "user", "content": next_text})

        async def _worker() -> None:
            while True:
                try:
                    u_idx, sc, seed = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await _execute_unit(u_idx, sc, seed)
                finally:
                    queue.task_done()

        t_start_ns = time.perf_counter_ns()
        workers = [asyncio.create_task(_worker()) for _ in range(conc)]
        await asyncio.gather(*workers)
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)

        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        valid = [r for r in wave_records if r["http_status"] == 200 and not r["error"]]
        tot_prompt = sum(r["tokens"]["prompt"] for r in valid)
        tot_cached = sum(r["tokens"]["cached_prompt"] for r in valid)
        tot_committed = sum(r["tokens"]["committed_decode"] for r in valid)
        tot_drafted = sum(r["speculative"]["drafted_tokens"] for r in valid)
        tot_accepted = sum(r["speculative"]["accepted_tokens"] for r in valid)
        tot_spec_rounds = sum(r["speculative"]["speculative_rounds"] for r in valid)
        c_ttfts = [r["client_ttft_ms"] for r in valid if r["client_ttft_ms"] is not None]
        s_ttfts = [r["timings_ms"]["ttft"] for r in valid if r["timings_ms"]["ttft"] > 0]
        tpots = [r["timings_ms"]["tpot"] for r in valid if r["timings_ms"]["tpot"] > 0]

        summary = {
            "requests": len(wave_records),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "aggregate_decode_tokens_per_second": tot_committed / makespan_s if valid else None,
            "requests_per_second": len(valid) / makespan_s,
            "committed_decode_tokens": tot_committed,
            "client_ttft_ms_p50": _percentile(c_ttfts, 50.0),
            "client_ttft_ms_p95": _percentile(c_ttfts, 95.0),
            "client_ttft_ms_p99": _percentile(c_ttfts, 99.0),
            "server_ttft_ms_p50": _percentile(s_ttfts, 50.0),
            "server_ttft_ms_p95": _percentile(s_ttfts, 95.0),
            "server_ttft_ms_p99": _percentile(s_ttfts, 99.0),
            "chunk_itl_ms_p50": _percentile(wave_itls, 50.0),
            "chunk_itl_ms_p95": _percentile(wave_itls, 95.0),
            "chunk_itl_ms_p99": _percentile(wave_itls, 99.0),
            "tpot_ms_mean": _mean(tpots),
            "tpot_ms_p50": _percentile(tpots, 50.0),
            "tpot_ms_p95": _percentile(tpots, 95.0),
            "prefix_cache_hit_rate": (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0,
            "wave_speculative_acceptance_rate": (tot_accepted / tot_drafted) if tot_drafted > 0 else None,
            "tokens_per_round": (1.0 + tot_accepted / tot_spec_rounds) if tot_spec_rounds > 0 else None,
            "peak_kv_utilization": stats_delta.get("peak_kv_utilization", 0.0),
            "preemptions": stats_delta["totals"]["preemptions"],
        }
        concurrency_runs.append(
            {
                "concurrency": conc,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": wave_records,
            }
        )
        if conc == 1:
            c1_records = wave_records
        _log(
            f"agentic C={conc}: makespan={makespan_s:.2f}s, agg_decode={_display(summary['aggregate_decode_tokens_per_second'])} tok/s, "
            f"ttft_p50={_display(summary['client_ttft_ms_p50'])}ms, hit={summary['prefix_cache_hit_rate']*100:.1f}%, "
            f"acc={_display(summary['wave_speculative_acceptance_rate'], '.1%')}"
        )

    # C=1 category breakdown and multi-turn cache split.
    cat_order = ("multi_turn_agent", "code_generation", "deep_reasoning", "structured_output")
    c1_by_category: dict[str, Any] = {}
    for cat in cat_order:
        cat_recs = [r for r in c1_records if r["category"] == cat]
        if cat_recs:
            c1_by_category[cat] = _summarize_records_group(cat_recs)

    mt_recs = [r for r in c1_records if r["category"] == "multi_turn_agent" and r["http_status"] == 200 and not r["error"]]
    t1 = [r for r in mt_recs if r.get("turn_index") == 1]
    tf = [r for r in mt_recs if (r.get("turn_index") or 0) >= 2]

    def _mt_group(grp: list[dict[str, Any]]) -> tuple[int, float | None, float | None, float, float | None, float | None]:
        tp = sum(r["tokens"]["prompt"] for r in grp)
        tc = sum(r["tokens"]["cached_prompt"] for r in grp)
        return (
            len(grp),
            _mean([float(r["tokens"]["prompt"]) for r in grp]),
            _mean([float(r["tokens"]["cached_prompt"]) for r in grp]),
            (tc / tp) if tp > 0 else 0.0,
            _mean([r["timings_ms"]["ttft"] for r in grp if r["timings_ms"]["ttft"] > 0]),
            _mean([r["client_ttft_ms"] for r in grp if r["client_ttft_ms"] is not None]),
        )

    t1_n, t1_p, t1_c, t1_h, t1_st, t1_ct = _mt_group(t1)
    tf_n, tf_p, tf_c, tf_h, tf_st, tf_ct = _mt_group(tf)
    c1_multiturn_cache = {
        "turn1_requests": t1_n,
        "turn1_prompt_mean": t1_p,
        "turn1_cached_mean": t1_c,
        "turn1_hit_rate": t1_h,
        "turn1_server_ttft_ms_mean": t1_st,
        "turn1_client_ttft_ms_mean": t1_ct,
        "followup_requests": tf_n,
        "followup_prompt_mean": tf_p,
        "followup_cached_mean": tf_c,
        "followup_hit_rate": tf_h,
        "followup_server_ttft_ms_mean": tf_st,
        "followup_client_ttft_ms_mean": tf_ct,
    }

    return {
        "profile": profile,
        "prefix_cache": prefix_cache,
        "c1_by_category": c1_by_category,
        "c1_multiturn_cache": c1_multiturn_cache,
        "concurrency_runs": concurrency_runs,
    }


async def run_batch_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    batch_sizes: list[int],
    prompt_tokens_target: int = 2048,
    decode_tokens: int = 256,
    sampling_mode: str = "common",
    thinking_budget: int | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Suite C: Simultaneous batch-scaling waves with exact /stats steady deltas."""
    mode = (boot_info.get("model") or {}).get("speculative_mode", "unknown")
    max_ctx, kv_peak, max_batch = _capacity_limits(boot_info)
    calibrator = ContextPromptCalibrator(client, model_id)
    waves: list[dict[str, Any]] = []

    for b in batch_sizes:
        if max_batch > 0 and b > max_batch:
            waves.append(
                {
                    "concurrency": b,
                    "status": "skipped_capacity",
                    "reason": f"B={b} > max_batch={max_batch}",
                    "samples": [],
                }
            )
            continue
        est_kv_need = b * (prompt_tokens_target + decode_tokens + 64)
        if kv_peak > 0 and est_kv_need > kv_peak:
            waves.append(
                {
                    "concurrency": b,
                    "status": "skipped_capacity",
                    "reason": f"B*(prompt+decode) ({est_kv_need}) > kv_capacity ({kv_peak})",
                    "samples": [],
                }
            )
            continue
        if max_ctx > 0 and (prompt_tokens_target + decode_tokens + 64) > max_ctx:
            waves.append(
                {
                    "concurrency": b,
                    "status": "skipped_capacity",
                    "reason": f"prompt+decode > max_context ({max_ctx})",
                    "samples": [],
                }
            )
            continue

        _log(f"batch[{mode}] B={b} (prompt={prompt_tokens_target}, decode={decode_tokens})...")
        lane_payloads: list[dict[str, Any]] = []
        for lane in range(b):
            nonce = f"{run_id}-batch-B{b}-lane{lane}"
            msgs, _, _ = await calibrator.build_calibrated_messages(
                target_tokens=prompt_tokens_target,
                seed=1001 + lane,
                nonce=nonce,
                with_needle_instruction=False,
            )
            p_lane: dict[str, Any] = {
                "model": model_id,
                "messages": msgs,
                "max_tokens": decode_tokens,
                "ignore_eos": True,
                "chat_template_kwargs": build_chat_template_kwargs(False),
                **build_sampling_params(sampling_mode, seed=1001 + lane),
            }
            _apply_thinking_budget(p_lane, thinking_budget, decode_tokens)
            lane_payloads.append(p_lane)

        stats_before = await wait_server_drained(client)
        t_start_ns = time.perf_counter_ns()
        results = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in lane_payloads)
        )
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        samples: list[dict[str, Any]] = []
        for lane, res in enumerate(results):
            rec, _ = _build_record(
                res,
                suite="batch",
                sample_id=f"batch_B{b}_lane{lane}",
                category="batch_scaling",
                scenario_id=f"batch_B{b}",
                seed=1001 + lane,
                concurrency=b,
                expect_cold_prefill=True,
            )
            samples.append(rec)

        valid = [r for r in samples if r["http_status"] == 200 and not r["error"]]
        tot_committed = sum(r["tokens"]["committed_decode"] for r in valid)
        b_bucket = stats_delta["steps"]["decode_by_batch"].get(str(b)) or {}
        summary = {
            "requests": len(samples),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "aggregate_decode_tokens_per_second": tot_committed / makespan_s if valid else None,
            "steady_decode_tokens_per_second": b_bucket.get("steady_decode_tokens_per_second"),
            "steady_cadence_ms": b_bucket.get("steady_cadence_ms"),
            "step_latency_mean_ms": b_bucket.get("step_latency_mean_ms"),
            "steady_steps": b_bucket.get("steady_steps", 0),
            "steady_seconds": b_bucket.get("steady_seconds", 0.0),
            "peak_kv_utilization": stats_delta.get("peak_kv_utilization", 0.0),
            "preemptions": stats_delta["totals"]["preemptions"],
        }
        waves.append(
            {
                "concurrency": b,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": samples,
            }
        )
        _log(
            f"batch[{mode}] B={b}: steady={_display(summary['steady_decode_tokens_per_second'])} tok/s "
            f"(cadence={_display(summary['steady_cadence_ms'], '.2f')}ms, {summary['steady_steps']} steps), "
            f"agg={_display(summary['aggregate_decode_tokens_per_second'])} tok/s"
        )

    return {
        "mode": mode,
        "prompt_tokens_target": prompt_tokens_target,
        "decode_tokens": decode_tokens,
        "waves": waves,
    }


async def run_saturation_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    batch_sizes: list[int],
    max_tokens: int = 4096,
    thinking_budget: int | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Suite D: Peak speculative ceiling reference via deterministic JSONL->TOML transcoding."""
    mode = (boot_info.get("model") or {}).get("speculative_mode", "unknown")
    max_ctx, kv_peak, max_batch = _capacity_limits(boot_info)
    jsonl_blob = load_config_transcode_jsonl()
    probe_msgs = build_saturation_transcode_messages(jsonl_blob, nonce=f"{run_id}-probe")
    measured_prompt = await count_input_tokens(
        client, model_id=model_id, messages=probe_msgs, enable_thinking=False, timeout_s=60.0
    )
    est_prompt = measured_prompt if measured_prompt is not None else (len(probe_msgs[0]["content"]) // 4)
    # 90 TOML sections expand to ~4,500 tokens; stopping well below max_tokens indicates early stop.
    early_stop_threshold = int(max_tokens * 0.80)

    waves: list[dict[str, Any]] = []
    for b in batch_sizes:
        if max_batch > 0 and b > max_batch:
            waves.append(
                {
                    "concurrency": b,
                    "status": "skipped_capacity",
                    "reason": f"B={b} > max_batch={max_batch}",
                    "samples": [],
                }
            )
            continue
        est_kv_need = b * (est_prompt + max_tokens + 64)
        if kv_peak > 0 and est_kv_need > kv_peak:
            waves.append(
                {
                    "concurrency": b,
                    "status": "skipped_capacity",
                    "reason": f"B*(prompt+max_tokens) ({est_kv_need}) > kv_capacity ({kv_peak})",
                    "samples": [],
                }
            )
            continue
        if max_ctx > 0 and (est_prompt + max_tokens + 64) > max_ctx:
            waves.append(
                {
                    "concurrency": b,
                    "status": "skipped_capacity",
                    "reason": f"prompt+max_tokens ({est_prompt + max_tokens}) > max_context ({max_ctx})",
                    "samples": [],
                }
            )
            continue

        _log(
            f"saturation[{mode}] B={b} (config_transcode, prompt~{est_prompt}, max_tokens={max_tokens})..."
        )
        lane_payloads: list[dict[str, Any]] = []
        for lane in range(b):
            msgs = build_saturation_transcode_messages(
                jsonl_blob, nonce=f"{run_id}-sat-B{b}-lane{lane}"
            )
            p_sat: dict[str, Any] = {
                "model": model_id,
                "messages": msgs,
                "max_tokens": max_tokens,
                "ignore_eos": False,
                "chat_template_kwargs": build_chat_template_kwargs(False),
                **build_sampling_params("saturation", seed=2001 + lane),
            }
            _apply_thinking_budget(p_sat, thinking_budget, max_tokens)
            lane_payloads.append(p_sat)

        stats_before = await wait_server_drained(client)
        t_start_ns = time.perf_counter_ns()
        results = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in lane_payloads)
        )
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        samples: list[dict[str, Any]] = []
        early_stops = 0
        for lane, res in enumerate(results):
            rec, _ = _build_record(
                res,
                suite="saturation",
                sample_id=f"sat_B{b}_lane{lane}",
                category="peak_saturation",
                scenario_id="config_transcode",
                seed=2001 + lane,
                concurrency=b,
                check_kind="config_transcode",
                expect_cold_prefill=True,
            )
            comp_toks = rec["tokens"]["completion"]
            is_early = (
                rec["http_status"] == 200
                and rec["finish_reason"] == "stop"
                and comp_toks < early_stop_threshold
            )
            if is_early:
                early_stops += 1
                rec["audit"]["flags"].append("early_stop")
                rec["audit"]["ok"] = False
            rec["early_stop"] = is_early
            samples.append(rec)

        valid = [r for r in samples if r["http_status"] == 200 and not r["error"]]
        tot_committed = sum(r["tokens"]["committed_decode"] for r in valid)
        tot_drafted = sum(r["speculative"]["drafted_tokens"] for r in valid)
        tot_accepted = sum(r["speculative"]["accepted_tokens"] for r in valid)
        tot_spec_rounds = sum(r["speculative"]["speculative_rounds"] for r in valid)
        b_bucket = stats_delta["steps"]["decode_by_batch"].get(str(b)) or {}
        summary = {
            "requests": len(samples),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "aggregate_decode_tokens_per_second": tot_committed / makespan_s if valid else None,
            "steady_decode_tokens_per_second": b_bucket.get("steady_decode_tokens_per_second"),
            "steady_cadence_ms": b_bucket.get("steady_cadence_ms"),
            "step_latency_mean_ms": b_bucket.get("step_latency_mean_ms"),
            "steady_steps": b_bucket.get("steady_steps", 0),
            "steady_seconds": b_bucket.get("steady_seconds", 0.0),
            "wave_speculative_acceptance_rate": (tot_accepted / tot_drafted) if tot_drafted > 0 else None,
            "tokens_per_round": (1.0 + tot_accepted / tot_spec_rounds) if tot_spec_rounds > 0 else None,
            "early_stop_count": early_stops,
            "peak_kv_utilization": stats_delta.get("peak_kv_utilization", 0.0),
            "preemptions": stats_delta["totals"]["preemptions"],
        }
        waves.append(
            {
                "concurrency": b,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": samples,
            }
        )
        _log(
            f"saturation[{mode}] B={b}: steady={_display(summary['steady_decode_tokens_per_second'])} tok/s "
            f"(acc={_display(summary['wave_speculative_acceptance_rate'], '.1%')}, tpr={_display(summary['tokens_per_round'], '.2f')}, "
            f"early_stops={early_stops}/{b})"
        )

    return {
        "mode": mode,
        "fixture": "config_transcode",
        "prompt_tokens_measured": est_prompt,
        "max_tokens": max_tokens,
        "early_stop_threshold_tokens": early_stop_threshold,
        "waves": waves,
    }


def aggregate_quality_outcomes(suites_data: dict[str, Any]) -> dict[str, Any]:
    """Collects non-destructive completion & quality audit totals across every suite."""
    all_recs: list[dict[str, Any]] = []

    for mode_data in (suites_data.get("context") or {}).values():
        for pt in mode_data.get("points") or []:
            all_recs.extend(pt.get("samples") or [])

    agentic = suites_data.get("agentic") or {}
    for cr in agentic.get("concurrency_runs") or []:
        all_recs.extend(cr.get("samples") or [])

    batch_s = suites_data.get("batch") or {}
    for w in batch_s.get("waves") or []:
        all_recs.extend(w.get("samples") or [])

    sat_s = suites_data.get("saturation") or {}
    for w in sat_s.get("waves") or []:
        all_recs.extend(w.get("samples") or [])

    finish_reasons: dict[str, int] = {}
    flag_counts: dict[str, int] = {}
    flagged_samples: list[dict[str, Any]] = []
    clean = 0

    for rec in all_recs:
        fr = rec.get("finish_reason") or "none"
        finish_reasons[fr] = finish_reasons.get(fr, 0) + 1
        audit = rec.get("audit") or {}
        flags = list(audit.get("flags") or [])
        if not flags:
            clean += 1
        else:
            for fl in flags:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1
            flagged_samples.append(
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
        "flagged_requests": len(flagged_samples),
        "finish_reasons": finish_reasons,
        "flag_counts": flag_counts,
        "flagged_samples": flagged_samples,
    }
