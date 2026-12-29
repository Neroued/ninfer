"""Track A (Workstation / Open-Source) suites: context, agentic, fixed-K step ruler, saturation."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any

from .http_client import AsyncHttpClient
from .server import (
    compute_normalized_decode,
    compute_stats_delta,
    reference_engine,
    resolve_batch_bucket,
    wait_server_drained,
)
from .suites_common import (
    _apply_thinking_budget,
    _build_record,
    _capacity_limits,
    _display,
    _log,
    _mean,
    _percentile,
    _stddev,
    _summarize_records_group,
    _topology_dims,
)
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
    """Suite A1: Cold long-context profile with fixed-length decode (ignore_eos=true) + needle recall.

    Uses ignore_eos=true for both `none` and `spec` to prevent 17-token early-stop variance
    distortion while still embedding the 60%-depth AUDIT_TOKEN anchor for recall verification.
    """
    max_ctx, kv_peak, _ = _capacity_limits(boot_info)
    _, dp_size, _ = _topology_dims(boot_info)
    positive_caps = [c for c in (max_ctx, kv_peak) if c > 0]
    effective_cap = min(positive_caps) if positive_caps else 0

    calibrator = ContextPromptCalibrator(client, model_id)
    is_spec = mode_label != "none"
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
        stats_before = await wait_server_drained(client, model_id=model_id)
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
                "ignore_eos": True,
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

        stats_after = await wait_server_drained(client, model_id=model_id)
        stats_delta = compute_stats_delta(stats_before, stats_after)
        b1_bucket, _, _ = resolve_batch_bucket(stats_delta, 1, dp_size=dp_size)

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
            "step_latency_mean_ms": b1_bucket.get("step_latency_mean_ms"),
            "steady_cadence_ms": b1_bucket.get("steady_cadence_ms"),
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
            f"decode={_display(summary['decode_tokens_per_second_mean'])} tok/s, "
            f"step={_display(summary['step_latency_mean_ms'], '.2f')} ms, "
            f"ttft={_display(summary['server_ttft_ms_mean'])} ms"
        )

    return {
        "mode": mode_label,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "points": points,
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
    """Suite A2: Realistic 4-category closed-loop serving workload (C=1..8, prefix_cache=1)."""
    fixtures = load_agentic_fixtures()
    all_scenarios = fixtures["scenarios"]
    scenarios = (
        [sc for sc in all_scenarios if sc.get("dev_representative")]
        if profile == "dev"
        else list(all_scenarios)
    )
    prefix_cache = reference_engine(boot_info)["model"]["features"]["prefix_cache"]
    _, dp_size, _ = _topology_dims(boot_info)
    _, _, max_batch = _capacity_limits(boot_info)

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
        stats_before = await wait_server_drained(client, model_id=model_id)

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

        stats_after = await wait_server_drained(client, model_id=model_id)
        stats_delta = compute_stats_delta(stats_before, stats_after)
        c_bucket, _, _ = resolve_batch_bucket(stats_delta, conc, dp_size=dp_size)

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
            "full_batch_steady_decode_tokens_per_second": c_bucket.get("steady_decode_tokens_per_second"),
            "full_batch_steady_steps": c_bucket.get("steady_steps", 0),
            "full_batch_step_latency_mean_ms": c_bucket.get("step_latency_mean_ms"),
            "lifetime_max_pressure_ratio": stats_delta["lifetime_max_pressure_ratio"],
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


async def run_step_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    mode_label: str,
    context_lengths: list[int],
    batch_sizes: list[int],
    decode_tokens: int = 256,
    sampling_mode: str = "common",
    norm_tokens_per_step: float | None = None,
    thinking_budget: int | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Suite A3: Acceptance-decoupled full-batch step ruler on the real speculative (fixed-K) or none path.

    Sweeps ``context_lengths`` (e.g. 2048 for weights/GEMM/draft isolation, 32768 for KV/indexer)
    x ``batch_sizes`` (canonical CUDA Graph B buckets 1..32). Flags an anomaly if speculative
    decoding is enabled while ``model.speculative.adaptive=true`` on the server.
    """
    spec = reference_engine(boot_info)["model"]["speculative"]
    spec_mode = str(spec.get("mode") or ("none" if mode_label == "none" else "unknown"))
    draft_tokens = int(spec.get("draft_tokens") or 0)
    proposal_head = str(spec.get("proposal_head") or "none")
    spec_adaptive = spec.get("adaptive")
    adaptive_warning = (spec_mode != "none") and (spec_adaptive is True)

    world_size, dp_size, _ = _topology_dims(boot_info)
    max_ctx, kv_peak, max_batch = _capacity_limits(boot_info)
    calibrator = ContextPromptCalibrator(client, model_id)
    by_context: dict[str, dict[str, Any]] = {}

    for ctx_len in context_lengths:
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
            est_kv_need = b * (ctx_len + decode_tokens + 64)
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
            if max_ctx > 0 and (ctx_len + decode_tokens + 64) > max_ctx:
                waves.append(
                    {
                        "concurrency": b,
                        "status": "skipped_capacity",
                        "reason": f"prompt+decode ({ctx_len + decode_tokens}) > max_context ({max_ctx})",
                        "samples": [],
                    }
                )
                continue

            _log(f"step[{mode_label}:{spec_mode}] L={ctx_len} B={b} (decode={decode_tokens})...")
            lane_payloads: list[dict[str, Any]] = []
            for lane in range(b):
                nonce = f"{run_id}-step-{mode_label}-L{ctx_len}-B{b}-lane{lane}"
                msgs, _, _ = await calibrator.build_calibrated_messages(
                    target_tokens=ctx_len,
                    seed=1001 + lane,
                    nonce=nonce,
                    with_needle_instruction=False,
                    tolerance=max(16, ctx_len // 500),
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

            stats_before = await wait_server_drained(client, model_id=model_id)
            t_start_ns = time.perf_counter_ns()
            results = await asyncio.gather(
                *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in lane_payloads)
            )
            makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
            stats_after = await wait_server_drained(client, model_id=model_id)
            stats_delta = compute_stats_delta(stats_before, stats_after)

            samples: list[dict[str, Any]] = []
            for lane, res in enumerate(results):
                rec, _ = _build_record(
                    res,
                    suite=f"step_{mode_label}",
                    sample_id=f"step_{mode_label}_L{ctx_len}_B{b}_lane{lane}",
                    category="step_ruler",
                    scenario_id=f"step_L{ctx_len}_B{b}",
                    seed=1001 + lane,
                    concurrency=b,
                    expect_cold_prefill=True,
                )
                samples.append(rec)

            valid = [r for r in samples if r["http_status"] == 200 and not r["error"]]
            tot_committed = sum(r["tokens"]["committed_decode"] for r in valid)
            tot_drafted = sum(r["speculative"]["drafted_tokens"] for r in valid)
            tot_accepted = sum(r["speculative"]["accepted_tokens"] for r in valid)
            tot_spec_rounds = sum(r["speculative"]["speculative_rounds"] for r in valid)

            b_bucket, matched_b, match_kind = resolve_batch_bucket(stats_delta, b, dp_size=dp_size)
            step_ms = b_bucket.get("step_latency_mean_ms")
            cadence_ms = b_bucket.get("steady_cadence_ms")
            host_gap_ms = (
                (cadence_ms - step_ms)
                if (cadence_ms is not None and step_ms is not None)
                else None
            )
            norm = compute_normalized_decode(
                concurrency=b,
                step_ms=step_ms,
                cadence_ms=cadence_ms,
                norm_tokens_per_step=norm_tokens_per_step if spec_mode != "none" else None,
                world_size=world_size,
            )

            summary = {
                "requests": len(samples),
                "valid_requests": len(valid),
                "makespan_s": makespan_s,
                "aggregate_decode_tokens_per_second": tot_committed / makespan_s if valid else None,
                "steady_decode_tokens_per_second": b_bucket.get("steady_decode_tokens_per_second"),
                "steady_cadence_ms": cadence_ms,
                "step_latency_mean_ms": step_ms,
                "host_gap_ms": host_gap_ms,
                "steady_steps": b_bucket.get("steady_steps", 0),
                "steady_seconds": b_bucket.get("steady_seconds", 0.0),
                "bucket_matched_batch": matched_b,
                "bucket_match_kind": match_kind,
                "wave_speculative_acceptance_rate": (tot_accepted / tot_drafted) if tot_drafted > 0 else None,
                "tokens_per_round": (1.0 + tot_accepted / tot_spec_rounds) if tot_spec_rounds > 0 else None,
                "lifetime_max_pressure_ratio": stats_delta["lifetime_max_pressure_ratio"],
                "preemptions": stats_delta["totals"]["preemptions"],
                **norm,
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
                f"step[{mode_label}:{spec_mode}] L={ctx_len} B={b}: "
                f"step={_display(step_ms, '.2f')}ms, cadence={_display(cadence_ms, '.2f')}ms "
                f"({summary['steady_steps']} steady steps), "
                f"steady={_display(summary['steady_decode_tokens_per_second'])} tok/s"
            )
        by_context[str(ctx_len)] = {
            "prompt_tokens_target": ctx_len,
            "decode_tokens": decode_tokens,
            "waves": waves,
        }

    return {
        "mode_label": mode_label,
        "speculative_mode": spec_mode,
        "draft_tokens": draft_tokens,
        "proposal_head": proposal_head,
        "speculative_adaptive": spec_adaptive,
        "adaptive_warning": adaptive_warning,
        "norm_tokens_per_step": norm_tokens_per_step if spec_mode != "none" else None,
        "by_context": by_context,
    }


def compute_step_overhead_comparison(step_suites: dict[str, Any]) -> list[dict[str, Any]]:
    """Computes spec_step_ms / none_step_ms (= break-even tokens/round) at shared (L, B) points."""
    spec_ctxs = ((step_suites.get("spec") or {}).get("by_context") or {})
    none_ctxs = ((step_suites.get("none") or {}).get("by_context") or {})
    rows: list[dict[str, Any]] = []
    for cl_key in sorted(set(spec_ctxs.keys()) & set(none_ctxs.keys()), key=int):
        spec_by_b = {
            int(w["concurrency"]): w
            for w in (spec_ctxs[cl_key].get("waves") or [])
            if w.get("status") == "ok"
        }
        none_by_b = {
            int(w["concurrency"]): w
            for w in (none_ctxs[cl_key].get("waves") or [])
            if w.get("status") == "ok"
        }
        for b in sorted(set(spec_by_b.keys()) & set(none_by_b.keys())):
            s_ms = (spec_by_b[b].get("summary") or {}).get("step_latency_mean_ms")
            n_ms = (none_by_b[b].get("summary") or {}).get("step_latency_mean_ms")
            ratio = (float(s_ms) / float(n_ms)) if (s_ms and n_ms and n_ms > 0) else None
            rows.append(
                {
                    "context_tokens": int(cl_key),
                    "batch": b,
                    "none_step_ms": n_ms,
                    "spec_step_ms": s_ms,
                    "step_overhead_ratio": ratio,
                    "breakeven_tokens_per_round": ratio,
                }
            )
    return rows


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
    """Suite A4: Single highest-acceptance upper-bound showcase ceiling (config_transcode, B=1..32)."""
    mode = reference_engine(boot_info)["model"]["speculative"]["mode"]
    _, dp_size, _ = _topology_dims(boot_info)
    max_ctx, kv_peak, max_batch = _capacity_limits(boot_info)
    jsonl_blob = load_config_transcode_jsonl()
    probe_msgs = build_saturation_transcode_messages(jsonl_blob, nonce=f"{run_id}-probe")
    measured_prompt = await count_input_tokens(
        client, model_id=model_id, messages=probe_msgs, enable_thinking=False, timeout_s=60.0
    )
    est_prompt = measured_prompt if measured_prompt is not None else (len(probe_msgs[0]["content"]) // 4)
    early_stop_threshold = int(max_tokens * 0.80)

    waves: list[dict[str, Any]] = []
    b1_steady: float | None = None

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

        stats_before = await wait_server_drained(client, model_id=model_id)
        t_start_ns = time.perf_counter_ns()
        results = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in lane_payloads)
        )
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
        stats_after = await wait_server_drained(client, model_id=model_id)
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
        b_bucket, matched_b, match_kind = resolve_batch_bucket(stats_delta, b, dp_size=dp_size)
        steady_tps = b_bucket.get("steady_decode_tokens_per_second")
        if b == 1 and steady_tps is not None and steady_tps > 0:
            b1_steady = float(steady_tps)
        speedup_vs_b1 = (float(steady_tps) / b1_steady) if (steady_tps and b1_steady) else None

        summary = {
            "requests": len(samples),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "aggregate_decode_tokens_per_second": tot_committed / makespan_s if valid else None,
            "steady_decode_tokens_per_second": steady_tps,
            "speedup_vs_b1": speedup_vs_b1,
            "steady_cadence_ms": b_bucket.get("steady_cadence_ms"),
            "step_latency_mean_ms": b_bucket.get("step_latency_mean_ms"),
            "steady_steps": b_bucket.get("steady_steps", 0),
            "steady_seconds": b_bucket.get("steady_seconds", 0.0),
            "bucket_matched_batch": matched_b,
            "bucket_match_kind": match_kind,
            "wave_speculative_acceptance_rate": (tot_accepted / tot_drafted) if tot_drafted > 0 else None,
            "tokens_per_round": (1.0 + tot_accepted / tot_spec_rounds) if tot_spec_rounds > 0 else None,
            "early_stop_count": early_stops,
            "lifetime_max_pressure_ratio": stats_delta["lifetime_max_pressure_ratio"],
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
            f"saturation[{mode}] B={b}: steady={_display(steady_tps)} tok/s "
            f"(acc={_display(summary['wave_speculative_acceptance_rate'], '.1%')}, "
            f"tpr={_display(summary['tokens_per_round'], '.2f')}, early_stops={early_stops}/{b})"
        )

    return {
        "mode": mode,
        "fixture": "config_transcode",
        "prompt_tokens_measured": est_prompt,
        "max_tokens": max_tokens,
        "early_stop_threshold_tokens": early_stop_threshold,
        "waves": waves,
    }
