"""Track B (Cluster / Business SLA) suites: sla_prefill, sla_decode, sla_drift."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .http_client import AsyncHttpClient
from .server import (
    compute_normalized_decode,
    compute_stats_delta,
    resolve_batch_bucket,
    wait_server_drained,
)
from .suites_common import (
    _build_record,
    _capacity_limits,
    _display,
    _log,
    _mean,
    _percentile,
    _topology_dims,
)
from .workloads import (
    ContextPromptCalibrator,
    PrefixHitWorkloadBuilder,
    build_chat_template_kwargs,
    build_drift_domain_prompts,
    build_sampling_params,
)


async def _warm_shared_anchor(
    client: AsyncHttpClient,
    *,
    model_id: str,
    shared_prefix_text: str,
    dp_size: int,
    target_hit_ratio: float,
    tag: str,
    timeout_s: float,
) -> tuple[bool, str, float]:
    """Promotes SharedAnchor checkpoints across all DP replicas via multi-wave distinct-tail warmup.

    Hybrid linear-attention models require >=2 diverging hits on a prefix branch node before
    pinning an exact 64-token recurrent state checkpoint; otherwise hits fall back to coarse
    periodic strides. Runs up to 3 concurrent waves of max(2, 2 * dp_size) requests with
    distinct tiny tails until every request meets the target hit threshold.
    """
    warm_cc = max(2, 2 * max(1, int(dp_size)))
    min_required_hit = max(0.0, min(0.985, target_hit_ratio - 0.015))
    best_min_hit = 0.0

    for wave_idx in range(3):
        await wait_server_drained(client)
        payloads = []
        for lane in range(warm_cc):
            tail = (
                f"\n\nWarmup-Anchor-Probe: {tag}-w{wave_idx}-l{lane} "
                f"salt={wave_idx * 997 + lane * 37}\nAcknowledge receipt with OK."
            )
            payloads.append(
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": shared_prefix_text + tail}],
                    "max_tokens": 1,
                    "ignore_eos": True,
                    "chat_template_kwargs": build_chat_template_kwargs(False),
                    **build_sampling_params("greedy", seed=10 + wave_idx * 100 + lane),
                }
            )
        res_list = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in payloads)
        )
        bad = [r for r in res_list if r.http_status != 200 or r.error]
        if bad:
            return (
                False,
                f"prefix anchor warmup wave {wave_idx} failed on {len(bad)}/{warm_cc} requests",
                best_min_hit,
            )
        ratios: list[float] = []
        for r in res_list:
            toks = (r.ninfer_metrics or {}).get("tokens") or {}
            pt = int(toks.get("prompt") or 0)
            ct = int(toks.get("cached_prompt") or 0)
            if pt > 0:
                ratios.append(ct / pt)
        min_hit = min(ratios) if ratios else 0.0
        best_min_hit = max(best_min_hit, min_hit)
        _log(
            f"anchor warmup [{tag}] wave={wave_idx} cc={warm_cc}: "
            f"min_hit={min_hit * 100:.2f}% (target>={min_required_hit * 100:.1f}%)"
        )
        if wave_idx >= 1 and min_hit >= min_required_hit:
            break

    return True, "", best_min_hit


async def run_sla_prefill_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    cases: list[tuple[int, float, int]],  # list of (target_isl, hit_ratio, concurrency)
    hit_tolerance: float = 0.025,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Suite B1: Cluster Prefill SLA (designed for PP4 / PP8 / PP4xN Prefill topologies).

    Supports both cold sweeps (hit_ratio=0.0) and business high-hit SLA (e.g. 110K @ 0.93 hit).
    Explicitly verifies server-reported cached_prompt / prompt matches target hit_ratio.
    """
    world_size, dp_size, pp_size = _topology_dims(boot_info)
    max_ctx, kv_peak, max_batch = _capacity_limits(boot_info)
    calibrator = ContextPromptCalibrator(client, model_id)
    builder = PrefixHitWorkloadBuilder(calibrator)
    warmed_anchors: set[tuple[int, int]] = set()

    points: list[dict[str, Any]] = []
    for idx, (target_isl, hit_ratio, conc) in enumerate(cases):
        if max_batch > 0 and conc > max_batch:
            points.append(
                {
                    "target_isl": target_isl,
                    "target_hit_ratio": hit_ratio,
                    "concurrency": conc,
                    "status": "skipped_capacity",
                    "reason": f"C={conc} > max_batch={max_batch}",
                    "samples": [],
                }
            )
            continue
        if max_ctx > 0 and target_isl + 16 > max_ctx:
            points.append(
                {
                    "target_isl": target_isl,
                    "target_hit_ratio": hit_ratio,
                    "concurrency": conc,
                    "status": "skipped_capacity",
                    "reason": f"ISL={target_isl} > max_context={max_ctx}",
                    "samples": [],
                }
            )
            continue
        # For hit_ratio > 0, unique KV footprint per wave is prefix + conc * suffix.
        est_unique_kv = (
            int(target_isl * hit_ratio + conc * target_isl * (1.0 - hit_ratio)) + 64 * conc
            if hit_ratio > 0.0
            else conc * (target_isl + 64)
        )
        if kv_peak > 0 and est_unique_kv > kv_peak:
            points.append(
                {
                    "target_isl": target_isl,
                    "target_hit_ratio": hit_ratio,
                    "concurrency": conc,
                    "status": "skipped_capacity",
                    "reason": f"estimated unique KV ({est_unique_kv}) > kv_capacity ({kv_peak})",
                    "samples": [],
                }
            )
            continue

        hit_pct = int(round(hit_ratio * 100))
        prefix_tag = f"{run_id}-slapf-L{target_isl}-H{hit_pct}"
        wave_nonce = f"{prefix_tag}|i{idx}-C{conc}"
        _log(f"sla_prefill ISL={target_isl} hit={hit_ratio:.2f} C={conc}...")
        built = await builder.build_wave_prompts(
            target_isl=target_isl,
            hit_ratio=hit_ratio,
            wave_nonce=wave_nonce,
            lanes=conc,
            base_seed=4001 + idx * 100,
        )

        # Promote SharedAnchor checkpoint once per (target_isl, hit_pct) across all replicas.
        anchor_key = (target_isl, hit_pct)
        if hit_ratio > 0.0 and built.get("shared_prefix_text") and anchor_key not in warmed_anchors:
            ok_w, err_w, _ = await _warm_shared_anchor(
                client,
                model_id=model_id,
                shared_prefix_text=str(built["shared_prefix_text"]),
                dp_size=dp_size,
                target_hit_ratio=0.98,
                tag=f"pf-L{target_isl}-H{hit_pct}",
                timeout_s=timeout_s,
            )
            if not ok_w:
                points.append(
                    {
                        "target_isl": target_isl,
                        "target_hit_ratio": hit_ratio,
                        "concurrency": conc,
                        "status": "failed",
                        "reason": err_w,
                        "samples": [],
                    }
                )
                continue
            warmed_anchors.add(anchor_key)

        stats_before = await wait_server_drained(client)
        payloads = [
            {
                "model": model_id,
                "messages": msgs,
                "max_tokens": 1,
                "ignore_eos": True,
                "chat_template_kwargs": build_chat_template_kwargs(False),
                **build_sampling_params("greedy", seed=4100 + lane),
            }
            for lane, msgs in enumerate(built["lane_messages"])
        ]
        t_start_ns = time.perf_counter_ns()
        results = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in payloads)
        )
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        hit_range = (
            (max(0.0, hit_ratio - hit_tolerance), min(1.0, hit_ratio + hit_tolerance))
            if hit_ratio > 0.0
            else None
        )
        samples: list[dict[str, Any]] = []
        for lane, res in enumerate(results):
            rec, _ = _build_record(
                res,
                suite="sla_prefill",
                sample_id=f"slapf_L{target_isl}_H{int(round(hit_ratio*100))}_C{conc}_l{lane}",
                category="sla_prefill",
                scenario_id=f"isl_{target_isl}_hit_{int(round(hit_ratio*100))}",
                seed=4100 + lane,
                concurrency=conc,
                expect_cold_prefill=(hit_ratio == 0.0),
                expected_hit_ratio_range=hit_range,
            )
            samples.append(rec)

        valid = [r for r in samples if r["http_status"] == 200 and not r["error"]]
        tot_prompt = sum(r["tokens"]["prompt"] for r in valid)
        tot_cached = sum(r["tokens"]["cached_prompt"] for r in valid)
        tot_computed = sum(r["tokens"]["computed_prefill"] for r in valid)
        actual_hit = (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0
        if hit_ratio == 0.0:
            hit_ok = tot_cached == 0
        else:
            hit_ok = (hit_ratio - hit_tolerance) <= actual_hit <= (hit_ratio + hit_tolerance)

        s_ttft = [r["timings_ms"]["ttft"] for r in valid if r["timings_ms"]["ttft"] > 0]
        c_ttft = [r["client_ttft_ms"] for r in valid if r["client_ttft_ms"] is not None]
        computed_tps = (tot_computed / makespan_s) if valid else None
        effective_tps = (tot_prompt / makespan_s) if valid else None

        summary = {
            "requests": len(samples),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "prompt_tokens_mean": _mean([float(r["tokens"]["prompt"]) for r in valid]),
            "computed_prefill_tokens_mean": _mean([float(r["tokens"]["computed_prefill"]) for r in valid]),
            "actual_prefix_hit_rate": actual_hit,
            "hit_ratio_ok": hit_ok,
            "computed_prefill_tokens_per_second": computed_tps,
            "computed_prefill_tokens_per_second_per_rank": (
                computed_tps / world_size if computed_tps is not None else None
            ),
            "effective_input_tokens_per_second": effective_tps,
            "effective_input_tokens_per_second_per_rank": (
                effective_tps / world_size if effective_tps is not None else None
            ),
            "server_ttft_ms_p50": _percentile(s_ttft, 50.0),
            "server_ttft_ms_p95": _percentile(s_ttft, 95.0),
            "client_ttft_ms_p50": _percentile(c_ttft, 50.0),
            "client_ttft_ms_p95": _percentile(c_ttft, 95.0),
            "peak_kv_utilization": stats_delta.get("peak_kv_utilization", 0.0),
            "preemptions": stats_delta["totals"]["preemptions"],
        }
        points.append(
            {
                "target_isl": target_isl,
                "target_hit_ratio": hit_ratio,
                "concurrency": conc,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": samples,
            }
        )
        _log(
            f"sla_prefill ISL={target_isl} hit={actual_hit*100:.1f}% (target {hit_ratio*100:.0f}%) "
            f"C={conc}: inc={_display(computed_tps)} tok/s ({_display(summary['computed_prefill_tokens_per_second_per_rank'])}/rank), "
            f"ttft_p50={_display(summary['server_ttft_ms_p50'])}ms"
        )

    return {
        "world_size": world_size,
        "pp_size": pp_size,
        "hit_tolerance": hit_tolerance,
        "points": points,
    }


async def run_sla_decode_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    target_isl: int,
    concurrencies: list[int],
    decode_tokens: int = 224,
    prefix_hit_ratio: float = 0.999,
    norm_tokens_per_step: float | None = 3.2,
    sla_tpot_ms: float | None = None,
    sampling_mode: str = "common",
    timeout_s: float = 1200.0,
) -> dict[str, Any]:
    """Suite B2: Long-context high-concurrency Cluster Decode SLA (DP8/DP16+EP+VTP+MTP).

    Reports acceptance-decoupled step_ms, norm_tps (total & per-rank), and norm_TPOT alongside
    actual measured real_tps, real_TPOT, acceptance %, and exact global decode_by_batch bucket.
    """
    model_info = boot_info.get("model") or {}
    spec_mode = str(model_info.get("speculative_mode") or "none")
    draft_tokens = int(model_info.get("draft_tokens") or 0)
    spec_adaptive = model_info.get("speculative_adaptive")
    adaptive_warning = (spec_mode != "none") and (spec_adaptive is True)

    world_size, dp_size, _ = _topology_dims(boot_info)
    max_ctx, kv_peak, max_batch = _capacity_limits(boot_info)
    calibrator = ContextPromptCalibrator(client, model_id)
    builder = PrefixHitWorkloadBuilder(calibrator)
    anchor_warmed = False
    prefix_tag = f"{run_id}-sladec-L{target_isl}"

    waves: list[dict[str, Any]] = []
    for idx, cc in enumerate(concurrencies):
        if max_batch > 0 and cc > max_batch:
            waves.append(
                {
                    "concurrency": cc,
                    "local_batch": (cc / dp_size) if dp_size > 0 else cc,
                    "status": "skipped_capacity",
                    "reason": f"CC={cc} > global max_batch={max_batch}",
                    "samples": [],
                }
            )
            continue
        if max_ctx > 0 and (target_isl + decode_tokens + 64) > max_ctx:
            waves.append(
                {
                    "concurrency": cc,
                    "local_batch": (cc / dp_size) if dp_size > 0 else cc,
                    "status": "skipped_capacity",
                    "reason": f"ISL+decode ({target_isl + decode_tokens}) > max_context ({max_ctx})",
                    "samples": [],
                }
            )
            continue

        wave_nonce = f"{prefix_tag}|i{idx}-CC{cc}"
        _log(
            f"sla_decode ISL={target_isl} CC={cc} (B_local={cc/dp_size:.1f}, "
            f"decode={decode_tokens}, prefix_hit={prefix_hit_ratio:.3f})..."
        )
        built = await builder.build_wave_prompts(
            target_isl=target_isl,
            hit_ratio=prefix_hit_ratio,
            wave_nonce=wave_nonce,
            lanes=cc,
            base_seed=5001 + idx * 1000,
        )

        # Promote SharedAnchor checkpoint once across ALL DP replicas so >=99.9% hits cleanly.
        if prefix_hit_ratio > 0.0 and built.get("shared_prefix_text") and not anchor_warmed:
            ok_w, err_w, _ = await _warm_shared_anchor(
                client,
                model_id=model_id,
                shared_prefix_text=str(built["shared_prefix_text"]),
                dp_size=dp_size,
                target_hit_ratio=prefix_hit_ratio,
                tag=f"dec-L{target_isl}",
                timeout_s=timeout_s,
            )
            if not ok_w:
                waves.append(
                    {
                        "concurrency": cc,
                        "local_batch": (cc / dp_size) if dp_size > 0 else cc,
                        "status": "failed",
                        "reason": err_w,
                        "samples": [],
                    }
                )
                continue
            anchor_warmed = True

        stats_before = await wait_server_drained(client)
        payloads = [
            {
                "model": model_id,
                "messages": msgs,
                "max_tokens": decode_tokens,
                "ignore_eos": True,
                "chat_template_kwargs": build_chat_template_kwargs(False),
                **build_sampling_params(sampling_mode, seed=6001 + lane),
            }
            for lane, msgs in enumerate(built["lane_messages"])
        ]
        t_start_ns = time.perf_counter_ns()
        results = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in payloads)
        )
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        samples: list[dict[str, Any]] = []
        for lane, res in enumerate(results):
            rec, _ = _build_record(
                res,
                suite="sla_decode",
                sample_id=f"sladec_L{target_isl}_CC{cc}_l{lane}",
                category="sla_decode",
                scenario_id=f"sla_decode_L{target_isl}_CC{cc}",
                seed=6001 + lane,
                concurrency=cc,
                expect_cold_prefill=(prefix_hit_ratio == 0.0),
            )
            samples.append(rec)

        valid = [r for r in samples if r["http_status"] == 200 and not r["error"]]
        tot_prompt = sum(r["tokens"]["prompt"] for r in valid)
        tot_cached = sum(r["tokens"]["cached_prompt"] for r in valid)
        tot_committed = sum(r["tokens"]["committed_decode"] for r in valid)
        tot_drafted = sum(r["speculative"]["drafted_tokens"] for r in valid)
        tot_accepted = sum(r["speculative"]["accepted_tokens"] for r in valid)
        tot_spec_rounds = sum(r["speculative"]["speculative_rounds"] for r in valid)

        b_bucket, matched_b, match_kind = resolve_batch_bucket(stats_delta, cc, dp_size=dp_size)
        step_ms = b_bucket.get("step_latency_mean_ms")
        cadence_ms = b_bucket.get("steady_cadence_ms")
        steady_tps = b_bucket.get("steady_decode_tokens_per_second")
        cluster_steady_tps = steady_tps
        agg_tps = (tot_committed / makespan_s) if valid else None
        real_tps = cluster_steady_tps if cluster_steady_tps is not None else agg_tps
        real_tps_per_rank = (real_tps / world_size) if real_tps is not None else None
        real_tpot_ms = (cc * 1000.0 / real_tps) if (real_tps and real_tps > 0) else None

        norm = compute_normalized_decode(
            concurrency=cc,
            step_ms=step_ms,
            cadence_ms=cadence_ms,
            norm_tokens_per_step=norm_tokens_per_step,
            world_size=world_size,
        )
        sla_pass: bool | None = None
        if sla_tpot_ms is not None and norm["norm_tpot_ms"] is not None:
            sla_pass = norm["norm_tpot_ms"] <= sla_tpot_ms

        summary = {
            "requests": len(samples),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "actual_prefix_hit_rate": (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0,
            "step_latency_mean_ms": step_ms,
            "steady_cadence_ms": cadence_ms,
            "steady_steps": b_bucket.get("steady_steps", 0),
            "bucket_matched_batch": matched_b,
            "bucket_match_kind": match_kind,
            "aggregate_decode_tokens_per_second": agg_tps,
            "steady_decode_tokens_per_second": cluster_steady_tps,
            "real_decode_tokens_per_second_per_rank": real_tps_per_rank,
            "real_tpot_ms": real_tpot_ms,
            "wave_speculative_acceptance_rate": (tot_accepted / tot_drafted) if tot_drafted > 0 else None,
            "tokens_per_round": (1.0 + tot_accepted / tot_spec_rounds) if tot_spec_rounds > 0 else None,
            "sla_tpot_pass": sla_pass,
            "peak_kv_utilization": stats_delta.get("peak_kv_utilization", 0.0),
            "preemptions": stats_delta["totals"]["preemptions"],
            **norm,
        }
        waves.append(
            {
                "concurrency": cc,
                "local_batch": (cc / dp_size) if dp_size > 0 else cc,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": samples,
            }
        )
        _log(
            f"sla_decode CC={cc} (B_local={cc/dp_size:.1f}): "
            f"step={_display(step_ms, '.2f')}ms, norm_tps={_display(norm['norm_decode_tokens_per_second'])}, "
            f"norm_TPOT={_display(norm['norm_tpot_ms'], '.2f')}ms, real_tps={_display(real_tps)}, "
            f"acc={_display(summary['wave_speculative_acceptance_rate'], '.1%')}"
        )

    return {
        "world_size": world_size,
        "dp_size": dp_size,
        "target_isl": target_isl,
        "decode_tokens": decode_tokens,
        "prefix_hit_ratio": prefix_hit_ratio,
        "speculative_mode": spec_mode,
        "draft_tokens": draft_tokens,
        "speculative_adaptive": spec_adaptive,
        "adaptive_warning": adaptive_warning,
        "norm_tokens_per_step": norm_tokens_per_step,
        "sla_tpot_ms": sla_tpot_ms,
        "waves": waves,
    }


async def run_sla_drift_suite(
    client: AsyncHttpClient,
    *,
    model_id: str,
    boot_info: dict[str, Any],
    run_id: str,
    stages_spec: list[tuple[str, str, int]],  # (stage_name, domain, concurrency)
    decode_tokens: int = 224,
    norm_tokens_per_step: float | None = 3.2,
    domain_texts: dict[str, str] | None = None,
    sampling_mode: str = "common",
    timeout_s: float = 1200.0,
) -> dict[str, Any]:
    """Suite B3: Sequential real multi-domain waves (e.g. Code -> Math) for EPLB online drift evaluation."""
    world_size, dp_size, _ = _topology_dims(boot_info)
    custom_map = domain_texts or {}
    stages_out: list[dict[str, Any]] = []

    for s_idx, (stage_name, domain, cc) in enumerate(stages_spec):
        _log(f"sla_drift stage={stage_name} domain={domain} CC={cc}...")
        prompts = build_drift_domain_prompts(
            domain=domain,
            count=cc,
            seed=7001 + s_idx * 1000,
            wave_nonce=f"{run_id}-drift-{s_idx}-{stage_name}",
            custom_text=custom_map.get(domain),
        )
        payloads = [
            {
                "model": model_id,
                "messages": msgs,
                "max_tokens": decode_tokens,
                "ignore_eos": True,
                "chat_template_kwargs": build_chat_template_kwargs(False),
                **build_sampling_params(sampling_mode, seed=7100 + s_idx * 1000 + lane),
            }
            for lane, msgs in enumerate(prompts)
        ]

        stats_before = await wait_server_drained(client)
        t_start_ns = time.perf_counter_ns()
        results = await asyncio.gather(
            *(client.stream_chat_completion(p, timeout_s=timeout_s) for p in payloads)
        )
        makespan_s = max(1e-6, (time.perf_counter_ns() - t_start_ns) / 1e9)
        stats_after = await wait_server_drained(client)
        stats_delta = compute_stats_delta(stats_before, stats_after)

        samples: list[dict[str, Any]] = []
        for lane, res in enumerate(results):
            rec, _ = _build_record(
                res,
                suite="sla_drift",
                sample_id=f"drift_{stage_name}_l{lane}",
                category=f"drift_{domain}",
                scenario_id=stage_name,
                seed=7100 + s_idx * 1000 + lane,
                concurrency=cc,
            )
            samples.append(rec)

        valid = [r for r in samples if r["http_status"] == 200 and not r["error"]]
        tot_committed = sum(r["tokens"]["committed_decode"] for r in valid)
        tot_drafted = sum(r["speculative"]["drafted_tokens"] for r in valid)
        tot_accepted = sum(r["speculative"]["accepted_tokens"] for r in valid)
        tot_spec_rounds = sum(r["speculative"]["speculative_rounds"] for r in valid)

        b_bucket, matched_b, match_kind = resolve_batch_bucket(stats_delta, cc, dp_size=dp_size)
        step_ms = b_bucket.get("step_latency_mean_ms")
        cadence_ms = b_bucket.get("steady_cadence_ms")
        steady_tps = b_bucket.get("steady_decode_tokens_per_second")
        real_tps = steady_tps if steady_tps is not None else (tot_committed / makespan_s if valid else None)
        norm = compute_normalized_decode(
            concurrency=cc,
            step_ms=step_ms,
            cadence_ms=cadence_ms,
            norm_tokens_per_step=norm_tokens_per_step,
            world_size=world_size,
        )

        summary = {
            "requests": len(samples),
            "valid_requests": len(valid),
            "makespan_s": makespan_s,
            "step_latency_mean_ms": step_ms,
            "steady_cadence_ms": cadence_ms,
            "steady_steps": b_bucket.get("steady_steps", 0),
            "bucket_matched_batch": matched_b,
            "bucket_match_kind": match_kind,
            "real_decode_tokens_per_second": real_tps,
            "wave_speculative_acceptance_rate": (tot_accepted / tot_drafted) if tot_drafted > 0 else None,
            "tokens_per_round": (1.0 + tot_accepted / tot_spec_rounds) if tot_spec_rounds > 0 else None,
            "preemptions": stats_delta["totals"]["preemptions"],
            **norm,
        }
        stages_out.append(
            {
                "stage": stage_name,
                "domain": domain,
                "concurrency": cc,
                "status": "ok" if valid else "failed",
                "summary": summary,
                "stats_delta": stats_delta,
                "samples": samples,
            }
        )
        _log(
            f"sla_drift {stage_name} ({domain}, CC={cc}): step={_display(step_ms, '.2f')}ms, "
            f"norm_tps={_display(norm['norm_decode_tokens_per_second'])}, real_tps={_display(real_tps)}"
        )

    return {
        "world_size": world_size,
        "dp_size": dp_size,
        "decode_tokens": decode_tokens,
        "norm_tokens_per_step": norm_tokens_per_step,
        "stages": stages_out,
    }
