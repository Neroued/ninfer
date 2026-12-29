"""Artifact writers: manifest.json, results.json (schema_version=3), report.md, and SVG charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION
from .charts import generate_charts
from .server import rank_zero, reference_engine


def _fmt(val: Any, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{f:.{digits}f}{suffix}"


def _fmt_pm(mean: Any, stddev: Any, digits: int = 1) -> str:
    if mean is None:
        return "-"
    m = float(mean)
    if stddev is None:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {float(stddev):.{digits}f}"


def _fmt_pct(ratio: Any, digits: int = 1) -> str:
    if ratio is None:
        return "-"
    return f"{float(ratio) * 100.0:.{digits}f}%"


def _gib(bytes_val: Any) -> str:
    if bytes_val is None:
        return "-"
    return f"{float(bytes_val) / (1024.0 ** 3):.2f} GiB"


def _fmt_triple(stats: dict[str, Any] | None, unit: str = "") -> str:
    if not isinstance(stats, dict):
        return "-"
    return f"{stats.get('min', '-')}/{stats.get('median', '-')}/{stats.get('max', '-')}{unit}"


def write_artifacts(
    out_dir: Path,
    *,
    manifest: dict[str, Any],
    results: dict[str, Any],
    generate_svg: bool = True,
    chart_prefix: str = "bench",
) -> tuple[Path, Path, Path, list[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_payload = {"schema_version": SCHEMA_VERSION, **results}

    boot = reference_engine(_pick_primary_boot(manifest))
    model_name = (boot.get("model") or {}).get("model_id") or manifest.get("model_id") or "NInfer"
    hw_name = rank_zero(boot).get("device_name") or (manifest.get("gpu_snapshot") or {}).get("name") or ""
    chart_title = f"{model_name} ({hw_name})" if hw_name else str(model_name)

    chart_paths: list[Path] = []
    if generate_svg:
        chart_paths = generate_charts(
            results=results_payload,
            out_dir=out_dir,
            prefix=chart_prefix,
            title_prefix=chart_title,
        )
    results_payload["charts"] = [p.name for p in chart_paths]

    manifest_path = out_dir / "manifest.json"
    results_path = out_dir / "results.json"
    report_path = out_dir / "report.md"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    results_path.write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report_md = render_markdown_report(manifest=manifest, results=results_payload)
    report_path.write_text(report_md, encoding="utf-8")
    return manifest_path, results_path, report_path, chart_paths


def _pick_primary_boot(manifest: dict[str, Any]) -> dict[str, Any]:
    boots = manifest.get("boot_reports") or {}
    for key in ("step_spec", "peak", "agentic", "none", "external"):
        if key in boots and isinstance(boots[key], dict) and boots[key]:
            return boots[key]
    for v in boots.values():
        if isinstance(v, dict) and v:
            return v
    return {}


def render_markdown_report(*, manifest: dict[str, Any], results: dict[str, Any]) -> str:
    lines: list[str] = []
    service = _pick_primary_boot(manifest)
    boot = reference_engine(service)
    hw = rank_zero(boot)
    model = boot.get("model") or {}
    mem = hw.get("memory") or {}
    capacity = boot.get("capacity") or {}
    topo = boot.get("topology") or {}
    git = manifest.get("git") or {}
    gpu = manifest.get("gpu_snapshot") or {}
    gpu_tel = manifest.get("gpu_telemetry") or {}

    model_name = model.get("model_id") or manifest.get("model_id") or "unknown"
    track = manifest.get("track", "workstation")
    profile = manifest.get("profile", "custom")
    lines.append(f"# NInfer Serving Benchmark Report — `{model_name}` (`{track}` / `{profile}`)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{manifest.get('timestamp_utc', '-')}`")
    lines.append(
        f"- **Git**: `{git.get('branch', '-')}` @ `{(git.get('commit') or '-')[:12]}`"
        f"{' (dirty)' if git.get('dirty') else ''}"
    )
    lines.append(
        f"- **Track / Mode**: `{track}` / `{manifest.get('mode', '-')}` | "
        f"**Sampling**: `{manifest.get('sampling', '-')}`"
    )
    lines.append(f"- **Suites**: `{', '.join(manifest.get('suites_requested') or [])}`")
    lines.append("")

    # Top-level Anomalies Banner (Honest Reporting Gate)
    anomalies = results.get("anomalies") or []
    if anomalies:
        lines.append("## Anomalies & Warnings")
        lines.append("")
        lines.append("| Code | Scope | Detail |")
        lines.append("|---|---|---|")
        for an in anomalies:
            lines.append(f"| `{an.get('code', '-')}` | `{an.get('scope', '-')}` | {an.get('detail', '')} |")
        lines.append("")

    # Section 1: Hardware & Deployment Summary
    lines.append("## Hardware & Deployment Summary")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    if "workers" in service:
        lines.append(
            f"| Router | Build `{service['version']}`, {len(service['workers'])} selected workers, "
            f"reference engine `{boot['instance_id']}` ({boot['role']}) |"
        )
    dev_name = hw.get("device_name") or gpu.get("name") or "-"
    cc = hw.get("compute_capability") or "-"
    unified = hw.get("unified_memory")
    lines.append(f"| Device | `{dev_name}` (CC `{cc}`, unified_memory=`{unified}`) |")
    if gpu_tel:
        lines.append(
            f"| Under-Load GPU Telemetry (`{gpu_tel.get('samples', 0)}` samples, min/med/max) | "
            f"SM `{_fmt_triple(gpu_tel.get('sm_clock_mhz'), ' MHz')}`, "
            f"Mem `{_fmt_triple(gpu_tel.get('mem_clock_mhz'), ' MHz')}`, "
            f"Temp `{_fmt_triple(gpu_tel.get('temperature_c'), ' C')}`, "
            f"Power `{_fmt_triple(gpu_tel.get('power_draw_w'), ' W')}` |"
        )
    elif gpu:
        lines.append(
            f"| GPU Pre-Run Snapshot | SM `{gpu.get('sm_clock_mhz', '-')}` MHz, "
            f"Mem `{gpu.get('mem_clock_mhz', '-')}` MHz, "
            f"`{gpu.get('temperature_c', '-')}` C, `{gpu.get('power_draw_w', '-')}` W, "
            f"driver `{gpu.get('driver_version', '-')}` |"
        )
    if topo:
        axes = ("tp", "pp", "dp", "pcp", "dcp", "kv_cp", "sp", "ep", "etp", "vocab_tp")
        dims = ", ".join(f"{axis}=`{topo[axis]}`" for axis in axes if axis in topo)
        lines.append(
            f"| Topology | world=`{topo.get('world_size', 1)}`, {dims}, comm=`{hw.get('comm_backend', '-')}` |"
        )
    if model:
        ngram = model.get("ngram") or {}
        limits = model.get("limits") or {}
        features = model.get("features") or {}
        spec = model.get("speculative") or {}
        lines.append(
            f"| Model & Quant | `{model.get('architecture', '-')}`, "
            f"kv_quant=`{model.get('kv_quant', '-')}`, "
            f"linear_state_dtype=`{model.get('linear_state_dtype', '-')}`, "
            f"prefix_cache=`{features.get('prefix_cache', '-')}`, "
            f"ngram_placement=`{ngram.get('placement', '-')}`, ngram_format=`{ngram.get('format', '-')}` |"
        )
        lines.append(
            f"| Engine & Speculative | max_context=`{limits.get('max_context_tokens', '-')}`, "
            f"max_batch_total=`{limits.get('max_batch_size_total', '-')}`, "
            f"prefill_chunk=`{limits.get('prefill_chunk_tokens', '-')}`, "
            f"spec=`{spec.get('mode', '-')}` (K=`{spec.get('draft_tokens', 0)}`, "
            f"head=`{spec.get('proposal_head', '-')}`, adaptive=`{spec.get('adaptive', '-')}`), "
            f"graph=`{model.get('graph', {}).get('enabled', '-')}`, overlap=`{features.get('overlap', '-')}` |"
        )
    timings = boot.get("startup_timings_ms") or {}
    if timings:
        lines.append(
            f"| Startup | Total boot {_fmt(timings.get('total_boot'))} ms, "
            f"rank 0 load {_fmt(timings.get('model_load_rank0'))} ms, "
            f"warmup {_fmt(timings.get('warmup_total_rank0'))} ms, "
            f"graphs captured {hw.get('warmup_graphs_captured', '-')} |"
        )
    if mem:
        lines.append(
            f"| Memory Ledger (rank 0) | total `{_gib(mem.get('device_total_bytes'))}`, "
            f"weights `{_gib(mem.get('device_weights_bytes'))}`, "
            f"arena `{_gib(mem.get('device_arena_bytes'))}`, "
            f"free_post_boot `{_gib(mem.get('device_free_post_boot_bytes'))}` |"
        )
    if capacity:
        lines.append(
            f"| Engine Capacity | KV tokens at peak `{capacity.get('kv_tokens_total_peak', '-')}`, "
            f"at max batch `{capacity.get('kv_tokens_total_at_max_batch', '-')}`, "
            f"peak state slots per replica `{capacity.get('max_state_slots_per_replica_peak', '-')}` |"
        )

    boots = manifest.get("boot_reports") or {}
    if len(boots) > 1:
        grp_parts = []
        for gname, gboot in boots.items():
            gm = (gboot or {}).get("model") or {}
            gspec = gm.get("speculative") or {}
            gmem = rank_zero(gboot).get("memory") or {}
            grp_parts.append(
                f"`{gname}`(spec={gspec.get('mode', '-')}/adp={gspec.get('adaptive', '-')}, "
                f"prefix={gm.get('features', {}).get('prefix_cache', '-')}, max_ctx={gm.get('limits', {}).get('max_context_tokens', '-')}, "
                f"free={_gib(gmem.get('device_free_post_boot_bytes'))})"
            )
        lines.append(f"| Managed Server Groups | {'; '.join(grp_parts)} |")
    lines.append("")

    charts = results.get("charts") or []
    if charts:
        lines.append("Generated charts: " + ", ".join(f"[{c}]({c})" for c in charts))
        lines.append("")

    suites_data = results.get("suites") or {}

    # Track A — Context
    ctx_runs = suites_data.get("context") or {}
    if ctx_runs:
        lines.append("## Long-Context Profile (`context`)")
        lines.append("")
        for mode_label, run_data in ctx_runs.items():
            lines.append(f"### Mode: `{mode_label}` (`ignore_eos={run_data.get('ignore_eos')}`, `max_tokens={run_data.get('max_tokens')}`)")
            lines.append("")
            if mode_label != "none":
                lines.append(
                    "| Target | Status | Prompt (avg) | Prefill (tok/s) | Server TTFT (ms) | "
                    "Client TTFT (ms) | Decode (tok/s) | Step (ms) | Mean Acc (%) | Tok/Round | Needle |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            else:
                lines.append(
                    "| Target | Status | Prompt (avg) | Prefill (tok/s) | Server TTFT (ms) | "
                    "Client TTFT (ms) | Decode (tok/s) | Step (ms) | Cold |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|")
            for pt in run_data.get("points") or []:
                tgt = f"{pt.get('target_tokens', 0):,}"
                st = pt.get("status", "-")
                if st != "ok":
                    reason = pt.get("reason", "")
                    cols = " | ".join(["-"] * (9 if mode_label != "none" else 7))
                    lines.append(f"| {tgt} | `{st}` ({reason}) | {cols} |")
                    continue
                s = pt.get("summary") or {}
                p_avg = _fmt(s.get("prompt_tokens_mean"), 0)
                pf = _fmt_pm(s.get("prefill_tokens_per_second_mean"), s.get("prefill_tokens_per_second_stddev"), 1)
                sttft = _fmt_pm(s.get("server_ttft_ms_mean"), s.get("server_ttft_ms_stddev"), 1)
                cttft = _fmt_pm(s.get("client_ttft_ms_mean"), s.get("client_ttft_ms_stddev"), 1)
                dec = _fmt_pm(s.get("decode_tokens_per_second_mean"), s.get("decode_tokens_per_second_stddev"), 1)
                step_s = _fmt(s.get("step_latency_mean_ms"), 2)
                if mode_label != "none":
                    acc = _fmt_pct(s.get("speculative_acceptance_rate_mean"), 1)
                    tpr = _fmt(s.get("tokens_per_round_mean"), 2)
                    needle = f"{s.get('needle_hits', 0)}/{s.get('samples', 0)}"
                    lines.append(
                        f"| {tgt} | ok | {p_avg} | {pf} | {sttft} | {cttft} | {dec} | {step_s} | {acc} | {tpr} | {needle} |"
                    )
                else:
                    cold = "yes" if s.get("all_cold_prefill", False) else "CACHE_HIT"
                    lines.append(
                        f"| {tgt} | ok | {p_avg} | {pf} | {sttft} | {cttft} | {dec} | {step_s} | {cold} |"
                    )
            lines.append("")

    # Track A — Agentic
    agentic = suites_data.get("agentic")
    if isinstance(agentic, dict) and agentic:
        lines.append("## Realistic Agentic Workload (`agentic`)")
        lines.append("")
        c1_cats = agentic.get("c1_by_category") or {}
        if c1_cats:
            lines.append("### Single-Request (`C=1`) Category Breakdown")
            lines.append("")
            lines.append(
                "| Category | Reqs | Prompt (avg) | Cache Hit (%) | Prefill (tok/s) | "
                "Server TTFT (ms) | Decode (tok/s) | TPOT (ms) | Mean Acc (%) | Tok/Round | Reasoning |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for cat_name, cs in c1_cats.items():
                lines.append(
                    f"| `{cat_name}` | {cs.get('requests', 0)} | {_fmt(cs.get('prompt_tokens_mean'), 0)} | "
                    f"{_fmt_pct(cs.get('prefix_cache_hit_rate'), 1)} | "
                    f"{_fmt_pm(cs.get('prefill_tokens_per_second_mean'), cs.get('prefill_tokens_per_second_stddev'), 1)} | "
                    f"{_fmt_pm(cs.get('server_ttft_ms_mean'), cs.get('server_ttft_ms_stddev'), 1)} | "
                    f"{_fmt_pm(cs.get('decode_tokens_per_second_mean'), cs.get('decode_tokens_per_second_stddev'), 1)} | "
                    f"{_fmt(cs.get('tpot_ms_mean'), 2)} | "
                    f"{_fmt_pct(cs.get('speculative_acceptance_rate_mean'), 1)} | "
                    f"{_fmt(cs.get('tokens_per_round_mean'), 2)} | "
                    f"{_fmt_pct(cs.get('reasoning_share'), 1)} |"
                )
            lines.append("")

        mt = agentic.get("c1_multiturn_cache") or {}
        if mt and (mt.get("turn1_requests", 0) > 0 or mt.get("followup_requests", 0) > 0):
            lines.append("### Multi-Turn Radix Prefix Reuse (`C=1`)")
            lines.append("")
            lines.append("| Turn Group | Reqs | Avg Prompt | Avg Cached | Prefix Hit (%) | Server TTFT (ms) | Client TTFT (ms) |")
            lines.append("|---|---|---|---|---|---|---|")
            lines.append(
                f"| Turn 1 (Cold) | {mt.get('turn1_requests', 0)} | {_fmt(mt.get('turn1_prompt_mean'), 0)} | "
                f"{_fmt(mt.get('turn1_cached_mean'), 0)} | {_fmt_pct(mt.get('turn1_hit_rate'), 1)} | "
                f"{_fmt(mt.get('turn1_server_ttft_ms_mean'), 1)} | {_fmt(mt.get('turn1_client_ttft_ms_mean'), 1)} |"
            )
            lines.append(
                f"| Turns 2..4 (Warm) | {mt.get('followup_requests', 0)} | {_fmt(mt.get('followup_prompt_mean'), 0)} | "
                f"{_fmt(mt.get('followup_cached_mean'), 0)} | {_fmt_pct(mt.get('followup_hit_rate'), 1)} | "
                f"{_fmt(mt.get('followup_server_ttft_ms_mean'), 1)} | {_fmt(mt.get('followup_client_ttft_ms_mean'), 1)} |"
            )
            lines.append("")

        concs = agentic.get("concurrency_runs") or []
        if concs:
            lines.append("### Closed-Loop Concurrency Scaling")
            lines.append("")
            lines.append(
                "| C | Reqs | Makespan (s) | Aggregate Decode (tok/s) | Req/s | "
                "Client TTFT p50/p95 (ms) | Chunk ITL p50/p95 (ms) | "
                "Prefix Hit (%) | Wave Acc (%) | Full-B Steady (tok/s) | Lifetime Peak Pressure (%) | Preempt |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for cr in concs:
                s = cr.get("summary") or {}
                c_val = cr.get("concurrency", 0)
                steady_str = (
                    f"{_fmt(s.get('full_batch_steady_decode_tokens_per_second'), 1)} ({s.get('full_batch_steady_steps', 0)} st)"
                    if s.get("full_batch_steady_steps", 0) > 0
                    else "-"
                )
                lines.append(
                    f"| {c_val} | {s.get('requests', 0)} | {_fmt(s.get('makespan_s'), 2)} | "
                    f"{_fmt(s.get('aggregate_decode_tokens_per_second'), 1)} | {_fmt(s.get('requests_per_second'), 2)} | "
                    f"{_fmt(s.get('client_ttft_ms_p50'), 1)} / {_fmt(s.get('client_ttft_ms_p95'), 1)} | "
                    f"{_fmt(s.get('chunk_itl_ms_p50'), 2)} / {_fmt(s.get('chunk_itl_ms_p95'), 2)} | "
                    f"{_fmt_pct(s.get('prefix_cache_hit_rate'), 1)} | "
                    f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | "
                    f"{steady_str} | {_fmt_pct(s.get('lifetime_max_pressure_ratio'), 1)} | {s.get('preemptions', 0)} |"
                )
            lines.append("")

    # Track A — Fixed-K Step Ruler (spec primary + none baseline + break-even overhead)
    step_data = suites_data.get("step")
    if isinstance(step_data, dict) and step_data:
        lines.append("## Fixed-K Step Ruler (`step` — Acceptance-Decoupled Optimization Baseline)")
        lines.append("")
        for mode_key in ("spec", "none"):
            entry = step_data.get(mode_key)
            if not isinstance(entry, dict):
                continue
            spec_m = entry.get("speculative_mode", mode_key)
            k_val = entry.get("draft_tokens", 0)
            adp = entry.get("speculative_adaptive")
            norm_r = entry.get("norm_tokens_per_step")
            lines.append(
                f"### Mode: `{mode_key}` (`spec={spec_m}`, `K={k_val}`, `adaptive={adp}`"
                + (f", `norm_tok/step={norm_r}`" if norm_r else "")
                + ")"
            )
            lines.append("")
            for cl_key, cl_run in sorted((entry.get("by_context") or {}).items(), key=lambda kv: int(kv[0])):
                lines.append(f"#### Context `L={int(cl_key):,}` (`decode={cl_run.get('decode_tokens')}`, `ignore_eos=true`)")
                lines.append("")
                if norm_r:
                    lines.append(
                        "| B | Status | Step (ms) | Cadence (ms) | Host Gap (ms) | Norm TPS | Norm TPOT (ms) | "
                        "Real Steady (tok/s) | Wave Acc (%) | Steady Steps | Lifetime Peak Pressure (%) |"
                    )
                    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
                else:
                    lines.append(
                        "| B | Status | Step (ms) | Cadence (ms) | Host Gap (ms) | "
                        "Real Steady (tok/s) | Wave Acc (%) | Tok/Round | Steady Steps | Lifetime Peak Pressure (%) |"
                    )
                    lines.append("|---|---|---|---|---|---|---|---|---|---|")
                for w in cl_run.get("waves") or []:
                    b = w.get("concurrency", 0)
                    if w.get("status") != "ok":
                        cols = " | ".join(["-"] * (9 if norm_r else 8))
                        lines.append(f"| {b} | `{w.get('status')}` ({w.get('reason', '')}) | {cols} |")
                        continue
                    s = w.get("summary") or {}
                    if norm_r:
                        lines.append(
                            f"| {b} | ok | {_fmt(s.get('step_latency_mean_ms'), 2)} | {_fmt(s.get('steady_cadence_ms'), 2)} | "
                            f"{_fmt(s.get('host_gap_ms'), 2)} | {_fmt(s.get('norm_decode_tokens_per_second'), 1)} | "
                            f"{_fmt(s.get('norm_tpot_ms'), 2)} | {_fmt(s.get('steady_decode_tokens_per_second'), 1)} | "
                            f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | {s.get('steady_steps', 0)} | "
                            f"{_fmt_pct(s.get('lifetime_max_pressure_ratio'), 1)} |"
                        )
                    else:
                        lines.append(
                            f"| {b} | ok | {_fmt(s.get('step_latency_mean_ms'), 2)} | {_fmt(s.get('steady_cadence_ms'), 2)} | "
                            f"{_fmt(s.get('host_gap_ms'), 2)} | {_fmt(s.get('steady_decode_tokens_per_second'), 1)} | "
                            f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | {_fmt(s.get('tokens_per_round'), 2)} | "
                            f"{s.get('steady_steps', 0)} | {_fmt_pct(s.get('lifetime_max_pressure_ratio'), 1)} |"
                        )
                lines.append("")

        overhead = step_data.get("overhead_vs_none") or []
        if overhead:
            lines.append("### Speculative Step Overhead & Break-Even Acceptance (`spec / none`)")
            lines.append("")
            lines.append("| Context | B | `none` Step (ms) | `spec` Step (ms) | Overhead Ratio (`spec/none`) | Break-Even Tok/Round |")
            lines.append("|---|---|---|---|---|---|")
            for row in overhead:
                lines.append(
                    f"| {row['context_tokens']:,} | {row['batch']} | {_fmt(row['none_step_ms'], 2)} | "
                    f"{_fmt(row['spec_step_ms'], 2)} | {_fmt(row['step_overhead_ratio'], 2, '×')} | "
                    f"{_fmt(row['breakeven_tokens_per_round'], 2)} |"
                )
            lines.append("")

    # Track A — Peak Saturation (Upper-Bound Showcase Ceiling)
    sat = suites_data.get("saturation")
    if isinstance(sat, dict) and sat.get("waves"):
        lines.append("## Peak Saturation (`saturation` — Upper-Bound Showcase Reference)")
        lines.append("")
        lines.append(
            f"- Single highest-acceptance workload: `{sat.get('fixture', 'config_transcode')}` "
            f"(90-record deterministic JSONL->TOML transcode; `ignore_eos=false`, `max_tokens={sat.get('max_tokens', '-')}`, "
            "`temperature=0.2, top_p=0.95, presence_penalty=0.0`). "
            "Upper-bound ceiling reference only — do not conflate with realistic `agentic` throughput."
        )
        lines.append("")
        lines.append(
            "| B | Status | Steady @ B (tok/s) | Speedup vs B=1 | Step (ms) | Cadence (ms) | "
            "Wave Acc (%) | Tok/Round | Steady Steps | Makespan (s) | Early Stops |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for w in sat["waves"]:
            b = w.get("concurrency", 0)
            if w.get("status") != "ok":
                lines.append(f"| {b} | `{w.get('status')}` ({w.get('reason', '')}) | - | - | - | - | - | - | - | - | - |")
                continue
            s = w.get("summary") or {}
            lines.append(
                f"| {b} | ok | {_fmt(s.get('steady_decode_tokens_per_second'), 1)} | "
                f"{_fmt(s.get('speedup_vs_b1'), 2, '×')} | {_fmt(s.get('step_latency_mean_ms'), 2)} | "
                f"{_fmt(s.get('steady_cadence_ms'), 2)} | {_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | "
                f"{_fmt(s.get('tokens_per_round'), 2)} | {s.get('steady_steps', 0)} | "
                f"{_fmt(s.get('makespan_s'), 2)} | {s.get('early_stop_count', 0)}/{b} |"
            )
        lines.append("")

    # Track B — Cluster SLA Prefill
    sla_pf = suites_data.get("sla_prefill")
    if isinstance(sla_pf, dict) and sla_pf.get("points"):
        lines.append("## Cluster Prefill SLA (`sla_prefill`)")
        lines.append("")
        lines.append(
            "| Target ISL | Target Hit | Actual Hit | C | Status | Computed Prefill (tok/s) | "
            "Per-Rank Prefill (tok/s) | Effective Input (tok/s) | Server TTFT p50/p95 (ms) | Client TTFT p50/p95 (ms) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for pt in sla_pf["points"]:
            isl = f"{pt.get('target_isl', 0):,}"
            thit = _fmt_pct(pt.get("target_hit_ratio"), 0)
            c_val = pt.get("concurrency", 0)
            if pt.get("status") != "ok":
                lines.append(f"| {isl} | {thit} | - | {c_val} | `{pt.get('status')}` ({pt.get('reason', '')}) | - | - | - | - | - |")
                continue
            s = pt.get("summary") or {}
            hit_tag = _fmt_pct(s.get("actual_prefix_hit_rate"), 1) + ("" if s.get("hit_ratio_ok") else " (!)")
            lines.append(
                f"| {isl} | {thit} | {hit_tag} | {c_val} | ok | "
                f"{_fmt(s.get('computed_prefill_tokens_per_second'), 1)} | "
                f"{_fmt(s.get('computed_prefill_tokens_per_second_per_rank'), 1)} | "
                f"{_fmt(s.get('effective_input_tokens_per_second'), 1)} | "
                f"{_fmt(s.get('server_ttft_ms_p50'), 1)} / {_fmt(s.get('server_ttft_ms_p95'), 1)} | "
                f"{_fmt(s.get('client_ttft_ms_p50'), 1)} / {_fmt(s.get('client_ttft_ms_p95'), 1)} |"
            )
        lines.append("")

    # Track B — Cluster SLA Decode
    sla_dec = suites_data.get("sla_decode")
    if isinstance(sla_dec, dict) and sla_dec.get("waves"):
        lines.append("## Cluster Decode SLA (`sla_decode`)")
        lines.append("")
        lines.append(
            f"- `ISL={sla_dec.get('target_isl', 0):,}`, `decode_tokens={sla_dec.get('decode_tokens')}`, "
            f"`prefix_hit_target={_fmt_pct(sla_dec.get('prefix_hit_ratio'), 1)}`, "
            f"`world={sla_dec.get('world_size')}`, `dp={sla_dec.get('dp_size')}`, "
            f"`spec={sla_dec.get('speculative_mode')}`(K=`{sla_dec.get('draft_tokens')}`, "
            f"adaptive=`{sla_dec.get('speculative_adaptive')}`), "
            f"`norm_tokens_per_step={sla_dec.get('norm_tokens_per_step')}`"
            + (f", `SLA TPOT <= {sla_dec.get('sla_tpot_ms')} ms`" if sla_dec.get("sla_tpot_ms") else "")
        )
        lines.append("")
        lines.append(
            "| CC | B_local | Status | Step (ms) | Cadence (ms) | Norm TPS (Total / Rank) | Norm TPOT (ms) | "
            "Real TPS (Total / Rank) | Wave Acc (%) | Prefix Hit (%) | Bucket | Preempt |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for w in sla_dec["waves"]:
            cc = w.get("concurrency", 0)
            bl = _fmt(w.get("local_batch"), 1)
            if w.get("status") != "ok":
                lines.append(f"| {cc} | {bl} | `{w.get('status')}` ({w.get('reason', '')}) | - | - | - | - | - | - | - | - | - |")
                continue
            s = w.get("summary") or {}
            sla_badge = ""
            if s.get("sla_tpot_pass") is True:
                sla_badge = " PASS"
            elif s.get("sla_tpot_pass") is False:
                sla_badge = " FAIL"
            real_tot = s.get("steady_decode_tokens_per_second") or s.get("aggregate_decode_tokens_per_second")
            lines.append(
                f"| {cc} | {bl} | ok | {_fmt(s.get('step_latency_mean_ms'), 2)} | "
                f"{_fmt(s.get('steady_cadence_ms'), 2)} | "
                f"{_fmt(s.get('norm_decode_tokens_per_second'), 1)} / {_fmt(s.get('norm_decode_tokens_per_second_per_rank'), 1)} | "
                f"{_fmt(s.get('norm_tpot_ms'), 2)}{sla_badge} | "
                f"{_fmt(real_tot, 1)} / {_fmt(s.get('real_decode_tokens_per_second_per_rank'), 1)} | "
                f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | "
                f"{_fmt_pct(s.get('actual_prefix_hit_rate'), 1)} | "
                f"`{s.get('bucket_match_kind', '-')}`({s.get('bucket_matched_batch', '-')}) | "
                f"{s.get('preemptions', 0)} |"
            )
        lines.append("")

    # Track B — Online Domain Drift (EPLB)
    sla_dr = suites_data.get("sla_drift")
    if isinstance(sla_dr, dict) and sla_dr.get("stages"):
        lines.append("## Multi-Domain Online Drift (`sla_drift` — EPLB Dynamic Convergence)")
        lines.append("")
        lines.append(
            "| Stage | Domain | CC | Status | Step (ms) | Cadence (ms) | Norm TPS | Real TPS | Wave Acc (%) | Preempt |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for st in sla_dr["stages"]:
            s = st.get("summary") or {}
            lines.append(
                f"| `{st.get('stage')}` | `{st.get('domain')}` | {st.get('concurrency')} | {st.get('status')} | "
                f"{_fmt(s.get('step_latency_mean_ms'), 2)} | {_fmt(s.get('steady_cadence_ms'), 2)} | "
                f"{_fmt(s.get('norm_decode_tokens_per_second'), 1)} | {_fmt(s.get('real_decode_tokens_per_second'), 1)} | "
                f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | {s.get('preemptions', 0)} |"
            )
        lines.append("")

    # Completion & Quality Outcomes
    quality_summary = results.get("quality_summary") or {}
    lines.append("## Completion & Quality Audit")
    lines.append("")
    lines.append(
        f"- **Total Requests**: `{quality_summary.get('total_requests', 0)}` | "
        f"**Clean Audit**: `{quality_summary.get('clean_requests', 0)}` | "
        f"**Flagged**: `{quality_summary.get('flagged_requests', 0)}`"
    )
    fr_counts = quality_summary.get("finish_reasons") or {}
    if fr_counts:
        lines.append("- **Finish Reasons**: " + ", ".join(f"`{k}`={v}" for k, v in sorted(fr_counts.items())))
    flag_counts = quality_summary.get("flag_counts") or {}
    if flag_counts:
        lines.append("- **Audit Flags**: " + ", ".join(f"`{k}`={v}" for k, v in sorted(flag_counts.items())))
    flagged_samples = quality_summary.get("flagged_samples") or []
    if flagged_samples:
        lines.append("")
        lines.append("| Suite | Sample ID | Finish Reason | Prompt / Completion | Flags | Error |")
        lines.append("|---|---|---|---|---|---|")
        for item in flagged_samples[:40]:
            lines.append(
                f"| `{item.get('suite', '-')}` | `{item.get('sample_id', '-')}` | "
                f"`{item.get('finish_reason', '-')}` | "
                f"{item.get('prompt_tokens', 0)} / {item.get('completion_tokens', 0)} | "
                f"`{', '.join(item.get('flags') or [])}` | `{(item.get('error') or '')[:80]}` |"
            )
    lines.append("")
    return "\n".join(lines)
