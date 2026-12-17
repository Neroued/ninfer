"""Artifact writers: manifest.json, results.json (schema_version=2), and report.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION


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


def write_artifacts(
    out_dir: Path,
    *,
    manifest: dict[str, Any],
    results: dict[str, Any],
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_payload = {"schema_version": SCHEMA_VERSION, **results}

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
    return manifest_path, results_path, report_path


def _pick_primary_boot(manifest: dict[str, Any]) -> dict[str, Any]:
    boots = manifest.get("boot_reports") or {}
    for key in ("peak", "none", "agentic", "external"):
        if key in boots and isinstance(boots[key], dict) and boots[key]:
            return boots[key]
    for v in boots.values():
        if isinstance(v, dict) and v:
            return v
    return {}


def render_markdown_report(*, manifest: dict[str, Any], results: dict[str, Any]) -> str:
    lines: list[str] = []
    boot = _pick_primary_boot(manifest)
    hw = boot.get("hardware") or {}
    model = boot.get("model") or {}
    mem = boot.get("memory") or {}
    topo = boot.get("topology") or {}
    git = manifest.get("git") or {}
    gpu = manifest.get("gpu_snapshot") or {}

    model_name = model.get("model_id") or manifest.get("model_id") or "unknown"
    profile = manifest.get("profile", "custom")
    lines.append(f"# NInfer v2 Serving Benchmark Report — `{model_name}` (`{profile}`)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{manifest.get('timestamp_utc', '-')}`")
    lines.append(
        f"- **Git**: `{git.get('branch', '-')}` @ `{(git.get('commit') or '-')[:12]}`"
        f"{' (dirty)' if git.get('dirty') else ''}"
    )
    lines.append(f"- **Mode**: `{manifest.get('mode', '-')}` | **Sampling**: `{manifest.get('sampling', '-')}`")
    lines.append(f"- **Suites**: `{', '.join(manifest.get('suites_requested') or [])}`")
    lines.append("")

    # Section 1: Hardware & Deployment Summary
    lines.append("## 1. Hardware & Deployment Summary")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    dev_name = hw.get("device_name") or gpu.get("name") or "-"
    cc = hw.get("compute_capability") or "-"
    unified = hw.get("unified_memory")
    lines.append(f"| Device | `{dev_name}` (CC `{cc}`, unified_memory=`{unified}`) |")
    if gpu:
        lines.append(
            f"| GPU Pre-Run Snapshot | SM `{gpu.get('sm_clock_mhz', '-')}` MHz, "
            f"Mem `{gpu.get('mem_clock_mhz', '-')}` MHz, "
            f"`{gpu.get('temperature_c', '-')}` C, `{gpu.get('power_draw_w', '-')}` W, "
            f"driver `{gpu.get('driver_version', '-')}` |"
        )
    if topo:
        lines.append(
            f"| Topology | world=`{topo.get('world_size', 1)}`, "
            f"tp=`{topo.get('tp_size', topo.get('tp', 1))}`, "
            f"pp=`{topo.get('pp_size', topo.get('pp', 1))}`, "
            f"dp=`{topo.get('dp_size', topo.get('dp', 1))}`, "
            f"adp=`{topo.get('adp_size', topo.get('adp', 1))}`, "
            f"ep=`{topo.get('ep_size', topo.get('ep', 1))}`, "
            f"comm=`{hw.get('comm_backend', '-')}` |"
        )
    if model:
        ngram_fmt = model.get("ngram_format")
        ngram_fmt_str = (
            f", ngram_format=`{ngram_fmt}`" if ngram_fmt and ngram_fmt != "none" else ""
        )
        lines.append(
            f"| Model & Quant | `{model.get('architecture', '-')}`, "
            f"kv_quant=`{model.get('kv_quant', '-')}`, "
            f"linear_state_dtype=`{model.get('linear_state_dtype', '-')}`, "
            f"prefix_cache=`{model.get('prefix_cache', '-')}`, "
            f"ngram_placement=`{model.get('ngram_placement', '-')}`{ngram_fmt_str} |"
        )
        lines.append(
            f"| Engine Limits | max_context=`{model.get('max_context_tokens', '-')}`, "
            f"max_batch=`{model.get('max_batch_size', '-')}`, "
            f"prefill_chunk=`{model.get('prefill_chunk_tokens', '-')}`, "
            f"graph=`{model.get('graph_enabled', '-')}`, overlap=`{model.get('overlap_enabled', '-')}` |"
        )
    timings = boot.get("startup_timings_ms") or {}
    if timings:
        lines.append(
            f"| Model startup ({boot.get('model_startup_scope', '-')}) | "
            f"load {_fmt(timings.get('model_load'))} ms, warmup {_fmt(timings.get('warmup_total'))} ms, "
            f"graphs captured {boot.get('warmup_graphs_captured', '-')} |"
        )
    if mem:
        state_str = (
            f", state_slots=`{mem.get('max_state_slots_peak')}`"
            if mem.get("max_state_slots_peak")
            else ""
        )
        lines.append(
            f"| Memory Ledger | total `{_gib(mem.get('device_total_bytes'))}`, "
            f"weights `{_gib(mem.get('device_weights_bytes'))}`, "
            f"arena `{_gib(mem.get('device_arena_bytes'))}`, "
            f"free_post_boot `{_gib(mem.get('device_free_post_boot_bytes'))}`, "
            f"kv_peak_tokens=`{mem.get('kv_capacity_tokens_peak', '-')}`{state_str} |"
        )

    boots = manifest.get("boot_reports") or {}
    if len(boots) > 1:
        grp_parts = []
        for gname, gboot in boots.items():
            gm = (gboot or {}).get("model") or {}
            gmem = (gboot or {}).get("memory") or {}
            grp_parts.append(
                f"`{gname}`(spec={gm.get('speculative_mode', '-')}, "
                f"prefix_cache={gm.get('prefix_cache', '-')}, "
                f"max_ctx={gm.get('max_context_tokens', '-')}, "
                f"free={_gib(gmem.get('device_free_post_boot_bytes'))})"
            )
        lines.append(f"| Managed Server Groups | {'; '.join(grp_parts)} |")

    vram_checks = manifest.get("vram_checks") or {}
    low_groups = [k for k, v in vram_checks.items() if isinstance(v, dict) and v.get("low_vram_headroom")]
    if low_groups:
        lines.append(
            f"| VRAM Headroom Warning | LOW HEADROOM (<512 MiB) overridden on groups: `{', '.join(low_groups)}` |"
        )
    lines.append("")

    lines.append(
        "Rates marked ± show the sample standard deviation across requests. "
        "A dash means no sample. Mean acceptance weights requests equally. "
        "Wave acceptance divides total accepted drafts by total proposed drafts. "
        "Aggregate decode includes the full wave duration. Steady decode uses consecutive "
        "unpreempted pure decode commits at the specified batch size."
    )
    lines.append("")
    suites_data = results.get("suites") or {}

    # Section 2: Suite A — Context
    ctx_runs = suites_data.get("context") or {}
    if ctx_runs:
        lines.append("## 2. Suite A — Long-Context Profile (`context`)")
        lines.append("")
        for mode_label, run_data in ctx_runs.items():
            lines.append(f"### Mode: `{mode_label}`")
            lines.append("")
            if mode_label == "spec":
                lines.append(
                    "| Target | Status | Prompt (avg) | Prefill (tok/s) | Server TTFT (ms) | "
                    "Client TTFT (ms) | Decode (tok/s) | TPOT (ms) | Mean Acceptance (%) | Tokens/Round | Needle |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            else:
                lines.append(
                    "| Target | Status | Prompt (avg) | Prefill (tok/s) | Server TTFT (ms) | "
                    "Client TTFT (ms) | Decode (tok/s) | TPOT (ms) | Cold Cache |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|")
            for pt in run_data.get("points") or []:
                tgt = f"{pt.get('target_tokens', 0):,}"
                st = pt.get("status", "-")
                if st != "ok":
                    reason = pt.get("reason", "")
                    if mode_label == "spec":
                        lines.append(f"| {tgt} | `{st}` ({reason}) | - | - | - | - | - | - | - | - | - |")
                    else:
                        lines.append(f"| {tgt} | `{st}` ({reason}) | - | - | - | - | - | - | - |")
                    continue
                s = pt.get("summary") or {}
                p_avg = _fmt(s.get("prompt_tokens_mean"), 0)
                pf = _fmt_pm(s.get("prefill_tokens_per_second_mean"), s.get("prefill_tokens_per_second_stddev"), 1)
                sttft = _fmt_pm(s.get("server_ttft_ms_mean"), s.get("server_ttft_ms_stddev"), 1)
                cttft = _fmt_pm(s.get("client_ttft_ms_mean"), s.get("client_ttft_ms_stddev"), 1)
                dec = _fmt_pm(s.get("decode_tokens_per_second_mean"), s.get("decode_tokens_per_second_stddev"), 1)
                tpot = _fmt(s.get("tpot_ms_mean"), 2)
                if mode_label == "spec":
                    acc = _fmt_pct(s.get("speculative_acceptance_rate_mean"), 1)
                    tpr = _fmt(s.get("tokens_per_round_mean"), 2)
                    needle = f"{s.get('needle_hits', 0)}/{s.get('samples', 0)}"
                    lines.append(
                        f"| {tgt} | ok | {p_avg} | {pf} | {sttft} | {cttft} | {dec} | {tpot} | {acc} | {tpr} | {needle} |"
                    )
                else:
                    cold = "yes" if s.get("all_cold_prefill", False) else "CACHE_HIT"
                    lines.append(
                        f"| {tgt} | ok | {p_avg} | {pf} | {sttft} | {cttft} | {dec} | {tpot} | {cold} |"
                    )
            lines.append("")

    # Section 3: Suite B — Agentic
    agentic = suites_data.get("agentic")
    if isinstance(agentic, dict) and agentic:
        lines.append("## 3. Suite B — Modern Agentic Workload (`agentic`)")
        lines.append("")
        c1_cats = agentic.get("c1_by_category") or {}
        if c1_cats:
            lines.append("### 3.1 Single-Request (`C=1`) Breakdown by Category")
            lines.append("")
            lines.append(
                "| Category | Reqs | Prompt (avg) | Cache Hit (%) | Prefill (tok/s) | "
                "Server TTFT (ms) | Decode (tok/s) | TPOT (ms) | Mean Acceptance (%) | Tokens/Round | Reasoning Share |"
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
            lines.append("### 3.2 Multi-Turn Prefix Cache Reuse (`C=1`)")
            lines.append("")
            lines.append("| Turn Group | Reqs | Avg Prompt | Avg Cached | Prefix Hit (%) | Server TTFT Mean (ms) | Client TTFT Mean (ms) |")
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
            lines.append("### 3.3 Closed-Loop Concurrency Scaling")
            lines.append("")
            lines.append(
                "| C | Reqs | Makespan (s) | Aggregate Decode (tok/s) | Req/s | "
                "Client TTFT p50/p95 (ms) | Chunk ITL p50/p95 (ms) | "
                "Prefix Hit (%) | Wave Acceptance (%) | Full-B Steady (tok/s) | Peak KV (%) | Preempt |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for cr in concs:
                s = cr.get("summary") or {}
                c_val = cr.get("concurrency", 0)
                bucket = (cr.get("stats_delta") or {}).get("steps", {}).get("decode_by_batch", {}).get(str(c_val)) or {}
                steady_str = (
                    f"{_fmt(bucket.get('steady_decode_tokens_per_second'), 1)} ({bucket.get('steady_steps', 0)} st)"
                    if bucket.get("steady_steps", 0) > 0
                    else "-"
                )
                lines.append(
                    f"| {c_val} | {s.get('requests', 0)} | {_fmt(s.get('makespan_s'), 2)} | "
                    f"{_fmt(s.get('aggregate_decode_tokens_per_second'), 1)} | {_fmt(s.get('requests_per_second'), 2)} | "
                    f"{_fmt(s.get('client_ttft_ms_p50'), 1)} / {_fmt(s.get('client_ttft_ms_p95'), 1)} | "
                    f"{_fmt(s.get('chunk_itl_ms_p50'), 2)} / {_fmt(s.get('chunk_itl_ms_p95'), 2)} | "
                    f"{_fmt_pct(s.get('prefix_cache_hit_rate'), 1)} | "
                    f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | "
                    f"{steady_str} | "
                    f"{_fmt_pct(s.get('peak_kv_utilization'), 1)} | "
                    f"{s.get('preemptions', 0)} |"
                )
            lines.append("")

    # Section 4: Suite C — Batch
    batch_suite = suites_data.get("batch")
    if isinstance(batch_suite, dict) and batch_suite.get("waves"):
        lines.append(f"## 4. Suite C — Batch Scaling (`batch`, mode `{batch_suite['mode']}`)")
        lines.append("")
        lines.append(
            f"- Prompt calibrated target: `{batch_suite.get('prompt_tokens_target', 2048)}` tokens (cold, unique nonce), "
            f"Decode: `{batch_suite.get('decode_tokens', '-')}` tokens (`ignore_eos=true`)."
        )
        lines.append("")
        lines.append(
            "| B | Status | Makespan (s) | Aggregate Decode (tok/s) | Steady @ B (tok/s) | "
            "Per-Seq Steady (tok/s) | Steady Cadence (ms) | Step Latency (ms) | Steady Steps | Peak KV (%) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for w in batch_suite["waves"]:
            b = w.get("concurrency", 0)
            if w.get("status") != "ok":
                lines.append(f"| {b} | `{w.get('status')}` ({w.get('reason', '')}) | - | - | - | - | - | - | - | - |")
                continue
            s = w.get("summary") or {}
            steady = s.get("steady_decode_tokens_per_second")
            per_seq = steady / b if b > 0 and steady is not None else None
            lines.append(
                f"| {b} | ok | {_fmt(s.get('makespan_s'), 2)} | {_fmt(s.get('aggregate_decode_tokens_per_second'), 1)} | "
                f"{_fmt(steady, 1)} | {_fmt(per_seq, 1)} | {_fmt(s.get('steady_cadence_ms'), 2)} | "
                f"{_fmt(s.get('step_latency_mean_ms'), 2)} | {s.get('steady_steps', 0)} | "
                f"{_fmt_pct(s.get('peak_kv_utilization'), 1)} |"
            )
        lines.append("")

    # Section 5: Suite D — Peak Saturation (Ceiling Reference)
    sat = suites_data.get("saturation")
    if isinstance(sat, dict) and sat.get("waves"):
        lines.append("## 5. Suite D — Peak Saturation (Ceiling Reference, `saturation`)")
        lines.append("")
        lines.append(
            f"- Fixture: `{sat.get('fixture', 'config_transcode')}` "
            f"(deterministic 90-record JSONL->TOML transcode; `ignore_eos=false`, `max_tokens={sat.get('max_tokens', '-')}`, "
            "`temperature=0.2, top_p=0.95, presence_penalty=0.0`). "
            "Ceiling reference only — do not conflate with realistic `agentic` throughput."
        )
        lines.append("")
        lines.append(
            "| B | Status | Makespan (s) | Aggregate Decode (tok/s) | Steady @ B (tok/s) | "
            "Steady Cadence (ms) | Step Latency (ms) | Steady Steps | Wave Acceptance (%) | Tokens/Round | Early Stops |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for w in sat["waves"]:
            b = w.get("concurrency", 0)
            if w.get("status") != "ok":
                lines.append(f"| {b} | `{w.get('status')}` ({w.get('reason', '')}) | - | - | - | - | - | - | - | - | - |")
                continue
            s = w.get("summary") or {}
            lines.append(
                f"| {b} | ok | {_fmt(s.get('makespan_s'), 2)} | {_fmt(s.get('aggregate_decode_tokens_per_second'), 1)} | "
                f"{_fmt(s.get('steady_decode_tokens_per_second'), 1)} | {_fmt(s.get('steady_cadence_ms'), 2)} | "
                f"{_fmt(s.get('step_latency_mean_ms'), 2)} | {s.get('steady_steps', 0)} | "
                f"{_fmt_pct(s.get('wave_speculative_acceptance_rate'), 1)} | {_fmt(s.get('tokens_per_round'), 2)} | "
                f"{s.get('early_stop_count', 0)}/{b} |"
            )
        lines.append("")

    # Section 6: Completion & Quality Outcomes
    quality_summary = results.get("quality_summary") or {}
    lines.append("## 6. Completion & Quality Outcomes")
    lines.append("")
    lines.append(
        f"- **Total Requests**: `{quality_summary.get('total_requests', 0)}` | "
        f"**Clean Audit**: `{quality_summary.get('clean_requests', 0)}` | "
        f"**Flagged**: `{quality_summary.get('flagged_requests', 0)}`"
    )
    fr_counts = quality_summary.get("finish_reasons") or {}
    if fr_counts:
        fr_str = ", ".join(f"`{k}`={v}" for k, v in sorted(fr_counts.items()))
        lines.append(f"- **Finish Reasons**: {fr_str}")
    flag_counts = quality_summary.get("flag_counts") or {}
    if flag_counts:
        fl_str = ", ".join(f"`{k}`={v}" for k, v in sorted(flag_counts.items()))
        lines.append(f"- **Audit Flags**: {fl_str}")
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
