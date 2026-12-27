"""CLI entrypoint for NInfer dual-track serving benchmarks (workstation & cluster SLA)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import re
import sys
from pathlib import Path
from typing import Any

from .http_client import AsyncHttpClient
from .report import write_artifacts
from .server import (
    GpuTelemetrySampler,
    ManagedServer,
    check_vram_headroom,
    collect_git_metadata,
    collect_gpu_snapshot,
    pick_free_port,
)
from .suites_common import aggregate_quality_outcomes, collect_anomalies, _topology_dims
from .suites_sla import run_sla_decode_suite, run_sla_drift_suite, run_sla_prefill_suite
from .suites_workstation import (
    compute_step_overhead_comparison,
    run_agentic_suite,
    run_context_suite,
    run_saturation_suite,
    run_step_suite,
)

WORKSTATION_SUITES = ("context", "agentic", "step", "saturation")
SLA_SUITES = ("sla_prefill", "sla_decode", "sla_drift")
ALL_SUITES = WORKSTATION_SUITES + SLA_SUITES

WORKSTATION_PROFILES: dict[str, dict[str, Any]] = {
    "dev": {
        "seeds": [101],
        "context_lengths": [8192, 32768, 131072],
        "context_max_tokens": 128,
        "context_run_spec": False,
        "agentic_concurrencies": [1, 4],
        "step_context_lengths": [2048],
        "step_none_context_lengths": [2048],
        "step_batches": [1, 4, 8],
        "step_decode_tokens": 128,
        "saturation_batches": [1, 4, 8],
        "saturation_max_tokens": 512,
    },
    "release": {
        "seeds": [101, 202, 303],
        "context_lengths": [8192, 32768, 65536, 131072, 262144],
        "context_max_tokens": 128,
        "context_run_spec": True,
        "agentic_concurrencies": [1, 2, 4, 8],
        "step_context_lengths": [2048, 32768],
        "step_none_context_lengths": [2048],
        "step_batches": [1, 2, 4, 8, 16, 32],
        "step_decode_tokens": 256,
        "saturation_batches": [1, 2, 4, 8, 16, 32],
        "saturation_max_tokens": 4096,
    },
}


def _parse_int_csv(val: str) -> list[int]:
    out = [int(part.strip()) for part in val.split(",") if part.strip()]
    if not out:
        raise ValueError(f"Expected non-empty integer CSV, got {val!r}")
    return out


def _parse_float_csv(val: str) -> list[float]:
    out = [float(part.strip()) for part in val.split(",") if part.strip()]
    if not out:
        raise ValueError(f"Expected non-empty float CSV, got {val!r}")
    return out


def _parse_suites(val: str, *, track: str) -> list[str]:
    allowed = WORKSTATION_SUITES if track == "workstation" else SLA_SUITES
    if val.strip().lower() == "all":
        return list(allowed)
    chosen = [s.strip().lower() for s in val.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown suite(s) {unknown} for --track {track}. Valid choices: {', '.join(allowed)}"
        )
    return chosen


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-") or "model"


def _parse_drift_stages(raw: str, default_cc: int) -> list[tuple[str, str, int]]:
    if not raw.strip():
        return [
            ("code_conv1", "code", default_cc),
            ("code_conv2", "code", default_cc),
            ("code_steady", "code", default_cc),
            ("math_shift1", "math", default_cc),
            ("math_shift2", "math", default_cc),
            ("math_steady", "math", default_cc),
        ]
    out: list[tuple[str, str, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) == 2:
            out.append((parts[0].strip(), parts[1].strip(), default_cc))
        elif len(parts) == 3:
            out.append((parts[0].strip(), parts[1].strip(), int(parts[2].strip())))
        else:
            raise ValueError(f"Invalid --drift-stages entry {item!r}; expected name:domain[:cc]")
    return out


def _load_domain_files(entries: list[str]) -> dict[str, str]:
    loaded: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Invalid --domain-file {entry!r}; expected domain=/path/to/file")
        dom, fpath = entry.split("=", 1)
        loaded[dom.strip()] = Path(fpath.strip()).read_text(encoding="utf-8", errors="replace")
    return loaded


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m tools.bench.serve",
        allow_abbrev=False,
        description="NInfer native dual-track end-to-end serving benchmark suite (pure Python stdlib).",
    )
    p.add_argument(
        "--track",
        choices=("workstation", "sla"),
        default="workstation",
        help="Benchmark protocol track: workstation (context/agentic/step/saturation) or sla (sla_prefill/sla_decode/sla_drift)",
    )
    p.add_argument("--profile", choices=("dev", "release"), default="dev")
    p.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites for the chosen track, or 'all'",
    )
    p.add_argument(
        "--url",
        default="",
        help="External ninfer-serve / ninfer-router base URL (e.g. http://127.0.0.1:8000). Required for --track sla.",
    )

    # Managed server options (workstation track)
    p.add_argument("--serve-bin", default="./build/rtx5090-release/apps/ninfer-serve")
    p.add_argument("--artifact", default="", help="Path to .ninfer model artifact (managed mode)")
    p.add_argument("--ngram-artifact", default="", help="Optional companion n-gram table .ninfer override")
    p.add_argument("--model", default="", help="Served model ID (auto-detected if omitted)")
    p.add_argument("--device", type=int, default=0, help="GPU device index (default: 0)")
    p.add_argument("--kv-quant", default="fp8")
    p.add_argument("--linear-state-dtype", default="fp32", choices=("fp32", "FP32", "bf16", "BF16"))
    p.add_argument("--ngram-placement", default="auto", choices=("auto", "device", "host", "disk"))
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--max-context", default="auto")
    p.add_argument("--agentic-max-context", default="32768")
    p.add_argument("--speculative", default="none", choices=("none", "mtp", "dflash"))
    p.add_argument("--draft-tokens", type=int, default=0)
    p.add_argument("--proposal-head", default="dedicated", choices=("dedicated", "main"))
    bool_values = ("0", "1", "true", "false")
    p.add_argument("--warmup", choices=bool_values, default="1")
    p.add_argument("--graph", choices=bool_values, default="1")
    p.add_argument("--overlap", choices=bool_values, default="1")
    p.add_argument("--device-memory-budget", help="Explicit process device memory ceiling")
    p.add_argument("--device-headroom", default="auto")
    p.add_argument("--allow-low-vram-headroom", action="store_true")
    p.add_argument("--extra-serve-arg", action="append", default=[])

    # Workstation & SLA sampling mode ('auto' -> 'common' for workstation, 'sla' for Track B SLA)
    p.add_argument("--sampling", choices=("auto", "common", "sla", "greedy"), default="auto")
    p.add_argument("--seeds", default="", help="Seed count (e.g. '3') or CSV (e.g. '101,202,303')")
    p.add_argument("--concurrency", default="", help="Override agentic concurrency CSV (e.g. '1,2,4,8')")
    p.add_argument("--context-lengths", default="", help="Override context suite lengths CSV")
    p.add_argument("--context-spec", choices=("auto", "0", "1"), default="auto")
    p.add_argument("--step-context-lengths", default="", help="Override step ruler context lengths CSV (e.g. '2048,32768')")
    p.add_argument("--step-batches", default="", help="Override step ruler batch sizes CSV (e.g. '1,2,4,8,16,32')")
    p.add_argument("--step-decode-tokens", type=int, default=0)
    p.add_argument("--step-include-none", choices=("auto", "0", "1"), default="auto")
    p.add_argument("--saturation-batches", default="", help="Override saturation batch sizes CSV (e.g. '1,2,4,8,16,32')")
    p.add_argument("--saturation-max-tokens", type=int, default=0)
    p.add_argument("--reasoning-max-tokens", type=int, default=0)
    p.add_argument("--thinking-budget", type=int, default=0)
    p.add_argument("--tool-think-delay-ms", type=int, default=0)

    # Cluster / Business SLA options (--track sla, plus optional --norm-tokens-per-step on step ruler)
    p.add_argument("--norm-tokens-per-step", type=float, default=0.0, help="Fixed reference mean accepted tokens/step for norm_tps and norm_TPOT")
    p.add_argument("--sla-tpot-ms", type=float, default=0.0, help="Optional SLA TPOT ceiling in ms (e.g. 20.0 or 50.0)")
    p.add_argument("--sla-isl", type=int, default=112640, help="Primary SLA input sequence length (default: 112640 = 110 Ki)")
    p.add_argument("--sla-prefill-cold-isls", default="8192,32768,112640", help="Cold prefill ISL CSV for sla_prefill")
    p.add_argument("--sla-prefill-hit-ratio", type=float, default=0.93, help="Business high-hit target ratio for sla_prefill (default: 0.93)")
    p.add_argument("--sla-prefill-hit-concurrencies", default="1,4,8", help="Concurrencies for high-hit sla_prefill")
    p.add_argument("--sla-prefill-cold-concurrencies", default="", help="Concurrencies for cold sla_prefill (default: 1,pp_size)")
    p.add_argument("--sla-prefill-skip-cold", action="store_true", help="Run only business high-hit prefill cases")
    p.add_argument("--sla-decode-concurrencies", default="", help="Explicit total concurrencies CSV for sla_decode")
    p.add_argument("--sla-local-batches", default="4,8,16,24,32", help="Per-DP-rank batch sizes expanded by dp_size when --sla-decode-concurrencies is omitted")
    p.add_argument("--sla-decode-tokens", type=int, default=224, help="Decode tokens per request for sla_decode and sla_drift")
    p.add_argument("--sla-decode-prefix-hit", type=float, default=0.999, help="Shared prefix ratio for sla_decode seeding (0.0 = independent KV)")
    p.add_argument("--drift-concurrency", type=int, default=64, help="Default concurrency for sla_drift stages")
    p.add_argument("--drift-stages", default="", help="Custom stages CSV: name:domain[:cc],...")
    p.add_argument("--domain-file", action="append", default=[], help="Custom domain corpus file: domain=/path/to/file")

    # Telemetry, charts & output
    p.add_argument("--gpu-poll-interval-s", type=float, default=2.0, help="Under-load GPU telemetry poll interval (0 disables)")
    p.add_argument("--charts", choices=("0", "1"), default="1", help="Generate pure-stdlib SVG charts alongside report.md")
    p.add_argument("--chart-prefix", default="bench", help="Filename prefix for generated SVG charts")
    p.add_argument("--ready-timeout-s", type=float, default=240.0)
    p.add_argument("--request-timeout-s", type=float, default=600.0)
    p.add_argument("--out-dir", default="./bench_results")
    p.add_argument("--run-dir", default="")
    return p


def _resolve_seeds(raw: str, default_seeds: list[int]) -> list[int]:
    if not raw.strip():
        return list(default_seeds)
    if "," not in raw.strip():
        n = int(raw.strip())
        if n <= 0:
            raise ValueError("--seeds count must be positive")
        return [101 * (i + 1) for i in range(n)]
    return _parse_int_csv(raw)


def _build_serve_cmd(
    args: argparse.Namespace,
    *,
    port: int,
    speculative: str,
    spec_adaptive: int,
    prefix_cache: int,
    max_context: str,
    max_batch: int,
) -> list[str]:
    cmd = [
        str(args.serve_bin),
        "--artifact", str(args.artifact),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--device", str(args.device),
        "--kv-quant", str(args.kv_quant),
        "--linear-state-dtype", str(args.linear_state_dtype),
        "--ngram-placement", str(args.ngram_placement),
        "--prefill-chunk", str(args.prefill_chunk),
        "--max-batch", str(max_batch),
        "--max-context", str(max_context),
        "--speculative", str(speculative),
        "--prefix-cache", str(prefix_cache),
        "--warmup", args.warmup,
        "--graph", str(args.graph),
        "--overlap", str(args.overlap),
        "--device-headroom", str(args.device_headroom),
        "--vision", "0",
        "--status-interval", "0",
    ]
    if getattr(args, "ngram_artifact", ""):
        cmd.extend(["--ngram-artifact", str(args.ngram_artifact)])
    if args.device_memory_budget is not None:
        cmd.extend(["--device-memory-budget", args.device_memory_budget])
    if args.model:
        cmd.extend(["--model", str(args.model)])
    if speculative != "none":
        if args.draft_tokens > 0:
            cmd.extend(["--draft-tokens", str(args.draft_tokens)])
        cmd.extend(["--proposal-head", str(args.proposal_head)])
        cmd.extend(["--spec-adaptive", str(spec_adaptive)])
    for raw_arg in args.extra_serve_arg:
        cmd.append(raw_arg)
    return cmd


async def _run_workstation_external(
    args: argparse.Namespace,
    *,
    suites_req: list[str],
    cfg: dict[str, Any],
    run_id: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    client = AsyncHttpClient(args.url, timeout_s=args.request_timeout_s)
    info_resp = await client.get_json("/v1/system/info", timeout_s=15.0)
    boot_info = info_resp.data if (info_resp.status == 200 and isinstance(info_resp.data, dict)) else {}
    manifest["boot_reports"]["external"] = boot_info
    if boot_info:
        manifest["vram_checks"]["external"] = check_vram_headroom(
            boot_info, allow_low_vram=args.allow_low_vram_headroom
        )

    model_id = args.model or (boot_info.get("model") or {}).get("model_id") or "default"
    manifest["model_id"] = model_id
    spec_mode = (boot_info.get("model") or {}).get("speculative_mode") or "none"
    mode_lbl = "spec" if spec_mode != "none" else "none"
    norm_r = args.norm_tokens_per_step if args.norm_tokens_per_step > 0 else None

    suites_data: dict[str, Any] = {}
    if "context" in suites_req:
        suites_data["context"] = {
            mode_lbl: await run_context_suite(
                client,
                model_id=model_id,
                boot_info=boot_info,
                run_id=run_id,
                mode_label=mode_lbl,
                context_lengths=cfg["context_lengths"],
                seeds=cfg["seeds"],
                max_tokens=cfg["context_max_tokens"],
                sampling_mode=args.sampling,
                thinking_budget=(args.thinking_budget or None),
                timeout_s=args.request_timeout_s,
            )
        }
    if "agentic" in suites_req:
        suites_data["agentic"] = await run_agentic_suite(
            client,
            model_id=model_id,
            boot_info=boot_info,
            run_id=run_id,
            profile=args.profile,
            seeds=cfg["seeds"],
            concurrencies=cfg["agentic_concurrencies"],
            sampling_mode=args.sampling,
            reasoning_max_tokens=(args.reasoning_max_tokens or None),
            thinking_budget=(args.thinking_budget or None),
            tool_think_delay_ms=args.tool_think_delay_ms,
            timeout_s=args.request_timeout_s,
        )
    if "step" in suites_req:
        suites_data["step"] = {
            mode_lbl: await run_step_suite(
                client,
                model_id=model_id,
                boot_info=boot_info,
                run_id=run_id,
                mode_label=mode_lbl,
                context_lengths=cfg["step_context_lengths"],
                batch_sizes=cfg["step_batches"],
                decode_tokens=cfg["step_decode_tokens"],
                sampling_mode=args.sampling,
                norm_tokens_per_step=norm_r,
                thinking_budget=(args.thinking_budget or None),
                timeout_s=args.request_timeout_s,
            )
        }
    if "saturation" in suites_req:
        suites_data["saturation"] = await run_saturation_suite(
            client,
            model_id=model_id,
            boot_info=boot_info,
            run_id=run_id,
            batch_sizes=cfg["saturation_batches"],
            max_tokens=cfg["saturation_max_tokens"],
            thinking_budget=(args.thinking_budget or None),
            timeout_s=max(args.request_timeout_s, 900.0),
        )
    return suites_data


async def _run_workstation_managed(
    args: argparse.Namespace,
    *,
    suites_req: list[str],
    cfg: dict[str, Any],
    run_id: str,
    out_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if not args.artifact:
        raise ValueError("Managed mode requires --artifact <path.ninfer> (or pass --url for external mode)")

    suites_data: dict[str, Any] = {}
    has_spec = args.speculative != "none"
    run_ctx_none = "context" in suites_req
    run_ctx_spec = "context" in suites_req and has_spec and cfg["context_run_spec"]
    run_step_spec = "step" in suites_req and has_spec
    run_step_none = "step" in suites_req and (not has_spec or cfg["step_include_none"])
    norm_r = args.norm_tokens_per_step if args.norm_tokens_per_step > 0 else None

    req_max_b = max(
        [args.max_batch]
        + (cfg["step_batches"] if "step" in suites_req else [])
        + (cfg["saturation_batches"] if "saturation" in suites_req else [])
        + (cfg["agentic_concurrencies"] if "agentic" in suites_req else [])
    )

    # Group 1 (`none`): speculative=none, prefix_cache=0 -> context[none] + step[none]
    if run_ctx_none or run_step_none:
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative="none",
            spec_adaptive=0,
            prefix_cache=0,
            max_context=args.max_context,
            max_batch=req_max_b,
        )
        manifest["server_commands"]["none"] = cmd
        async with ManagedServer(
            cmd, port, out_dir / "server_none.log", ready_timeout_s=args.ready_timeout_s
        ) as srv:
            manifest["boot_reports"]["none"] = srv.boot_info
            manifest["vram_checks"]["none"] = check_vram_headroom(
                srv.boot_info, allow_low_vram=args.allow_low_vram_headroom
            )
            model_id = args.model or (srv.boot_info.get("model") or {}).get("model_id") or "default"
            manifest["model_id"] = model_id
            client = AsyncHttpClient(srv.base_url, timeout_s=args.request_timeout_s)

            if run_ctx_none:
                suites_data.setdefault("context", {})["none"] = await run_context_suite(
                    client,
                    model_id=model_id,
                    boot_info=srv.boot_info,
                    run_id=run_id,
                    mode_label="none",
                    context_lengths=cfg["context_lengths"],
                    seeds=cfg["seeds"],
                    max_tokens=cfg["context_max_tokens"],
                    sampling_mode=args.sampling,
                    thinking_budget=(args.thinking_budget or None),
                    timeout_s=args.request_timeout_s,
                )
            if run_step_none:
                none_ctxs = cfg["step_none_context_lengths"] if has_spec else cfg["step_context_lengths"]
                suites_data.setdefault("step", {})["none"] = await run_step_suite(
                    client,
                    model_id=model_id,
                    boot_info=srv.boot_info,
                    run_id=run_id,
                    mode_label="none",
                    context_lengths=none_ctxs,
                    batch_sizes=cfg["step_batches"],
                    decode_tokens=cfg["step_decode_tokens"],
                    sampling_mode=args.sampling,
                    norm_tokens_per_step=None,
                    thinking_budget=(args.thinking_budget or None),
                    timeout_s=args.request_timeout_s,
                )

    # Group 2 (`step_spec`): speculative=<spec>, spec_adaptive=0 (FIXED K!), prefix_cache=0 -> step[spec]
    if run_step_spec:
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative=args.speculative,
            spec_adaptive=0,
            prefix_cache=0,
            max_context=args.max_context,
            max_batch=req_max_b,
        )
        manifest["server_commands"]["step_spec"] = cmd
        async with ManagedServer(
            cmd, port, out_dir / "server_step_spec.log", ready_timeout_s=args.ready_timeout_s
        ) as srv:
            manifest["boot_reports"]["step_spec"] = srv.boot_info
            manifest["vram_checks"]["step_spec"] = check_vram_headroom(
                srv.boot_info, allow_low_vram=args.allow_low_vram_headroom
            )
            model_id = args.model or (srv.boot_info.get("model") or {}).get("model_id") or "default"
            manifest["model_id"] = model_id
            client = AsyncHttpClient(srv.base_url, timeout_s=args.request_timeout_s)

            suites_data.setdefault("step", {})["spec"] = await run_step_suite(
                client,
                model_id=model_id,
                boot_info=srv.boot_info,
                run_id=run_id,
                mode_label="spec",
                context_lengths=cfg["step_context_lengths"],
                batch_sizes=cfg["step_batches"],
                decode_tokens=cfg["step_decode_tokens"],
                sampling_mode=args.sampling,
                norm_tokens_per_step=norm_r,
                thinking_budget=(args.thinking_budget or None),
                timeout_s=args.request_timeout_s,
            )

    if "step" in suites_data:
        overhead = compute_step_overhead_comparison(suites_data["step"])
        if overhead:
            suites_data["step"]["overhead_vs_none"] = overhead

    # Group 3 (`agentic`): speculative=<spec>, spec_adaptive=1, prefix_cache=1 -> agentic
    if "agentic" in suites_req:
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative=args.speculative,
            spec_adaptive=1,
            prefix_cache=1,
            max_context=args.agentic_max_context,
            max_batch=req_max_b,
        )
        manifest["server_commands"]["agentic"] = cmd
        async with ManagedServer(
            cmd, port, out_dir / "server_agentic.log", ready_timeout_s=args.ready_timeout_s
        ) as srv:
            manifest["boot_reports"]["agentic"] = srv.boot_info
            manifest["vram_checks"]["agentic"] = check_vram_headroom(
                srv.boot_info, allow_low_vram=args.allow_low_vram_headroom
            )
            model_id = args.model or (srv.boot_info.get("model") or {}).get("model_id") or "default"
            manifest["model_id"] = model_id
            client = AsyncHttpClient(srv.base_url, timeout_s=args.request_timeout_s)

            suites_data["agentic"] = await run_agentic_suite(
                client,
                model_id=model_id,
                boot_info=srv.boot_info,
                run_id=run_id,
                profile=args.profile,
                seeds=cfg["seeds"],
                concurrencies=cfg["agentic_concurrencies"],
                sampling_mode=args.sampling,
                reasoning_max_tokens=(args.reasoning_max_tokens or None),
                thinking_budget=(args.thinking_budget or None),
                tool_think_delay_ms=args.tool_think_delay_ms,
                timeout_s=args.request_timeout_s,
            )

    # Group 4 (`peak`): speculative=<spec>, spec_adaptive=1, prefix_cache=0 -> context[spec] + saturation
    if run_ctx_spec or ("saturation" in suites_req):
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative=args.speculative,
            spec_adaptive=1,
            prefix_cache=0,
            max_context=args.max_context,
            max_batch=req_max_b,
        )
        manifest["server_commands"]["peak"] = cmd
        async with ManagedServer(
            cmd, port, out_dir / "server_peak.log", ready_timeout_s=args.ready_timeout_s
        ) as srv:
            manifest["boot_reports"]["peak"] = srv.boot_info
            manifest["vram_checks"]["peak"] = check_vram_headroom(
                srv.boot_info, allow_low_vram=args.allow_low_vram_headroom
            )
            model_id = args.model or (srv.boot_info.get("model") or {}).get("model_id") or "default"
            manifest["model_id"] = model_id
            client = AsyncHttpClient(srv.base_url, timeout_s=args.request_timeout_s)

            if run_ctx_spec:
                suites_data.setdefault("context", {})["spec"] = await run_context_suite(
                    client,
                    model_id=model_id,
                    boot_info=srv.boot_info,
                    run_id=run_id,
                    mode_label="spec",
                    context_lengths=cfg["context_lengths"],
                    seeds=cfg["seeds"],
                    max_tokens=cfg["context_max_tokens"],
                    sampling_mode=args.sampling,
                    thinking_budget=(args.thinking_budget or None),
                    timeout_s=args.request_timeout_s,
                )
            if "saturation" in suites_req:
                suites_data["saturation"] = await run_saturation_suite(
                    client,
                    model_id=model_id,
                    boot_info=srv.boot_info,
                    run_id=run_id,
                    batch_sizes=cfg["saturation_batches"],
                    max_tokens=cfg["saturation_max_tokens"],
                    thinking_budget=(args.thinking_budget or None),
                    timeout_s=max(args.request_timeout_s, 900.0),
                )

    return suites_data


async def _run_sla_external(
    args: argparse.Namespace,
    *,
    suites_req: list[str],
    run_id: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if not args.url:
        raise ValueError("--track sla requires --url <http://host:port> pointing to a running Prefill, Decode, or Router endpoint")
    client = AsyncHttpClient(args.url, timeout_s=args.request_timeout_s)
    info_resp = await client.get_json("/v1/system/info", timeout_s=15.0)
    boot_info = info_resp.data if (info_resp.status == 200 and isinstance(info_resp.data, dict)) else {}
    manifest["boot_reports"]["external"] = boot_info

    model_id = args.model or (boot_info.get("model") or {}).get("model_id") or "default"
    manifest["model_id"] = model_id
    _, dp_size, pp_size = _topology_dims(boot_info)
    norm_r = args.norm_tokens_per_step if args.norm_tokens_per_step > 0 else 3.2
    sla_tpot = args.sla_tpot_ms if args.sla_tpot_ms > 0 else None

    suites_data: dict[str, Any] = {}
    if "sla_prefill" in suites_req:
        cases: list[tuple[int, float, int]] = []
        hit_concs = _parse_int_csv(args.sla_prefill_hit_concurrencies)
        for c in hit_concs:
            cases.append((args.sla_isl, args.sla_prefill_hit_ratio, c))
        if not args.sla_prefill_skip_cold:
            cold_isls = _parse_int_csv(args.sla_prefill_cold_isls)
            cold_concs = (
                _parse_int_csv(args.sla_prefill_cold_concurrencies)
                if args.sla_prefill_cold_concurrencies.strip()
                else sorted({1, pp_size})
            )
            for isl in cold_isls:
                for c in cold_concs:
                    cases.append((isl, 0.0, c))
        suites_data["sla_prefill"] = await run_sla_prefill_suite(
            client,
            model_id=model_id,
            boot_info=boot_info,
            run_id=run_id,
            cases=cases,
            timeout_s=max(args.request_timeout_s, 900.0),
        )

    if "sla_decode" in suites_req:
        if args.sla_decode_concurrencies.strip():
            ccs = _parse_int_csv(args.sla_decode_concurrencies)
        else:
            local_bs = _parse_int_csv(args.sla_local_batches)
            ccs = [b * dp_size for b in local_bs]
        suites_data["sla_decode"] = await run_sla_decode_suite(
            client,
            model_id=model_id,
            boot_info=boot_info,
            run_id=run_id,
            target_isl=args.sla_isl,
            concurrencies=ccs,
            decode_tokens=args.sla_decode_tokens,
            prefix_hit_ratio=args.sla_decode_prefix_hit,
            norm_tokens_per_step=norm_r,
            sla_tpot_ms=sla_tpot,
            sampling_mode=args.sampling,
            timeout_s=max(args.request_timeout_s, 1200.0),
        )

    if "sla_drift" in suites_req:
        stages = _parse_drift_stages(args.drift_stages, args.drift_concurrency)
        domain_texts = _load_domain_files(args.domain_file)
        suites_data["sla_drift"] = await run_sla_drift_suite(
            client,
            model_id=model_id,
            boot_info=boot_info,
            run_id=run_id,
            stages_spec=stages,
            decode_tokens=args.sla_decode_tokens,
            norm_tokens_per_step=norm_r,
            domain_texts=domain_texts,
            sampling_mode=args.sampling,
            timeout_s=max(args.request_timeout_s, 1200.0),
        )

    return suites_data


async def run_cli_async(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.sampling == "auto":
        args.sampling = "sla" if args.track == "sla" else "common"
    suites_req = _parse_suites(args.suite, track=args.track)

    cfg: dict[str, Any] = {}
    if args.track == "workstation":
        cfg = dict(WORKSTATION_PROFILES[args.profile])
        cfg["seeds"] = _resolve_seeds(args.seeds, cfg["seeds"])
        if args.context_lengths:
            cfg["context_lengths"] = _parse_int_csv(args.context_lengths)
        if args.concurrency:
            cfg["agentic_concurrencies"] = _parse_int_csv(args.concurrency)
        if args.step_context_lengths:
            cfg["step_context_lengths"] = _parse_int_csv(args.step_context_lengths)
        if args.step_batches:
            cfg["step_batches"] = _parse_int_csv(args.step_batches)
        if args.step_decode_tokens > 0:
            cfg["step_decode_tokens"] = int(args.step_decode_tokens)
        if args.step_include_none == "1":
            cfg["step_include_none"] = True
        elif args.step_include_none == "0":
            cfg["step_include_none"] = False
        else:
            cfg["step_include_none"] = (args.profile == "release")
        if args.saturation_batches:
            cfg["saturation_batches"] = _parse_int_csv(args.saturation_batches)
        if args.saturation_max_tokens > 0:
            cfg["saturation_max_tokens"] = int(args.saturation_max_tokens)
        if args.context_spec == "1":
            cfg["context_run_spec"] = True
        elif args.context_spec == "0":
            cfg["context_run_spec"] = False
        if args.thinking_budget > 0:
            cfg["thinking_budget"] = int(args.thinking_budget)

    now_utc = dt.datetime.now(dt.timezone.utc)
    run_id = now_utc.strftime("%Y%m%d_%H%M%S")
    label_src = args.model or (Path(args.artifact).stem if args.artifact else "external")
    out_dir = (
        Path(args.run_dir)
        if args.run_dir
        else Path(args.out_dir) / f"{run_id}_{_slugify(label_src)}_{args.track}_{args.profile}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parents[3]
    is_local_gpu = not args.url and args.gpu_poll_interval_s > 0
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": now_utc.isoformat(),
        "track": args.track,
        "profile": args.profile,
        "mode": "external" if args.url else "managed",
        "external_url": args.url or None,
        "sampling": args.sampling,
        "suites_requested": suites_req,
        "effective_config": cfg,
        "cli_argv": list(sys.argv[1:] if argv is None else argv),
        "model_id": args.model or None,
        "git": collect_git_metadata(repo_root),
        "gpu_snapshot": collect_gpu_snapshot(args.device) if not args.url else None,
        "gpu_telemetry": None,
        "server_commands": {},
        "boot_reports": {},
        "vram_checks": {},
    }

    async with GpuTelemetrySampler(
        device_id=args.device,
        interval_s=args.gpu_poll_interval_s if args.gpu_poll_interval_s > 0 else 2.0,
        enabled=is_local_gpu,
    ) as sampler:
        if args.track == "sla":
            suites_data = await _run_sla_external(
                args, suites_req=suites_req, run_id=run_id, manifest=manifest
            )
        elif args.url:
            suites_data = await _run_workstation_external(
                args, suites_req=suites_req, cfg=cfg, run_id=run_id, manifest=manifest
            )
        else:
            suites_data = await _run_workstation_managed(
                args, suites_req=suites_req, cfg=cfg, run_id=run_id, out_dir=out_dir, manifest=manifest
            )
    manifest["gpu_telemetry"] = sampler.summary()

    quality_summary = aggregate_quality_outcomes(suites_data)
    anomalies = collect_anomalies(manifest=manifest, suites_data=suites_data)
    results = {
        "run_id": run_id,
        "track": args.track,
        "profile": args.profile,
        "suites": suites_data,
        "quality_summary": quality_summary,
        "anomalies": anomalies,
    }
    manifest_p, results_p, report_p, chart_ps = write_artifacts(
        out_dir,
        manifest=manifest,
        results=results,
        generate_svg=(args.charts == "1"),
        chart_prefix=args.chart_prefix,
    )
    print(f"Benchmark complete:\n  manifest: {manifest_p}\n  results:  {results_p}\n  report:   {report_p}")
    for cp in chart_ps:
        print(f"  chart:    {cp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run_cli_async(argv))


if __name__ == "__main__":
    raise SystemExit(main())
