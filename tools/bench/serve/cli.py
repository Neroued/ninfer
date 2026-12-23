"""CLI entrypoint and managed 3-group server orchestrator for NInfer v2 serving benchmarks."""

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
    ManagedServer,
    check_vram_headroom,
    collect_git_metadata,
    collect_gpu_snapshot,
    pick_free_port,
)
from .suites import (
    aggregate_quality_outcomes,
    run_agentic_suite,
    run_batch_suite,
    run_context_suite,
    run_saturation_suite,
)

ALL_SUITES = ("context", "agentic", "batch", "saturation")

PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "dev": {
        "seeds": [101],
        "context_lengths": [8192, 32768, 131072],
        "context_max_tokens": 64,
        "context_run_spec": False,
        "agentic_concurrencies": [1, 4],
        "batch_sizes": [1, 4, 8],
        "batch_decode_tokens": 128,
        "saturation_batches": [1, 4, 8],
        "saturation_max_tokens": 512,
    },
    "release": {
        "seeds": [101, 202, 303],
        "context_lengths": [8192, 32768, 65536, 131072, 262144],
        "context_max_tokens": 128,
        "context_run_spec": True,
        "agentic_concurrencies": [1, 2, 4, 8],
        "batch_sizes": [1, 2, 4, 8, 16],
        "batch_decode_tokens": 256,
        "saturation_batches": [1, 2, 4, 8, 16],
        "saturation_max_tokens": 4096,
    },
}


def _parse_int_csv(val: str) -> list[int]:
    out = [int(part.strip()) for part in val.split(",") if part.strip()]
    if not out:
        raise ValueError(f"Expected non-empty integer CSV, got {val!r}")
    return out


def _parse_suites(val: str) -> list[str]:
    if val.strip().lower() == "all":
        return list(ALL_SUITES)
    chosen = [s.strip().lower() for s in val.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"Unknown suite(s): {unknown}. Valid choices: {', '.join(ALL_SUITES)}")
    return chosen


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-") or "model"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m tools.bench.serve",
        allow_abbrev=False,
        description="NInfer v2 native end-to-end serving benchmark suite (pure Python stdlib).",
    )
    p.add_argument("--profile", choices=("dev", "release"), default="dev")
    p.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites to run: context,agentic,batch,saturation or all (default: all)",
    )
    p.add_argument(
        "--url",
        default="",
        help="External ninfer-serve / router base URL (e.g. http://127.0.0.1:8000). "
        "When set, server lifecycle is not managed.",
    )
    p.add_argument(
        "--serve-bin",
        default="./build/rtx5090-release/apps/ninfer-serve",
        help="Path to ninfer-serve binary in managed mode",
    )
    p.add_argument("--artifact", default="", help="Path to .ninfer model artifact (managed mode)")
    p.add_argument(
        "--ngram-artifact",
        default="",
        help="Optional path to companion n-gram table .ninfer override (managed mode)",
    )
    p.add_argument("--model", default="", help="Served model ID (auto-detected if omitted)")
    p.add_argument("--device", type=int, default=0, help="GPU device index (default: 0)")
    p.add_argument("--kv-quant", default="fp8", help="KV cache quantization (default: fp8)")
    p.add_argument("--linear-state-dtype", default="fp32", choices=("fp32", "FP32", "bf16", "BF16"))
    p.add_argument("--ngram-placement", default="auto", choices=("auto", "device", "host", "disk"))
    p.add_argument("--prefill-chunk", type=int, default=4096, help="Prefill chunk tokens (default: 4096)")
    p.add_argument("--max-batch", type=int, default=32, help="Server max-batch (default: 32)")
    p.add_argument(
        "--max-context",
        default="auto",
        help="Server max-context for long-context/peak groups (default: auto)",
    )
    p.add_argument(
        "--agentic-max-context",
        default="32768",
        help="Server max-context for Group 2 agentic instance (default: 32768)",
    )
    p.add_argument(
        "--speculative",
        default="none",
        choices=("none", "mtp", "dflash"),
        help="Speculative mode for Group 2/3 (default: none)",
    )
    p.add_argument("--draft-tokens", type=int, default=0, help="Draft tokens K (0 = model default)")
    p.add_argument(
        "--proposal-head",
        default="dedicated",
        choices=("dedicated", "main"),
        help="Speculative proposal head (default: dedicated)",
    )
    bool_values = ("0", "1", "true", "false")
    p.add_argument("--warmup", choices=bool_values, default="1")
    p.add_argument("--graph", choices=bool_values, default="1", help="Enable CUDA Graph (default: 1)")
    p.add_argument("--overlap", choices=bool_values, default="1", help="Enable decode overlap (default: 1)")
    p.add_argument("--device-memory-budget", help="Explicit process device memory ceiling")
    p.add_argument(
        "--device-headroom",
        default="auto",
        help="Target free device memory (default auto, 0 disables)",
    )
    p.add_argument(
        "--allow-low-vram-headroom",
        action="store_true",
        help="Override the 512 MiB discrete GPU post-boot VRAM guard (records warning in manifest)",
    )
    p.add_argument(
        "--extra-serve-arg",
        action="append",
        default=[],
        help="Extra raw CLI argument forwarded to ninfer-serve (repeatable)",
    )
    p.add_argument(
        "--sampling",
        choices=("common", "greedy"),
        default="common",
        help="Default sampling preset for context/agentic/batch (saturation uses saturation preset)",
    )
    p.add_argument(
        "--seeds",
        default="",
        help="Override seeds: either count (e.g. '5') or comma-separated ints (e.g. '101,202,303')",
    )
    p.add_argument("--concurrency", default="", help="Override agentic concurrency CSV (e.g. '1,2,4,8')")
    p.add_argument("--batch-sizes", default="", help="Override batch & saturation wave CSV (e.g. '1,4,8')")
    p.add_argument("--context-lengths", default="", help="Override context lengths CSV")
    p.add_argument(
        "--context-spec",
        choices=("auto", "0", "1"),
        default="auto",
        help="Whether to also run context in speculative mode (default: auto = 1 in release, 0 in dev)",
    )
    p.add_argument(
        "--saturation-max-tokens",
        type=int,
        default=0,
        help="Override saturation max_tokens (0 = profile default)",
    )
    p.add_argument(
        "--reasoning-max-tokens",
        type=int,
        default=0,
        help="Override max_tokens for deep_reasoning scenarios (0 = profile default)",
    )
    p.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        help="Optional chat request thinking_budget for bounded reasoning (0 = omitted; capped below max_tokens)",
    )
    p.add_argument(
        "--tool-think-delay-ms",
        type=int,
        default=0,
        help="Optional client-side delay between multi-turn agent tool turns in ms (default: 0)",
    )
    p.add_argument(
        "--ready-timeout-s",
        type=float,
        default=240.0,
        help="Managed server startup readiness timeout in seconds (default: 240)",
    )
    p.add_argument(
        "--request-timeout-s",
        type=float,
        default=600.0,
        help="Per-request HTTP/SSE timeout in seconds (default: 600)",
    )
    p.add_argument(
        "--out-dir",
        default="./bench_results",
        help="Base output directory for timestamped run artifacts (default: ./bench_results)",
    )
    p.add_argument(
        "--run-dir",
        default="",
        help="Explicit output directory path (overrides auto-timestamped folder under --out-dir)",
    )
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
    prefix_cache: int,
    max_context: str,
) -> list[str]:
    cmd = [
        str(args.serve_bin),
        "--artifact",
        str(args.artifact),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        str(args.device),
        "--kv-quant",
        str(args.kv_quant),
        "--linear-state-dtype",
        str(args.linear_state_dtype),
        "--ngram-placement",
        str(args.ngram_placement),
        "--prefill-chunk",
        str(args.prefill_chunk),
        "--max-batch",
        str(args.max_batch),
        "--max-context",
        str(max_context),
        "--speculative",
        str(speculative),
        "--prefix-cache",
        str(prefix_cache),
        "--warmup",
        args.warmup,
        "--graph",
        str(args.graph),
        "--overlap",
        str(args.overlap),
        "--device-headroom",
        str(args.device_headroom),
        "--vision",
        "0",
        "--status-interval",
        "0",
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
    for raw_arg in args.extra_serve_arg:
        cmd.append(raw_arg)
    return cmd


async def _run_external(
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
    is_spec_server = spec_mode != "none"

    suites_data: dict[str, Any] = {}
    if "context" in suites_req:
        mode_lbl = "spec" if is_spec_server else "none"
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
    if "batch" in suites_req:
        suites_data["batch"] = await run_batch_suite(
            client,
            model_id=model_id,
            boot_info=boot_info,
            run_id=run_id,
            batch_sizes=cfg["batch_sizes"],
            prompt_tokens_target=2048,
            decode_tokens=cfg["batch_decode_tokens"],
            sampling_mode=args.sampling,
            thinking_budget=(args.thinking_budget or None),
            timeout_s=args.request_timeout_s,
        )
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


async def _run_managed(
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

    need_group1 = run_ctx_none or ("batch" in suites_req)
    need_group2 = "agentic" in suites_req
    need_group3 = run_ctx_spec or ("saturation" in suites_req)

    # Group 1: `none` (speculative=none, prefix_cache=0) -> context(none) + batch(none)
    if need_group1:
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative="none",
            prefix_cache=0,
            max_context=args.max_context,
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
            if "batch" in suites_req:
                suites_data["batch"] = await run_batch_suite(
                    client,
                    model_id=model_id,
                    boot_info=srv.boot_info,
                    run_id=run_id,
                    batch_sizes=cfg["batch_sizes"],
                    prompt_tokens_target=2048,
                    decode_tokens=cfg["batch_decode_tokens"],
                    sampling_mode=args.sampling,
                    thinking_budget=(args.thinking_budget or None),
                    timeout_s=args.request_timeout_s,
                )

    # Group 2: Speculative (or none) Agentic instance (prefix_cache=1) -> agentic
    if need_group2:
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative=args.speculative,
            prefix_cache=1,
            max_context=args.agentic_max_context,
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

    # Group 3: Speculative Peak & Long-Context instance (prefix_cache=0) -> context(spec) + saturation
    if need_group3:
        port = pick_free_port()
        cmd = _build_serve_cmd(
            args,
            port=port,
            speculative=args.speculative,
            prefix_cache=0,
            max_context=args.max_context,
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


async def run_cli_async(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    suites_req = _parse_suites(args.suite)

    base_cfg = dict(PROFILE_DEFAULTS[args.profile])
    base_cfg["seeds"] = _resolve_seeds(args.seeds, base_cfg["seeds"])
    if args.context_lengths:
        base_cfg["context_lengths"] = _parse_int_csv(args.context_lengths)
    if args.concurrency:
        base_cfg["agentic_concurrencies"] = _parse_int_csv(args.concurrency)
    if args.batch_sizes:
        bs = _parse_int_csv(args.batch_sizes)
        base_cfg["batch_sizes"] = bs
        base_cfg["saturation_batches"] = bs
    if args.context_spec == "1":
        base_cfg["context_run_spec"] = True
    elif args.context_spec == "0":
        base_cfg["context_run_spec"] = False
    if args.saturation_max_tokens > 0:
        base_cfg["saturation_max_tokens"] = int(args.saturation_max_tokens)
    if args.thinking_budget > 0:
        base_cfg["thinking_budget"] = int(args.thinking_budget)

    now_utc = dt.datetime.now(dt.timezone.utc)
    run_id = now_utc.strftime("%Y%m%d_%H%M%S")
    label_src = args.model or (Path(args.artifact).stem if args.artifact else "external")
    out_dir = (
        Path(args.run_dir)
        if args.run_dir
        else Path(args.out_dir) / f"{run_id}_{_slugify(label_src)}_{args.profile}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parents[3]
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": now_utc.isoformat(),
        "profile": args.profile,
        "mode": "external" if args.url else "managed",
        "external_url": args.url or None,
        "sampling": args.sampling,
        "suites_requested": suites_req,
        "effective_config": base_cfg,
        "cli_argv": list(sys.argv[1:] if argv is None else argv),
        "model_id": args.model or None,
        "git": collect_git_metadata(repo_root),
        "gpu_snapshot": collect_gpu_snapshot(args.device),
        "server_commands": {},
        "boot_reports": {},
        "vram_checks": {},
    }

    if args.url:
        suites_data = await _run_external(
            args, suites_req=suites_req, cfg=base_cfg, run_id=run_id, manifest=manifest
        )
    else:
        suites_data = await _run_managed(
            args,
            suites_req=suites_req,
            cfg=base_cfg,
            run_id=run_id,
            out_dir=out_dir,
            manifest=manifest,
        )

    quality_summary = aggregate_quality_outcomes(suites_data)
    results = {
        "run_id": run_id,
        "profile": args.profile,
        "suites": suites_data,
        "quality_summary": quality_summary,
    }
    manifest_p, results_p, report_p = write_artifacts(out_dir, manifest=manifest, results=results)
    print(f"Benchmark complete:\n  manifest: {manifest_p}\n  results:  {results_p}\n  report:   {report_p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run_cli_async(argv))


if __name__ == "__main__":
    raise SystemExit(main())
