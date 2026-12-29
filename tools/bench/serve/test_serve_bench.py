"""Pure-CPU unit tests for dual-track tools.bench.serve (workstation, SLA, DP buckets, SVG charts)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from tools.bench.serve import SCHEMA_VERSION
from tools.bench.serve.charts import main as charts_main
from tools.bench.serve.cli import _build_serve_cmd, build_arg_parser, run_cli_async
from tools.bench.serve.http_client import AsyncHttpClient, ChatStreamResult
from tools.bench.serve.quality import (
    audit_stream_result,
    check_json_object,
    check_jsonl,
    detect_repetitive_suffix,
)
from tools.bench.serve.server import (
    GpuTelemetrySampler,
    check_vram_headroom,
    compute_normalized_decode,
    compute_stats_delta,
    resolve_batch_bucket,
)
from tools.bench.serve.suites_common import (
    _build_record,
    _capacity_limits,
    _topology_dims,
    collect_anomalies,
)
from tools.bench.serve.suites_workstation import compute_step_overhead_comparison


class _MockNInferServer:
    """Minimal asyncio HTTP/1.1 mock implementing ninfer-serve native APIs, DP buckets, and prefix cache."""

    def __init__(
        self,
        *,
        max_context: int = 65536,
        kv_peak: int = 65536,
        world_size: int = 1,
        dp_size: int = 1,
        pp_size: int = 1,
        max_batch_per_rank: int = 32,
        speculative_mode: str = "dflash",
        draft_tokens: int = 7,
        speculative_adaptive: bool = False,
        enable_prefix_cache: bool = True,
        router: bool = False,
        messages_sse: bool = False,
    ) -> None:
        self.router = router
        self.messages_sse = messages_sse
        self.speculative_mode = speculative_mode
        self.draft_tokens = draft_tokens if speculative_mode != "none" else 0
        self.speculative_adaptive = speculative_adaptive
        self.enable_prefix_cache = enable_prefix_cache
        self.max_context = max_context
        self.kv_peak = kv_peak
        self.world_size = world_size
        self.dp_size = dp_size
        self.pp_size = pp_size
        self.max_batch_per_rank = max_batch_per_rank
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.request_count = 0
        self.steps_by_batch: dict[int, dict[str, int]] = {}
        self.totals = {
            "computed_prefill_tokens": 0,
            "reused_prompt_tokens": 0,
            "committed_decode_tokens": 0,
            "decode_steps": 0,
            "generated_total": 0,
            "spec_row_rounds": 0,
            "decode_row_rounds": 0,
            "speculative_drafts_proposed": 0,
            "speculative_drafts_accepted": 0,
            "preemptions": 0,
            "optimistic_rollbacks": 0,
        }
        self._active = 0
        self._warmed_texts: list[str] = []
        self.chat_payloads: list[dict[str, Any]] = []

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
        total_words = 0
        for m in messages:
            c = m.get("content") or ""
            if isinstance(c, str):
                total_words += len(c.split())
        return max(8, int(round(total_words * 1.35)))

    def _longest_cached_prefix_tokens(self, full_text: str) -> int:
        if not self.enable_prefix_cache:
            return 0
        best_chars = 0
        for prev in self._warmed_texts:
            limit = min(len(prev), len(full_text))
            idx = 0
            # Fast block scan for common prefix length.
            step = 256
            while idx + step <= limit and prev[idx : idx + step] == full_text[idx : idx + step]:
                idx += step
            while idx < limit and prev[idx] == full_text[idx]:
                idx += 1
            if idx > best_chars:
                best_chars = idx
        if best_chars < 64:
            return 0
        return int(round(len(full_text[:best_chars].split()) * 1.35))

    async def _send_json(
        self, writer: asyncio.StreamWriter, status: int, obj: Any, *, chunked: bool = False
    ) -> None:
        body = json.dumps(obj).encode("utf-8")
        reason = "OK" if status == 200 else "ERROR"
        if chunked:
            hdr = (
                f"HTTP/1.1 {status} {reason}\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(hdr)
            writer.write(f"{len(body):x}\r\n".encode("latin-1") + body + b"\r\n0\r\n\r\n")
        else:
            hdr = (
                f"HTTP/1.1 {status} {reason}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(hdr + body)
        await writer.drain()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
                text = line.decode("latin-1").strip()
                if ":" in text:
                    k, v = text.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            cl = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(cl) if cl > 0 else b""
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}

            if method == "GET" and path == "/health":
                await self._send_json(writer, 200, {"status": "ok"})
            elif method == "GET" and path == "/obs/info":
                info = self._instance_info()
                if self.router:
                    info = {
                        "service": "router",
                        "version": info["version"],
                        "workers": [{
                            "instance_id": info["instance_id"], "role": "unified",
                            "model_id": info["model"]["model_id"], "connected": True,
                            "hello_received": True, "topology": info["topology"],
                            "features": {"speculative_mode": self.speculative_mode},
                        }],
                    }
                await self._send_json(writer, 200, info)
            elif method == "GET" and path == "/obs/snapshot":
                snapshot = self._snapshot()
                if self.router:
                    snapshot = {
                        "service": "router",
                        "requests": snapshot["requests"],
                        "workers": [
                            {"instance_id": "unrelated", "healthy": True, "model_id": "other"},
                            {"instance_id": "mock-0", "healthy": True, "model_id": "mock-model"},
                        ],
                        "cluster_totals": {"peak_pressure_ratio": 0.3, "decode_steps": 0},
                    }
                await self._send_json(writer, 200, snapshot)
            elif self.router and method == "GET" and path == "/obs/workers/mock-0/info":
                await self._send_json(writer, 200, self._instance_info())
            elif self.router and method == "GET" and path == "/obs/workers/mock-0/snapshot":
                await self._send_json(writer, 200, self._snapshot())
            elif method == "POST" and path == "/v1/responses/input_tokens":
                msgs = payload.get("input") or []
                toks = self._estimate_tokens(msgs if isinstance(msgs, list) else [])
                await self._send_json(
                    writer, 200, {"object": "response.input_tokens", "input_tokens": toks}
                )
            elif method == "POST" and path == "/v1/chat/completions":
                self.chat_payloads.append(payload)
                await self._handle_chat(writer, payload, headers)
            else:
                await self._send_json(writer, 404, {"error": f"not found: {path}"})
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    def _instance_info(self) -> dict[str, Any]:
        return {
            "service": "serve",
            "version": "1.0.0-test",
            "binary": "ninfer-serve",
            "instance_id": "mock-0",
            "role": "unified",
            "listen_port": self.port,
            "topology": {
                "world_size": self.world_size, "tp": 1, "pp": self.pp_size, "dp": self.dp_size,
                "kv_cp": 1, "ep": self.dp_size, "etp": 1,
            },
            "model": {
                "model_id": "mock-model",
                "architecture": "test",
                "kv_quant": "fp8",
                "linear_state_dtype": "fp32",
                "ngram": {"placement": "device", "format": "none"},
                "speculative": {
                    "mode": self.speculative_mode,
                    "draft_tokens": self.draft_tokens,
                    "proposal_head": "main" if self.speculative_mode != "none" else "none",
                    "adaptive": self.speculative_adaptive,
                },
                "graph": {"enabled": True, "buckets": [1, 2, 4, 8, 16, 32]},
                "features": {"overlap": True, "prefix_cache": self.enable_prefix_cache},
                "limits": {
                    "max_batch_size_per_replica": self.max_batch_per_rank,
                    "max_batch_size_total": self.max_batch_per_rank * self.dp_size,
                    "max_context_tokens": self.max_context,
                    "prefill_chunk_tokens": 4096,
                },
            },
            "startup_timings_ms": {"model_load_rank0": 10.0, "warmup_total_rank0": 8.0, "total_boot": 20.0},
            "capacity": {
                "kv_tokens_per_replica_peak": self.kv_peak,
                "kv_tokens_total_peak": self.kv_peak * self.dp_size,
                "kv_tokens_total_at_max_batch": (self.kv_peak - 128) * self.dp_size,
            },
            "ranks": [{
                "rank": rank,
                "device_name": "Mock device",
                "unified_memory": False,
                "comm_backend": "noop",
                "warmup_graphs_captured": 6,
                "memory": {
                    "device_total_bytes": 32 * 1024**3,
                    "device_weights_bytes": 20 * 1024**3,
                    "device_arena_bytes": 8 * 1024**3,
                    "device_free_post_boot_bytes": 2 * 1024**3,
                },
            } for rank in range(self.world_size)],
        }

    def _snapshot(self) -> dict[str, Any]:
        by_b = []
        for b, st in sorted(self.steps_by_batch.items()):
            steps = st["steps"]
            steady_steps = st["steady_steps"]
            steady_ns = st["steady_ns"]
            by_b.append(
                {
                    "batch": b,
                    "steps": steps,
                    "rows": st["rows"],
                    "committed_tokens": st["committed_tokens"],
                    "drafted_tokens": st["drafted_tokens"],
                    "accepted_tokens": st["accepted_tokens"],
                    "cadence_ms": (st["busy_cadence_ns"] / 1e6 / steps) if steps else 0.0,
                    "latency_mean_ms": (st["total_latency_ns"] / 1e6 / steps) if steps else 0.0,
                    "total_latency_ns": st["total_latency_ns"],
                    "busy_cadence_ns": st["busy_cadence_ns"],
                    "steady_steps": steady_steps,
                    "steady_tokens": st["steady_tokens"],
                    "steady_ns": steady_ns,
                    "steady_cadence_ms": (steady_ns / 1e6 / steady_steps) if steady_steps else 0.0,
                    "steady_decode_tokens_per_second": (
                        st["steady_tokens"] * 1e9 / steady_ns if steady_ns else 0.0
                    ),
                }
            )
        return {
            "service": "serve",
            "instance": {"id": "mock-0", "role": "unified"},
            "requests": {"active": self._active, "queued": 0, "completed": self.request_count},
            "context": {"device": {"pressure_ratio": 0.1, "lifetime_max_pressure_ratio": 0.25}},
            "tokens": {
                "computed_prefill": self.totals["computed_prefill_tokens"],
                "reused_prompt": self.totals["reused_prompt_tokens"],
                "committed_decode": self.totals["committed_decode_tokens"],
                "generated_total": self.totals["generated_total"],
            },
            "scheduling": {key: self.totals[key] for key in (
                "decode_steps", "decode_row_rounds", "preemptions", "optimistic_rollbacks"
            )},
            "speculative": {
                "drafts_proposed": self.totals["speculative_drafts_proposed"],
                "drafts_accepted": self.totals["speculative_drafts_accepted"],
                "spec_row_rounds": self.totals["spec_row_rounds"],
                "fallback_steps": 0,
            },
            "steps": {
                "prefill": {"steps": self.request_count, "rows": self.request_count},
                "decode": {"steps": 0, "rows": 0},
                "speculative_verify": {"steps": sum(v["steps"] for v in self.steps_by_batch.values())},
                "mixed": {"steps": 0, "prefill_rows": 0, "decode_rows": 0},
                "decode_by_batch": by_b,
            },
        }

    async def _handle_chat(
        self, writer: asyncio.StreamWriter, payload: dict[str, Any], headers: dict[str, str]
    ) -> None:
        self._active += 1
        try:
            await asyncio.sleep(0.015)
            batch_now = self._active
            msgs = payload.get("messages") or []
            prompt_toks = self._estimate_tokens(msgs)
            full_text = "\n".join(str(m.get("content") or "") for m in msgs)

            if len(msgs) > 2 and self.enable_prefix_cache:
                cached_toks = int(prompt_toks * 0.65)
            else:
                cached_toks = min(prompt_toks - 1, self._longest_cached_prefix_tokens(full_text))
                cached_toks = max(0, cached_toks)
            if self.enable_prefix_cache:
                self._warmed_texts.append(full_text)
                if len(self._warmed_texts) > 32:
                    self._warmed_texts.pop(0)

            computed_toks = max(0, prompt_toks - cached_toks)
            thinking = bool((payload.get("chat_template_kwargs") or {}).get("enable_thinking", False))
            has_tools = bool(payload.get("tools"))
            max_tokens = int(payload.get("max_tokens", 128))
            first_user = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")

            tool_calls = None
            reasoning = ""
            finish_reason = "stop"
            if max_tokens == 1:
                content = "OK"
                finish_reason = "length"
            elif "80 valid JSONL" in first_user:
                content = "\n".join(
                    json.dumps(
                        {
                            "id": i,
                            "cluster": "us-west",
                            "node": f"gpu-node-{i:02d}",
                            "gpu_util_pct": 85,
                            "vram_used_gib": 28.4,
                            "active_batch": 8,
                            "kv_cache_pct": 42.1,
                            "status": "healthy",
                        }
                    )
                    for i in range(1, 11)
                )
            elif "strict JSON incident report" in first_user:
                content = json.dumps({"incident_id": "INC-2026-1214-RDMA", "affected_nodes": ["node-07"]})
            elif "Convert ALL" in first_user and "TOML" in first_user:
                content = (
                    '[workers.worker-001]\nid = 1\ncluster = "us-west"\nrole = "prefill"\n'
                    'port = 8001\nmax_batch = 64\nkv_quant = "fp8"'
                )
                finish_reason = "length"
            elif has_tools and len(msgs) <= 4:
                content = ""
                tool_calls = [
                    {
                        "index": 0,
                        "id": f"call_{self.request_count}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"src/a.cpp"}'},
                    }
                ]
                finish_reason = "tool_calls"
            else:
                if thinking:
                    reasoning = "Analyzing memory ordering and CUDA Graph event edges step by step."
                content = "AUDIT_TOKEN: KESTREL-7429. Summary completed cleanly."
                if payload.get("ignore_eos"):
                    finish_reason = "length"

            comp_toks = 1 if max_tokens == 1 else min(max_tokens, max(16, len(content.split()) + len(reasoning.split()) + 8))
            committed = max(0, comp_toks - 1) if max_tokens == 1 else max(1, comp_toks - 1)
            reas_toks = 12 if thinking else 0
            if self.speculative_mode == "none" or max_tokens == 1:
                drafted, accepted, spec_rounds = 0, 0, 0
            else:
                drafted, accepted = (28, 26) if self.request_count % 2 == 0 else (14, 7)
                spec_rounds = 4

            rounds = spec_rounds or (1 if committed > 0 else 0)
            self.request_count += 1
            self.totals["computed_prefill_tokens"] += computed_toks
            self.totals["reused_prompt_tokens"] += cached_toks
            self.totals["committed_decode_tokens"] += committed
            self.totals["decode_steps"] += rounds
            self.totals["generated_total"] += comp_toks
            self.totals["spec_row_rounds"] += spec_rounds * batch_now
            self.totals["decode_row_rounds"] += rounds * batch_now
            self.totals["speculative_drafts_proposed"] += drafted
            self.totals["speculative_drafts_accepted"] += accepted

            if rounds > 0:
                # Mirror ninfer-serve's StepMetricsTable: always indexed by global active rows.
                bucket_key = batch_now
                b_entry = self.steps_by_batch.setdefault(
                    bucket_key,
                    {
                        "steps": 0,
                        "rows": 0,
                        "committed_tokens": 0,
                        "drafted_tokens": 0,
                        "accepted_tokens": 0,
                        "total_latency_ns": 0,
                        "busy_cadence_ns": 0,
                        "steady_steps": 0,
                        "steady_tokens": 0,
                        "steady_ns": 0,
                    },
                )
                step_ns = 5_000_000 if self.speculative_mode != "none" else 3_000_000
                cad_ns = step_ns + 200_000
                b_entry["steps"] += rounds
                b_entry["rows"] += rounds * bucket_key
                b_entry["committed_tokens"] += committed
                b_entry["drafted_tokens"] += drafted
                b_entry["accepted_tokens"] += accepted
                b_entry["total_latency_ns"] += rounds * step_ns
                b_entry["busy_cadence_ns"] += rounds * cad_ns
                b_entry["steady_steps"] += rounds - 1
                b_entry["steady_tokens"] += committed if rounds > 1 else 0
                b_entry["steady_ns"] += (rounds - 1) * cad_ns

            hdr = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(hdr)

            def _send_sse(obj: dict[str, Any] | str) -> None:
                event = f"event: {obj['type']}\n" if isinstance(obj, dict) and "type" in obj else ""
                payload = obj if isinstance(obj, str) else json.dumps(obj)
                data = f"{event}data: {payload}\n\n".encode("utf-8")
                writer.write(f"{len(data):x}\r\n".encode("latin-1") + data + b"\r\n")

            metrics = {
                "request_id": self.request_count,
                "finish_reason": finish_reason,
                "route_mode": "direct" if self.router else "local",
                "prefill_instance_id": "mock-0",
                "decode_instance_id": "mock-0",
                "timings_ms": {
                    "preprocess": 0.5,
                    "queue": 0.2,
                    "pd_transfer": 0.0,
                    "prefill": 12.0,
                    "ttft": 13.0,
                    "decode": 25.0 if committed > 0 else 0.0,
                    "e2e": 38.0 if committed > 0 else 13.5,
                    "tpot": (25.0 / committed) if committed > 0 else 0.0,
                },
                "prompt_tokens": prompt_toks,
                "cached_prompt_tokens": cached_toks,
                "computed_prefill_tokens": computed_toks,
                "completion_tokens": comp_toks,
                "reasoning_tokens": reas_toks,
                "committed_decode_tokens": committed,
                "decode_rounds": rounds,
                "speculative_rounds": spec_rounds,
                "drafted_tokens": drafted,
                "accepted_tokens": accepted,
                "fallback_steps": 0,
                "acceptance_rate": accepted / drafted if drafted else 0.0,
                "tokens_per_round": 1.0 + accepted / spec_rounds if spec_rounds else 1.0,
                "preemptions": 0,
                "host_restores": 0,
            }
            extra = {"ninfer_metrics": metrics} if headers.get("x-ninfer-metrics") == "1" else {}
            if self.messages_sse:
                _send_sse({"type": "message_start", "message": {"role": "assistant"}})
                _send_sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": content}})
                _send_sse({
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": comp_toks},
                    **extra,
                })
                _send_sse({"type": "message_stop"})
            else:
                if reasoning:
                    _send_sse({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}]})
                if tool_calls:
                    _send_sse({"choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}]})
                elif content:
                    mid = max(1, len(content) // 2)
                    _send_sse({"choices": [{"index": 0, "delta": {"content": content[:mid]}, "finish_reason": None}]})
                    if len(content) > 1:
                        _send_sse({"choices": [{"index": 0, "delta": {"content": content[mid:]}, "finish_reason": None}]})
                _send_sse({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
                _send_sse({
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                    **extra,
                })
                _send_sse("[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            self._active -= 1


class ServeBenchUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_cli_options_and_managed_cmd_spec_adaptive_flag(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args([
            "--track", "workstation", "--profile", "release",
            "--artifact", "/models/qwen4.ninfer",
            "--speculative", "dflash", "--draft-tokens", "7", "--proposal-head", "main",
            "--linear-state-dtype", "BF16", "--ngram-placement", "disk",
            "--ngram-artifact", "/models/qwen4.ngram-q8.ninfer",
            "--device-memory-budget", "10GiB", "--warmup", "false",
        ])
        self.assertEqual(args.proposal_head, "main")
        self.assertEqual(args.linear_state_dtype, "BF16")
        cmd_fixed = _build_serve_cmd(
            args, port=8000, speculative="dflash", spec_adaptive=0, prefix_cache=0, max_context="auto", max_batch=32
        )
        self.assertIn("--spec-adaptive", cmd_fixed)
        self.assertEqual(cmd_fixed[cmd_fixed.index("--spec-adaptive") + 1], "0")
        self.assertEqual(cmd_fixed[cmd_fixed.index("--max-batch") + 1], "32")

        for flag, value in (("--proposal-head", "optimized"), ("--proposal-head", "full"), ("--warmup", "2")):
            with self.assertRaises(SystemExit):
                parser.parse_args([flag, value])

    async def test_quality_checks_vram_guard_and_hit_ratio(self) -> None:
        self.assertTrue(detect_repetitive_suffix(("A" * 64) * 7))
        self.assertFalse(detect_repetitive_suffix("Normal non-repeating prose about GPU kernels."))
        self.assertTrue(check_jsonl('{"a":1}\n{"a":2}\n{"a":3}')["valid"])
        self.assertFalse(check_jsonl('{"a":1}\nnot-json\n{"a":3}')["valid"])
        self.assertTrue(check_json_object('```json\n{"ok": true}\n```')["valid"])

        low_boot = {"ranks": [{"unified_memory": False, "memory": {"device_free_post_boot_bytes": 100 * 1024**2}}]}
        with self.assertRaises(RuntimeError):
            check_vram_headroom(low_boot, allow_low_vram=False)
        self.assertTrue(check_vram_headroom(low_boot, allow_low_vram=True)["low_vram_headroom"])

        low_boot["ranks"][0]["unified_memory"] = True
        self.assertFalse(check_vram_headroom(low_boot)["low_vram_headroom"])
        self.assertFalse(check_vram_headroom({"service": "router", "workers": []})["checked"])

        sr_ok = ChatStreamResult(
            http_status=200, content="ok", finish_reason="length",
            ninfer_metrics={"prompt_tokens": 1000, "cached_prompt_tokens": 930,
                            "computed_prefill_tokens": 70, "completion_tokens": 1, "reasoning_tokens": 0},
        )
        self.assertTrue(audit_stream_result(sr_ok, expected_hit_ratio_range=(0.905, 0.955))["ok"])

        sr_bad = ChatStreamResult(
            http_status=200, content="ok", finish_reason="length",
            ninfer_metrics={"prompt_tokens": 1000, "cached_prompt_tokens": 400,
                            "computed_prefill_tokens": 600, "completion_tokens": 1, "reasoning_tokens": 0},
        )
        a_bad = audit_stream_result(sr_bad, expected_hit_ratio_range=(0.905, 0.955))
        self.assertFalse(a_bad["ok"])
        self.assertIn("hit_ratio_mismatch", a_bad["flags"])

    async def test_messages_sse_request_record(self) -> None:
        srv = _MockNInferServer(messages_sse=True)
        await srv.start()
        try:
            client = AsyncHttpClient(f"http://127.0.0.1:{srv.port}")
            payload = {"messages": [{"role": "user", "content": "Measure"}], "max_tokens": 16}
            result = await client.stream_chat_completion(payload)
            self.assertIsNone(result.error)
            self.assertEqual(result.finish_reason, "end_turn")
            self.assertTrue(result.content)
            record, _ = _build_record(result, suite="context", sample_id="1")
            self.assertTrue(record["audit"]["ok"])
            self.assertEqual(record["tokens"]["completion"], result.usage["output_tokens"])
            self.assertEqual(record["timings_ms"]["ttft"], 13)
            self.assertEqual(record["speculative"]["decode_rounds"], 4)
            self.assertEqual(record["rates"]["decode_tokens_per_second"], 15 * 1000 / 25)
            plain = await client.stream_chat_completion(payload, request_metrics=False)
            self.assertIsNone(plain.ninfer_metrics)
        finally:
            await srv.stop()

    def test_flat_metrics_account_for_recomputed_tokens(self) -> None:
        result = ChatStreamResult(
            http_status=200, content="output", finish_reason="stop",
            ninfer_metrics={
                "prompt_tokens": 70, "cached_prompt_tokens": 10, "computed_prefill_tokens": 90,
                "completion_tokens": 7, "reasoning_tokens": 1, "committed_decode_tokens": 6,
                "preemptions": 1, "host_restores": 2, "fallback_steps": 3,
                "drafted_tokens": 10, "accepted_tokens": 6, "acceptance_rate": 0.6,
                "tokens_per_round": 2.5, "prefill_ms": 120, "decode_ms": 60, "pd_transfer_ms": 1.5,
                "prefill_tokens_per_second": 750, "decode_tokens_per_second": 100,
            },
        )
        record, _ = _build_record(result, suite="step", sample_id="1", expect_reasoning=True)
        self.assertTrue(record["audit"]["ok"])
        self.assertEqual(record["timings_ms"]["pd_transfer"], 1.5)
        self.assertEqual(record["scheduling"], {"preemptions": 1, "host_restores": 2})
        self.assertEqual(record["speculative"]["fallback_steps"], 3)
        self.assertEqual(record["speculative"]["acceptance_rate"], 0.6)
        self.assertEqual(record["speculative"]["tokens_per_round"], 2.5)
        result.ninfer_metrics.update(preemptions=0, route_mode="direct")
        self.assertIn("token_conservation_mismatch", audit_stream_result(result)["flags"])
        result.ninfer_metrics.update(route_mode="pd", computed_prefill_tokens=61)
        self.assertNotIn("token_conservation_mismatch", audit_stream_result(result)["flags"])
        result.ninfer_metrics["computed_prefill_tokens"] = 59
        self.assertIn("token_conservation_mismatch", audit_stream_result(result)["flags"])

    async def test_router_drill_down_measures_steps_before_delayed_rollup(self) -> None:
        srv = _MockNInferServer(router=True, world_size=2, dp_size=2)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = await run_cli_async([
                    "--url", f"http://127.0.0.1:{srv.port}", "--suite", "step",
                    "--step-context-lengths", "1024", "--step-batches", "2", "--run-dir", tmp,
                ])
                self.assertEqual(rc, 0)
                manifest = json.loads((Path(tmp) / "manifest.json").read_text())
                results = json.loads((Path(tmp) / "results.json").read_text())
                report = (Path(tmp) / "report.md").read_text()
                cluster = manifest["boot_reports"]["external"]
                self.assertEqual(cluster["service"], "router")
                self.assertEqual(cluster["workers"][0]["info"]["instance_id"], "mock-0")
                self.assertEqual(manifest["model_id"], "mock-model")
                self.assertEqual(manifest["vram_checks"]["external"]["device_free_post_boot_mib"], 2048)
                self.assertTrue(all(p["model"] == "mock-model" for p in srv.chat_payloads))
                self.assertIn("Mock device", report)
                self.assertIn("rank 0 load 10.0 ms", report)
                self.assertIn("KV tokens at peak `131072`", report)
                self.assertIn("max_batch_total=`64`", report)
                wave = results["suites"]["step"]["spec"]["by_context"]["1024"]["waves"][0]
                self.assertGreater(wave["stats_delta"]["totals"]["decode_steps"], 0)
                self.assertEqual(wave["stats_delta"]["lifetime_max_pressure_ratio"], 0.25)
                self.assertEqual(wave["summary"]["bucket_matched_batch"], 2)
                self.assertEqual(wave["samples"][0]["route_mode"], "direct")
                self.assertEqual(wave["samples"][0]["decode_instance_id"], "mock-0")
        finally:
            await srv.stop()

    def test_split_pool_topology_and_capacity(self) -> None:
        def worker(role, ranks, dp):
            info = _MockNInferServer(world_size=ranks, dp_size=dp, pp_size=ranks // dp,
                                     kv_peak=4096, max_batch_per_rank=16)._instance_info()
            info["role"] = role
            return {"info": info}

        cluster = {"workers": [worker("prefill", 4, 1), worker("decode", 2, 2), worker("decode", 1, 1)]}
        self.assertEqual(_topology_dims(cluster, "prefill"), (4, 1, 4))
        self.assertEqual(_topology_dims(cluster, "decode"), (3, 3, 1))
        self.assertEqual(_capacity_limits(cluster, "prefill"), (65536, 4096, 16))
        self.assertEqual(_capacity_limits(cluster, "decode"), (65536, 12288, 48))

    def test_cluster_deltas_and_independent_engine_batches(self) -> None:
        delta = compute_stats_delta(
            {"cluster_totals": {"decode_steps": 2, "decode_row_rounds": 4}},
            {"cluster_totals": {"decode_steps": 6, "decode_row_rounds": 16, "peak_pressure_ratio": 0.3,
                                "spec_drafts_accepted": 5, "spec_drafts_proposed": 8}},
        )
        self.assertEqual(delta["totals"]["average_batch"], 3)
        self.assertEqual(delta["totals"]["speculative_acceptance_rate"], 5 / 8)
        self.assertIsNone(delta["lifetime_max_pressure_ratio"])

        worker = {"instance": {"role": "decode"}, "tokens": {"committed_decode": 10},
                  "steps": {"decode_by_batch": [{"batch": 2, "steps": 5}]}}
        delta = compute_stats_delta(
            {"worker_snapshots": {"a": {}, "b": {}}},
            {"worker_snapshots": {"a": worker, "b": worker}},
        )
        self.assertEqual(delta["totals"]["committed_decode_tokens"], 20)
        self.assertEqual(delta["steps"]["decode_engine_count"], 2)
        self.assertEqual(resolve_batch_bucket(delta, 2)[2], "missing")
        single = compute_stats_delta(
            {"worker_snapshots": {"p": {}, "d": {}}},
            {"worker_snapshots": {"p": {"instance": {"role": "prefill"}}, "d": worker}},
        )
        self.assertEqual(single["steps"]["decode_engine_count"], 1)
        for stats, expected in ((delta, 0), (single, 2)):
            wave = {
                "status": "ok", "concurrency": 4, "stats_delta": stats,
                "summary": {"bucket_match_kind": resolve_batch_bucket(stats, 4)[2]},
            }
            suites = {
                "step": {"spec": {"by_context": {"1024": {"waves": [wave]}}}},
                "sla_decode": {"waves": [wave]},
            }
            alerts = collect_anomalies(manifest={}, suites_data=suites)
            self.assertEqual([a["code"] for a in alerts], ["BATCH_BUCKET_MISSING"] * expected)
        with self.assertRaisesRegex(RuntimeError, "membership"):
            compute_stats_delta({"worker_snapshots": {"a": worker}}, {"worker_snapshots": {"b": worker}})
        with self.assertRaisesRegex(RuntimeError, "reset"):
            compute_stats_delta(worker, {"tokens": {"committed_decode": 0}})

    def test_dp_bucket_resolution_normalized_decode_and_overhead(self) -> None:
        delta = compute_stats_delta(
            {
                "tokens": {"computed_prefill": 50, "reused_prompt": 7, "committed_decode": 200},
                "scheduling": {"decode_steps": 12, "decode_row_rounds": 72, "preemptions": 1},
                "speculative": {"drafts_proposed": 12, "drafts_accepted": 7},
                "steps": {
                    "mixed": {"steps": 4, "prefill_rows": 7, "decode_rows": 12},
                    "decode_by_batch": [{"batch": 64, "steps": 1, "total_latency_ns": 50_000_000}],
                },
            },
            {
                "tokens": {"computed_prefill": 125, "reused_prompt": 17, "committed_decode": 840},
                "scheduling": {
                    "decode_steps": 37, "decode_row_rounds": 247, "preemptions": 3, "optimistic_rollbacks": 1,
                },
                "speculative": {"drafts_proposed": 52, "drafts_accepted": 37},
                "steps": {
                    "mixed": {"steps": 5, "prefill_rows": 9, "decode_rows": 18},
                    "decode_by_batch": [
                        {
                            "batch": 24,
                            "steps": 5,
                            "rows": 120,
                            "committed_tokens": 180,
                            "drafted_tokens": 200,
                            "accepted_tokens": 120,
                            "total_latency_ns": 190_000_000,
                            "busy_cadence_ns": 195_000_000,
                            "steady_steps": 4,
                            "steady_tokens": 144,
                            "steady_ns": 156_000_000,
                        },
                        {
                            "batch": 64,
                            "steps": 20,
                            "rows": 1280,
                            "committed_tokens": 4096,
                            "drafted_tokens": 6400,
                            "accepted_tokens": 3840,
                            "total_latency_ns": 1_000_000_000,
                            "busy_cadence_ns": 1_040_000_000,
                            "steady_steps": 18,
                            "steady_tokens": 3686,
                            "steady_ns": 936_000_000,
                        },
                    ]
                },
                "context": {"device": {"lifetime_max_pressure_ratio": 0.4, "occupancy_ratio": 0.9}},
            },
        )
        self.assertEqual(delta["totals"]["computed_prefill_tokens"], 75)
        self.assertEqual(delta["totals"]["reused_prompt_tokens"], 10)
        self.assertEqual(delta["totals"]["committed_decode_tokens"], 640)
        self.assertEqual(delta["totals"]["decode_steps"], 25)
        self.assertEqual(delta["totals"]["average_batch"], 7)
        self.assertEqual(delta["totals"]["speculative_acceptance_rate"], 0.75)
        self.assertEqual(delta["totals"]["preemptions"], 2)
        self.assertEqual(delta["totals"]["optimistic_rollbacks"], 1)
        self.assertEqual(delta["steps"]["mixed"]["prefill_rows"], 2)
        self.assertEqual(delta["steps"]["mixed"]["decode_rows"], 6)
        self.assertEqual(delta["lifetime_max_pressure_ratio"], 0.4)
        self.assertEqual(delta["steps"]["decode_by_batch"]["64"]["steps"], 19)
        # DP=8, CC=64 -> matches exact global active batch 64!
        bucket, matched, kind = resolve_batch_bucket(delta, 64, dp_size=8)
        self.assertEqual(kind, "exact_global")
        self.assertEqual(matched, 64)
        self.assertAlmostEqual(bucket["step_latency_mean_ms"], 50.0, places=3)
        self.assertAlmostEqual(bucket["steady_cadence_ms"], 52.0, places=3)

        # Missing CC=192 on DP=8 must NEVER silently grab transient ramp-up bucket 24 (192 // 8)!
        _, m_miss, k_miss = resolve_batch_bucket(delta, 192, dp_size=8)
        self.assertEqual(k_miss, "missing")
        self.assertIsNone(m_miss)

        norm = compute_normalized_decode(
            concurrency=64, step_ms=50.0, cadence_ms=52.0, norm_tokens_per_step=3.2, world_size=8
        )
        self.assertAlmostEqual(norm["norm_tpot_ms"], 52.0 / 3.2, places=3)
        self.assertAlmostEqual(norm["norm_decode_tokens_per_second"], 64 * 3.2 * 1000.0 / 52.0, places=2)
        self.assertAlmostEqual(norm["norm_decode_tokens_per_second_per_rank"], norm["norm_decode_tokens_per_second"] / 8.0, places=2)

        overhead = compute_step_overhead_comparison(
            {
                "spec": {"by_context": {"2048": {"waves": [{"concurrency": 4, "status": "ok", "summary": {"step_latency_mean_ms": 9.0}}]}}},
                "none": {"by_context": {"2048": {"waves": [{"concurrency": 4, "status": "ok", "summary": {"step_latency_mean_ms": 4.5}}]}}},
            }
        )
        self.assertEqual(len(overhead), 1)
        self.assertAlmostEqual(overhead[0]["step_overhead_ratio"], 2.0, places=4)

    def test_gpu_telemetry_sampler_filters_idle_and_detects_throttle(self) -> None:
        sampler = GpuTelemetrySampler(enabled=False)
        sampler._samples = [
            {"sm_clock_mhz": "1147", "mem_clock_mhz": "16001", "temperature_c": "42", "power_draw_w": "66.0", "gpu_util_pct": "2"},
            {"sm_clock_mhz": "2850", "mem_clock_mhz": "16001", "temperature_c": "64", "power_draw_w": "450.0", "gpu_util_pct": "98"},
            {"sm_clock_mhz": "2820", "mem_clock_mhz": "16001", "temperature_c": "68", "power_draw_w": "470.0", "gpu_util_pct": "99"},
            {"sm_clock_mhz": "2300", "mem_clock_mhz": "16001", "temperature_c": "84", "power_draw_w": "520.0", "gpu_util_pct": "95"},
        ]
        summary = sampler.summary()
        assert summary is not None
        self.assertEqual(summary["loaded_samples"], 3)
        self.assertEqual(summary["sm_clock_mhz"]["min"], 2300.0)
        self.assertEqual(summary["sm_clock_mhz"]["max"], 2850.0)
        self.assertTrue(summary["clock_throttle_warning"])

        # Idle mid-clock desktop sample (util=2%) must not false-trigger throttling when loaded clocks are steady.
        steady = GpuTelemetrySampler(enabled=False)
        steady._samples = [
            {"sm_clock_mhz": "1147", "mem_clock_mhz": "16001", "temperature_c": "40", "power_draw_w": "65.0", "gpu_util_pct": "2"},
            {"sm_clock_mhz": "2850", "mem_clock_mhz": "16001", "temperature_c": "65", "power_draw_w": "460.0", "gpu_util_pct": "97"},
            {"sm_clock_mhz": "2830", "mem_clock_mhz": "16001", "temperature_c": "66", "power_draw_w": "465.0", "gpu_util_pct": "98"},
            {"sm_clock_mhz": "2810", "mem_clock_mhz": "16001", "temperature_c": "67", "power_draw_w": "468.0", "gpu_util_pct": "96"},
        ]
        s_sum = steady.summary()
        assert s_sum is not None
        self.assertEqual(s_sum["loaded_samples"], 3)
        self.assertFalse(s_sum["clock_throttle_warning"])

    async def test_workstation_full_e2e_fixed_k_step_and_svg_charts(self) -> None:
        srv = _MockNInferServer(max_context=32768, kv_peak=32768, speculative_mode="dflash", speculative_adaptive=False)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "ws_run"
                rc = await run_cli_async(
                    [
                        "--track", "workstation", "--profile", "dev",
                        "--url", f"http://127.0.0.1:{srv.port}",
                        "--context-lengths", "1024,65536",
                        "--seeds", "2",
                        "--concurrency", "1,2",
                        "--step-context-lengths", "1024,2048",
                        "--step-batches", "1,2",
                        "--saturation-batches", "1,2",
                        "--norm-tokens-per-step", "4.5",
                        "--run-dir", str(run_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
                report = (run_dir / "report.md").read_text(encoding="utf-8")

                self.assertEqual(results["schema_version"], SCHEMA_VERSION)
                self.assertEqual(results["anomalies"], [])

                # Context: 1024 ok with ignore_eos=True & Step (ms) populated; 65536 skipped_capacity.
                ctx_spec = results["suites"]["context"]["spec"]
                self.assertTrue(ctx_spec["ignore_eos"])
                self.assertEqual(ctx_spec["points"][0]["status"], "ok")
                self.assertIsNotNone(ctx_spec["points"][0]["summary"]["step_latency_mean_ms"])
                self.assertEqual(ctx_spec["points"][0]["summary"]["needle_hits"], 2)
                self.assertEqual(ctx_spec["points"][1]["status"], "skipped_capacity")

                # Fixed-K step ruler ran both 1024 and 2048 with normalized TPS.
                step_spec = results["suites"]["step"]["spec"]
                self.assertFalse(step_spec["adaptive_warning"])
                self.assertIn("1024", step_spec["by_context"])
                self.assertIn("2048", step_spec["by_context"])
                w0 = step_spec["by_context"]["1024"]["waves"][0]["summary"]
                self.assertAlmostEqual(w0["step_latency_mean_ms"], 5.0, places=3)
                self.assertGreater(w0["norm_decode_tokens_per_second"], 0.0)

                # Saturation & Agentic ran cleanly.
                self.assertEqual(len(results["suites"]["agentic"]["c1_by_category"]), 4)
                self.assertEqual(results["suites"]["saturation"]["waves"][0]["status"], "ok")
                self.assertIn("Peak Saturation (`saturation`", report)
                self.assertEqual(results["quality_summary"]["flagged_requests"], 0)

                # Verify both workstation SVG charts exist, are valid XML, and standalone charts CLI works.
                for fname in ("bench-context.svg", "bench-decode.svg"):
                    svg_p = run_dir / fname
                    self.assertTrue(svg_p.exists(), f"Missing {fname}")
                    root = ET.fromstring(svg_p.read_text(encoding="utf-8"))
                    self.assertTrue(root.tag.endswith("svg"))

                regen_dir = Path(tmp) / "regen"
                self.assertEqual(charts_main([str(run_dir / "results.json"), "--out-dir", str(regen_dir), "--prefix", "r"]), 0)
                self.assertTrue((regen_dir / "r-context.svg").exists())
                self.assertTrue((regen_dir / "r-decode.svg").exists())
        finally:
            await srv.stop()

    async def test_step_ruler_flags_adaptive_enabled_anomaly(self) -> None:
        srv = _MockNInferServer(max_context=16384, kv_peak=16384, speculative_mode="dflash", speculative_adaptive=True)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = await run_cli_async(
                    [
                        "--track", "workstation", "--url", f"http://127.0.0.1:{srv.port}",
                        "--suite", "step", "--step-context-lengths", "1024", "--step-batches", "1",
                        "--run-dir", tmp,
                    ]
                )
                self.assertEqual(rc, 0)
                results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
                codes = [a["code"] for a in results["anomalies"]]
                self.assertIn("ADAPTIVE_ENABLED_IN_STEP_RULER", codes)
        finally:
            await srv.stop()

    async def test_sla_track_prefill_093_hit_dp8_decode_drift_and_svg(self) -> None:
        srv = _MockNInferServer(
            max_context=32768, kv_peak=65536,
            world_size=8, dp_size=8, pp_size=4, max_batch_per_rank=16,
            speculative_mode="mtp", draft_tokens=5, speculative_adaptive=False,
            enable_prefix_cache=True,
        )
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "sla_run"
                rc = await run_cli_async(
                    [
                        "--track", "sla",
                        "--url", f"http://127.0.0.1:{srv.port}",
                        "--suite", "sla_prefill,sla_decode,sla_drift",
                        "--sla-isl", "2048",
                        "--sla-prefill-hit-ratio", "0.93",
                        "--sla-prefill-hit-concurrencies", "2",
                        "--sla-prefill-cold-isls", "1024",
                        "--sla-prefill-cold-concurrencies", "1",
                        "--sla-local-batches", "1,2",
                        "--sla-decode-tokens", "64",
                        "--sla-decode-prefix-hit", "0.95",
                        "--norm-tokens-per-step", "3.2",
                        "--sla-tpot-ms", "20.0",
                        "--drift-stages", "code_conv:code:8,math_shift:math:8",
                        "--run-dir", str(run_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
                report = (run_dir / "report.md").read_text(encoding="utf-8")

                # SLA Prefill: hit=0.93 verified within tolerance + cold hit=0.0 verified,
                # using leading `system` message for single-wave Tier-A SharedAnchor hit.
                pf_pts = results["suites"]["sla_prefill"]["points"]
                self.assertEqual(len(pf_pts), 2)
                self.assertTrue(pf_pts[0]["summary"]["hit_ratio_ok"], pf_pts[0]["summary"])
                self.assertGreaterEqual(pf_pts[0]["summary"]["actual_prefix_hit_rate"], 0.905)
                self.assertTrue(pf_pts[1]["summary"]["hit_ratio_ok"])
                self.assertEqual(pf_pts[1]["summary"]["actual_prefix_hit_rate"], 0.0)
                sys_payloads = [
                    p for p in srv.chat_payloads
                    if isinstance(p.get("messages"), list) and len(p["messages"]) == 2
                    and p["messages"][0].get("role") == "system" and p["messages"][1].get("role") == "user"
                ]
                self.assertGreater(len(sys_payloads), 0)

                # SLA Decode: DP=8 expanded local_batches=[1,2] -> CC=[8,16], matched exact_global buckets,
                # and defaulted to `sla` sampling (presence_penalty=0.0 for Portable cross-replica VTP).
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["sampling"], "sla")
                decode_payloads = [p for p in srv.chat_payloads if int(p.get("max_tokens") or 0) > 1]
                self.assertGreater(len(decode_payloads), 0)
                for dp_req in decode_payloads:
                    self.assertEqual(dp_req.get("presence_penalty"), 0.0)
                dec_waves = results["suites"]["sla_decode"]["waves"]
                self.assertEqual([w["concurrency"] for w in dec_waves], [8, 16])
                self.assertEqual(dec_waves[0]["summary"]["bucket_match_kind"], "exact_global")
                self.assertEqual(dec_waves[0]["summary"]["bucket_matched_batch"], 8)
                self.assertTrue(dec_waves[0]["summary"]["sla_tpot_pass"])
                self.assertGreater(dec_waves[0]["summary"]["norm_decode_tokens_per_second"], 0.0)
                self.assertIn("PASS", report)

                # SLA Drift: both stages succeeded.
                dr_stages = results["suites"]["sla_drift"]["stages"]
                self.assertEqual([s["stage"] for s in dr_stages], ["code_conv", "math_shift"])
                self.assertEqual(dr_stages[0]["status"], "ok")
                self.assertEqual(dr_stages[1]["status"], "ok")

                # SLA SVG generated and valid XML.
                sla_svg = run_dir / "bench-sla.svg"
                self.assertTrue(sla_svg.exists())
                root = ET.fromstring(sla_svg.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))
        finally:
            await srv.stop()

    async def test_sla_prefill_flags_hit_ratio_mismatch(self) -> None:
        srv = _MockNInferServer(max_context=16384, kv_peak=16384, enable_prefix_cache=False)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = await run_cli_async(
                    [
                        "--track", "sla", "--url", f"http://127.0.0.1:{srv.port}",
                        "--suite", "sla_prefill", "--sla-isl", "1024",
                        "--sla-prefill-hit-ratio", "0.93", "--sla-prefill-hit-concurrencies", "1",
                        "--sla-prefill-skip-cold", "--run-dir", tmp,
                    ]
                )
                self.assertEqual(rc, 0)
                results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
                self.assertFalse(results["suites"]["sla_prefill"]["points"][0]["summary"]["hit_ratio_ok"])
                self.assertIn("HIT_RATIO_MISMATCH", [a["code"] for a in results["anomalies"]])
        finally:
            await srv.stop()

    async def test_thinking_budget_forwarding_and_capping(self) -> None:
        srv = _MockNInferServer(max_context=32768, kv_peak=32768)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = await run_cli_async(
                    [
                        "--track", "workstation", "--profile", "dev",
                        "--url", f"http://127.0.0.1:{srv.port}",
                        "--suite", "context,agentic,saturation",
                        "--context-lengths", "1024", "--concurrency", "1",
                        "--saturation-batches", "1", "--thinking-budget", "128",
                        "--run-dir", tmp,
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertGreater(len(srv.chat_payloads), 0)
                for p in srv.chat_payloads:
                    mt = int(p["max_tokens"])
                    expected = min(128, mt - 16) if mt > 16 else max(1, mt // 2)
                    self.assertEqual(p.get("thinking_budget"), expected)
                    self.assertEqual((p.get("chat_template_kwargs") or {}).get("enable_thinking"), True)
        finally:
            await srv.stop()

    async def test_workstation_none_mode_and_missing_bucket_anomaly(self) -> None:
        srv = _MockNInferServer(
            max_context=32768,
            kv_peak=32768,
            speculative_mode="none",
            draft_tokens=0,
            enable_prefix_cache=False,
        )
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "none_run"
                rc = await run_cli_async(
                    [
                        "--track", "workstation", "--profile", "dev",
                        "--url", f"http://127.0.0.1:{srv.port}",
                        "--suite", "context,step",
                        "--context-lengths", "1024",
                        "--seeds", "1",
                        "--step-context-lengths", "1024",
                        "--step-batches", "1",
                        "--run-dir", str(run_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
                report = (run_dir / "report.md").read_text(encoding="utf-8")

                ctx_none = results["suites"]["context"]["none"]
                self.assertTrue(ctx_none["ignore_eos"])
                pt0 = ctx_none["points"][0]["summary"]
                self.assertTrue(pt0["all_cold_prefill"])
                self.assertIsNone(pt0["speculative_acceptance_rate_mean"])
                self.assertIsNotNone(pt0["step_latency_mean_ms"])

                step_none = results["suites"]["step"]["none"]
                w0 = step_none["by_context"]["1024"]["waves"][0]["summary"]
                self.assertAlmostEqual(w0["step_latency_mean_ms"], 3.0, places=3)
                self.assertIsNone(w0["wave_speculative_acceptance_rate"])
                self.assertIn("### Mode: `none`", report)
        finally:
            await srv.stop()


if __name__ == "__main__":
    unittest.main()
