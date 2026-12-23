"""Pure-CPU unit tests for tools.bench.serve using an in-process async mock HTTP/SSE server."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from tools.bench.serve.cli import build_arg_parser, run_cli_async
from tools.bench.serve.http_client import AsyncHttpClient, ChatStreamResult
from tools.bench.serve.quality import (
    audit_stream_result,
    check_json_object,
    check_jsonl,
    detect_repetitive_suffix,
)
from tools.bench.serve.server import check_vram_headroom, compute_stats_delta


class _MockNInferServer:
    """Minimal asyncio HTTP/1.1 mock implementing ninfer-serve's native observability APIs."""

    def __init__(self, *, max_context: int = 65536, kv_peak: int = 65536) -> None:
        self.speculative_mode = "dflash"
        self.max_context = max_context
        self.kv_peak = kv_peak
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.request_count = 0
        self.steps_by_batch: dict[int, dict[str, int]] = {}
        self.totals = {
            "computed_prefill_tokens": 0,
            "reused_prompt_tokens": 0,
            "committed_decode_tokens": 0,
            "decode_rounds": 0,
            "decode_row_rounds": 0,
            "speculative_drafts_proposed": 0,
            "speculative_drafts_accepted": 0,
            "preemptions": 0,
            "optimistic_rollbacks": 0,
        }
        self._active = 0
        self._seen_prefixes: set[str] = set()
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
            elif method == "GET" and path == "/v1/system/info":
                await self._send_json(writer, 200, self._boot_report())
            elif method == "GET" and path == "/stats":
                await self._send_json(writer, 200, self._stats_payload())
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

    def _boot_report(self) -> dict[str, Any]:
        return {
            "schema_version": 3,
            "version": "2.0.0-test",
            "binary": "ninfer-serve",
            "instance_id": "mock-0",
            "role": "unified",
            "listen_host": "127.0.0.1",
            "listen_port": self.port,
            "hardware": {
                "device_id": 0,
                "device_name": "Mock GPU",
                "compute_capability": "12.0",
                "unified_memory": False,
                "rdma_hca_count": 0,
                "comm_backend": "noop",
            },
            "topology": {
                "world_size": 1,
                "tp_size": 1,
                "pp_size": 1,
                "dp_size": 1,
                "cp_size": 1,
                "ep_size": 1,
                "etp_size": 1,
            },
            "model": {
                "model_id": "mock-qwen4",
                "architecture": "qwen4",
                "kv_quant": "fp8",
                "linear_state_dtype": "fp32",
                "ngram_placement": "device",
                "speculative_mode": self.speculative_mode,
                "draft_tokens": 7 if self.speculative_mode != "none" else 0,
                "proposal_head": "main",
                "speculative_adaptive": True,
                "graph_enabled": True,
                "graph_buckets": [1, 2, 4, 8],
                "overlap_enabled": True,
                "prefix_cache": True,
                "max_batch_size": 8,
                "max_context_tokens": self.max_context,
                "prefill_chunk_tokens": 4096,
            },
            "model_startup_scope": "rank0",
            "startup_timings_ms": {"model_load": 10.0, "warmup_total": 8.0},
            "warmup_graphs_captured": 4,
            "memory": {
                "device_total_bytes": 32 * 1024**3,
                "device_weights_bytes": 20 * 1024**3,
                "device_arena_bytes": 8 * 1024**3,
                "device_free_post_boot_bytes": 2 * 1024**3,
                "kv_capacity_tokens_peak": self.kv_peak,
            },
        }

    def _stats_payload(self) -> dict[str, Any]:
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
            "schema_version": 3,
            "requests": {"active": self._active, "queued": 0, "completed": self.request_count},
            "memory": {"peak_kv_utilization": 0.25},
            "totals": dict(self.totals),
            "steps": {
                "prefill": {"steps": self.request_count, "rows": self.request_count},
                "decode": {"steps": 0, "rows": 0},
                "speculative_verify": {"steps": sum(v["steps"] for v in self.steps_by_batch.values())},
                "decode_by_batch": by_b,
            },
        }

    async def _handle_chat(
        self, writer: asyncio.StreamWriter, payload: dict[str, Any], headers: dict[str, str]
    ) -> None:
        self._active += 1
        try:
            batch_now = self._active
            await asyncio.sleep(0.01)
            msgs = payload.get("messages") or []
            prompt_toks = self._estimate_tokens(msgs)
            # Simulate prefix cache hit for multi-turn messages (len > 2).
            cached_toks = int(prompt_toks * 0.65) if len(msgs) > 2 else 0
            computed_toks = prompt_toks - cached_toks

            thinking = bool((payload.get("chat_template_kwargs") or {}).get("enable_thinking", False))
            has_tools = bool(payload.get("tools"))
            max_tokens = int(payload.get("max_tokens", 128))
            first_user = " ".join(
                str(m.get("content") or "") for m in msgs if m.get("role") == "user"
            )

            # Craft valid deterministic output matching the requested check_kind.
            tool_calls = None
            reasoning = ""
            finish_reason = "stop"
            if "80 valid JSONL" in first_user:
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
                content = '[workers.worker-001]\nid = 1\ncluster = "us-west"\nrole = "prefill"\nport = 8001\nmax_batch = 64\nkv_quant = "fp8"'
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

            comp_toks = min(max_tokens, max(16, len(content.split()) + len(reasoning.split()) + 8))
            committed = max(1, comp_toks - 1)
            reas_toks = 12 if thinking else 0
            if self.speculative_mode == "none":
                drafted, accepted, spec_rounds = 0, 0, 0
            else:
                drafted, accepted = (28, 26) if self.request_count % 2 == 0 else (14, 7)
                spec_rounds = 4

            # A single decode step has latency but no consecutive commit interval.
            rounds = spec_rounds or 1
            # Update aggregate counters & batch bucket.
            self.request_count += 1
            self.totals["computed_prefill_tokens"] += computed_toks
            self.totals["reused_prompt_tokens"] += cached_toks
            self.totals["committed_decode_tokens"] += committed
            self.totals["decode_rounds"] += rounds
            self.totals["decode_row_rounds"] += rounds * batch_now
            self.totals["speculative_drafts_proposed"] += drafted
            self.totals["speculative_drafts_accepted"] += accepted

            b_entry = self.steps_by_batch.setdefault(
                batch_now,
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
            b_entry["steps"] += rounds
            b_entry["rows"] += rounds * batch_now
            b_entry["committed_tokens"] += committed
            b_entry["drafted_tokens"] += drafted
            b_entry["accepted_tokens"] += accepted
            b_entry["total_latency_ns"] += rounds * 4_000_000
            b_entry["busy_cadence_ns"] += rounds * 4_200_000
            b_entry["steady_steps"] += rounds - 1
            b_entry["steady_tokens"] += committed if rounds > 1 else 0
            b_entry["steady_ns"] += (rounds - 1) * 4_200_000

            # Stream SSE chunks using chunked transfer encoding.
            hdr = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(hdr)

            def _send_sse(obj: dict[str, Any] | str) -> None:
                data = (f"data: {obj}\n\n" if isinstance(obj, str) else f"data: {json.dumps(obj)}\n\n").encode(
                    "utf-8"
                )
                writer.write(f"{len(data):x}\r\n".encode("latin-1") + data + b"\r\n")

            if reasoning:
                _send_sse({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}]})
            if tool_calls:
                _send_sse({"choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}]})
            elif content:
                mid = max(1, len(content) // 2)
                _send_sse({"choices": [{"index": 0, "delta": {"content": content[:mid]}, "finish_reason": None}]})
                _send_sse({"choices": [{"index": 0, "delta": {"content": content[mid:]}, "finish_reason": None}]})

            _send_sse({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})

            final_chunk: dict[str, Any] = {
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
            }
            if headers.get("x-ninfer-metrics") == "1":
                final_chunk["ninfer_metrics"] = {
                    "request_id": self.request_count,
                    "finish_reason": finish_reason,
                    "timings_ms": {
                        "preprocess": 0.5,
                        "queue": 0.2,
                        "pd_transfer": 0.0,
                        "prefill": 12.0,
                        "ttft": 13.0,
                        "decode": 25.0,
                        "e2e": 38.0,
                        "tpot": 25.0 / committed,
                    },
                    "tokens": {
                        "prompt": prompt_toks,
                        "cached_prompt": cached_toks,
                        "computed_prefill": computed_toks,
                        "completion": comp_toks,
                        "reasoning": reas_toks,
                        "committed_decode": committed,
                    },
                    "rates": {
                        "prefill_tokens_per_second": computed_toks * 1000.0 / 12.0,
                        "decode_tokens_per_second": committed * 1000.0 / 25.0,
                    },
                    "speculative": {
                        "decode_rounds": rounds,
                        "speculative_rounds": spec_rounds,
                        "drafted_tokens": drafted,
                        "accepted_tokens": accepted,
                        "fallback_steps": 0,
                        "acceptance_rate": accepted / drafted if drafted else 0.0,
                        "tokens_per_round": 1.0 + accepted / spec_rounds if spec_rounds else 1.0,
                    },
                    "scheduling": {"preemptions": 0, "host_restores": 0},
                }
            _send_sse(final_chunk)
            _send_sse("[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            self._active -= 1


class ServeBenchUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_model_options(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args([
            "--linear-state-dtype", "BF16", "--ngram-placement", "disk",
            "--ngram-artifact", "/models/qwen4.ngram-q8.ninfer",
            "--device-memory-budget", "10GiB", "--warmup", "false",
        ])
        self.assertEqual(args.linear_state_dtype, "BF16")
        self.assertEqual(args.ngram_placement, "disk")
        self.assertEqual(args.ngram_artifact, "/models/qwen4.ngram-q8.ninfer")
        self.assertEqual(args.device_memory_budget, "10GiB")
        self.assertEqual(args.warmup, "false")
        for flag, value in (("--linear-state-dtype", "fp16"), ("--warmup", "2")):
            with self.assertRaises(SystemExit):
                parser.parse_args([flag, value])

    def test_proposal_head_modes(self) -> None:
        parser = build_arg_parser()
        self.assertEqual(parser.parse_args([]).proposal_head, "dedicated")
        for mode in ("dedicated", "main"):
            self.assertEqual(parser.parse_args(["--proposal-head", mode]).proposal_head, mode)
        for mode in ("optimized", "full"):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--proposal-head", mode])

    async def test_quality_checks_and_vram_guard(self) -> None:
        self.assertTrue(detect_repetitive_suffix(("A" * 64) * 7))
        self.assertFalse(detect_repetitive_suffix("Normal non-repeating prose about GPU kernels."))
        self.assertTrue(check_jsonl('{"a":1}\n{"a":2}\n{"a":3}')["valid"])
        self.assertFalse(check_jsonl('{"a":1}\nnot-json\n{"a":3}')["valid"])
        self.assertTrue(check_json_object('```json\n{"ok": true}\n```')["valid"])

        low_boot = {
            "hardware": {"unified_memory": False},
            "memory": {"device_free_post_boot_bytes": 100 * 1024 * 1024},
        }
        with self.assertRaises(RuntimeError):
            check_vram_headroom(low_boot, allow_low_vram=False)
        res = check_vram_headroom(low_boot, allow_low_vram=True)
        self.assertTrue(res["low_vram_headroom"])

        unified_boot = {
            "hardware": {"unified_memory": True},
            "memory": {"device_free_post_boot_bytes": 64 * 1024 * 1024},
        }
        self.assertFalse(check_vram_headroom(unified_boot)["low_vram_headroom"])

    async def test_stats_delta_reconstructs_latency_from_mean(self) -> None:
        before = {
            "totals": {"committed_decode_tokens": 100, "decode_rounds": 20, "decode_row_rounds": 40},
            "steps": {
                "decode_by_batch": [
                    {
                        "batch": 2,
                        "steps": 10,
                        "rows": 20,
                        "committed_tokens": 50,
                        "drafted_tokens": 60,
                        "accepted_tokens": 40,
                        "cadence_ms": 5.0,
                        "latency_mean_ms": 4.0,
                        "steady_steps": 8,
                        "steady_tokens": 40,
                        "steady_ns": 40_000_000,
                    }
                ]
            },
            "memory": {"peak_kv_utilization": 0.1},
        }
        after = {
            "totals": {"committed_decode_tokens": 220, "decode_rounds": 40, "decode_row_rounds": 80},
            "steps": {
                "decode_by_batch": [
                    {
                        "batch": 2,
                        "steps": 30,
                        "rows": 60,
                        "committed_tokens": 170,
                        "drafted_tokens": 180,
                        "accepted_tokens": 148,
                        "cadence_ms": 6.0,
                        "latency_mean_ms": 5.0,
                        "steady_steps": 28,
                        "steady_tokens": 160,
                        "steady_ns": 140_000_000,
                    }
                ]
            },
            "memory": {"peak_kv_utilization": 0.4},
        }
        delta = compute_stats_delta(before, after)
        b2 = delta["steps"]["decode_by_batch"]["2"]
        self.assertEqual(b2["steps"], 20)
        self.assertEqual(b2["steady_steps"], 20)
        self.assertAlmostEqual(b2["steady_decode_tokens_per_second"], 1200.0, places=3)
        # (30*5 - 10*4) / 20 = 110 / 20 = 5.5 ms
        self.assertAlmostEqual(b2["step_latency_mean_ms"], 5.5, places=3)

    async def test_audit_flags_missing_metrics_and_cache_mismatch(self) -> None:
        sr = ChatStreamResult(
            http_status=200,
            content="[workers.worker-001]\nkv_quant = \"fp8\"\n... omitted for brevity",
            finish_reason="stop",
            ninfer_metrics={
                "tokens": {"prompt": 100, "cached_prompt": 10, "computed_prefill": 80, "completion": 5, "reasoning": 0}
            },
        )
        audit = audit_stream_result(
            sr, check_kind="config_transcode", expect_cold_prefill=True, expect_reasoning=True
        )
        self.assertFalse(audit["ok"])
        self.assertIn("token_conservation_mismatch", audit["flags"])
        self.assertIn("unexpected_cache_hit", audit["flags"])
        self.assertIn("zero_reasoning_tokens", audit["flags"])
        self.assertIn("abbreviated_output", audit["flags"])

        # Preempted request recomputes extra prefill tokens; must NOT trigger conservation mismatch.
        sr_preempt = ChatStreamResult(
            http_status=200,
            content="ok",
            finish_reason="stop",
            ninfer_metrics={
                "tokens": {"prompt": 100, "cached_prompt": 0, "computed_prefill": 250, "completion": 20, "reasoning": 0},
                "scheduling": {"preemptions": 1, "host_restores": 0},
            },
        )
        audit_p = audit_stream_result(sr_preempt)
        self.assertTrue(audit_p["ok"])

    async def test_no_drafts_or_steady_samples(self) -> None:
        srv = _MockNInferServer()
        srv.speculative_mode = "none"
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = await run_cli_async([
                    "--url", f"http://127.0.0.1:{srv.port}", "--suite", "context,batch,saturation",
                    "--context-lengths", "1024", "--batch-sizes", "1", "--run-dir", tmp,
                ])
                self.assertEqual(rc, 0)
                suites = json.loads((Path(tmp) / "results.json").read_text())["suites"]
                point = suites["context"]["none"]["points"][0]
                self.assertEqual(point["summary"]["valid_samples"], 1)
                self.assertIsNone(point["summary"]["prefill_tokens_per_second_stddev"])
                self.assertIsNone(point["summary"]["speculative_acceptance_rate_mean"])
                self.assertEqual(suites["batch"]["mode"], "none")
                wave = suites["saturation"]["waves"][0]
                self.assertIsNone(wave["summary"]["wave_speculative_acceptance_rate"])
                self.assertIsNone(wave["summary"]["steady_decode_tokens_per_second"])
                self.assertAlmostEqual(wave["summary"]["step_latency_mean_ms"], 4.0)
                self.assertGreater(wave["summary"]["aggregate_decode_tokens_per_second"], 0)
        finally:
            await srv.stop()

    async def test_full_end_to_end_external_cli_against_mock_server(self) -> None:
        srv = _MockNInferServer(max_context=32768, kv_peak=32768)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "mock_run"
                rc = await run_cli_async(
                    [
                        "--profile",
                        "dev",
                        "--url",
                        f"http://127.0.0.1:{srv.port}",
                        "--context-lengths",
                        "1024,65536",
                        "--seeds",
                        "2",
                        "--concurrency",
                        "1,2",
                        "--batch-sizes",
                        "1,2",
                        "--run-dir",
                        str(run_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
                report = (run_dir / "report.md").read_text(encoding="utf-8")

                self.assertEqual(results["schema_version"], 2)
                self.assertEqual(manifest["model_id"], "mock-qwen4")

                # Context: 1024 ran cleanly, 65536 cleanly marked skipped_capacity.
                ctx_pts = results["suites"]["context"]["spec"]["points"]
                self.assertEqual(ctx_pts[0]["status"], "ok")
                summary = ctx_pts[0]["summary"]
                self.assertAlmostEqual(summary["speculative_acceptance_rate_mean"], (26 / 28 + 7 / 14) / 2)
                self.assertGreater(summary["prefill_tokens_per_second_mean"], 0)
                self.assertEqual(summary["server_ttft_ms_stddev"], 0.0)
                self.assertIn("ngram_placement=`device`", report)
                self.assertIn("graphs captured 4", report)
                self.assertIn("prefix_cache=`True`", report)
                self.assertEqual(ctx_pts[1]["status"], "skipped_capacity")

                # Agentic: all 4 dev categories populated, multi-turn cache hit > 0.
                ag = results["suites"]["agentic"]
                self.assertTrue(ag["prefix_cache"])
                self.assertEqual(len(ag["c1_by_category"]), 4)
                run = ag["concurrency_runs"][0]
                self.assertAlmostEqual(run["summary"]["wave_speculative_acceptance_rate"], 33 / 42)
                self.assertGreater(ag["c1_multiturn_cache"]["followup_hit_rate"], 0.5)
                self.assertEqual(len(ag["concurrency_runs"]), 2)

                # Batch & Saturation ran cleanly.
                self.assertEqual(results["suites"]["batch"]["waves"][0]["status"], "ok")
                self.assertEqual(results["suites"]["saturation"]["waves"][0]["status"], "ok")
                self.assertIn("Peak Saturation (Ceiling Reference", report)
                self.assertIn("Completion & Quality Outcomes", report)
                self.assertEqual(results["quality_summary"]["flagged_requests"], 0)
        finally:
            await srv.stop()


    async def test_thinking_budget_forwarding_and_capping(self) -> None:
        srv = _MockNInferServer(max_context=32768, kv_peak=32768)
        await srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = await run_cli_async(
                    [
                        "--profile",
                        "dev",
                        "--url",
                        f"http://127.0.0.1:{srv.port}",
                        "--suite",
                        "context,agentic,saturation",
                        "--context-lengths",
                        "1024",
                        "--concurrency",
                        "1",
                        "--batch-sizes",
                        "1",
                        "--thinking-budget",
                        "128",
                        "--run-dir",
                        tmp,
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertGreater(len(srv.chat_payloads), 0)
                for p in srv.chat_payloads:
                    mt = int(p["max_tokens"])
                    expected = min(128, mt - 16) if mt > 16 else max(1, mt // 2)
                    self.assertEqual(p.get("thinking_budget"), expected)
                    self.assertEqual((p.get("chat_template_kwargs") or {}).get("enable_thinking"), True)
                manifest = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["effective_config"].get("thinking_budget"), 128)
        finally:
            await srv.stop()


if __name__ == "__main__":
    unittest.main()
