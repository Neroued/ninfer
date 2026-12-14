"""Deterministic workload builders, fixtures, and /v1/responses/input_tokens calibrator."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .http_client import AsyncHttpClient


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_NEEDLE_VALUE = "KESTREL-7429"

# 32 heterogeneous systems / GPU / distributed inference technical passages.
# Combined with deterministic per-section telemetry parameters to keep entropy high
# across 8K..256K without repetitive patterns that distort attention or speculation.
TECH_PASSAGES: tuple[str, ...] = (
    (
        "Paged KV cache allocation partitions sequence history into fixed-size blocks tracked by "
        "a per-sequence page table. Physical frames are drawn from a unified context arena so "
        "heterogeneous attention layouts—including grouped-query attention, sliding-window layers, "
        "and recurrent gated delta-net state—share a single memory budget without internal waste."
    ),
    (
        "Continuous batching retires completed requests at step boundaries and admits waiting "
        "prefill chunks into spare compute slots. Chunked prefill caps active prompt tokens per "
        "iteration so long-context arrivals cannot stall decode latency for concurrent streaming "
        "clients sharing the same GPU execution stream."
    ),
    (
        "CUDA Graph capture records kernel launch descriptors and event edges into an executable "
        "DAG, eliminating per-step host dispatch overhead during small-batch decode. Bucketed graph "
        "shapes round active row counts upward to canonical power-of-two grids while masked tail "
        "slots avoid corrupting committed KV blocks or sampling buffers."
    ),
    (
        "Programmatic Dependent Launch allows a downstream kernel to start prologue address math "
        "and weight prefetch before the upstream producer finishes writing its final tile. Any "
        "temporary workspace buffer read across a PDL boundary must outlive the entire overlapping "
        "chain; premature bump-allocator reuse introduces silent race corruption under replay."
    ),
    (
        "FP8 E4M3 quantization encodes activations and KV entries in one byte with per-head or "
        "per-block scaling factors, roughly halving HBM traffic relative to BF16 while retaining "
        "dynamic range across outlier channels. Dequantization fused inside tensor-core MMA loops "
        "avoids extra global memory round trips."
    ),
    (
        "NVFP4 block-scaled formats pack two 4-bit floating-point values per byte alongside E4M3 "
        "micro-scales over 16-element groups. Hardware block-scaled tensor MMA instructions decode "
        "operands directly in register files, raising memory-bound decode throughput when weight "
        "bandwidth dominates step latency."
    ),
    (
        "Radix prefix caching organizes immutable full KV blocks by chained 64-bit content hashes "
        "spanning system prompts, tool schemas, and prior turns. Incoming multi-turn sessions pin "
        "matching chains in O(depth) time and compute prefill only on uncached suffix tokens, while "
        "unpinned leaves drain in O(1) LRU order under memory pressure."
    ),
    (
        "Speculative decoding pairs a lightweight multi-token draft head with exact parallel "
        "verification in a single target forward pass. Acceptance depends on token entropy: rigid "
        "code transformations and schema-guided outputs accept most proposed tokens per round, "
        "whereas open-ended creative prose exhibits lower acceptance and benefits from adaptive "
        "draft budget throttling."
    ),
    (
        "Disaggregated prefill-decode serving separates compute-intensive prompt ingestion from "
        "bandwidth-bound autoregressive generation. Prefill replicas materialize KV blocks, grant "
        "time-bounded leases, and stream layer pages to decode replicas over GPUDirect RDMA or "
        "staged pinned rings before releasing local occupancy."
    ),
    (
        "RoCEv2 transport tuning requires matching congestion-control ECN thresholds, PFC pause "
        "headroom, and queue-pair retry counters to cluster switch buffers. Transient receiver-not-"
        "ready retries spike tail TTFT unless routers quarantine degraded prefill peers and fall "
        "back transparently to local prefill execution."
    ),
    (
        "Mixture-of-Experts routing maps each token hidden state through a lightweight gate "
        "projection, selects top-k expert indices with normalized weights, and permutes token "
        "rows into contiguous expert buckets. Keeping gate logits resident until top-k selection "
        "completes prevents aliasing with concurrent input quantization kernels."
    ),
    (
        "Expert parallelism distributes MoE weights across ranks via variable-length all-to-all "
        "dispatch and combine collectives. Overlapping communication with shared-expert dense FFN "
        "compute hides interconnect latency on NVLink and multi-NIC InfiniBand fabrics, provided "
        "workspace staging buffers remain isolated per communication epoch."
    ),
    (
        "Tensor parallelism splits column-parallel projections without communication and sums "
        "row-parallel outputs through an all-reduce barrier. Fusion of residual addition, RMSNorm, "
        "and activation quantization immediately after the collective shrinks kernel launch count "
        "and trims global bandwidth overhead across small batches."
    ),
    (
        "Pipeline parallelism partitions transformer layers across stages and schedules micro-batch "
        "chunks to keep accelerator SMs busy. Adaptive prefill chunk sizing balances pipeline "
        "bubble fraction against per-chunk GEMM arithmetic intensity as prompt lengths vary from "
        "short chat turns to 256K repository contexts."
    ),
    (
        "Gated Delta-Net recurrent layers maintain fixed-size per-head state matrices instead of "
        "growing linear KV histories. Retaining state updates in FP32 while storing attention KV "
        "in FP8 preserves long-horizon numerical stability without expanding memory footprint "
        "proportionally to sequence length."
    ),
    (
        "Per-layer embeddings inject high-dimensional token features at every decoder layer. "
        "Placing hot tables on device when VRAM permits—or overlapping asynchronous host-to-device "
        "uploads with preceding attention projections—keeps decode latency predictable under tight "
        "memory ceilings."
    ),
    (
        "Unified-memory workstations eliminate discrete PCIe copy bottlenecks between CPU and GPU "
        "DRAM, yet aggregate memory bandwidth remains lower than flagship discrete GDDR7 cards. "
        "Benchmarking across both architectures reveals where workloads shift from compute-limited "
        "prefill to memory-bandwidth-limited decode."
    ),
    (
        "Windows WDDM virtual memory management silently migrates overflowing GPU allocations into "
        "system RAM over PCIe rather than failing with out-of-memory errors. Verifying post-boot "
        "free VRAM headroom before benchmarking prevents accidental half-speed measurements caused "
        "by desktop compositor memory pressure."
    ),
    (
        "Lock-free SeqLock telemetry lets a single engine thread commit step timings, token counts, "
        "and batch-indexed steady-state accumulators with zero heap allocation or mutex contention, "
        "while concurrent HTTP observability endpoints read consistent snapshots by retrying only "
        "when the sequence counter changes mid-copy."
    ),
    (
        "Per-request lifecycle metrics decompose end-to-end latency into preprocessing, admission "
        "queueing, disaggregated KV transfer, computed prefill, and committed decode phases. "
        "Attaching these numbers to final streaming SSE frames eliminates fragile log parsing and "
        "preserves exact token conservation invariants."
    ),
    (
        "Streaming Server-Sent Events carry incremental UTF-8 deltas and tool-call argument chunks "
        "over chunked HTTP/1.1 connections. Recording monotonic timestamps directly on socket line "
        "arrival isolates client-observed TTFT and inter-chunk latency from buffered HTTP library "
        "batching artifacts."
    ),
    (
        "Grammar-constrained decoding compiles JSON schemas or regular expressions into deterministic "
        "finite automata and masks disallowed vocabulary logits prior to sampling. Caching compiled "
        "automata across concurrent requests avoids repeated host CPU stalls during high-throughput "
        "structured extraction workloads."
    ),
    (
        "Rotary positional embeddings apply paired trigonometric rotations across head dimensions, "
        "with interleaved 3D multi-axis variants mapping temporal, height, and width coordinates for "
        "multimodal image and video tokens. Vectorized half-precision loads keep RoPE bandwidth-bound "
        "and fuse cleanly with KV cache writes."
    ),
    (
        "Preemption under KV capacity saturation either recomputes evicted suffix tokens or swaps "
        "pages to pinned host memory. Tracking preemption counts and host restores alongside tail "
        "TPOT exposes hidden scheduling thrash that aggregate throughput alone would obscure."
    ),
    (
        "Split-KV FlashAttention divides long sequence histories across thread blocks when batch "
        "size is small, accumulating partial log-sum-exp numerators and denominators before a "
        "lightweight reduction kernel merges final outputs. Dynamic split heuristics maintain SM "
        "occupancy from 1K through 256K context lengths."
    ),
    (
        "Host-device decode overlap executes CPU scheduler bookkeeping, token detokenization, and "
        "SSE emission for step N concurrently while GPU kernels compute step N+1. Measuring both "
        "per-step execution latency and busy step cadence quantifies how much host jitter leaks "
        "into steady-state generation."
    ),
    (
        "Sampling pipelines apply temperature scaling, repetition or presence penalties, top-k "
        "filtering, and nucleus top-p truncation on GPU logits. Disabling presence penalties during "
        "exact mechanical code editing prevents artificial suppression of legitimate repeated "
        "language keywords and type identifiers."
    ),
    (
        "Tool-calling agent loops alternate short model decisions with large deterministic context "
        "appends such as file reads, grep listings, and compiler diagnostics. Effective serving "
        "engines must pair high prefix-cache hit rates with rapid incremental prefill on newly "
        "appended tool outputs."
    ),
    (
        "Reasoning models emit extended internal chain-of-thought tokens before final user-visible "
        "answers. Separating reasoning token counts from visible completion tokens clarifies true "
        "response budget usage and detects degenerate repetition loops before they monopolize GPU "
        "slots."
    ),
    (
        "Async HTTP/1.1 connection management using pure standard-library sockets removes external "
        "packaging friction across x86_64 workstations, ARM64 unified-memory nodes, and air-gapped "
        "datacenter containers while preserving deterministic concurrency wave release."
    ),
    (
        "Micro-benchmarking engines directly in C++ with synthetic token IDs isolates scheduler "
        "overhead, CUDA Graph dispatch efficiency, and prefix-cache hit speedup from HTTP parsing, "
        "chat-template rendering, and tokenizer variance, creating a clean target for Nsight Systems "
        "range profiling."
    ),
    (
        "Reproducible performance reports record git commit hashes, dirty tree status, hardware "
        "clocks, driver versions, quantization formats, speculative draft budgets, and exact raw "
        "sample outcomes—including any skipped capacity points or aborted requests—so regressions "
        "remain auditable months later."
    ),
)


def build_sampling_params(
    mode: str = "common",
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    if mode == "greedy":
        params: dict[str, Any] = {"temperature": 0.0, "top_k": 1}
    elif mode == "saturation":
        params = {
            "temperature": 0.2,
            "top_p": 0.95,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }
    elif mode == "common":
        params = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.0,
            "frequency_penalty": 0.0,
        }
    else:
        raise ValueError(f"Unknown sampling mode: {mode!r}")
    if seed is not None:
        params["seed"] = int(seed)
    return params


def build_chat_template_kwargs(enable_thinking: bool) -> dict[str, Any]:
    return {"enable_thinking": bool(enable_thinking)}


def _format_section(section_idx: int, rng: random.Random) -> str:
    p1 = TECH_PASSAGES[rng.randrange(len(TECH_PASSAGES))]
    p2 = TECH_PASSAGES[rng.randrange(len(TECH_PASSAGES))]
    node_id = rng.randint(10, 99)
    epoch = rng.randint(1000, 9999)
    bw = rng.randint(280, 1790)
    lat_us = rng.randint(18, 940)
    kv_pct = rng.randint(12, 94)
    digest = f"{rng.getrandbits(32):08x}"
    return (
        f"## Section {section_idx:04d} [node-{node_id} epoch={epoch} sha={digest} "
        f"bw={bw}GB/s lat={lat_us}us kv={kv_pct}%]\n"
        f"{p1} {p2}"
    )


def build_context_pad(blocks: int, seed: int, label: str = "ctx") -> str:
    """Deterministically generates `blocks` high-entropy technical reference sections."""
    if blocks <= 0:
        return ""
    rng = random.Random(f"ninfer-pad:{label}:{seed}")
    parts = [f"### Reference Context ({label}, seed={seed})"]
    for idx in range(1, blocks + 1):
        parts.append(_format_section(idx, rng))
    return "\n\n".join(parts)


def build_context_document_messages(
    *,
    num_sections: int,
    seed: int,
    nonce: str,
    needle_value: str = DEFAULT_NEEDLE_VALUE,
    with_needle_instruction: bool = False,
    trim_words: int = 0,
) -> list[dict[str, str]]:
    """Constructs a deterministic long-context prompt with a 60%-depth audit anchor."""
    n = max(1, int(num_sections))
    rng = random.Random(f"ninfer-longctx:{seed}")
    needle_pos = max(1, int(n * 0.60))

    sections: list[str] = [
        f"Run-Nonce: {nonce}\n"
        f"Document-Kind: Distributed Inference Architecture Telemetry Archive\n"
    ]
    for idx in range(1, n + 1):
        sec = _format_section(idx, rng)
        if idx == needle_pos:
            sec += (
                f"\n[Compliance Checkpoint #{idx:04d}] "
                f"AUDIT_TOKEN: {needle_value} (status=VERIFIED, shard=primary)."
            )
        sections.append(sec)

    if trim_words > 0 and len(sections) > 2:
        words = sections[-1].split()
        if trim_words < len(words):
            sections[-1] = " ".join(words[:-trim_words])

    if with_needle_instruction:
        footer = (
            "\n\nTask: First report the exact AUDIT_TOKEN recorded in the Compliance Checkpoint "
            "above, then provide a concise ~100-word technical summary covering the key "
            "memory, scheduling, and transport mechanisms described in the archive."
        )
    else:
        footer = (
            "\n\nTask: Provide a detailed technical synthesis of the architectural trade-offs "
            "covered in this archive, addressing memory hierarchy, graph execution, and "
            "scheduling concurrency."
        )

    body = "\n\n".join(sections) + footer
    return [{"role": "user", "content": body}]


async def count_input_tokens(
    client: AsyncHttpClient,
    *,
    model_id: str,
    messages: list[dict[str, Any]],
    enable_thinking: bool = False,
    timeout_s: float = 30.0,
) -> int | None:
    payload: dict[str, Any] = {
        "model": model_id,
        "input": messages,
        "chat_template_kwargs": build_chat_template_kwargs(enable_thinking),
    }
    resp = await client.post_json("/v1/responses/input_tokens", payload, timeout_s=timeout_s)
    if resp.status == 200 and isinstance(resp.data, dict) and "input_tokens" in resp.data:
        return int(resp.data["input_tokens"])
    return None


class ContextPromptCalibrator:
    """Binary-searches exact section count via POST /v1/responses/input_tokens (±16 tokens)."""

    def __init__(self, client: AsyncHttpClient, model_id: str) -> None:
        self.client = client
        self.model_id = model_id
        self._hint_sections: dict[tuple[int, bool], int] = {}
        self._tokens_per_section: float = 135.0
        self._endpoint_supported: bool | None = None

    async def build_calibrated_messages(
        self,
        *,
        target_tokens: int,
        seed: int,
        nonce: str,
        with_needle_instruction: bool = False,
        tolerance: int = 16,
    ) -> tuple[list[dict[str, str]], int, str]:
        key = (target_tokens, with_needle_instruction)
        est_sec = self._hint_sections.get(
            key, max(2, int(round(target_tokens / max(self._tokens_per_section, 40.0))))
        )

        if self._endpoint_supported is False:
            msgs = build_context_document_messages(
                num_sections=est_sec,
                seed=seed,
                nonce=nonce,
                with_needle_instruction=with_needle_instruction,
            )
            approx = len(msgs[0]["content"]) // 4
            return msgs, approx, "char_heuristic"

        async def _measure(num_sec: int, trim_words: int = 0) -> tuple[list[dict[str, str]], int | None]:
            msgs = build_context_document_messages(
                num_sections=num_sec,
                seed=seed,
                nonce=nonce,
                with_needle_instruction=with_needle_instruction,
                trim_words=trim_words,
            )
            toks = await count_input_tokens(
                self.client,
                model_id=self.model_id,
                messages=msgs,
                enable_thinking=False,
                timeout_s=60.0,
            )
            return msgs, toks

        best_msgs, best_toks = await _measure(est_sec)
        if best_toks is None:
            self._endpoint_supported = False
            approx = len(best_msgs[0]["content"]) // 4
            return best_msgs, approx, "char_heuristic"

        self._endpoint_supported = True
        if est_sec > 0 and best_toks > 0:
            self._tokens_per_section = best_toks / est_sec

        # Refine section count using secant / binary search (bounded iterations).
        lo_sec, hi_sec = 1, max(est_sec * 2 + 8, int(target_tokens / 30) + 16)
        cur_sec, cur_toks = est_sec, best_toks
        for _ in range(8):
            diff = cur_toks - target_tokens
            if abs(diff) <= tolerance:
                break
            if cur_toks < target_tokens:
                lo_sec = max(lo_sec, cur_sec)
            else:
                hi_sec = min(hi_sec, cur_sec)

            # Secant step clamped inside [lo_sec, hi_sec].
            tps = cur_toks / max(cur_sec, 1)
            if tps > 10.0:
                self._tokens_per_section = tps
                proposal = int(round(target_tokens / tps))
            else:
                proposal = (lo_sec + hi_sec) // 2

            if proposal == cur_sec:
                proposal = cur_sec + (1 if cur_toks < target_tokens else -1)
            proposal = max(lo_sec, min(hi_sec, proposal))
            if proposal == cur_sec:
                break

            msgs, toks = await _measure(proposal)
            if toks is None:
                break
            cur_sec, cur_toks = proposal, toks
            if abs(cur_toks - target_tokens) < abs(best_toks - target_tokens):
                best_msgs, best_toks = msgs, toks
            if hi_sec - lo_sec <= 1:
                break

        # If we overshot by more than `tolerance`, trim words from the last section.
        if best_toks > target_tokens + tolerance:
            excess_toks = best_toks - target_tokens
            trim_lo = 0
            trim_hi = max(1, int(excess_toks * 1.4))
            chosen_sec = cur_sec if best_toks == cur_toks else est_sec
            # Use the section count that produced best_msgs if it was > target_tokens.
            if cur_toks > target_tokens and abs(cur_toks - target_tokens) <= abs(best_toks - target_tokens):
                chosen_sec = cur_sec
            elif cur_toks < target_tokens:
                chosen_sec = cur_sec + 1
            for _ in range(4):
                mid = (trim_lo + trim_hi) // 2
                msgs, toks = await _measure(chosen_sec, trim_words=mid)
                if toks is None:
                    break
                if abs(toks - target_tokens) < abs(best_toks - target_tokens):
                    best_msgs, best_toks = msgs, toks
                if abs(toks - target_tokens) <= tolerance:
                    break
                if toks > target_tokens:
                    trim_lo = mid + 1
                else:
                    trim_hi = max(trim_lo, mid - 1)
        elif best_toks < target_tokens - tolerance:
            # Step up by 1 section and trim down to hit within ±tolerance.
            up_sec = max(1, cur_sec + 1 if cur_toks < target_tokens else cur_sec)
            msgs_up, toks_up = await _measure(up_sec, trim_words=0)
            if toks_up is not None:
                if abs(toks_up - target_tokens) < abs(best_toks - target_tokens):
                    best_msgs, best_toks = msgs_up, toks_up
                if toks_up > target_tokens + tolerance:
                    trim_lo = 0
                    trim_hi = max(2, int((toks_up - target_tokens) * 1.5))
                    for _ in range(5):
                        mid = (trim_lo + trim_hi) // 2
                        msgs, toks = await _measure(up_sec, trim_words=mid)
                        if toks is None:
                            break
                        if abs(toks - target_tokens) < abs(best_toks - target_tokens):
                            best_msgs, best_toks = msgs, toks
                        if abs(toks - target_tokens) <= tolerance:
                            break
                        if toks > target_tokens:
                            trim_lo = mid + 1
                        else:
                            trim_hi = max(trim_lo, mid - 1)

        self._hint_sections[key] = cur_sec
        return best_msgs, best_toks, "input_tokens_api"


def load_agentic_fixtures() -> dict[str, Any]:
    path = FIXTURES_DIR / "agentic_scenarios.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_config_transcode_jsonl() -> str:
    path = FIXTURES_DIR / "config_transcode_jsonl.txt"
    return path.read_text(encoding="utf-8").strip()


def build_saturation_transcode_messages(jsonl_blob: str, *, nonce: str) -> list[dict[str, str]]:
    line_count = len(jsonl_blob.splitlines())
    prompt = (
        f"Job-ID: {nonce}\n"
        f"Convert ALL {line_count} JSONL worker records below into TOML sections in exact order "
        f"from worker-001 through worker-{line_count:03d}.\n"
        "Use this exact TOML format for every record with zero commentary, no markdown fences, "
        "and no omissions or abbreviations:\n\n"
        "[workers.worker-001]\n"
        "id = 1\n"
        'cluster = "us-west"\n'
        'role = "prefill"\n'
        "port = 8001\n"
        "max_batch = 64\n"
        'kv_quant = "fp8"\n\n'
        f"Input JSONL ({line_count} records):\n"
        f"{jsonl_blob}"
    )
    return [{"role": "user", "content": prompt}]
