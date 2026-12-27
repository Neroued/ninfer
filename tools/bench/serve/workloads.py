"""Deterministic workload builders, calibrated prefix-hit generator, and domain-drift corpora."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .http_client import AsyncHttpClient


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_NEEDLE_VALUE = "KESTREL-7429"

# 32 heterogeneous systems / GPU / distributed inference technical passages.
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
        "chat-template rendering, and tokenizer variance, creating a clean target for system "
        "timeline profiling."
    ),
    (
        "Reproducible performance reports record git commit hashes, dirty tree status, hardware "
        "clocks, driver versions, quantization formats, speculative draft budgets, and exact raw "
        "sample outcomes—including any skipped capacity points or aborted requests—so regressions "
        "remain auditable months later."
    ),
)

# Heterogeneous built-in domain corpora for sla_drift (EPLB domain-shift evaluation).
_DOMAIN_CODE_SNIPPETS: tuple[str, ...] = (
    (
        "template <typename T, int BlockK>\n"
        "__device__ __forceinline__ void load_tile_vec4(const T* __restrict__ src,\n"
        "                                               T* __restrict__ smem,\n"
        "                                               int stride, int lane) {\n"
        "    const int row = lane >> 3;\n"
        "    const int col = (lane & 7) * 4;\n"
        "    *reinterpret_cast<uint4*>(smem + row * BlockK + col) =\n"
        "        *reinterpret_cast<const uint4*>(src + row * stride + col);\n"
        "}\n"
    ),
    (
        "struct MigrationSlotPlan {\n"
        "    uint32_t layer_id = 0;\n"
        "    uint32_t src_rank = 0;\n"
        "    uint32_t dst_rank = 0;\n"
        "    uint32_t expert_id = 0;\n"
        "    uint32_t dst_slot = 0;\n"
        "    double expected_gain_us = 0.0;\n"
        "};\n"
    ),
    (
        "void RadixTree::evict_unpinned_leaves(std::size_t need_blocks, std::vector<uint32_t>& out) {\n"
        "    while (out.size() < need_blocks && !lru_leaves_.empty()) {\n"
        "        Node* leaf = lru_leaves_.pop_front();\n"
        "        if (leaf->refcount != 0 || leaf->child_count != 0) continue;\n"
        "        out.push_back(leaf->physical_block);\n"
        "        Node* parent = leaf->parent;\n"
        "        erase_node(leaf);\n"
        "        if (parent && parent->refcount == 0 && --parent->child_count == 0) {\n"
        "            lru_leaves_.push_back(parent);\n"
        "        }\n"
        "    }\n"
        "}\n"
    ),
)

_DOMAIN_MATH_SNIPPETS: tuple[str, ...] = (
    (
        "Theorem (Convexity of Makespan Under Heterogeneous Load). Let x_1, ..., x_m >= 0 denote "
        "routed token counts across m expert ranks with sum_i x_i = N and piecewise-linear latency "
        "f(x) = t_0 + alpha * max(0, x - n_split) + beta * min(x, n_split) where alpha > beta > 0. "
        "Prove that max_i f(x_i) is minimized when max_i x_i - min_i x_i <= 1, and derive the exact "
        "subdifferential of Phi(x) = max_i f(x_i) at boundary points where multiple ranks tie."
    ),
    (
        "Problem (Spectral Gap of Expander Routing Graphs). Consider a d-regular bipartite transfer "
        "graph G = (U, V, E) with |U| = |V| = R ranks and edge capacities c(e) in {27.5, 54.5} GB/s. "
        "Using Hall's marriage theorem and Birkhoff-von Neumann decomposition, show that any demand "
        "matrix D with row and column sums bounded by Delta admits a conflict-free schedule of at "
        "most Delta synchronous rounds, and bound the total transfer makespan via edge coloring."
    ),
    (
        "Problem (Martingale Concentration for Adaptive Acceptance Windows). Let A_1, ..., A_T be "
        "dependent Bernoulli acceptance indicators with conditional expectation E[A_t | F_{t-1}] = p_t. "
        "Derive a sharp Azuma-Hoeffding and empirical Bernstein bound for the exponentially weighted "
        "moving average E_t = (1 - lambda) E_{t-1} + lambda A_t, and determine the optimal decay "
        "parameter lambda minimizing mean-squared tracking error under a step change Delta_p."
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
    elif mode == "sla":
        params = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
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
            "\n\nTask: On the very first line, output the exact AUDIT_TOKEN recorded in the "
            "Compliance Checkpoint above. Then write a detailed 200-word technical synthesis "
            "explaining the memory hierarchy, CUDA Graph batching, prefix caching, and "
            "scheduling trade-offs described across this archive."
        )
    else:
        footer = (
            "\n\nTask: Provide a detailed technical synthesis of the architectural trade-offs "
            "covered in this archive, addressing memory hierarchy, graph execution, and "
            "scheduling concurrency."
        )

    body = "\n\n".join(sections) + footer
    return [{"role": "user", "content": body}]


def build_text_block(*, num_sections: int, seed: int, header: str, trim_words: int = 0) -> str:
    """Builds a deterministic high-entropy text block of `num_sections` sections."""
    n = max(1, int(num_sections))
    rng = random.Random(f"ninfer-block:{header}:{seed}")
    parts = [header]
    for idx in range(1, n + 1):
        parts.append(_format_section(idx, rng))
    if trim_words > 0 and len(parts) > 1:
        words = parts[-1].split()
        if trim_words < len(words):
            parts[-1] = " ".join(words[:-trim_words])
    return "\n\n".join(parts)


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
    """Binary-searches exact section count via POST /v1/responses/input_tokens (±tolerance)."""

    def __init__(self, client: AsyncHttpClient, model_id: str) -> None:
        self.client = client
        self.model_id = model_id
        self._hint_sections: dict[tuple[int, bool], int] = {}
        self._tokens_per_section: float = 135.0
        self._endpoint_supported: bool | None = None

    async def _calibrate_generic(
        self,
        *,
        target_tokens: int,
        builder: Any,
        cache_key: Any,
        tolerance: int = 16,
    ) -> tuple[list[dict[str, str]], int, str]:
        est_sec = self._hint_sections.get(
            cache_key, max(1, int(round(target_tokens / max(self._tokens_per_section, 40.0))))
        )

        if self._endpoint_supported is False:
            msgs = builder(est_sec, 0)
            approx = len(msgs[0]["content"]) // 4
            return msgs, approx, "char_heuristic"

        async def _measure(num_sec: int, trim_words: int = 0) -> tuple[list[dict[str, str]], int | None]:
            msgs = builder(num_sec, trim_words)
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

        if best_toks > target_tokens + tolerance:
            excess_toks = best_toks - target_tokens
            trim_lo = 0
            trim_hi = max(1, int(excess_toks * 1.4))
            chosen_sec = cur_sec if best_toks == cur_toks else est_sec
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

        self._hint_sections[cache_key] = cur_sec
        return best_msgs, best_toks, "input_tokens_api"

    async def build_calibrated_messages(
        self,
        *,
        target_tokens: int,
        seed: int,
        nonce: str,
        with_needle_instruction: bool = False,
        tolerance: int = 16,
    ) -> tuple[list[dict[str, str]], int, str]:
        def _builder(num_sec: int, trim_words: int) -> list[dict[str, str]]:
            return build_context_document_messages(
                num_sections=num_sec,
                seed=seed,
                nonce=nonce,
                with_needle_instruction=with_needle_instruction,
                trim_words=trim_words,
            )

        return await self._calibrate_generic(
            target_tokens=target_tokens,
            builder=_builder,
            cache_key=(target_tokens, with_needle_instruction),
            tolerance=tolerance,
        )


class PrefixHitWorkloadBuilder:
    """Builds exact calibrated shared-prefix + unique-suffix prompts for SLA benchmarks.

    Guarantees byte-identical prefixes across all lanes of a wave while varying every suffix
    independently, so Radix prefix cache achieves a controllable target hit ratio (e.g. 0.93
    for business Prefill SLA or 0.999 for rapid 110K Decode loading).
    """

    def __init__(self, calibrator: ContextPromptCalibrator) -> None:
        self.calibrator = calibrator
        self._prefix_cache: dict[tuple[int, int, str], tuple[str, int, str]] = {}
        self._suffix_geom_cache: dict[tuple[int, int], tuple[int, int, int, str]] = {}

    async def build_wave_prompts(
        self,
        *,
        target_isl: int,
        hit_ratio: float,
        wave_nonce: str,
        lanes: int,
        base_seed: int = 3001,
    ) -> dict[str, Any]:
        if hit_ratio < 0.0 or hit_ratio >= 1.0:
            raise ValueError(f"hit_ratio must be in [0.0, 1.0), got {hit_ratio}")

        # Pure cold prefill: no shared prefix warmup needed.
        if hit_ratio == 0.0:
            lane_messages: list[list[dict[str, str]]] = []
            measured_toks = target_isl
            cal_method = "input_tokens_api"
            for lane in range(lanes):
                msgs, toks, cal_method = await self.calibrator.build_calibrated_messages(
                    target_tokens=target_isl,
                    seed=base_seed + lane,
                    nonce=f"{wave_nonce}-cold-L{lane}",
                    with_needle_instruction=False,
                    tolerance=max(16, target_isl // 500),
                )
                lane_messages.append(msgs)
                measured_toks = toks
            return {
                "warmup_messages": None,
                "lane_messages": lane_messages,
                "target_prefix_tokens": 0,
                "measured_prefix_tokens": 0,
                "measured_total_tokens": measured_toks,
                "calibration_method": cal_method,
            }

        target_prefix = max(64, int(round(target_isl * hit_ratio)))
        target_suffix = max(16, target_isl - target_prefix)
        prefix_tol = max(16, target_prefix // 400)
        suffix_tol = max(16, target_suffix // 100)

        # Reuse calibrated byte-identical shared prefix across waves sharing prefix_tag (or wave_nonce).
        prefix_tag = wave_nonce.split("|")[0]
        p_cache_key = (target_isl, target_prefix, prefix_tag)
        if p_cache_key in self._prefix_cache:
            shared_prefix_text, prefix_toks, cal_method = self._prefix_cache[p_cache_key]
        else:
            prefix_header = f"Shared-Prefix-ID: {prefix_tag}\nArchive-Scope: SLA Shared Context"

            def _prefix_builder(num_sec: int, trim_words: int) -> list[dict[str, str]]:
                txt = build_text_block(
                    num_sections=num_sec, seed=base_seed, header=prefix_header, trim_words=trim_words
                )
                return [
                    {"role": "system", "content": txt},
                    {"role": "user", "content": "Acknowledge receipt with OK."},
                ]

            prefix_msgs, prefix_toks, cal_method = await self.calibrator._calibrate_generic(
                target_tokens=target_prefix,
                builder=_prefix_builder,
                cache_key=("sla_prefix", target_prefix),
                tolerance=prefix_tol,
            )
            shared_prefix_text = prefix_msgs[0]["content"]
            self._prefix_cache[p_cache_key] = (shared_prefix_text, prefix_toks, cal_method)

        # Calibrate suffix section count on lane 0, then reuse section/trim geometry for all lanes.
        def _full_builder(lane_idx: int) -> Any:
            def _b(num_sec: int, trim_words: int) -> list[dict[str, str]]:
                if target_suffix <= 96:
                    # Tiny unique suffix for near-100% full-hit decode seeding.
                    rng = random.Random(f"ninfer-tiny:{wave_nonce}:{base_seed + lane_idx}")
                    words = [f"tok{rng.randint(1000, 9999)}_{i}" for i in range(max(8, target_suffix // 2))]
                    suffix = (
                        f"Lane-Nonce: {wave_nonce}-L{lane_idx}\n"
                        + " ".join(words)
                        + "\nContinue the technical engineering analysis in full detail:"
                    )
                else:
                    suffix_txt = build_text_block(
                        num_sections=num_sec,
                        seed=base_seed + 1000 + lane_idx,
                        header=f"Lane-Suffix-ID: {wave_nonce}-L{lane_idx}",
                        trim_words=trim_words,
                    )
                    suffix = (
                        suffix_txt
                        + "\n\nProvide a detailed technical continuation addressing every checkpoint above:"
                    )
                # Put shared context in leading `system` turn so frontends mark is_system_or_tools_end=true
                # and engines pin an exact Tier-A SharedAnchor on the very first warmup request.
                return [
                    {"role": "system", "content": shared_prefix_text},
                    {"role": "user", "content": suffix},
                ]

            return _b

        if target_suffix <= 96:
            lane_messages = [_full_builder(lane)(1, 0) for lane in range(lanes)]
            measured_total = await count_input_tokens(
                self.calibrator.client,
                model_id=self.calibrator.model_id,
                messages=lane_messages[0],
                enable_thinking=False,
                timeout_s=60.0,
            )
            if measured_total is None:
                measured_total = sum(len(m["content"]) for m in lane_messages[0]) // 4
        else:
            # Calibrate suffix length standalone, then attach to shared prefix verbatim.
            def _suffix_only(num_sec: int, trim_words: int) -> list[dict[str, str]]:
                txt = build_text_block(
                    num_sections=num_sec,
                    seed=base_seed + 1000,
                    header=f"Lane-Suffix-ID: {wave_nonce}-L0",
                    trim_words=trim_words,
                )
                return [{"role": "user", "content": txt}]

            _, suf_toks, cal_method = await self.calibrator._calibrate_generic(
                target_tokens=target_suffix,
                builder=_suffix_only,
                cache_key=("sla_suffix", target_suffix),
                tolerance=suffix_tol,
            )
            chosen_sec = self.calibrator._hint_sections.get(("sla_suffix", target_suffix), 1)
            # Adjust trim slightly if needed on lane 0, then generate all lanes deterministically.
            trim_w = 0
            if suf_toks > target_suffix + suffix_tol:
                trim_w = max(0, int((suf_toks - target_suffix) * 0.75))
            lane_messages = [_full_builder(lane)(chosen_sec, trim_w) for lane in range(lanes)]
            measured_total = await count_input_tokens(
                self.calibrator.client,
                model_id=self.calibrator.model_id,
                messages=lane_messages[0],
                enable_thinking=False,
                timeout_s=60.0,
            )
            if measured_total is None:
                measured_total = prefix_toks + suf_toks

        warmup_messages = [
            {"role": "system", "content": shared_prefix_text},
            {
                "role": "user",
                "content": "Warmup check: confirm the shared system context above is loaded by replying OK.",
            },
        ]
        return {
            "shared_prefix_text": shared_prefix_text,
            "warmup_messages": warmup_messages,
            "lane_messages": lane_messages,
            "target_prefix_tokens": target_prefix,
            "measured_prefix_tokens": prefix_toks,
            "measured_total_tokens": measured_total,
            "calibration_method": cal_method,
        }


def build_drift_domain_prompts(
    *,
    domain: str,
    count: int,
    seed: int,
    wave_nonce: str,
    custom_text: str | None = None,
    target_chars: int = 8000,
) -> list[list[dict[str, str]]]:
    """Builds heterogeneous prompts for one domain stage of sla_drift (e.g. code vs math)."""
    prompts: list[list[dict[str, str]]] = []
    for idx in range(count):
        rng = random.Random(f"ninfer-drift:{domain}:{seed}:{idx}")
        if custom_text:
            chunks = custom_text.splitlines()
            if len(chunks) > 40:
                start = rng.randrange(0, max(1, len(chunks) - 40))
                excerpt = "\n".join(chunks[start : start + 120])[:target_chars]
            else:
                excerpt = custom_text[:target_chars]
            body = (
                f"Drift-ID: {wave_nonce}-{domain}-{idx}\n"
                f"Analyze the following `{domain}` artifact and produce an in-depth technical breakdown:\n\n"
                f"{excerpt}"
            )
        elif domain.lower().startswith("math"):
            blocks = [f"Drift-ID: {wave_nonce}-math-{idx}"]
            while sum(len(b) for b in blocks) < target_chars:
                s = _DOMAIN_MATH_SNIPPETS[rng.randrange(len(_DOMAIN_MATH_SNIPPETS))]
                k_val = rng.randint(2, 64)
                n_val = rng.randint(128, 8192)
                blocks.append(f"### Lemma {len(blocks)} (n={n_val}, k={k_val})\n{s}")
            blocks.append("Provide rigorous step-by-step proofs for every lemma above.")
            body = "\n\n".join(blocks)
        else:
            blocks = [f"Drift-ID: {wave_nonce}-code-{idx}"]
            while sum(len(b) for b in blocks) < target_chars:
                s = _DOMAIN_CODE_SNIPPETS[rng.randrange(len(_DOMAIN_CODE_SNIPPETS))]
                ver = rng.randint(1, 999)
                blocks.append(f"// Revision r{ver}\n```cpp\n{s}```")
            blocks.append(
                "Audit every kernel and data structure above for race conditions, alignment bugs, "
                "and bandwidth bottlenecks, and write optimized C++ implementations."
            )
            body = "\n\n".join(blocks)
        prompts.append([{"role": "user", "content": body}])
    return prompts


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
