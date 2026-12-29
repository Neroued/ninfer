# Weight Quantization, Offline Conversion & Quantizer ABI

NInfer separates offline weight preparation (`tools/convert/`) from runtime execution: all platform-independent mathematics, quantization search, static folding, and resource bundling run once offline to emit a portable `.ninfer v3` artifact. Hardware-specific memory swizzling never enters disk files—L1 `WeightStoragePreparer` performs target-private device packing at load time.

This guide covers hardware-class format selection and target capability boundaries, the `python3 -m tools.convert` CLI and programmable `Recipe` API, the precision-monotone gate, built-in methods, and source-structure preservation rules, the mathematical and empirical design principles behind NInfer's quantization policies, single-pass streaming diagnostics, and the hardware-neutral `quant_abi.h` backend and plugin contract. For the `.ninfer v3` binary container specification see [artifact-format.md](artifact-format.md); for adding new model adapters see [architecture/model-onboarding.md](architecture/model-onboarding.md); and for target hardware capability profiles see [architecture/op-and-platform-extension.md](architecture/op-and-platform-extension.md).

---

## 1. Format Selection by Hardware Class & Support Boundary

Weight formats should match the compute-to-vector ratio and native tensor-core instructions of the target accelerator class:

- **Native Block-Scaled FP4/FP8 Tensor Cores with Abundant Vector Units (e.g., NVIDIA SM12x)**:
  - Use `nvfp4` / `nvfp4_mul` and `mxfp8` for compute-rich projections and expert banks where native block-scaled MMA balances throughput and dynamic range.
  - Small-batch decode is often weight-bandwidth bound; abundant vector units absorb dequantization cleanly, making `q4_g64_fp16` and `q8_g32_fp16` effective for linear layers and experts, and `nf4_g16_e4m3fn` effective for paged lookup tables (`q5_g64_fp16` and `q6_g64_fp16` remain supported for existing artifacts).
  - For very large MoE checkpoints (500B+ parameters) where resident expert capacity gates deployment, 2/3/4-bit EXL3 trellis encodings (`exl3_mul1_b2`, `exl3_mul1_b3`, `exl3_mul1_b4`) trade extra decode compute for minimal footprint; `exl3_tile_nmajor_v1` vs. `exl3_tile_kmajor_v1` must match the matrix sharding direction.
- **High TCU/VALU-Ratio FP8/INT8 Accelerators Without Native Block-Scaled FP4 MMA**:
  - When matrix-unit throughput greatly exceeds vector-unit throughput, per-element unpacking and fine-grained rescaling bottleneck GEMM throughput.
  - Keep numerically sensitive layers in `bf16`; use row-scaled `fp8_e4m3fn_row_bf16` or block-scaled `fp8_e4m3fn_block128x128_bf16` / `fp8_e4m3fn_block128x128_fp32` (preserving native source block scales) for low-precision projections.
  - Prefer `fp4_e2m1_g256_fp32` as the primary 4-bit format (one FP32 multiplier per 256 K-elements amortizes group decode into FP8 matrix math). Even when optimally tuned, `int4_row_fp32` retains roughly `2.4×`–`2.7×` the end-to-end KL divergence of `fp4_e2m1_g256_fp32` under W4A8, making `int4_row_fp32` a secondary high-speed path when row-wise accuracy suffices.
  - Use `int8_row_fp32` for embeddings and KV materialization; weight quantization and KV-cache quantization contracts remain fully independent.
- **Authoritative Support Matrix**: Each target's `hw_profile` and production operator pools jointly define executable `(QType, QuantLayout)` combinations per usage domain. Production recipes must emit only combinations backed by at least one target's real operator pool—format registration alone never implies runtime support.

---

## 2. Offline Conversion CLI & Programmable `Recipe` API

Install converter dependencies via `pip install -r tools/convert/requirements.txt` and run `python3 -m tools.convert --list-recipes` to inspect built-in official recipes. Model adapters construct a declarative `Model` of logical `Parameter`s backed by lazy `LogicalSource` streams (with MoE experts composed into `[E, N, K]` banks preserving per-expert scalars). Recipes assign formats, methods, packing, and activation policies in ordinary Python without executing quantization until `convert` streams the artifact to disk:

```bash
python3 -m tools.convert --list-recipes

python3 -m tools.convert \
  --model /path/to/checkpoint \
  --recipe <official_name | path/to/recipe.py[:function]> \
  --components text,vision,mtp \
  --out /path/to/model.ninfer \
  [--override path/to/override.py[:function]] \
  [--source NAME=PATH ...] [--resource ROLE=PATH ...] [--chat-template PATH] \
  [--proposal --proposal-rows 131072 --ranking /path/to/counts.npy] \
  [--device cuda] [--rows-per-chunk N] [--cpu-threads N] \
  [--source-cache-mib 2048] [--max-file-bytes BYTES]
```

Built-in official recipes (`tools/convert/official_recipes.py`):
- **Qwen4**: `qwen4_35b_a3b`, `qwen4_35b_a3b_a16`, `qwen4_ngram_q8`, `qwen4_ngram_bf16`
- **Qwen3.6 / 3.8**: `qwen3_6_27b`, `qwen3_6_27b_nvfp4`, `qwen3_8_27b`, `qwen3_8_27b_nvfp4`, `qwen3_6_35b_a3b`, `qwen3_8_flash_next`
- **GLM-5.3-Flash (`glm5next`)**: `glm5next`, `glm5next_fp8_orig`, `glm5next_f4f8_perf`, `glm5next_fp4_local`
- **DeepSeek-V4.1-Flash (`deepseek_v41`)**: `deepseek_v41_spark_exl3`, `deepseek_v41_f4f8`

- **Named Sources & Components**: Optional `--source NAME=PATH` inputs (such as `quantized`, `exl3`, `dflash`, or `dflash2`) open lazily only when requested by the recipe or selected `--components`. Passing `--components ngram_table` builds a standalone table-override artifact without reading backbone weights.
- **Declarative `Recipe` Primitives**:
  - `Recipe.assign(selectors, format=..., layout=..., method=..., source=..., parameters=..., activation_policy=..., rows=...)`: Selects encoding, optional row subranges, and per-parameter activation policy using exact names or glob patterns.
  - `Recipe.use(parameter, input_name, activation_policy=..., auxiliaries=...)` and `Recipe.auxiliary_tensor`: Bind call-site `activation_policy` (`A16Only`, `AllowA8`, `AllowA4`) and calibration auxiliaries (`activation_input_divisor` / `activation_input_multiplier`).
  - `Recipe.group`, `Recipe.separate`, `Recipe.parent`, `Recipe.share`, and `Recipe.place`: Control physical parent packing, explicit alias sharing (while preserving independent `Use` calibration records), and deterministic output ordering.
- **Bounded Streaming Execution**: `convert` overlaps an I/O prefetch thread, device compute, and a bounded async write thread. Default row chunking budgets `256 MiB` of FP32 work on GPU (`CUDA_CHUNK_BYTES`) or `16 MiB` on CPU (`CHUNK_BYTES`), aligning block formats to 128 rows and whole-matrix paths to complete experts. Two-pass stored-scale jobs cache up to `source_cache_bytes` (`2 GiB` default, `0` to stream both passes) while determining matrix scalars.

---

## 3. Precision-Monotone Gate, Built-In Methods & Source Preservation

`SourceStream` decouples `M` source encodings from `N` target formats in `O(M + N)` paths and enforces `validate_source_to_target` during preparation before any payload is written:

- **Precision Monotonicity & EXL3 Rule**: Every `quantize_*` method enforces `target_bits <= source_bits` on code-word bit width (refusing, for example, 4-bit MXFP4/NVFP4 up-quantization to 8-bit, Q6, or Q5). Only explicit `cast_direct` may dequantize encoded sources to `bf16` or `fp32`. EXL3 sources support only lossless native `import_encoded` and cannot be dequantized or re-quantized.

| Built-In Method | Target Formats & Key Defaults |
|---|---|
| `cast_direct` | Direct `bf16`, `fp32`, or `int32` output (allows explicit dequantization from encoded sources) |
| `import_encoded` | Exact validated passthrough of matching codes, scales, matrix scalars, and native `csf_32x2_v1` planes |
| `quantize_fp8_row` | `fp8_e4m3fn_row_bf16` (E4M3FN codes + BF16 row scales), `phase_mode="auto"` |
| `quantize_fp8_block` | `128×128` E4M3FN blocks with BF16 or FP32 scales, `phase_mode="auto"` |
| `quantize_mxfp8` | `mxfp8` (K32 E4M3FN codes + ceiling power-of-two UE8M0 scale) |
| `quantize_fp4_g256` | `fp4_e2m1_g256_fp32` (K256 E2M1 + FP32 scale); default `lp=3.0` (`2.0` for MSE), `maxabs_only=False` |
| `quantize_int4_row` | `int4_row_fp32`; default `lp=0.0` (auto 3-tier: `K<=2048 -> 3.0`, `<=8192 -> 3.5`, `>8192 -> 4.0`) + `heavy_tail_bump=True` (`+0.5` capped at `4.0` when row `eta > 2.2`) |
| `quantize_int8_row` | `int8_row_fp32`; zero-clipping asymmetric max-abs over full rows |
| `quantize_stored_scale` | `nvfp4`, `nvfp4_mul`, or `nf4_g16_e4m3fn`; G16 exhaustive FP64 MSE search over stored E4M3FN scales |
| `quantize_grouped` | `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, or `q8_g32_fp16` (incl. `row_paged_g32_4k_v1`); exhaustive signed FP16 MSE search |

- **Integer & Channel-Weighted Options**: Both `quantize_int4_row` and `quantize_int8_row` default to `symmetric=False` and `allow_neg_scale=True` (evaluating both signs of the FP32 scale to orient two's-complement asymmetry). `quantize_fp4_g256` and `quantize_int4_row` accept optional positive per-column FP32 `channel_weights` directly or via a `calibration` JSON file (`{"parameters": {"<name>": {"channel_weights": [...]}}}`), enabling future activation-weighted calibration without changing method or container contracts.
- **Four Source-Structure Preservation Paths**:
  1. **Exact Passthrough & Lossless Widening**: Matching FP8 row, FP8 block, MXFP8, and NVFP4 (`nvfp4` / `nvfp4_mul`) inputs copy encoded words directly when `phase_mode="auto"`; FP8 block targets also permit lossless BF16-to-FP32 scale widening. Explicit FP8 `phase_mode` forces re-encoding.
  2. **FP8 Grid-Phase Preservation**: Under `phase_mode="auto"`, MXFP8-to-FP8 row/block uses `pow2_zero_clip`; 128-row-aligned block FP8-to-FP8 row uses `src_block_zero_clip` (selecting among power-of-two multiples of source block scales plus power-of-two/ceiling BF16 scales); other inputs use `maxabs`. Explicit `src_block` requires complete 128-row source blocks.
  3. **MXFP4-to-FP4 G256 Scale Injection**: MXFP4 inputs inject their eight G32 source scales directly into the candidate set; other inputs generate eight sub-group peak candidates.
  4. **MXFP4-to-NVFP4 Lossless Rebasing**: `mxfp4_to_nvfp4_aligned` preserves E2M1 codes per expert and rebases G32 UE8M0 scales to G16 E4M3FN in constant work per scale; if an expert's active groups span more than 17 octaves (`ScaleSpanError`), only that matrix falls back to native stored-scale search.

---

## 4. Empirical Quantization Principles & Eliminated False Optimizations

NInfer's default quantization policies are grounded in cross-architecture ablation across dense, MoE, and pre-quantized checkpoints rather than naive weight-space MSE:

- **Grid-Phase Preservation Law (Avoiding the Prime-Factor-7 Trap)**: When a source checkpoint is already floating-point quantized (`MXFP4`, `MXFP8`, or `FP8 Block128`), naive `maxabs` scaling (`amax / 448` where `448 = 7 * 2^6`, or `2688 / amax` where `2688 = 6 * 7 * 2^6`) injects a factor of `7` into the scale, knocking exact source grid points off-grid and inventing `2.5%`–`4.7%` spurious re-quantization error. Aligning scale phase eliminates this at zero runtime cost: `mxfp4_to_nvfp4_aligned` exploits E4M3FN's 18-octave exact power-of-two window (`[2^-9, 2^8]`) for bit-exact `MXFP4`-to-`NVFP4` rebasing; `pow2_zero_clip` shifts `MXFP8` exponents with zero mantissa rounding; and `src_block_zero_clip` cuts `FP8 Block128`-to-`FP8 Row` re-quantization error by `65%`–`74%` while halving top-0.1% outlier error.
- **Weight-MSE vs. End-to-End Fidelity Inversion & $L_p$ Tail Protection**: On coarse 4-bit formats (`fp4_e2m1_g256_fp32` and `int4_row_fp32`), minimizing pure weight L2 (`p = 2.0`) improves bulk Rel-RMSE while clipping the top-0.1% largest weights by `26%`–`31%`, severely degrading end-to-end distributions when clipped weights multiply high-variance activations (on `int4_row_fp32`, L2 clipping degrades end-to-end KL by roughly `2.5×` relative to `maxabs`). Minimizing the $L_p$ norm acts as data-free outlier protection:
  - `fp4_e2m1_g256_fp32` defaults to `lp=3.0` (cubic error, IRLS weight `|r|`, zero transcendental calls), forming the unified dense/MoE Pareto optimum under both W4A16 and W4A8-FP8.
  - `int4_row_fp32` scales its exponent analytically across row width `K` (`3.0` / `3.5` / `4.0`) because expected row extremes grow with `sqrt(2 * ln(K))`, adds `+0.5` on heavy-tailed rows (`eta > 2.2`), and evaluates `±scale` to orient two's-complement asymmetry (`[-8, 7]` vs. `[-7, 8]`) at zero runtime cost—cutting end-to-end KL by `43%`–`45%` vs. symmetric `maxabs` and `74%`–`76%` vs. L2 clipping.
- **Four Intentionally Eliminated False Optimizations**:

| Target Format | Evaluated Complexity | Empirical Result & Deliberate Policy |
|---|---|---|
| `mxfp8` | UE8M0 downward exponent search | Matches `ceil_pow2` to 5 decimal places on BF16 and breaks lossless UE8M0 passthrough → fixed `ceil_pow2`. |
| `nvfp4` / `nf4_g16_e4m3fn` (BF16 source) | Multi-point outer matrix divisor search | `< 0.02%`–`0.15%` RMSE delta while worsening top-0.1% tail error → fixed `maxabs` scalar + exact G16 B&B (`mxfp4_to_nvfp4_aligned` reserved for `MXFP4`). |
| `int8_row_fp32` | Row-level L2 clipping search | `~1%` RMSE reduction at the cost of `~3×` worse `top01_rel` → zero-clipping `±scale` max-abs (`1%`–`6%` free gain). |
| `fp8_e4m3fn_row_bf16` / `fp8_e4m3fn_block128x128_*` (BF16 source) | Clipping MSE search | `< 1.2%` RMSE gain while hurting outliers → zero-clipping `maxabs`, always preserving FP32 decoded inputs for encoded sources (never truncating through BF16). |

---

## 5. Single-Pass Streaming Quantization Diagnostics

Every quantized tensor estimates one chunk-invariant top-0.1% magnitude threshold (`estimate_top01_threshold`) before streaming. Native kernels accumulate FP64 reconstruction moments and per-unit `eta` / `peak_chop` vectors in a single pass; `QuantizationStats` aggregates across chunks, records percentiles into `<out>.conversion.json`, and releases per-unit arrays immediately. Lossless passthrough records zero error, and infinite or undefined `sqnr_db` serializes as JSON `null`. Top-level `quantization_diagnostics` summarizes `counts` (`ok` / `warn` / `alert`), `alerts`, and `warnings`:

| Metric | Definition | `warn` Threshold | `alert` Threshold |
|---|---|---|---|
| `eta_p95` | 95th percentile of unit peak-to-spread ratio `peak / (sigma * sqrt(2 * ln(m)))` | None | `> 2.2` |
| `top01_rel` | Relative L2 reconstruction error over top-0.1% magnitude elements | `> 0.15` | `> 0.22` |
| `top01_mse_share` | Share of total squared error contributed by top-0.1% magnitude elements | `> 0.04` | `> 0.08` |
| `peak_chop_p95` | 95th percentile of relative error at each unit's peak element | `> 0.35` | `> 0.45` |

- **Reading Diagnostics & End-to-End Validation**: Bulk `sqnr_db` alone rewards harmful over-clipping, so `top01_rel`, `top01_mse_share`, and `peak_chop_p95` serve as the true guards against tail-chopping distortion. An isolated `eta_p95 > 2.2` alert with low `top01_rel` and `peak_chop_p95` simply reflects an inherently heavy-tailed source weight (and can trigger even on lossless passthrough). When validating quantized checkpoints end-to-end, rank candidates primarily by full-vocabulary KL divergence rather than short-window perplexity, which can fluctuate noisily even below the reference model while KL rises across every domain.

---

## 6. Hardware-Neutral Quantization C ABI & Accelerator Plugins

`tools/convert/quantization/quant_abi.h` defines a pure C11/C++17 ABI with zero framework C++ extension headers and zero vendor macros. `tools/convert/quantization/backend.py` loads compiled shared libraries via `ctypes`, verifies memory-space compatibility (`ninfer_quant_memory_space`), logs backend identity (`ninfer_quant_backend_name`), and binds only the operators advertised in the 64-bit `ninfer_quant_capabilities` bitmask across all eight native kernels (`fp4_g256`, `int4_row`, `int8_row`, `fp8_row`, `fp8_block128`, `mxfp8`, `stored_scale`, `grouped_fp16`):

```mermaid
flowchart LR
    PY["tools/convert/quantization/backend.py\nctypes ABI Loader & Capability Dispatch"]
    ENV["NINFER_QUANT_BACKEND_LIB\n(Optional Explicit Library Override)"]
    PLG["plugins/*/plugin.py\nis_available() + get_library_path()\n(Device Accelerator Plugins)"]
    CUDA["Built-In CUDA JIT Backend\nquant_cuda_lp.cu + quant_cuda_bb.cu\n(All 8 Ops, Device Memory)"]
    CPU["Built-In C++17 OpenMP Backend\nquant_cpu.cpp\n(All 8 Ops, Host Memory & Fallback)"]

    PY --> ENV
    PY --> PLG
    PY --> CUDA
    PY --> CPU
    PLG -. "Uncovered Capability Bits Fall Back" .-> CPU
```

- **Built-In JIT-Cached Backends & Numerical Exactness**: `quant_cpu.cpp` (C++17 + OpenMP) implements all eight operators on host memory. On CUDA, `quant_cuda_lp.cu` fuses multi-step `Lp` grid search and IRLS in registers/shared memory (6 operators, eliminating repeated global traffic so whole-model conversion becomes I/O-bound), while `quant_cuda_bb.cu` (`stored_scale` and `grouped_fp16`) compiles separately with `--fmad=false` to preserve mathematically exact directed-rounding branch-and-bound pruning and bit-identical discrete outputs across backends. Both compile lazily into one cached `.so` under `~/.cache/ninfer/quant_backends/` keyed by compiler version, target flags/architecture, and SHA-256 hashes of all sources and headers (`quant_abi.h` and `quant_common.h`).
- **External Accelerator Plugins**: Third-party or target-specific accelerators plug in under `tools/convert/quantization/plugins/<name>/plugin.py` (exporting `is_available` and `get_library_path`) or via `NINFER_QUANT_BACKEND_LIB`. A plugin may implement any subset of `ninfer_quant_capabilities`; operators omitted from its bitmask fall back transparently to the host OpenMP backend with identical tie-breaking, analytical `lp` selection, and single-pass diagnostics.
