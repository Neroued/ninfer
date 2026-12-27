# NInfer Artifact Format (v3)

`.ninfer` (format version `3`) is NInfer's hardware-agnostic, self-describing binary container format for model weights, quantized planes, activation policies, calibration auxiliaries, and embedded resources. It separates physical byte storage from logical parameter bindings and keeps disk files completely independent of device-specific kernel layouts, allowing one converted artifact to run across heterogeneous GPU targets and arbitrary distributed sharding topologies.

This document specifies the v3 binary framing and multi-file payload model, the directory JSON schema and strict validation rules, the closed registries of persistent numeric formats and tensor layouts, demand-driven zero-decode sharded loading and load-time `WeightStoragePreparer` adaptation, and companion artifacts and inspection tooling. For overall system layers see [architecture/layered-architecture.md](architecture/layered-architecture.md); for model adapter and sharding integration see [architecture/model-onboarding.md](architecture/model-onboarding.md); for hardware target preparation hooks see [architecture/op-and-platform-extension.md](architecture/op-and-platform-extension.md); for quantization strategies, recipes, and offline conversion workflows see [weight-conversion.md](weight-conversion.md).

---

## 1. Binary Framing, Multi-File Payload & Atomic Publication

A v3 artifact consists of one entry file (`files[0]`, typically `<model>.ninfer`) and zero or more sibling continuation files (`files[1..]`, by convention `<entry>.part-0001`, `<entry>.part-0002`, ...). All multi-byte header integers are little-endian unsigned 64-bit values, and every payload segment begins on a `4096 B` boundary (`kPayloadAlignment = 4096`) to support direct unbuffered reads (`O_DIRECT`) alongside buffered I/O.

```mermaid
flowchart LR
    subgraph ENTRY["Entry File (files[0])"]
        EH["32 B Header\nkEntryMagic + json_bytes + ArtifactId"]
        EJ["UTF-8 Directory JSON\n(+ optional space pad to 4096 B)"]
        EP["Payload Segment 0\nfiles[0].payload_bytes"]
        EH --> EJ --> EP
    end

    subgraph PART["Continuation File (files[i], i >= 1)"]
        PH["32 B Header\nkPartMagic + part_index + ArtifactId"]
        PPAD["Zero Pad to 4096 B"]
        PP["Payload Segment i\nfiles[i].payload_bytes"]
        PH --> PPAD --> PP
    end

    subgraph LOGICAL["Contiguous Logical Payload [0, payload_bytes)"]
        OBJ["Ordered Non-Overlapping Objects\n(TensorObject / ResourceObject)"]
    end

    EP --> LOGICAL
    PP --> LOGICAL
    EJ -. "components / bindings / uses -> object ids" .-> OBJ
```

| File Kind | Offset `[0..7]` Magic | Offset `[8..15]` (`uint64_t` LE) | Offset `[16..31]` (`16 B`) | Payload Start Offset |
|---|---|---|---|---|
| **Entry (`files[0]`)** | `kEntryMagic` (`"NINFER\0\x03"`) | `json_bytes` (`> 0`, UTF-8 directory length) | `ArtifactId` (128-bit UUID) | `align_up(32 + json_bytes, 4096)` |
| **Continuation (`files[i]`, `i >= 1`)** | `kPartMagic` (`"NINPRT\0\x03"`) | `part_index` (exact 1-based index `i`) | Identical `ArtifactId` | `4096` (`kPayloadAlignment`) |

- **Contiguous Logical Address Space**: Concatenating `files[0].payload_bytes`, `files[1].payload_bytes`, ... defines one logical payload stream `[0, payload_bytes)`. Objects are addressed purely by logical `(offset, bytes)`. `Reader::segments` splits cross-file reads transparently across continuation boundaries, and unopened continuation files consume zero file descriptors and zero disk I/O until accessed.
- **Default Sharding Policy**: `ArtifactWriter` splits payloads targeting `32 GB` per file (rounded down to `4096 B`), merging a trailing part smaller than `30%` of the target into the preceding file when the combined file stays within `50 GB`. Passing an explicit `max_file_bytes` enforces a strict per-file ceiling.
- **Atomic Entry-Last Publication**: `ArtifactWriter` pre-allocates temporary files, verifies exact non-overlapping byte coverage for every declared object, flushes writeback and closes all file descriptors, hard-links continuation files `files[1..]` first, and publishes the entry file `files[0]` last so concurrent readers never observe a half-written artifact.

---

## 2. Directory JSON Schema & Validation Contract

The directory JSON is UTF-8 encoded and parsed under strict closed-world rules (`parse_json`, `parse_directory`): duplicate object keys are rejected recursively, non-finite numbers (`NaN`, `Infinity`) are forbidden, identifiers must be non-empty UTF-8 strings without NUL bytes, integer fields must fit nonnegative `uint64_t`, and unknown member keys fail immediately.

| Top-Level Key | Required | Structural Contract |
|---|---|---|
| `files` | Yes | Non-empty array of `{path, payload_bytes}`. `files[0].path` must be `null`; `files[1..]` must be unique sibling filenames forbidding `.`, `..`, `/`, and `\`. Every `payload_bytes` is positive. |
| `objects` | Yes | Non-empty array of physical objects sorted by strictly non-overlapping `[offset, offset + bytes)` within `[0, payload_bytes)` with unique `id`. Two kinds: `tensor` (`id`, `kind`, `shape`, `format`, `layout`, `offset`, `bytes`, optional `layout_parameters`) and `resource` (`id`, `kind`, `encoding`, `offset`, `bytes`). |
| `components` | Yes | Map of component id to `{config, target?, resources?, proposal?}`. Must include `"text"`. `target` references another component (e.g., draft targeting `"text"`). `resources` maps role names to `resource` object ids. `proposal` is valid only on `"text"` (`{"domain":"full"}` or `{"domain":"indexed","rows":<u64 > 0>}`). |
| `bindings` | Yes | Map of logical parameter name to either a whole tensor (`{"object":"<id>"}`) or an ordered list of flat element ranges (`{"parts":[{"object":"<id>","range":[begin,end]},...]}`). Lets fused projections share physical objects without duplicating bytes. |
| `uses` | Yes | Array uniquely keyed by `(parameter, input)` referencing an existing binding, carrying optional `activation_policy` (`"A16Only"`, `"AllowA8"`, `"AllowA4"`) and optional `auxiliaries` (`role -> Binding`, such as activation scales or smoothing vectors tied to a call site). |
| `metadata` | No | Free-form metadata object (if `metadata.name` is present, it must be a valid non-empty identifier). |
| `provenance` | No | Free-form conversion lineage object (source paths, recipe summary, toolchain versions). |

- **Demand-Driven Encoding & Generic `layout_parameters`**: Opening an artifact validates entry framing, entry file length, and directory structure without decoding unused tensors or opening unused continuations. Tensor `shape` supports ranks `0..16` with positive dimensions and non-overflowing element counts. `layout_parameters` parses generically as `map<string, uint64_t>` in both Python and C++ (`TensorObject::layout_parameters`), deferring layout-specific parameter and byte-geometry checks to `describe_tensor` (`Reader::geometry` / `Reader::validate_object`) when an object is actually consumed. Resource objects currently require `encoding: "raw_bytes_v1"`.

---

## 3. Persistent Numeric Formats (`format`)

`QType` and its persistent string spelling define the numerical interpretation of stored elements, independent of memory packing. Assigned numeric enum values and string spellings stay stable across releases; retired encodings leave holes rather than reusing identifiers.

| Family | Persistent `format` Spellings | Numerical Semantics |
|---|---|---|
| **Direct** | `bf16`, `fp32`, `int32` | Uncompressed little-endian 2 B / 4 B scalar words |
| **Grouped Signed Integer** | `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | Signed 4/5/6-bit (`G64`) or 8-bit (`G32`) codes with finite signed FP16 multiplier per group |
| **NVFP4** | `nvfp4`, `nvfp4_mul` | Packed 4-bit E2M1 codes, G16 nonnegative finite E4M3FN scales, plus per-matrix FP32 divisor (`nvfp4`) or multiplier (`nvfp4_mul`) |
| **Microscaling FP8** | `mxfp8` | 8-bit E4M3FN codes with one UE8M0 power-of-two multiplier per K32 group |
| **FP4 G256** | `fp4_e2m1_g256_fp32` | Packed 4-bit E2M1 codes with one FP32 multiplier per K256 group |
| **Row-Scaled** | `fp8_e4m3fn_row_bf16`, `int8_row_fp32`, `int4_row_fp32` | E4M3FN + nonnegative BF16 row scale, or signed 8-bit / packed 4-bit two's-complement codes + signed FP32 row scale |
| **Block-Scaled FP8** | `fp8_e4m3fn_block128x128_bf16`, `fp8_e4m3fn_block128x128_fp32` | E4M3FN codes with one BF16 or FP32 multiplier per `128×128` rectangular block |
| **Codebook NF4** | `nf4_g16_e4m3fn` | Fixed 16-entry NF4 codebook, G16 E4M3FN scales, plus FP32 matrix divisor |
| **EXL3 Trellis** | `exl3_mul1_b2`, `exl3_mul1_b3`, `exl3_mul1_b4` | 2/3/4-bit `16×16` mul1 trellis with independent 128-element input (`suh`) and output (`svh`) FP16 Hadamard transforms |

> **Load-Time Refinement Note**: `fp8_e4m3fn_block64x64_bf16` (`block_scale_m64_k64_v1`) exists solely as a load-time refinement synthesized by `slice_tensor` when a persistent `128×128` BF16-scaled matrix is sharded on 64-element boundaries; converters never write it directly as a persistent format.

---

## 4. Persistent Tensor Layouts (`layout`) & Plane Alignment

`QuantLayout` defines how code words, auxiliary bit planes, scale planes, and per-matrix scalars are packed inside an object's logical byte range. Multi-plane layouts align every internal plane to `256 B`, and every `TensorObject::offset` must satisfy its layout's object alignment (`256 B` or `4096 B`).

| Persistent `layout` | Object Align | Admitted Formats | Shape & Alignment Rules | Physical Plane Organization |
|---|---|---|---|---|
| `contiguous_le_v1` | `256 B` | `bf16`, `fp32`, `int32` | Rank `0..16` | Dense little-endian row-major elements |
| `row_split_k128_v1` | `256 B` | `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `[N, K]` (`K` padded to `128`) | `base` codes → `high` bits (`q5`/`q6`) → FP16 `scales` (each `256 B`-aligned) |
| `block_scale_k16_m128x4_v1` | `256 B` | `nvfp4`, `nvfp4_mul` | `[N, K]`, `N%128==0`, `K%64==0` | Packed codes → `256 B`-aligned `128×4` tiled E4M3FN scales → 4 B FP32 scalar |
| `batched_block_scale_k16_m128x4_v1` | `256 B` | `nvfp4`, `nvfp4_mul` | `[E, N, K]`, `N%128==0`, `K%64==0` | Batched form with `E` contiguous 4 B FP32 matrix scalars at tail |
| `block_scale_m128_k128_v1` | `256 B` | `fp8_e4m3fn_block128x128_bf16`, `fp8_e4m3fn_block128x128_fp32` | `[N, K]` or `[E, N, K]`, `N%128==0`, `K%128==0` | Codes → `256 B`-aligned `[E, N/128, K/128]` block scale plane |
| `row_scale_v1` | `256 B` | `fp8_e4m3fn_row_bf16`, `int8_row_fp32`, `int4_row_fp32` | `[N, K]` or `[E, N, K]` (`K%2==0` for INT4) | Codes → `256 B`-aligned per-row scale plane |
| `row_group_scale_v1` | `256 B` | `mxfp8` (`K%32==0`), `fp4_e2m1_g256_fp32` (`K%256==0`) | `[N, K]` or `[E, N, K]` | Codes → `256 B`-aligned per-row group scale plane |
| `row_interleaved_mxfp8_v1` | `256 B` | `mxfp8` | `[N, 256]` | Dense `264 B` rows (`256 B` codes + `8 B` UE8M0 scales), no page padding |
| `row_paged_g16_4k_v1` | `4096 B` | `nf4_g16_e4m3fn` | `[N, K]`, `K%16==0`, row `<= 4096 B` | Interleaved rows packed into `4096 B` pages → trailing 4 B FP32 divisor |
| `row_paged_g32_4k_v1` | `4096 B` | `q8_g32_fp16` (`K%32==0`), `mxfp8` (`K=256`) | `[N, K]`, row `<= 4096 B` | Interleaved rows packed into `4096 B` pages (zero-padded tails, no scalar) |
| `exl3_tile_nmajor_v1` | `256 B` | `exl3_mul1_b2`, `exl3_mul1_b3`, `exl3_mul1_b4` | `[N, K]` or `[E, N, K]`, `N%128==0`, `K%128==0` | `16×16` N-major trellis tiles → FP16 `suh[K]` → FP16 `svh[N]` per matrix |
| `exl3_tile_kmajor_v1` | `256 B` | `exl3_mul1_b2`, `exl3_mul1_b3`, `exl3_mul1_b4` | `[N, K]` or `[E, N, K]`, `N%128==0`, `K%128==0` | `16×16` K-major trellis tiles → FP16 `suh[K]` → FP16 `svh[N]` per matrix |
| `csf_32x2_v1` | `256 B` | `nvfp4_mul` | `[N, K]` or `[E, N, K]`, `N%32==0`, `K%16==0` | Requires exact `layout_parameters: {"exception_count": <u64>}` (`2*count < 2^32`); 7 `256 B`-aligned planes (`codes`, `matrix_scale`, `bases`, `nibbles`, `offsets`, `page_bases`, `exceptions`) |

---

## 5. Sharded Zero-Decode Slicing, Materialization & Load-Time Adaptation

Loading transforms a portable v3 artifact into immutable runtime `WeightParent` allocations without decoding quantized weights on CPU or baking device layouts onto disk:

1. **Zero-Decode Rank Slicing (`build_rank_tensor_requests`, `slice_tensor`, `whole_tensor`)**: Compiles L2 `RankWeightPlan` assignments into `EncodedTensor` byte-copy plans (`EncodedCopy`) directly over physical objects. Assignments marked `WeightOwnership::Omitted` emit no `TensorRequest` and perform zero disk I/O and zero memory allocation. `slice_tensor` enforces layout invariants (such as 256-column boundaries for `fp4_e2m1_g256_fp32`, 128-element Hadamard blocks for EXL3, single-domain matrix scales for NVFP4, automatic `128×128 -> 64×64` FP8 block-scale refinement on 64-element splits, and compressed-scale selection for `csf_32x2_v1`).
2. **Placement Planning & Adaptive I/O (`plan_materialization`, `materialize`)**: Deduplicates identical `TensorRequest`s into shared `StorageId` allocations across device, ordinary host, and DMA-registered host (`HostAccess::DeviceTransfer`) arenas, reserving alignment padding for `>256 B` (e.g., `4096 B`) device tensors and optional extra leading slices (for EPLB resident shadow slots). `resolve_weight_read_mode` selects `io::ReadMode::Buffered` or `io::ReadMode::Direct` (`NINFER_WEIGHT_IO=auto|buffered|direct`), overlapping staged disk reads with asynchronous H2D uploads.
3. **Target-Private Device Adaptation (`WeightStoragePreparer`)**: Disk payloads and host arenas always retain canonical v3 geometry. For device tensors, `plan_materialization` queries `WeightStoragePreparer::plan_device_weight` to reserve target byte footprints, alignment, scratch budgets, and `PreparedWeightMeta`; after H2D copy and before upload stream synchronization, `materialize` invokes `WeightStoragePreparer::prepare_device_weight` so the active hardware target can swizzle or interleave device copies in place.

---

## 6. Embedded Resources, Companion Artifacts & Inspection Tooling

- **Self-Contained Resources (`Binder`)**: Components bind opaque byte assets (`kind: "resource"`, `encoding: "raw_bytes_v1"`)—such as tokenizer tables, chat templates, vision configs, or hash controls—under semantic role names retrieved via `Binder::resource` and `Binder::resource_bytes`.
- **Companion / Override Artifacts**: Standalone companion files (such as external N-gram/PLE table artifacts supplied via `--ngram-artifact`) reuse identical v3 binary framing, directory schema, and `Reader`/`Binder` pipelines, declaring target compatibility fields inside `components.text.config` that model loaders validate against the base artifact before binding.
- **Zero-Dependency Inspection (`tools.artifact.inspect`)**: Inspect any v3 artifact without numerical or GPU libraries using `python3 -m tools.artifact.inspect <artifact> [--objects] [--bindings] [--json]`, printing `artifact_id`, component configurations, file counts and byte totals, format/layout histograms, and optional physical object, binding, and use records.
