#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

struct KvAppendOptions {
    bool hadamard_k     = false; // Apply normalized D256 Sylvester Hadamard to K before quantize/store
    bool hadamard_v     = false; // Apply normalized D256 Sylvester Hadamard to V before quantize/store
    bool store_v_as_f16 = true;  // For unquantized KV (KvQuantFormat::None): store V as FP16 (true) or BF16 (false)
};

// Descriptor for one source plane written into one compound PagedKvTrackView plane.
struct KvPlaneInput {
    const Tensor* src          = nullptr; // Contiguous Device BF16 [D, H, N]
    std::uint32_t data_plane   = 0;       // Index in PagedKvTrackView::planes for payload/codes
    std::uint32_t scale_plane  = UINT32_MAX; // Optional scale plane index (UINT32_MAX if unquantized)
    bool hadamard              = false;
    bool store_as_f16          = false;   // For unquantized plane: FP16_RNE(BF16) vs bit-exact BF16
};

// Host launch envelope for Graph-safe device-selected prefix append.
struct KvPrefixEnvelope {
    std::uint32_t min_count = 0;
    std::uint32_t max_count = 0;
};

// 1. Append ragged batch K & V directly into an L3 compound PagedKvTrackView
//    (native 4B PageOffset256 / SWA circular window / Context Parallelism / HostDirect).
//    k, v: contiguous Device BF16 [D, Hkv, N] (N == batch.total_tokens).
//    Supports None (BF16 K + FP16/BF16 V), Int8Group64F16, Fp8Group128Ue8m0, Nvfp4Group16Ue4m3,
//    and mixed K8V4 (planes[0].quant == Fp8Group128Ue8m0, planes[1].quant == Nvfp4Group16Ue4m3).
void kv_cache_append(const Tensor& k, const Tensor& v, const PagedKvTrackView& track,
                     std::uint32_t layer_idx, const RaggedBatchView& batch,
                     const ExecutionView& exec, KvAppendOptions opts = {});

// 2. Append device-selected prefixes [0, counts[b]) of batched K/V [D, Hkv, T, B] into PagedKvTrackView.
//    positions: Device I32 [T, B]; counts: Device I32 [B]; table_rows: Device I32 [B].
void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KvPrefixEnvelope envelope, const PagedKvTrackView& track,
                            std::uint32_t layer_idx, const ExecutionView& exec,
                            KvAppendOptions opts = {});

// 3. Generalized multi-plane append into an L3 PagedKvTrackView (MLA c_kv + k_pe, KPool Index, CSA2).
void kv_cache_append_planes(std::span<const KvPlaneInput> inputs, const PagedKvTrackView& track,
                            std::uint32_t layer_idx, const RaggedBatchView& batch,
                            const ExecutionView& exec);

// 4. Append K & V into L3 StateImage cyclic ring storage (slot = position % capacity).
//    Ragged form: k, v: BF16 [D, Hkv, N]. Prefix form: k, v: BF16 [D, Hkv, T, B], positions [T, B], counts [B].
//    Stores BF16 K and FP16/BF16 V into [D, padded_capacity, Hkv] fields inside StateImageBatchView.
void kv_cache_append_cyclic(const Tensor& k, const Tensor& v, const RaggedBatchView& batch,
                            const StateImageBatchView& state, const StateFieldSlice& k_field,
                            const StateFieldSlice& v_field, std::uint32_t layer_idx,
                            std::uint32_t capacity, std::uint32_t padded_capacity,
                            const ExecutionView& exec, bool store_v_as_f16 = true);

void kv_cache_append_cyclic_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, KvPrefixEnvelope envelope,
                                   const StateImageBatchView& state, const StateFieldSlice& k_field,
                                   const StateFieldSlice& v_field, std::uint32_t layer_idx,
                                   std::uint32_t capacity, std::uint32_t padded_capacity,
                                   const ExecutionView& exec, bool store_v_as_f16 = true);

// 5. Dynamic multi-layer context KV materialization (zero hardcoded layer count):
//    Projects normalized context through each layer's K/V weights, applies per-head RMSNorm + RoPE
//    to K in FP32, and writes cyclic BF16 K / FP16 V into each layer's StateImage slot.
struct KvMaterializeLayer {
    Weight key_weight{};
    Weight value_weight{};
    Tensor key_norm_weight; // BF16 or FP32 [head_dim]
    StateImageBatchView state{};
    StateFieldSlice k_field{};
    StateFieldSlice v_field{};
    std::uint32_t layer_idx       = 0;
    std::uint32_t capacity        = 0;
    std::uint32_t padded_capacity = 0;
};

struct KvMaterializeSpec {
    std::int32_t hidden_size = 0;
    std::int32_t head_dim    = 0;
    std::int32_t kv_heads    = 0;
    float epsilon            = 1e-6F;
    RopeSpec rope{};
    bool unit_offset         = false;
    bool store_v_as_f16      = true;
};

[[nodiscard]] std::size_t
context_kv_materialize_workspace_capacity_bytes(const KvMaterializeSpec& spec,
                                                std::int32_t max_tokens,
                                                std::int32_t max_layers = 1);

// Batched prefix form: context BF16 [H, C, B], positions I32 [C, B], counts I32 [B].
void context_kv_materialize(const Tensor& context, const Tensor& positions, const Tensor& counts,
                            KvPrefixEnvelope envelope, std::span<const KvMaterializeLayer> layers,
                            const KvMaterializeSpec& spec, WorkspaceArena& workspace,
                            const ExecutionView& exec);

// Ragged form: context BF16 [H, N], batch.positions I32 [N], batch.cu_seqlens I32 [S + 1].
void context_kv_materialize(const Tensor& context, const RaggedBatchView& batch,
                            std::span<const KvMaterializeLayer> layers,
                            const KvMaterializeSpec& spec, WorkspaceArena& workspace,
                            const ExecutionView& exec);

} // namespace ninfer::ops
