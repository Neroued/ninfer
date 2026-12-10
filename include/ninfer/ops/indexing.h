#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

inline constexpr std::size_t kMaxBatchedStateFields = 8;

// Generic bit-exact data movement primitives (dtype-generic over BF16 / FP16 / FP32 / FP8_E4M3 / I32 / I64).

// destination[:, indices[i]] = source[:, i]. Features (ne[0]) contiguous; outer column strides explicit.
void scatter(const Tensor& source, const Tensor& indices, Tensor& destination,
             const ExecutionView& exec);

// destination[:, j, lanes[b]] = source[:, j, b] for j < valid_columns[b].
// source: contiguous [D, W, B]; destination: [D, W, C] with contiguous features & explicit outer strides.
void scatter_batch(const Tensor& source, const Tensor& lanes, const Tensor& valid_columns,
                   Tensor& destination, const ExecutionView& exec);

// destination[d, t] = source[feature_offset + d, t]. Contiguous [D, T] -> [F, T].
void extract_features(const Tensor& source, std::int32_t feature_offset, Tensor& destination,
                      const ExecutionView& exec);

// out[0:D1, t] = first[:, t]; out[D1:D1+D2, t] = second[:, t]. Contiguous [D1, T], [D2, T] -> [D1+D2, T].
void concat_features(const Tensor& first, const Tensor& second, Tensor& out,
                     const ExecutionView& exec);

// Splits contiguous source [sum(Di), T] into 1..8 contiguous outputs [Di, T] along ne[0].
void split_features(const Tensor& source, std::span<const Tensor> outputs,
                    const ExecutionView& exec);

// dst[r * Chunk + d, t] = src[d, t, r]. Contiguous [Chunk, T, R] -> [Chunk * R, T].
// Single-launch layout transpose used by DCP head AllGather and outer-to-inner merges.
void concat_outer_to_inner(const Tensor& source, Tensor& destination, const ExecutionView& exec);

// dst[d, t, c] = src[inner_offset + d, t, c]. Contiguous [Full, T, C] -> [Chunk, T, C].
// Single-launch strided inner slice used by DCP/CP head extraction.
void extract_inner_slice(const Tensor& source, std::int32_t inner_offset, Tensor& destination,
                         const ExecutionView& exec);

// out[:, b] = source[:, selectors[b], b]. Contiguous [D, T, B] -> [D, B].
void gather_batch_columns(const Tensor& source, const Tensor& selectors, Tensor& out,
                          const ExecutionView& exec);

// out[:, t, b] = (rows[b] == -1) ? 0 : source[:, t, rows[b]]. Contiguous [D, T, S] -> [D, T, B].
void gather_batch_rows(const Tensor& source, const Tensor& rows, Tensor& out,
                       const ExecutionView& exec);

// ids[i] = id_map[ids[i]] in place. Both contiguous Device I32 1D vectors; disjoint storage.
void remap_ids_inplace(Tensor& ids, const Tensor& id_map, const ExecutionView& exec);

// L3 StateImageBatchView native gather / scatter primitives (zero-copy CoW & Graph-safe).
struct StateFieldGatherDesc {
    StateImageBatchView state{};
    StateFieldSlice field{};
    std::uint32_t layer = 0;
    Tensor active; // Device I32 [B]: > 0 gathers from state.src_offsets, <= 0 writes zero
    Tensor output; // Device [D, B], contiguous features
};

struct StateFieldScatterDesc {
    Tensor source;  // Device [D, T, B], contiguous features
    Tensor columns; // Device I32 [B]: >= 0 scatters source[:, columns[b], b] to state.dst_offsets; -1 skips
    StateImageBatchView state{};
    StateFieldSlice field{};
    std::uint32_t layer = 0;
};

// out[:, b] = (active[b] > 0 && src_offset != invalid) ? state.src[b].field[layer][:] : 0.
void gather_state_field(const StateImageBatchView& state, const StateFieldSlice& field,
                        std::uint32_t layer, const Tensor& active, Tensor& out,
                        const ExecutionView& exec);

// state.dst[b].field[layer][:] = source[:, b] for live rows (live_rows empty = all live, else Device I32 [B]).
void scatter_state_field(const Tensor& source, const StateImageBatchView& state,
                         const StateFieldSlice& field, std::uint32_t layer,
                         const Tensor& live_rows, const ExecutionView& exec);

// state.dst[b].field[layer][:] = source[:, columns[b], b] for columns[b] >= 0 (-1 preserves destination).
void scatter_state_batch_columns(const Tensor& source, const Tensor& columns,
                                 const StateImageBatchView& state, const StateFieldSlice& field,
                                 std::uint32_t layer, const ExecutionView& exec);

// state.dst[s].field[layer][:] = source[:, ragged.cu_seqlens[s + 1] - 1] for s in [0, ragged.num_seqs).
void scatter_ragged_last_columns(const Tensor& source, const RaggedBatchView& ragged,
                                 const StateImageBatchView& state, const StateFieldSlice& field,
                                 std::uint32_t layer, const ExecutionView& exec);

// Batched multi-field StateImage gather/scatter in a single kernel launch (up to kMaxBatchedStateFields).
void gather_state_fields(std::span<const StateFieldGatherDesc> fields, const ExecutionView& exec);
void scatter_state_fields(std::span<const StateFieldScatterDesc> fields, const ExecutionView& exec);

// Graph-safe CoW copy inside L3 StateImageBatchView:
// For each row b in [0, state.num_seqs), if src_offsets[b] != kInvalidByteOffset and
// src_offsets[b] != dst_offsets[b], copies [region_offset_bytes, region_offset_bytes + region_bytes)
// from src_offsets[b] to dst_offsets[b]. No-op when src == dst or src == invalid.
void copy_state_region_if_cow(const StateImageBatchView& state, std::size_t region_offset_bytes,
                              std::size_t region_bytes, const ExecutionView& exec);

} // namespace ninfer::ops
