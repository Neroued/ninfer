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

// Vision Aligner 3x3 spatial unfold (zero workspace, Graph-safe, bit-exact):
//   patch_hidden: contiguous Device BF16 [C, total_patches] (e.g. C = 1024, multi-image concatenated)
//   grid_hw:      contiguous Device I32  [2, num_images]    (per-image [grid_h, grid_w], both >= 1)
//   out:          contiguous Device BF16 [9 * C, total_out_tokens]
//   Each image is right/bottom zero-padded to multiples of 3:
//     out_h = (grid_h + 2) / 3, out_w = (grid_w + 2) / 3, out_tokens_img = out_h * out_w.
//   Output feature axis strictly follows C-order [C, kh=3, kw=3] (kw fastest, c slowest):
//     out[c * 9 + kh * 3 + kw, out_base + oh * out_w + ow] =
//       (ih < grid_h && iw < grid_w) ? patch_hidden[c, in_base + ih * grid_w + iw] : 0x0000
//     where ih = oh * 3 + kh, iw = ow * 3 + kw.
void vision_unfold_3x3(const Tensor& patch_hidden, const Tensor& grid_hw, Tensor& out,
                       const ExecutionView& exec);

// Mean-pools consecutive column groups along ne[1] (FP32 accumulation, RNE BF16 store):
//   source: contiguous Device BF16 [D, T_in]
//   out:    contiguous Device BF16 [D, T_out], disjoint from source, with T_out = T_in / group_size
//           (trailing remainder < group_size is ignored, matching PyTorch AvgPool1d(k, stride=k)).
//   out[d, g] = RN_BF16( (1 / group_size) * sum_{k=0..group_size-1} FP32(source[d, g * group_size + k]) ).
void mean_pool_columns(const Tensor& source, std::int32_t group_size, Tensor& out,
                       const ExecutionView& exec);

} // namespace ninfer::ops
