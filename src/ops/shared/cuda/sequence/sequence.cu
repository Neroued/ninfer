#include "cuda_bridge.h"
#include "ninfer/ops/sequence.h"
#include "ninfer/ops/sampling.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/launch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

template <class T>
struct StridedView3 {
    T* data        = nullptr;
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;

    __device__ __forceinline__ T& at(int i, int j = 0, int k = 0) const {
        return data[i * x + j * y + k * z];
    }
};

template <class T>
StridedView3<T> make_view(const Tensor& t) {
    if (!t.data) { return {}; }
    const auto esz = static_cast<std::int64_t>(sizeof(T));
    return {static_cast<T*>(t.data), t.nb[0] / esz, t.nb[1] / esz, t.nb[2] / esz};
}

__device__ __forceinline__ int find_segment_for_token(const std::int32_t* cu_seqlens, int num_seqs,
                                                      int tok) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= tok) lo = mid;
        else hi = mid;
    }
    return lo;
}

void check_strided_i32(const Tensor& t, std::initializer_list<int> dims, const char* name,
                       std::int32_t dev, const char* op) {
    common::check_device_tensor(t, name, dev, op, false);
    if (t.dtype != DType::I32 || !common::is_aligned_ptr(t.data, 4)) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be aligned I32");
    }
    int axis = 0;
    for (int d : dims) {
        if (t.ne[axis] != d) {
            throw std::invalid_argument(std::string(op) + ": " + name + " shape mismatch");
        }
        if ((t.nb[axis] % 4) != 0 || t.nb[axis] <= 0) {
            throw std::invalid_argument(std::string(op) + ": " + name + " stride invalid");
        }
        ++axis;
    }
    for (; axis < 4; ++axis) {
        if (t.ne[axis] != 1) {
            throw std::invalid_argument(std::string(op) + ": " + name + " rank mismatch");
        }
    }
}

void check_hidden_bf16(const Tensor& t, std::initializer_list<int> dims, const char* name,
                       std::int32_t dev, const char* op) {
    common::check_device_tensor(t, name, dev, op, false);
    if (t.dtype != DType::BF16 || !common::is_aligned_ptr(t.data, 16) || t.nb[0] != 2 ||
        (t.nb[1] % 16) != 0 || (t.nb[2] % 16) != 0) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must be 16B-aligned dense-column BF16");
    }
    int axis = 0;
    for (int d : dims) {
        if (t.ne[axis] != d) {
            throw std::invalid_argument(std::string(op) + ": " + name + " shape mismatch");
        }
        ++axis;
    }
    for (; axis < 4; ++axis) {
        if (t.ne[axis] != 1) {
            throw std::invalid_argument(std::string(op) + ": " + name + " rank mismatch");
        }
    }
}

// -----------------------------------------------------------------------------
// 1. prepare_causal_pairs (batched + ragged)
// -----------------------------------------------------------------------------
struct PairsArgs {
    StridedView3<const uint4> hidden, previous;
    StridedView3<uint4> paired;
    StridedView3<const std::int32_t> ids, positions, rope, previous_rope;
    StridedView3<std::int32_t> paired_ids, paired_positions, paired_rope;
    const std::int32_t *prefix, *skip, *rows;
    std::int32_t* lengths;
    int vectors, axes;
};

__global__ void pair_kernel(const __grid_constant__ PairsArgs a) {
    const int j    = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(blockIdx.y);
    const int b    = a.rows ? a.rows[r] : r;
    const int skip = b < 0 ? 0 : a.skip[b];
    const int n    = b < 0 ? 0 : max(a.prefix[b] - skip, 0);
    const int i    = j + skip;
    for (int d = static_cast<int>(threadIdx.x); d < a.vectors; d += static_cast<int>(blockDim.x)) {
        uint4 val{};
        if (j < n) { val = i ? a.hidden.at(d, i - 1, b) : a.previous.at(d, b); }
        a.paired.at(d, j, r) = val;
    }
    if (threadIdx.x == 0) {
        a.paired_ids.at(j, r)       = j < n ? a.ids.at(i, b) : 0;
        a.paired_positions.at(j, r) = j < n ? a.positions.at(i, b) - 1 : 0;
        if (j == 0) { a.lengths[r] = n; }
    }
    if (static_cast<int>(threadIdx.x) < a.axes) {
        const int axis = static_cast<int>(threadIdx.x);
        a.paired_rope.at(j, axis, r) =
            j < n ? (i ? a.rope.at(i - 1, axis, b) : a.previous_rope.at(axis, b)) : 0;
    }
}

struct RaggedPairsArgs {
    StridedView3<const uint4> hidden, previous;
    StridedView3<uint4> paired;
    StridedView3<const std::int32_t> ids, positions, rope, previous_rope;
    StridedView3<std::int32_t> paired_ids, paired_positions, paired_rope;
    const std::int32_t *in_cu, *out_cu;
    const std::int32_t *input_segments, *previous_rows, *skip;
    int out_seqs, total_out, vectors, axes;
};

__global__ void ragged_pair_kernel(const __grid_constant__ RaggedPairsArgs a, int col_offset) {
    const int out_col = col_offset + static_cast<int>(blockIdx.x);
    if (out_col >= a.total_out) { return; }
    const int m        = find_segment_for_token(a.out_cu, a.out_seqs, out_col);
    const int j        = out_col - a.out_cu[m];
    const int in_seg   = a.input_segments ? a.input_segments[m] : m;
    const int prev_row = a.previous_rows ? a.previous_rows[m] : in_seg;
    const int skip     = a.skip[m];
    const int i        = j + skip;
    const int in_col   = a.in_cu[in_seg] + i;

    for (int d = static_cast<int>(threadIdx.x); d < a.vectors; d += static_cast<int>(blockDim.x)) {
        const uint4 val =
            i > 0 ? a.hidden.at(d, in_col - 1, 0) : a.previous.at(d, prev_row, 0);
        a.paired.at(d, out_col, 0) = val;
    }
    if (threadIdx.x == 0) {
        a.paired_ids.at(out_col, 0)       = a.ids.at(in_col, 0);
        a.paired_positions.at(out_col, 0) = a.positions.at(in_col, 0) - 1;
    }
    if (static_cast<int>(threadIdx.x) < a.axes) {
        const int axis = static_cast<int>(threadIdx.x);
        a.paired_rope.at(out_col, axis, 0) =
            i > 0 ? a.rope.at(in_col - 1, axis, 0) : a.previous_rope.at(axis, prev_row, 0);
    }
}

// -----------------------------------------------------------------------------
// 2. prepare_verify_inputs / prepare_verify_ids
// -----------------------------------------------------------------------------
__global__ void prepare_verify_kernel(const std::int32_t* __restrict__ anchors,
                                      const std::int32_t* __restrict__ drafts,
                                      const std::int32_t* __restrict__ base_positions,
                                      const std::int32_t* __restrict__ current_extents,
                                      std::int32_t* __restrict__ verify_ids,
                                      std::int32_t* __restrict__ positions, int width,
                                      int max_extent, std::int64_t draft_col,
                                      std::int64_t draft_row) {
    const int row    = static_cast<int>(blockIdx.y);
    const int extent = min(max(current_extents[row], 0), max_extent);
    const int j      = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= width) { return; }
    const std::int64_t idx = static_cast<std::int64_t>(row) * width + j;
    verify_ids[idx] = (j > 0 && j <= extent)
                          ? drafts[row * draft_row + (j - 1) * draft_col]
                          : anchors[row];
    if (positions) { positions[idx] = base_positions[row] + min(j, extent); }
}

// -----------------------------------------------------------------------------
// 3. prepare_autoregressive_round (arbitrary dynamic K >= 1)
// -----------------------------------------------------------------------------
__global__ void prepare_autoregressive_round_kernel(
    const std::int32_t* __restrict__ verify_ids, const std::int32_t* __restrict__ next_anchors,
    const std::int32_t* __restrict__ accepted, const std::int32_t* __restrict__ updated_frontiers,
    const std::int32_t* __restrict__ remaining_budgets,
    const std::int32_t* __restrict__ licensed_counts, const std::int32_t* __restrict__ rope_deltas,
    std::int32_t* __restrict__ alignment_ids, std::int32_t* __restrict__ next_extents,
    std::int32_t* __restrict__ ar_positions, std::int32_t* __restrict__ ar_rope_positions,
    std::int32_t* __restrict__ ar_valid_columns, std::int32_t k, std::int32_t ar_step_stride,
    std::int32_t max_context) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int a         = accepted[row];
    a             = a < 0 ? 0 : (a > k ? k : a);
    for (int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); j < T;
         j += static_cast<int>(blockDim.x * gridDim.x)) {
        alignment_ids[static_cast<std::int64_t>(row) * T + j] =
            j < a ? verify_ids[static_cast<std::int64_t>(row) * T + j + 1] : next_anchors[row];
    }
    if (blockIdx.x == 0) {
        const int licensed       = licensed_counts[row];
        const int remaining      = remaining_budgets[row] - licensed;
        const int budget_extent  = remaining > 1 ? remaining - 1 : 0;
        const int context_extent = max_context - updated_frontiers[row] - 1;
        int next                 = budget_extent < context_extent ? budget_extent : context_extent;
        next                     = next < 0 ? 0 : (next > k ? k : next);
        if (threadIdx.x == 0) { next_extents[row] = next; }
        const int steps = k > 1 ? k - 1 : 1;
        for (int s = static_cast<int>(threadIdx.x); s < steps; s += static_cast<int>(blockDim.x)) {
            const std::int64_t off = static_cast<std::int64_t>(s) * ar_step_stride + row;
            const int pos          = updated_frontiers[row] + s;
            ar_positions[off]      = pos;
            ar_rope_positions[off] = pos + rope_deltas[row];
            ar_valid_columns[off]  = (s + 1 < next) ? 1 : 0;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. prepare_masked_block (arbitrary W >= 1)
// -----------------------------------------------------------------------------
__global__ void prepare_masked_block_kernel(const std::int32_t* __restrict__ anchors,
                                            const std::int32_t* __restrict__ lengths,
                                            const std::int32_t* __restrict__ valid_columns,
                                            std::int32_t mask_id, std::int32_t* __restrict__ ids,
                                            std::int32_t* __restrict__ positions,
                                            std::int32_t block_size) {
    const int b     = static_cast<int>(blockIdx.x);
    const int valid = valid_columns[b];
    for (int i = static_cast<int>(threadIdx.x); i < block_size; i += static_cast<int>(blockDim.x)) {
        const std::int64_t off = static_cast<std::int64_t>(b) * block_size + i;
        if (valid == 0) {
            ids[off]       = 0;
            positions[off] = 0;
        } else {
            ids[off]       = (i == 0) ? anchors[b] : mask_id;
            positions[off] = lengths[b] + min(i, valid - 1);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. prepare_ragged_prefix
// -----------------------------------------------------------------------------
constexpr int kRaggedPrefixBlock = 128;

__global__ void prepare_ragged_prefix_kernel(
    const uint4* __restrict__ source, const std::int32_t* __restrict__ lanes,
    const std::int32_t* __restrict__ starts, const std::int32_t* __restrict__ ends,
    uint4* __restrict__ destination, std::int32_t* __restrict__ positions,
    std::int32_t* __restrict__ counts, int vectors_per_col, int width,
    std::int64_t src_col_stride, std::int64_t src_lane_stride) {
    const int feat_tile = static_cast<int>(blockIdx.z);
    const int col       = static_cast<int>(blockIdx.x);
    const int batch     = static_cast<int>(blockIdx.y);
    const int count     = ends[batch] - starts[batch];
    const bool live     = col < count;
    const std::int64_t src_base =
        live ? (static_cast<std::int64_t>(lanes[batch]) * src_lane_stride +
                static_cast<std::int64_t>(col) * src_col_stride)
             : 0;
    const std::int64_t dst_base =
        (static_cast<std::int64_t>(batch) * width + col) * vectors_per_col;
    const uint4 zero{};
    for (int v = feat_tile * kRaggedPrefixBlock + static_cast<int>(threadIdx.x);
         v < vectors_per_col; v += static_cast<int>(gridDim.z) * kRaggedPrefixBlock) {
        destination[dst_base + v] = live ? source[src_base + v] : zero;
    }
    if (feat_tile == 0 && threadIdx.x == 0) {
        positions[static_cast<std::int64_t>(batch) * width + col] =
            starts[batch] + (live ? col : max(count - 1, 0));
        if (col == 0) { counts[batch] = count; }
    }
}

// -----------------------------------------------------------------------------
// 6. device_lookahead_init & device_lookahead_publish_and_advance
// -----------------------------------------------------------------------------
__global__ void device_lookahead_init_kernel(LookaheadDeviceControl* ctrl,
                                             const std::int64_t* state_slot_a,
                                             const std::int64_t* state_slot_b,
                                             std::int64_t* state_src_offsets,
                                             std::int64_t* state_dst_offsets,
                                             std::uint32_t batch_rows, std::uint32_t max_context) {
    const std::uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0U) {
        ctrl->cursor       = 0U;
        ctrl->step_counter = 0U;
        ctrl->batch_rows   = batch_rows;
        ctrl->max_context  = max_context;
    }
    if (r < batch_rows && state_slot_a && state_slot_b && state_src_offsets && state_dst_offsets) {
        state_src_offsets[r] = state_slot_a[r];
        state_dst_offsets[r] = state_slot_b[r];
    }
}

__global__ void device_lookahead_publish_and_advance_kernel(
    LookaheadDeviceControl* ctrl, const std::int32_t* sampled_ids, const std::int32_t* live_rows,
    const std::int64_t* state_slot_a, const std::int64_t* state_slot_b, std::int32_t* input_ids,
    std::int32_t* positions, std::int32_t* rope_positions, std::uint32_t rope_axes,
    std::int64_t* state_src_offsets, std::int64_t* state_dst_offsets, std::int32_t* egress_ids,
    std::uint32_t* egress_steps, std::uint32_t batch_rows) {
    const std::uint32_t slot      = ctrl->cursor & 1U;
    const std::uint32_t step      = ctrl->step_counter;
    const std::uint32_t next_slot = slot ^ 1U;
    const std::int32_t max_pos =
        ctrl->max_context > 0U ? static_cast<std::int32_t>(ctrl->max_context - 1U) : 0;

    for (std::uint32_t row = threadIdx.x; row < batch_rows; row += blockDim.x) {
        const std::int32_t tok = sampled_ids[row];
        if (egress_ids) { egress_ids[static_cast<std::size_t>(slot) * batch_rows + row] = tok; }

        const bool live = !live_rows || (live_rows[row] != 0);
        if (live) {
            input_ids[row]             = tok;
            const std::int32_t cur_pos = positions[row];
            const bool can_inc         = (cur_pos < max_pos);
            positions[row]             = can_inc ? (cur_pos + 1) : cur_pos;
            if (rope_positions && rope_axes > 0U && can_inc) {
                for (std::uint32_t axis = 0U; axis < rope_axes; ++axis) {
                    rope_positions[static_cast<std::size_t>(axis) * batch_rows + row] += 1;
                }
            }
        }
        if (state_slot_a && state_slot_b && state_src_offsets && state_dst_offsets) {
            state_src_offsets[row] = (next_slot == 0U) ? state_slot_a[row] : state_slot_b[row];
            state_dst_offsets[row] = (next_slot == 0U) ? state_slot_b[row] : state_slot_a[row];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        if (egress_steps) { egress_steps[slot] = step; }
        ctrl->cursor       = next_slot;
        ctrl->step_counter = step + 1U;
    }
}

} // namespace

void prepare_causal_pairs(const CausalPairInputs& in, const CausalPairOutputs& out,
                          const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("prepare_causal_pairs: invalid ExecutionView"); }
    constexpr const char* op = "prepare_causal_pairs";
    const auto dev           = exec.device_id();
    const int d = in.hidden.ne[0], w = in.hidden.ne[1], b = in.hidden.ne[2];
    const int p = out.hidden.ne[1], c = out.hidden.ne[2];
    if (d <= 0 || (d % 8) != 0 || w < 1 || p < 1 || b < 1 || c < 1 || (!in.rows.data && c != b)) {
        throw std::invalid_argument("prepare_causal_pairs: invalid shape");
    }
    check_hidden_bf16(in.hidden, {d, w, b}, "hidden", dev, op);
    check_hidden_bf16(in.previous_hidden, {d, b}, "previous_hidden", dev, op);
    check_hidden_bf16(out.hidden, {d, p, c}, "out.hidden", dev, op);
    check_strided_i32(in.ids, {w, b}, "ids", dev, op);
    check_strided_i32(in.positions, {w, b}, "positions", dev, op);
    common::check_contiguous_dtype(in.prefix, DType::I32, "prefix", dev, op, false);
    common::check_contiguous_dtype(in.skip_first, DType::I32, "skip_first", dev, op, false);
    if (in.prefix.ne[0] != b || in.skip_first.ne[0] != b) {
        throw std::invalid_argument("prepare_causal_pairs: prefix/skip_first length mismatch");
    }
    if (in.rows.data) {
        common::check_contiguous_dtype(in.rows, DType::I32, "rows", dev, op, false);
        if (in.rows.ne[0] != c) {
            throw std::invalid_argument("prepare_causal_pairs: rows length mismatch");
        }
    }
    check_strided_i32(out.ids, {p, c}, "out.ids", dev, op);
    check_strided_i32(out.positions, {p, c}, "out.positions", dev, op);
    common::check_contiguous_dtype(out.lengths, DType::I32, "out.lengths", dev, op, false);
    if (out.lengths.ne[0] != c) {
        throw std::invalid_argument("prepare_causal_pairs: out.lengths shape mismatch");
    }

    int axes = 0;
    if (in.rope.data || in.previous_rope.data || out.rope.data) {
        axes = in.rope.ne[1];
        if (axes != 1 && axes != 3) {
            throw std::invalid_argument("prepare_causal_pairs: rope axes must be 1 or 3");
        }
        check_strided_i32(in.rope, {w, axes, b}, "rope", dev, op);
        check_strided_i32(in.previous_rope, {axes, b}, "previous_rope", dev, op);
        check_strided_i32(out.rope, {p, axes, c}, "out.rope", dev, op);
    }

    auto h = make_view<const uint4>(in.hidden);
    auto prev = make_view<const uint4>(in.previous_hidden);
    auto res = make_view<uint4>(out.hidden);
    h.x = prev.x = res.x = 1;
    const PairsArgs args{
        h,
        prev,
        res,
        make_view<const std::int32_t>(in.ids),
        make_view<const std::int32_t>(in.positions),
        make_view<const std::int32_t>(in.rope),
        make_view<const std::int32_t>(in.previous_rope),
        make_view<std::int32_t>(out.ids),
        make_view<std::int32_t>(out.positions),
        make_view<std::int32_t>(out.rope),
        static_cast<const std::int32_t*>(in.prefix.data),
        static_cast<const std::int32_t*>(in.skip_first.data),
        static_cast<const std::int32_t*>(in.rows.data),
        static_cast<std::int32_t*>(out.lengths.data),
        d / 8,
        axes,
    };
    common::for_each_token_slice(c, 1, [&](int offset, int count) {
        auto sl = args;
        sl.paired.data += static_cast<std::int64_t>(offset) * sl.paired.z;
        sl.paired_ids.data += static_cast<std::int64_t>(offset) * sl.paired_ids.y;
        sl.paired_positions.data += static_cast<std::int64_t>(offset) * sl.paired_positions.y;
        if (sl.paired_rope.data) {
            sl.paired_rope.data += static_cast<std::int64_t>(offset) * sl.paired_rope.z;
        }
        sl.lengths += offset;
        if (sl.rows) {
            sl.rows += offset;
        } else {
            sl.hidden.data += static_cast<std::int64_t>(offset) * sl.hidden.z;
            sl.previous.data += static_cast<std::int64_t>(offset) * sl.previous.y;
            sl.ids.data += static_cast<std::int64_t>(offset) * sl.ids.y;
            sl.positions.data += static_cast<std::int64_t>(offset) * sl.positions.y;
            if (sl.rope.data) sl.rope.data += static_cast<std::int64_t>(offset) * sl.rope.z;
            if (sl.previous_rope.data) {
                sl.previous_rope.data += static_cast<std::int64_t>(offset) * sl.previous_rope.y;
            }
            sl.prefix += offset;
            sl.skip += offset;
        }
        pair_kernel<<<dim3(static_cast<unsigned>(p), static_cast<unsigned>(count)), 128, 0,
                      cuda_stream_of(exec)>>>(sl);
    });
    CUDA_CHECK(cudaGetLastError());
}

void prepare_causal_pairs(const RaggedCausalPairInputs& in, const RaggedCausalPairOutputs& out,
                          const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("prepare_causal_pairs: invalid ExecutionView"); }
    constexpr const char* op = "prepare_causal_pairs(ragged)";
    const auto dev           = exec.device_id();
    const int s_in = in.ragged.num_seqs, n_in = in.ragged.total_tokens;
    const int s_out = out.ragged.num_seqs, n_out = out.ragged.total_tokens;
    const int d = in.hidden.ne[0], b_prev = in.previous_hidden.ne[1];
    if (s_in < 1 || n_in < 1 || s_out < 1 || n_out < 1 || d <= 0 || (d % 8) != 0 || b_prev < 1 ||
        (!in.input_segments.data && s_out != s_in)) {
        throw std::invalid_argument("prepare_causal_pairs(ragged): invalid ragged shape");
    }
    common::check_contiguous_dtype(in.ragged.cu_seqlens, DType::I32, "in.cu_seqlens", dev, op,
                                   false);
    common::check_contiguous_dtype(out.ragged.cu_seqlens, DType::I32, "out.cu_seqlens", dev, op,
                                   false);
    if (in.ragged.cu_seqlens.ne[0] != s_in + 1 || out.ragged.cu_seqlens.ne[0] != s_out + 1) {
        throw std::invalid_argument("prepare_causal_pairs(ragged): cu_seqlens shape mismatch");
    }
    check_hidden_bf16(in.hidden, {d, n_in}, "hidden", dev, op);
    check_hidden_bf16(in.previous_hidden, {d, b_prev}, "previous_hidden", dev, op);
    check_hidden_bf16(out.hidden, {d, n_out}, "out.hidden", dev, op);
    check_strided_i32(in.ids, {n_in}, "ids", dev, op);
    check_strided_i32(in.positions, {n_in}, "positions", dev, op);
    check_strided_i32(out.ids, {n_out}, "out.ids", dev, op);
    check_strided_i32(out.positions, {n_out}, "out.positions", dev, op);
    common::check_contiguous_dtype(in.skip_first, DType::I32, "skip_first", dev, op, false);
    if (in.skip_first.ne[0] != s_out) {
        throw std::invalid_argument("prepare_causal_pairs(ragged): skip_first shape mismatch");
    }
    if (in.input_segments.data) {
        common::check_contiguous_dtype(in.input_segments, DType::I32, "input_segments", dev, op,
                                       false);
        if (in.input_segments.ne[0] != s_out) {
            throw std::invalid_argument("prepare_causal_pairs(ragged): input_segments mismatch");
        }
    }
    if (in.previous_rows.data) {
        common::check_contiguous_dtype(in.previous_rows, DType::I32, "previous_rows", dev, op,
                                       false);
        if (in.previous_rows.ne[0] != s_out) {
            throw std::invalid_argument("prepare_causal_pairs(ragged): previous_rows mismatch");
        }
    }
    int axes = 0;
    if (in.rope.data || in.previous_rope.data || out.rope.data) {
        axes = in.rope.ne[1];
        if (axes != 1 && axes != 3) {
            throw std::invalid_argument("prepare_causal_pairs(ragged): rope axes must be 1 or 3");
        }
        check_strided_i32(in.rope, {n_in, axes}, "rope", dev, op);
        check_strided_i32(in.previous_rope, {axes, b_prev}, "previous_rope", dev, op);
        check_strided_i32(out.rope, {n_out, axes}, "out.rope", dev, op);
    }

    auto h = make_view<const uint4>(in.hidden);
    auto prev = make_view<const uint4>(in.previous_hidden);
    auto res = make_view<uint4>(out.hidden);
    h.x = prev.x = res.x = 1;
    const RaggedPairsArgs args{
        h,
        prev,
        res,
        make_view<const std::int32_t>(in.ids),
        make_view<const std::int32_t>(in.positions),
        make_view<const std::int32_t>(in.rope),
        make_view<const std::int32_t>(in.previous_rope),
        make_view<std::int32_t>(out.ids),
        make_view<std::int32_t>(out.positions),
        make_view<std::int32_t>(out.rope),
        static_cast<const std::int32_t*>(in.ragged.cu_seqlens.data),
        static_cast<const std::int32_t*>(out.ragged.cu_seqlens.data),
        static_cast<const std::int32_t*>(in.input_segments.data),
        static_cast<const std::int32_t*>(in.previous_rows.data),
        static_cast<const std::int32_t*>(in.skip_first.data),
        s_out,
        n_out,
        d / 8,
        axes,
    };
    common::for_each_token_slice(n_out, 1, [&](int offset, int count) {
        ragged_pair_kernel<<<dim3(static_cast<unsigned>(count), 1), 128, 0, cuda_stream_of(exec)>>>(
            args, offset);
    });
    CUDA_CHECK(cudaGetLastError());
}

namespace {
void prepare_verify_impl(const Tensor& anchors, const Tensor& drafts,
                         const Tensor& current_extents, Tensor& verify_ids,
                         const Tensor* base_positions, Tensor* positions,
                         const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("prepare_verify: invalid ExecutionView"); }
    const char* op = positions ? "prepare_verify_inputs" : "prepare_verify_ids";
    const auto dev = exec.device_id();
    const int w = verify_ids.ne[0], b = verify_ids.ne[1], d = drafts.ne[0];
    if (w < 2 || d < 1 || b < 1) {
        throw std::invalid_argument(std::string(op) + ": invalid verification geometry");
    }
    common::check_contiguous_dtype(anchors, DType::I32, "anchors", dev, op, false);
    check_strided_i32(drafts, {d, b}, "drafts", dev, op);
    common::check_contiguous_dtype(current_extents, DType::I32, "current_extents", dev, op, false);
    common::check_contiguous_dtype(verify_ids, DType::I32, "verify_ids", dev, op, false);
    if (anchors.ne[0] != b || current_extents.ne[0] != b || verify_ids.ne[2] != 1) {
        throw std::invalid_argument(std::string(op) + ": shape mismatch");
    }
    if (positions) {
        common::check_contiguous_dtype(*base_positions, DType::I32, "base_positions", dev, op,
                                       false);
        common::check_contiguous_dtype(*positions, DType::I32, "positions", dev, op, false);
        if (base_positions->ne[0] != b || positions->ne[0] != w || positions->ne[1] != b) {
            throw std::invalid_argument(std::string(op) + ": positions shape mismatch");
        }
    }
    constexpr int kBlock = 32;
    common::for_each_token_slice(b, 1, [&](int offset, int count) {
        const std::int64_t begin = static_cast<std::int64_t>(offset) * w;
        const dim3 grid(static_cast<unsigned>(common::div_up(w, kBlock)),
                        static_cast<unsigned>(count));
        prepare_verify_kernel<<<grid, kBlock, 0, cuda_stream_of(exec)>>>(
            static_cast<const std::int32_t*>(anchors.data) + offset,
            static_cast<const std::int32_t*>(drafts.data) +
                static_cast<std::int64_t>(offset) * (drafts.nb[1] / 4),
            base_positions ? static_cast<const std::int32_t*>(base_positions->data) + offset
                           : nullptr,
            static_cast<const std::int32_t*>(current_extents.data) + offset,
            static_cast<std::int32_t*>(verify_ids.data) + begin,
            positions ? static_cast<std::int32_t*>(positions->data) + begin : nullptr, w,
            std::min(w - 1, d), drafts.nb[0] / 4, drafts.nb[1] / 4);
    });
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                           const Tensor& base_positions, const Tensor& current_extents,
                           Tensor& verify_ids, Tensor& positions, const ExecutionView& exec) {
    prepare_verify_impl(anchors, drafts, current_extents, verify_ids, &base_positions, &positions,
                        exec);
}

void prepare_verify_ids(const Tensor& anchors, const Tensor& drafts, const Tensor& current_extents,
                        Tensor& verify_ids, const ExecutionView& exec) {
    prepare_verify_impl(anchors, drafts, current_extents, verify_ids, nullptr, nullptr, exec);
}

void prepare_autoregressive_round(const Tensor& verify_ids, const Tensor& next_anchors,
                                  const Tensor& accepted, const Tensor& updated_frontiers,
                                  const Tensor& remaining_budgets, const Tensor& licensed_counts,
                                  const Tensor& rope_deltas, Tensor& alignment_ids,
                                  Tensor& next_extents, Tensor& ar_positions,
                                  Tensor& ar_rope_positions, Tensor& ar_valid_columns,
                                  std::int32_t max_context, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("prepare_autoregressive_round: invalid ExecutionView");
    }
    constexpr const char* op = "prepare_autoregressive_round";
    const auto dev           = exec.device_id();
    const int T = verify_ids.ne[0], B = verify_ids.ne[1];
    if (T < 2 || B < 1 || max_context <= 0) {
        throw std::invalid_argument("prepare_autoregressive_round: require T >= 2, B >= 1, max_context > 0");
    }
    const int K     = T - 1;
    const int steps = std::max(K - 1, 1);
    common::check_contiguous_dtype(verify_ids, DType::I32, "verify_ids", dev, op, false);
    common::check_contiguous_dtype(alignment_ids, DType::I32, "alignment_ids", dev, op, false);
    if (alignment_ids.ne[0] != T || alignment_ids.ne[1] != B) {
        throw std::invalid_argument("prepare_autoregressive_round: alignment_ids shape mismatch");
    }
    for (const Tensor* v : std::array<const Tensor*, 7>{&next_anchors, &accepted,
                                                         &updated_frontiers, &remaining_budgets,
                                                         &licensed_counts, &rope_deltas,
                                                         &next_extents}) {
        common::check_contiguous_dtype(*v, DType::I32, "vec", dev, op, false);
        if (v->ne[0] != B || v->ne[1] != 1) {
            throw std::invalid_argument("prepare_autoregressive_round: vector length mismatch");
        }
    }
    auto check_pitched = [&](const Tensor& t, const char* name) {
        common::check_device_tensor(t, name, dev, op, false);
        if (t.dtype != DType::I32 || t.ne[0] != B || t.ne[1] != steps || t.ne[2] != 1 ||
            t.ne[3] != 1 || t.nb[0] != 4 || t.nb[1] < static_cast<std::int64_t>(B) * 4 ||
            (t.nb[1] % 4) != 0) {
            throw std::invalid_argument(std::string(op) + ": invalid pitched matrix " + name);
        }
    };
    check_pitched(ar_positions, "ar_positions");
    check_pitched(ar_rope_positions, "ar_rope_positions");
    check_pitched(ar_valid_columns, "ar_valid_columns");
    if (ar_rope_positions.nb[1] != ar_positions.nb[1] ||
        ar_valid_columns.nb[1] != ar_positions.nb[1]) {
        throw std::invalid_argument("prepare_autoregressive_round: AR outputs must share step stride");
    }

    const int ar_step_stride = static_cast<int>(ar_positions.nb[1] / 4);
    constexpr int kBlock     = 32;
    common::for_each_token_slice(B, 1, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(common::div_up(T, kBlock)),
                        static_cast<unsigned>(count));
        prepare_autoregressive_round_kernel<<<grid, kBlock, 0, cuda_stream_of(exec)>>>(
            static_cast<const std::int32_t*>(verify_ids.data) +
                static_cast<std::int64_t>(offset) * T,
            static_cast<const std::int32_t*>(next_anchors.data) + offset,
            static_cast<const std::int32_t*>(accepted.data) + offset,
            static_cast<const std::int32_t*>(updated_frontiers.data) + offset,
            static_cast<const std::int32_t*>(remaining_budgets.data) + offset,
            static_cast<const std::int32_t*>(licensed_counts.data) + offset,
            static_cast<const std::int32_t*>(rope_deltas.data) + offset,
            static_cast<std::int32_t*>(alignment_ids.data) + static_cast<std::int64_t>(offset) * T,
            static_cast<std::int32_t*>(next_extents.data) + offset,
            static_cast<std::int32_t*>(ar_positions.data) + offset,
            static_cast<std::int32_t*>(ar_rope_positions.data) + offset,
            static_cast<std::int32_t*>(ar_valid_columns.data) + offset, K, ar_step_stride,
            max_context);
    });
    CUDA_CHECK(cudaGetLastError());
}

void prepare_masked_block(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                          std::int32_t mask_id, Tensor& ids, Tensor& positions,
                          const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("prepare_masked_block: invalid ExecutionView"); }
    constexpr const char* op = "prepare_masked_block";
    const auto dev           = exec.device_id();
    const int w = ids.ne[0], b = ids.ne[1];
    if (w < 1 || b < 1 || mask_id < 0) {
        throw std::invalid_argument("prepare_masked_block: invalid W/B/mask_id");
    }
    common::check_contiguous_dtype(anchors, DType::I32, "anchors", dev, op, false);
    common::check_contiguous_dtype(lengths, DType::I32, "lengths", dev, op, false);
    common::check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", dev, op, false);
    common::check_contiguous_dtype(ids, DType::I32, "ids", dev, op, false);
    common::check_contiguous_dtype(positions, DType::I32, "positions", dev, op, false);
    if (anchors.ne[0] != b || lengths.ne[0] != b || valid_columns.ne[0] != b ||
        positions.ne[0] != w || positions.ne[1] != b || ids.ne[2] != 1) {
        throw std::invalid_argument("prepare_masked_block: shape mismatch");
    }
    common::check_disjoint(ids, positions, "ids and positions", op);
    const unsigned threads = w <= 32 ? 32U : (w <= 128 ? 128U : 256U);
    prepare_masked_block_kernel<<<static_cast<unsigned>(b), threads, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(lengths.data),
        static_cast<const std::int32_t*>(valid_columns.data), mask_id,
        static_cast<std::int32_t*>(ids.data), static_cast<std::int32_t*>(positions.data), w);
    CUDA_CHECK(cudaGetLastError());
}

void prepare_ragged_prefix(const Tensor& source, const Tensor& lanes, const Tensor& starts,
                           const Tensor& ends, Tensor& destination, Tensor& positions,
                           Tensor& counts, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("prepare_ragged_prefix: invalid ExecutionView"); }
    constexpr const char* op = "prepare_ragged_prefix";
    const auto dev           = exec.device_id();
    const int d = source.ne[0], w = source.ne[1], c = source.ne[2], b = destination.ne[2];
    if (d <= 0 || (d % 8) != 0 || w <= 0 || c <= 0 || b <= 0) {
        throw std::invalid_argument("prepare_ragged_prefix: invalid geometry");
    }
    check_hidden_bf16(source, {d, w, c}, "source", dev, op);
    common::check_contiguous_dtype(destination, DType::BF16, "destination", dev, op, false);
    if (destination.ne[0] != d || destination.ne[1] != w || destination.ne[3] != 1 ||
        !common::is_aligned_ptr(destination.data, 16)) {
        throw std::invalid_argument("prepare_ragged_prefix: destination shape/alignment mismatch");
    }
    common::check_contiguous_dtype(positions, DType::I32, "positions", dev, op, false);
    if (positions.ne[0] != w || positions.ne[1] != b || positions.ne[2] != 1) {
        throw std::invalid_argument("prepare_ragged_prefix: positions shape mismatch");
    }
    for (const Tensor* v : std::array<const Tensor*, 4>{&lanes, &starts, &ends, &counts}) {
        common::check_contiguous_dtype(*v, DType::I32, "vec", dev, op, false);
        if (v->ne[0] != b || v->ne[1] != 1) {
            throw std::invalid_argument("prepare_ragged_prefix: vector length mismatch");
        }
    }
    const int vectors = d / 8;
    const int tiles   = common::div_up(vectors, kRaggedPrefixBlock);
    common::for_each_token_slice(b, 1, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(w), static_cast<unsigned>(count),
                        static_cast<unsigned>(std::min(tiles, 65535)));
        prepare_ragged_prefix_kernel<<<grid, kRaggedPrefixBlock, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint4*>(source.data),
            static_cast<const std::int32_t*>(lanes.data) + offset,
            static_cast<const std::int32_t*>(starts.data) + offset,
            static_cast<const std::int32_t*>(ends.data) + offset,
            static_cast<uint4*>(destination.data) + static_cast<std::int64_t>(offset) * w * vectors,
            static_cast<std::int32_t*>(positions.data) + static_cast<std::int64_t>(offset) * w,
            static_cast<std::int32_t*>(counts.data) + offset, vectors, w,
            source.nb[1] / static_cast<std::int64_t>(sizeof(uint4)),
            source.nb[2] / static_cast<std::int64_t>(sizeof(uint4)));
    });
    CUDA_CHECK(cudaGetLastError());
}

void device_lookahead_init(LookaheadDeviceControl* ctrl, const std::int64_t* state_slot_a,
                           const std::int64_t* state_slot_b, std::int64_t* state_src_offsets,
                           std::int64_t* state_dst_offsets, std::uint32_t batch_rows,
                           std::uint32_t max_context, const ExecutionView& exec) {
    if (!exec.valid() || !ctrl || batch_rows == 0U || max_context == 0U) {
        throw std::invalid_argument("device_lookahead_init: invalid arguments");
    }
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks       = (batch_rows + kThreads - 1U) / kThreads;
    device_lookahead_init_kernel<<<blocks, kThreads, 0, cuda_stream_of(exec)>>>(
        ctrl, state_slot_a, state_slot_b, state_src_offsets, state_dst_offsets, batch_rows,
        max_context);
    CUDA_CHECK(cudaGetLastError());
}

void device_lookahead_publish_and_advance(
    LookaheadDeviceControl* ctrl, const std::int32_t* sampled_ids, const std::int32_t* live_rows,
    const std::int64_t* state_slot_a, const std::int64_t* state_slot_b, std::int32_t* input_ids,
    std::int32_t* positions, std::int32_t* rope_positions, std::uint32_t rope_axes,
    std::int64_t* state_src_offsets, std::int64_t* state_dst_offsets, std::int32_t* egress_ids,
    std::uint32_t* egress_steps, std::uint32_t batch_rows, const ExecutionView& exec) {
    if (!exec.valid() || !ctrl || !sampled_ids || !input_ids || !positions || batch_rows == 0U) {
        throw std::invalid_argument("device_lookahead_publish_and_advance: invalid arguments");
    }
    const std::uint32_t threads = batch_rows <= 64U ? 64U : (batch_rows <= 256U ? 256U : 512U);
    device_lookahead_publish_and_advance_kernel<<<1, threads, 0, cuda_stream_of(exec)>>>(
        ctrl, sampled_ids, live_rows, state_slot_a, state_slot_b, input_ids, positions,
        rope_positions, rope_axes, state_src_offsets, state_dst_offsets, egress_ids, egress_steps,
        batch_rows);
    CUDA_CHECK(cudaGetLastError());
}


__global__ void resolve_prev_tokens_kernel(const std::int32_t* __restrict__ host_tokens,
                                           const std::int32_t* __restrict__ last_tokens_by_row,
                                           const std::int32_t* __restrict__ table_rows,
                                           const std::int32_t* __restrict__ use_gpu_prev,
                                           std::int32_t* __restrict__ out_tokens,
                                           std::int32_t batch, std::int32_t max_rows) {
    const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (b >= batch) { return; }
    if (use_gpu_prev != nullptr && use_gpu_prev[b] != 0) {
        const int r = table_rows[b];
        out_tokens[b] = (r >= 0 && r < max_rows) ? last_tokens_by_row[r] : 0;
    } else {
        out_tokens[b] = host_tokens[b];
    }
}

template <bool PerRow>
__global__ void commit_row_tokens_kernel(
    const std::int32_t* __restrict__ licensed_tokens,
    const std::int32_t* __restrict__ licensed_counts, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ live_rows, std::int32_t* __restrict__ last_tokens_by_row,
    std::int32_t* __restrict__ token_counts, std::int32_t* __restrict__ commit_col_out,
    std::int32_t* __restrict__ accept_count_out, std::int32_t w, std::int32_t batch,
    std::int32_t max_rows, std::int32_t vocab_size, const SamplingConfig* count_rows) {
    const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (b >= batch) { return; }
    const bool live = (live_rows == nullptr || live_rows[b] != 0);
    if (!live) {
        if (commit_col_out != nullptr) { commit_col_out[b] = -1; }
        if (accept_count_out != nullptr) { accept_count_out[b] = 0; }
        return;
    }
    int cnt = (licensed_counts != nullptr) ? licensed_counts[b] : 1;
    if (cnt < 1) { cnt = 1; }
    if (cnt > w) { cnt = w; }
    const int last_col = cnt - 1;
    const int r        = table_rows[b];
    const int base     = b * w;
    if (r >= 0 && r < max_rows) {
        last_tokens_by_row[r] = licensed_tokens[base + last_col];
        if (token_counts && (!PerRow || count_rows[b].token_counts)) {
            std::int32_t* row_cnts = token_counts + static_cast<std::int64_t>(r) * vocab_size;
            for (int j = 0; j < cnt; ++j) {
                const int tok = licensed_tokens[base + j];
                if (tok >= 0 && tok < vocab_size) { row_cnts[tok] += 1; }
            }
        }
    }
    if (commit_col_out != nullptr) { commit_col_out[b] = last_col; }
    if (accept_count_out != nullptr) { accept_count_out[b] = last_col; }
}

void resolve_prev_tokens(const Tensor& host_tokens, const Tensor& last_tokens_by_row,
                         const Tensor& table_rows, const Tensor& use_gpu_prev, Tensor& out_tokens,
                         const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("resolve_prev_tokens: invalid exec"); }
    const std::int32_t batch    = out_tokens.ne[0];
    const std::int32_t max_rows = last_tokens_by_row.ne[0];
    if (batch <= 0) { return; }
    const unsigned blocks = static_cast<unsigned>((batch + 63) / 64);
    resolve_prev_tokens_kernel<<<blocks, 64, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(host_tokens.data),
        static_cast<const std::int32_t*>(last_tokens_by_row.data),
        static_cast<const std::int32_t*>(table_rows.data),
        static_cast<const std::int32_t*>(use_gpu_prev.data),
        static_cast<std::int32_t*>(out_tokens.data), batch, max_rows);
    CUDA_CHECK(cudaGetLastError());
}

void commit_row_tokens(const Tensor& licensed_tokens, const Tensor& licensed_counts,
                       const Tensor& table_rows, const Tensor& live_rows,
                       Tensor& last_tokens_by_row, Tensor token_counts, Tensor commit_col_out,
                       Tensor accept_count_out, const ExecutionView& exec,
                       const SamplingConfig* count_rows) {
    if (!exec.valid()) { throw std::invalid_argument("commit_row_tokens: invalid exec"); }
    const std::int32_t w = (licensed_tokens.ne[1] > 1 || licensed_counts.data != nullptr)
                               ? licensed_tokens.ne[0]
                               : 1;
    const std::int32_t batch = (licensed_tokens.ne[1] > 1 || licensed_counts.data != nullptr)
                                   ? licensed_tokens.ne[1]
                                   : licensed_tokens.ne[0];
    if (batch <= 0) { return; }
    const std::int32_t max_rows   = last_tokens_by_row.ne[0];
    const std::int32_t vocab_size = token_counts.data != nullptr ? token_counts.ne[0] : 0;
    const unsigned blocks         = static_cast<unsigned>((batch + 63) / 64);
    auto launch                   = [&]<bool PerRow>() {
        commit_row_tokens_kernel<PerRow><<<blocks, 64, 0, cuda_stream_of(exec)>>>(
            static_cast<const std::int32_t*>(licensed_tokens.data),
            static_cast<const std::int32_t*>(licensed_counts.data),
            static_cast<const std::int32_t*>(table_rows.data),
            static_cast<const std::int32_t*>(live_rows.data),
            static_cast<std::int32_t*>(last_tokens_by_row.data),
            static_cast<std::int32_t*>(token_counts.data),
            static_cast<std::int32_t*>(commit_col_out.data),
            static_cast<std::int32_t*>(accept_count_out.data), w, batch, max_rows, vocab_size,
            count_rows);
    };
    if (count_rows)
        launch.operator()<true>();
    else
        launch.operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ void record_output(ShardedPenaltyTable table, int slot, int local, int n = 1) {
    if (table.output_bits) {
        atomicOr(table.output_bits + std::int64_t(slot) * table.shard_words + local / 32,
                 1U << (local % 32));
    }
    if (table.output_counts) {
        auto* count         = table.output_counts + std::int64_t(slot) * table.shard_rows + local;
        unsigned short seen = *count;
        while (seen != 65535) {
            const auto expected = seen;
            seen =
                atomicCAS(count, expected, static_cast<unsigned short>(min(65535, expected + n)));
            if (seen == expected) { break; }
        }
    }
}

__global__ void seed_outputs(const int* ids, int size, int slot, ShardedPenaltyTable table) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) { return; }
    const int local  = ids[i];
    const auto peers = __match_any_sync(__activemask(), local);
    if ((threadIdx.x & 31) == __ffs(peers) - 1) {
        record_output(table, slot, local, __popc(peers));
    }
}

__device__ void apply_record(const int* tokens, int count, int slot, ShardedPenaltyTable table) {
    if (slot < 0) { return; }
    for (int j = 0; j < count; ++j) {
        const int local = tokens[j] - table.shard_begin;
        if (local >= 0 && local < table.shard_rows) { record_output(table, slot, local); }
    }
}

__global__ void commit_outputs(const int* tokens, const int* counts, const int* indices,
                               const int* live, const SamplingRowDesc* rows, int* last,
                               ShardedPenaltyTable table, int* columns, int* accepted, int* records,
                               int width, int batch) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) { return; }
    const int count = live && !live[b] ? 0 : (counts ? counts[b] : 1);
    constexpr auto history = SamplingRowDesc::kFlagHasOutputPen | SamplingRowDesc::kFlagHasRepPen;
    const int slot         = rows && (rows[b].flags & history) ? rows[b].penalty_slot : -1;
    tokens += b * width;
    if (count) { last[indices[b]] = tokens[count - 1]; }
    if (columns) { columns[b] = count - 1; }
    if (accepted) { accepted[b] = max(0, count - 1); }
    if (records) {
        records += b * (width + 2);
        for (int j = 0; j < width; ++j) { records[j] = tokens[j]; }
        records[width]     = count;
        records[width + 1] = slot;
    } else {
        apply_record(tokens, count, slot, table);
    }
}

__global__ void apply_gathered(const int* records, int stride, int size,
                               ShardedPenaltyTable table) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) { return; }
    const auto* r = records + i * stride;
    apply_record(r, r[stride - 2], r[stride - 1], table);
}

void check_penalty_storage(const ShardedPenaltyTable& table, const ExecutionView& exec) {
    if (!exec.valid() ||
        (!table.empty() &&
         (table.device_id != exec.device_id() || table.shard_begin < 0 || table.shard_rows < 1 ||
          table.max_slots < 1 || table.shard_words != (table.shard_rows + 31) / 32))) {
        throw std::invalid_argument("invalid sharded penalty storage or execution view");
    }
}

} // namespace

void seed_sharded_output_penalties(const Tensor& tokens, std::int32_t slot,
                                   const ShardedPenaltyTable& penalties,
                                   const ExecutionView& exec) {
    check_penalty_storage(penalties, exec);
    if (!tokens.data) { return; }
    common::check_contiguous_dtype(tokens, DType::I32, "local_token_ids", exec.device_id(),
                                   "seed_sharded_output_penalties");
    const int n = static_cast<int>(common::tensor_numel(tokens));
    if (n <= 0) { return; }
    if (slot < 0 || slot >= penalties.max_slots ||
        (!penalties.output_bits && !penalties.output_counts)) {
        throw std::invalid_argument("seed_sharded_output_penalties: invalid output slot");
    }
    seed_outputs<<<(n + 255) / 256, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const int*>(tokens.data), n, slot, penalties);
    CUDA_CHECK(cudaGetLastError());
}

void commit_tokens_and_penalties(const Tensor& tokens, const Tensor& counts, const Tensor& indices,
                                 const Tensor& live, const SamplingRowDesc* rows, Tensor& last,
                                 const ShardedPenaltyTable& penalties, Tensor columns,
                                 Tensor accepted, Tensor records, const ExecutionView& exec) {
    constexpr auto op = "commit_tokens_and_penalties";
    check_penalty_storage(penalties, exec);
    const int b = indices.ne[0];
    const int w = counts.data ? tokens.ne[0] : 1;
    auto check  = [&](const Tensor& x, const char* name, int n, int m = 1) {
        common::check_contiguous_dtype(x, DType::I32, name, exec.device_id(), op, false);
        if (x.ne[0] != n || x.ne[1] != m || x.ne[2] != 1 || x.ne[3] != 1) {
            throw std::invalid_argument(std::string(op) + ": invalid " + name);
        }
    };
    check(indices, "table_rows", b);
    check(last, "last_tokens_by_row", last.ne[0]);
    if (w == 1 && tokens.ne[0] == b) {
        check(tokens, "licensed_tokens", b);
    } else {
        check(tokens, "licensed_tokens", w, b);
    }
    if (counts.data) { check(counts, "licensed_counts", b); }
    if (live.data) { check(live, "live_rows", b); }
    if (columns.data) { check(columns, "commit_col_out", b); }
    if (accepted.data) { check(accepted, "accept_count_out", b); }
    if (records.data) { check(records, "commit_record_out", w + 2, b); }
    commit_outputs<<<(b + 63) / 64, 64, 0, cuda_stream_of(exec)>>>(
        static_cast<const int*>(tokens.data), static_cast<const int*>(counts.data),
        static_cast<const int*>(indices.data), static_cast<const int*>(live.data), rows,
        static_cast<int*>(last.data), penalties, static_cast<int*>(columns.data),
        static_cast<int*>(accepted.data), static_cast<int*>(records.data), w, b);
    CUDA_CHECK(cudaGetLastError());
}

void update_sharded_penalties_from_gathered(const Tensor& records,
                                            const ShardedPenaltyTable& penalties,
                                            const ExecutionView& exec) {
    check_penalty_storage(penalties, exec);
    common::check_contiguous_dtype(records, DType::I32, "gathered_records", exec.device_id(),
                                   "update_sharded_penalties_from_gathered", false);
    if (records.ne[0] < 3 || records.ne[3] != 1) {
        throw std::invalid_argument("update_sharded_penalties_from_gathered: invalid records");
    }
    const int n = records.ne[1] * records.ne[2];
    apply_gathered<<<(n + 63) / 64, 64, 0, cuda_stream_of(exec)>>>(
        static_cast<const int*>(records.data), records.ne[0], n, penalties);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
