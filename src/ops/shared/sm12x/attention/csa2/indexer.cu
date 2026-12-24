#include "indexer_mma.cuh"
#include "pdl.cuh"
#include "indexer_plan.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "indexer_select.cuh"
#include "ninfer/core/execution_arena.h"
#include <algorithm>
#include <cmath>

namespace ninfer::ops {
namespace sm12x_attn::csa2 {
namespace {
struct Index {
    Query q;
    Batch b;
    Pages p;
    int ratio, splits;
    Selection slots, blocks;
    const int *filter, *counts;
    Key *partial, *parents;
    bool shared;

    __device__ int visible(int i) const {
        return b.valid && i % b.t >= b.valid[i / b.t] ? 0 : max(0, b.pos[i] + 1) / ratio;
    }

    __device__ int length(int i, int visible) const {
        if (filter) return visible ? counts[i] : 0;
        int blocks = (visible + 7) / 8;
        if (p.cp == 1) return blocks;
        int span = (1 << p.shift) / 8, cycle = span * p.cp;
        return (blocks / cycle) * span + min(span, max(0, blocks % cycle - int(p.rank) * span));
    }

    template <bool Source>
    __device__ int global_block(int q, int m) const {
        if (!Source && filter) {
            int id = filter[size_t(q) * blocks.k + m];
            return id >= 0 && p.owned(id * 8) ? id : -1;
        }
        if (p.cp == 1) return m;
        unsigned shift = p.shift - 3;
        return (((m >> shift) * p.cp + p.rank) << shift) + (m & ((1 << shift) - 1));
    }

    // Only unsharded rows without a requested score stream can emit
    // contiguous IDs directly. Sharded ranks must always rank real scores.
    __device__ bool dense_candidates(int n) const {
        return blocks.ids && !blocks.keys && p.cp == 1 && n <= blocks.k;
    }

    __device__ int fanout(int length) const { return min(splits, max(1, (length + 63) / 64)); }
};

// A monotone coarse digit keeps the usual score range spread over many bins.
// Saturated and tied bins are resolved using the original 64-bit keys.
__device__ int coarse(Key key) {
    int v   = int(unsigned(key >> 32) ^ 0x80000000u) >> 20;
    int mag = min(127, max(0, abs(v) - 120 * 8));
    return v < 0 ? 127 - mag : 128 + mag;
}

constexpr int extra = threads * sizeof(int) / sizeof(Key);

// Large score streams would require many CTA-wide bitonic passes.
// Reuse the inactive frontier for the complete 64-bit score/ID ordering.
__device__ void radix_scores(Key* keys, int size) {
    using Radix = cub::BlockRadixSort<Key, threads, 8>;
    static_assert(sizeof(Radix::TempStorage) <= parent_keys * sizeof(Key));
    Key values[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i     = j * threads + threadIdx.x;
        values[j] = i < size ? keys[i] : 0;
    }
    __syncthreads();
    auto& scratch = *reinterpret_cast<Radix::TempStorage*>(keys);
    Radix(scratch).SortDescendingBlockedToStriped(values);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) keys[j * threads + threadIdx.x] = values[j];
    __syncthreads();
}

struct Histogram {
    int bins[256], above[8], digit, need, hits;

    __device__ void locate(int k) {
        int t = threadIdx.x, lane = t % 32, w = t / 32;
        int v = bins[255 - t], sum = v;
#pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            int p = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += p;
        }
        if (lane == 31) above[w] = sum;
        __syncthreads();
        int warp = lane < 8 ? above[lane] : 0;
#pragma unroll
        for (int d = 1; d <= 4; d *= 2) {
            int p = __shfl_up_sync(0xffffffffu, warp, d);
            if (lane >= d) warp += p;
        }
        int prev = __shfl_sync(0xffffffffu, warp, (w + 7) % 8);
        sum += w ? prev : 0;
        if (sum >= k && sum - v < k) {
            digit = 255 - t;
            need  = k - sum + v;
            hits  = v;
        }
        __syncthreads();
    }

    template <bool Refine>
    __device__ Key threshold(const Key* src, int n, int k) {
        // MSD radix refinement over score, then inverted ID for exact ties.
        Key prefix = 0, mask = 0;
        int t      = threadIdx.x;
        bool exact = false;
        if constexpr (Refine) {
            // A first digit across exponent and mantissa avoids serializing
            // thousands of votes on the common sign and exponent prefix.
            bins[t] = 0;
            __syncthreads();
            for (int i = t; i < n; i += threads) atomicAdd(bins + coarse(src[i]), 1);
            __syncthreads();
            locate(k);
            int d = digit;
            exact = d > 0 && d != 127 && d != 128 && d < 255;
            if (exact) {
                int v  = d > 128 ? d - 128 + 960 : d - 127 - 960;
                mask   = ~Key(0) << 52;
                prefix = (Key(unsigned(v)) << 52) ^ (Key(1) << 63);
                k      = need;
            }
            bool complete = exact && hits == k;
            __syncthreads();
            if (complete) return prefix;
        }
        for (int bit = exact ? 48 : 56; bit >= 0; bit -= 8) {
            bins[t] = 0;
            __syncthreads();
            for (int i = t; i < n; i += threads) {
                Key key = src[i];
                if ((key & mask) == prefix) atomicAdd(bins + unsigned((key >> bit) & 255), 1);
            }
            __syncthreads();
            locate(k);
            prefix |= Key(digit) << bit;
            mask |= Key(255) << bit;
            k         = need;
            bool done = hits == k;
            __syncthreads();
            if (done) break;
        }
        return prefix;
    }
};

__device__ void add(Key* keys, int* size, Key key, bool keep) {
    unsigned ballot = __ballot_sync(0xffffffffu, keep);
    if (!ballot) return;
    int lane = threadIdx.x % 32;
    int off  = lane ? 0 : atomicAdd(size, __popc(ballot));
    off      = __shfl_sync(0xffffffffu, off, 0);
    if (keep) keys[off + __popc(ballot & ((1u << lane) - 1))] = key;
}

template <int Capacity, bool Tree = false>
struct Buffer {
    Key keys[Capacity], cut;
    int size;

    __device__ void init() {
        if (!threadIdx.x) {
            cut  = 0;
            size = 0;
        }
    }

    __device__ void insert(Key k) { add(keys, &size, k, k > cut); }

    __device__ void prune(Histogram& hist, int k) {
        int n = size;
        if (n <= k) return;
        Key bound = hist.threshold<Tree>(keys, n, k);
        Key local[(Capacity + threads - 1) / threads];
#pragma unroll
        for (int j = 0; j < int(sizeof(local) / sizeof(Key)); j++) {
            int i    = j * threads + threadIdx.x;
            local[j] = i < n ? keys[i] : 0;
        }
        __syncthreads();
        if (!threadIdx.x) {
            size = 0;
            cut  = bound;
        }
        __syncthreads();
#pragma unroll
        for (auto v : local) add(keys, &size, v, (!Tree || v) && v >= bound);
        __syncthreads();
    }

    __device__ void finish(Histogram& hist, Selection out, Key* dst, int width, int* bins) {
        prune(hist, out.k);
        if (dst && !bins) {
            for (int i = threadIdx.x; i < width; i += threads) dst[i] = i < size ? keys[i] : 0;
            return;
        }
        if (dst) {
            hist.bins[threadIdx.x] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < width; i += threads) {
                Key k  = i < size ? keys[i] : 0;
                dst[i] = k;
                atomicAdd(hist.bins + coarse(k), 1);
            }
            __syncthreads();
            bins[threadIdx.x] = hist.bins[threadIdx.x];
            __syncthreads();
        } else {
            // Sort only live keys. On short CP rows scores are still exact,
            // including the pinned block, but most of the list is padding.
            for (int i = size + threadIdx.x; i < out.k; i += threads) {
                out.ids[i] = -1;
                if (out.keys) out.keys[i] = 0;
            }
            if (size) {
                out.k      = size;
                bool radix = Tree && out.keys && size > 1024;
                if (radix) radix_scores(keys, size);
                publish_selection<Tree>(keys, out, 1, 0, 1, radix);
            } else if (!threadIdx.x)
                *out.count = 0;
        }
    }
};

__device__ void enumerate(Selection out, int n) {
    if (!threadIdx.x) *out.count = n;
    for (int i = threadIdx.x; i < out.k; i += threads) out.ids[i] = i < n ? i : -1;
}

__device__ void clear_selection(Selection out) {
    if (!threadIdx.x) *out.count = 0;
    for (int i = threadIdx.x; i < out.k; i += threads) {
        out.ids[i] = -1;
        if (out.keys) out.keys[i] = 0;
    }
}

template <Format F, bool Source>
__global__ void score_kernel(Index a) {
    // A candidate source retains a wider block frontier. Non-source CTAs
    // spend that memory on slots, and can fit three CTAs per SM.
    constexpr int slot_capacity  = Source ? 2560 : 3072;
    constexpr int block_capacity = Source ? 3200 : 1;
    __shared__ Buffer<slot_capacity> slots;
    __shared__ Buffer<block_capacity> blocks;
    __shared__ Histogram hist;
    int q = blockIdx.x / a.splits, split = blockIdx.x % a.splits;
    int vis = a.visible(q), n = a.length(q, vis);
    if (!vis && a.splits == 1) {
        clear_selection(a.slots.row(q));
        if constexpr (Source) clear_selection(a.blocks.row(q));
        return;
    }
    int fan = a.fanout(n);
    if (split >= fan) return;
    bool dense = Source && a.dense_candidates(n);
    if (dense && !split) enumerate(a.blocks.row(q), n);
    int lo = n * split / fan, hi = n * (split + 1) / fan;
    int row = a.b.rows[a.b.segment(q)];
    slots.init();
    if constexpr (Source) blocks.init();
    Tile<F> tile;
    if (n) tile.init(a.q, q, a.b.n);
    __syncthreads();
    // Each warp scores two 8-slot blocks. Append survivors above the previous
    // exact cutoff, pruning only when the next tile may overflow shared memory.
    for (int base = lo; base < hi; base += 64) {
        if (slots.size > slot_capacity - 512) slots.prune(hist, a.slots.k);
        if (Source && !dense && blocks.size > block_capacity - 64) blocks.prune(hist, a.blocks.k);
        __syncthreads();
#pragma unroll 1
        for (int m = base + threadIdx.x / 32 * 2; m < min(base + 64, hi); m += 16) {
            int index[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int id   = m + i < hi ? a.global_block<Source>(q, m + i) : -1;
                index[i] = (id >= 0 && id * 8 < vis) ? id : -1;
            }
            if (index[0] < 0 && index[1] < 0) continue;
            float score[2];
            tile.score(a.p, row, index, vis, score);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int lane = threadIdx.x % 32, id = index[i] * 8 + lane / 4;
                slots.insert(lane % 4 == 0 && id >= 0 && id < vis ? pack(score[i], id) : 0);
                if (Source && !dense) {
                    float best = common::warp_max(score[i]);
                    if (index[i] == (vis - 1) / 8) best = CUDART_INF_F;
                    blocks.insert(!lane && index[i] >= 0 ? pack(best, index[i]) : 0);
                }
            }
        }
        __syncthreads();
    }
    int stride = a.slots.k + extra + (a.blocks.ids ? a.blocks.k + extra : 0);
    Key* dst   = a.splits == 1 ? nullptr : a.partial + size_t(q) * a.splits * stride;
    int width  = (n + fan - 1) / fan;
    int sw     = min(width * 8, a.slots.k);
    slots.finish(hist, a.slots.row(q), dst ? dst + split * sw : nullptr, sw,
                 dst ? reinterpret_cast<int*>(dst + fan * sw + split * extra) : nullptr);
    if (Source && !dense) {
        if (dst) dst += fan * (sw + extra);
        int bw = min(width, a.blocks.k);
        blocks.finish(hist, a.blocks.row(q), dst ? dst + split * bw : nullptr, bw,
                      dst ? reinterpret_cast<int*>(dst + fan * bw + split * extra) : nullptr);
    }
}

#include "indexer_pipeline.cuh"

template <bool Tree>
__global__ void finish_kernel(Index a, int slot_parents = 0, int all_parents = 0) {
    __shared__ Histogram hist;
    __shared__ Buffer<4096, Tree> top;
    int q         = blockIdx.x;
    Selection out = (blockIdx.y ? a.blocks : a.slots).row(q);
    int n, fan;
    const Key* src;
    if constexpr (Tree) {
        Partition part(a, q);
        if (!a.visible(q) || (blockIdx.y && a.dense_candidates(part.n))) return;
        fan = part.parents(blockIdx.y);
        if (fan <= 1) return;
        src = a.parents + size_t(q) * all_parents * parent_stride +
              (blockIdx.y ? slot_parents * parent_stride : 0);
        n = fan * out.k;
    } else {
        int stride = a.slots.k + extra + (a.blocks.ids ? a.blocks.k + extra : 0);
        int len    = a.length(q, a.visible(q));
        fan        = a.fanout(len);
        int width  = (len + fan - 1) / fan;
        if (blockIdx.y && a.dense_candidates(len)) return;
        int sw = min(width * 8, a.slots.k);
        src    = a.partial + size_t(q) * a.splits * stride + (blockIdx.y ? fan * (sw + extra) : 0);
        n      = fan * (blockIdx.y ? min(width, a.blocks.k) : sw);
    }
    top.init();
    if constexpr (Tree) pdl::wait_for_dependencies();
    __syncthreads();
    int digit = 0;
    Key cut   = 0;
    // A short reduction fits entirely in the final CTA. Avoid generating
    // and reloading a second level of histograms for these rows.
    if (n > out.k && (!Tree || n > parent_keys)) {
        auto bins = reinterpret_cast<const int*>(src + n);
        int sum   = 0;
#pragma unroll 8
        for (int s = 0; s < fan; s++) sum += bins[s * threads + threadIdx.x];
        hist.bins[threadIdx.x] = sum;
        __syncthreads();
        hist.locate(out.k);
        digit       = hist.digit;
        bool refine = out.k - hist.need + hist.hits > 4096;
        __syncthreads();
        if (refine) cut = hist.threshold<Tree>(src, n, out.k);
    }
    for (int base = 0; base < n; base += 8 * threads) {
        int i = base + threadIdx.x;
        Key keys[8];
#pragma unroll
        for (int j = 0; j < 8; j++) keys[j] = i + j * threads < n ? src[i + j * threads] : 0;
#pragma unroll
        for (auto key : keys)
            add(top.keys, &top.size, key, key && coarse(key) >= digit && key >= cut);
    }
    __syncthreads();
    top.finish(hist, out, nullptr, 0, nullptr);
}

template <Format F>
void launch(Index a, cudaStream_t stream) {
    if constexpr (F != bf) query_kernel<F><<<a.b.n * 4, threads, 0, stream>>>(a.q, a.b);
    if constexpr (F != bf) {
        if (a.parents) {
            if (a.shared)
                pipeline_kernel<F, 4><<<a.b.b*((a.b.t + 3) / 4) * a.splits, 128, 0, stream>>>(a);
            else
                pipeline_kernel<F, 1><<<(a.b.n * a.splits + 1) / 2, 64, 0, stream>>>(a);
            // Even a padded final leaf adds fewer than one leaf of
            // extra blocks. Tighten the launch using the host-visible
            // local page or filter bound, without reading device lengths.
            size_t max_blocks =
                a.filter ? size_t(a.blocks.k) : size_t(a.p.stride) << (a.p.shift - 3);
            auto parent_count = [&](int units, int cap) {
                size_t bound = std::min(size_t(a.splits) * cap, max_blocks * units + cap - 1);
                return int((bound + parent_keys - 1) / parent_keys);
            };
            int slot_parents  = parent_count(8, leaf_slots);
            int block_parents = a.blocks.ids ? parent_count(1, 2048) : 0;
            int parents       = slot_parents + block_parents;
            CUDA_CHECK(pdl::launch_dependent({dim3(a.b.n * parents), dim3(threads), 0, stream},
                                             parent_kernel, a, slot_parents, parents));
            if (slot_parents > 1 || block_parents > 1)
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(a.b.n, a.blocks.ids ? 2 : 1), dim3(threads), 0, stream},
                    finish_kernel<true>, a, slot_parents, parents));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (a.blocks.ids)
        score_kernel<F, true><<<a.b.n * a.splits, threads, 0, stream>>>(a);
    else
        score_kernel<F, false><<<a.b.n * a.splits, threads, 0, stream>>>(a);
    if (a.splits > 1)
        finish_kernel<false><<<dim3(a.b.n, a.blocks.ids ? 2 : 1), threads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void index(const Tensor& q, const Tensor& weights, const Csa2CompressedTrackBinding& binding,
           Batch b, Csa2IndexerGeometry g, WorkspaceArena& ws, Csa2IndexerSelection& out,
           const ExecutionView& exec) {
    int dev = exec.device_id();
    require(g.valid() && g.head_dim == 128 && g.index_heads == 32 &&
                g.candidate_topk_blocks <= max_k && !(out.candidates_in && out.candidates_out),
            "csa2: invalid index geometry");
    require(binding.plane_base + 4 <= kMaxPagedTrackPlanes, "csa2: invalid plane base");
    const auto& tr = binding.track;
    Csa2KvFormat fmt{};
    fmt.page_tokens         = tr.block_tokens;
    fmt.compressed_kv_quant = tr.planes[binding.plane_base].quant;
    fmt.index_k_quant       = tr.planes[binding.plane_base + 2].quant;
    require(common::is_valid_csa2_kv_format(fmt, 512, 128) &&
                tr.block_tokens >= 8u * g.compress_ratio,
            "csa2: index format or page size");
    auto p = pages(binding, fmt, g.compress_ratio, dev, true);
    check(q, DType::BF16, 4096LL * b.n, dev, "query");
    bool fp32 = weights.dtype == DType::FP32;
    check(weights, fp32 ? DType::FP32 : DType::BF16, 32LL * b.n, dev, "head_weights");
    require(q.ne[0] == 128 && q.ne[1] == 32 && weights.ne[0] == 32, "csa2: expected [128,32,Q]");
    Index a{};
    a.b     = b;
    a.p     = p;
    a.ratio = g.compress_ratio;
    a.slots = output(out.slot_ids, out.slot_counts, out.slot_keys, g.top_k, b.n, dev, p.cp > 1);
    if (out.candidates_out || out.candidates_in) {
        require(g.candidate_block_size == 8 && g.candidate_topk_blocks > 0,
                "csa2: expected candidate blocks of 8");
        if (auto* c = out.candidates_out)
            a.blocks = output(c->block_ids, c->block_counts, c->block_keys, g.candidate_topk_blocks,
                              b.n, dev, p.cp > 1);
        else {
            const auto& src = *out.candidates_in;
            auto input      = output(src.block_ids, src.block_counts, src.block_keys,
                                     g.candidate_topk_blocks, b.n, dev, false);
            a.filter        = input.ids;
            a.counts        = input.count;
            a.blocks.k      = input.k;
        }
    }
    auto scope    = ws.scope();
    auto bytes    = csa2_sparse_indexer_workspace_capacity_bytes(g, fmt.index_k_quant, 1, b.n, b.n,
                                                                 exec.multiprocessor_count());
    auto* base    = reinterpret_cast<Byte*>(ws.alloc_bytes(bytes).data);
    a.q           = {ptr<BF>(q), weights.data,
                     base,       reinterpret_cast<float*>(base + size_t(b.n) * 4096),
                     fp32,       g.score_scale > 0 ? g.score_scale : 1.f / 64};
    size_t qbytes = (size_t(b.n) * 32 * 132 + 255) & ~size_t(255);
    a.partial     = reinterpret_cast<Key*>(base + qbytes);
    auto stride   = sizeof(Key) * (a.slots.k + extra + (a.blocks.ids ? a.blocks.k + extra : 0));
    int budget    = (bytes - qbytes) / stride;
    a.splits      = std::max(1, std::min(budget, exec.multiprocessor_count() * 2) / b.n);
    // With many independent rows, irregular filtered loads pay the cost
    // of shared staging without sharing K. Keep those tiles register-direct.
    // A single rank has twice the dense candidate frontier of a CP pair.
    // Prefer direct CTA-wide selection for MXFP4 in that regime, or if a
    // four-query grid cannot sustain two resident waves.
    const int sms            = exec.multiprocessor_count();
    constexpr int query_tile = 4;
    const bool short_tile    = !b.cu && b.t >= query_tile && b.t < 2 * query_tile;
    const bool gather_pipeline =
        fmt.index_k_quant == mx && p.cp == 1 && b.n >= sms && b.n < sms * 2;
    const bool independent = a.filter && b.t >= query_tile && !gather_pipeline;
    // Short verify windows have only one full shared tile per sequence.
    // Avoid a third reduction when direct CTAs already cover the machine.
    const bool verify = short_tile && ((!a.blocks.ids && b.n < 2 * query_tile) ||
                                       (a.blocks.ids && p.cp == 1 && b.n >= sms));
    const bool direct = independent || verify ||
                        (b.n >= sms * 2 && fmt.index_k_quant == mx &&
                         (!a.blocks.ids || p.cp == 1 || b.n < sms * 16));
    if (!direct && g.top_k == 512 && (!a.blocks.ids || a.blocks.k == 2048) &&
        fmt.index_k_quant != bf) {
        a.shared = !b.cu && b.t >= 4 && !a.filter;
        a.splits = std::max(1, sms * 6 / b.n);
        // Independent dense FP8 rows provide parallelism without
        // spending the whole split budget on intermediate slot lists.
        const bool batched_dense = !b.cu && b.t == 1 && b.n > 1 && !a.blocks.ids && !a.filter;
        if (batched_dense && fmt.index_k_quant == fp8) a.splits = std::max(1, sms * 4 / b.n);
        a.parents = a.partial + size_t(b.n) * a.splits * leaf_stride;
    }
    auto stream = cuda_stream_of(exec);
    switch (fmt.index_k_quant) {
    case mx:
        return launch<mx>(a, stream);
    case fp8:
        return launch<fp8>(a, stream);
    case bf:
        return launch<bf>(a, stream);
    default:
        throw std::invalid_argument("csa2: unsupported index format");
    }
}
} // namespace
} // namespace sm12x_attn::csa2

void csa2_sparse_indexer(const Tensor& q, const Tensor& w,
                         const Csa2CompressedTrackBinding& binding, const Tensor& p,
                         const Tensor& valid, const Tensor& rows, Csa2IndexerGeometry g,
                         WorkspaceArena& ws, Csa2IndexerSelection& out, const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    index(q, w, binding, batch_view(p, valid, rows, nullptr, exec.device_id()), g, ws, out, exec);
}

void csa2_sparse_indexer(const Tensor& q, const Tensor& w,
                         const Csa2CompressedTrackBinding& binding, const RaggedBatchView& b,
                         Csa2IndexerGeometry g, WorkspaceArena& ws, Csa2IndexerSelection& out,
                         const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    index(q, w, binding, batch_view(b.positions, {}, b.table_rows, &b, exec.device_id()), g, ws,
          out, exec);
}
} // namespace ninfer::ops
