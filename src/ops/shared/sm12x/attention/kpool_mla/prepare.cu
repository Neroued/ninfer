#include "arguments.cuh"
#include <algorithm>
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"

namespace ninfer::ops {
namespace sm12x_attn::kpool {
namespace {
using BF = __nv_bfloat16;
using common::kpool::Batch;
using common::kpool::Tail;
using common::kpool::Track;

struct alignas(8) Four {
    BF v[4];
};

struct Gain {
    const void* data;
    bool fp32;

    explicit Gain(const Tensor& t) : data(t.data), fp32(t.dtype == DType::FP32) {}

    __device__ void load(int d, float* out) const {
        if (fp32) {
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = static_cast<const float*>(data)[d + j];
        } else {
            const auto pack = common::load_vec<Four>(static_cast<const BF*>(data) + d);
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = __bfloat162float(pack.v[j]);
        }
    }
};

struct Prepare {
    Batch b;
    Track latent, index;
    Tail before, after;
    const BF *c, *k, *g, *q, *w, *ape;
    Gain cn, qn, kn, bias;
    float rms_eps, index_eps;
    bool rotate;
    BF *query, *keys, *gates;
    float* coeff;
    const int* offsets;
    int width;
};

__device__ std::uint16_t* tail_words(const Tail& t, int kind, int b, unsigned layer = 0) {
    return reinterpret_cast<std::uint16_t*>(t.base + t.offsets[b] + t.offset[kind] +
                                            t.stride[kind] * layer);
}

template <bool Cp>
__device__ __forceinline__ bool owns_page(const Track& t, int token) {
    if constexpr (!Cp) return true;
    const unsigned gp = static_cast<unsigned>(token) >> t.page_shift;
    return (gp % static_cast<unsigned>(t.cp_size)) == static_cast<unsigned>(t.cp_rank);
}

// Resolve page metadata independently of the projected features. The table
// carries 256-byte units so the offset can stay compact until publication.
template <bool Cp>
__device__ __forceinline__ unsigned record(const Track& t, int row, int token) {
    const unsigned gp = static_cast<unsigned>(token) >> t.page_shift;
    const int lp      = Cp ? static_cast<int>(gp / static_cast<unsigned>(t.cp_size))
                           : static_cast<int>(gp);
    return t.pages[std::int64_t(row) * t.stride + lp];
}

// One warp owns one scale group, four adjacent features per lane.
__device__ void publish(const Track& t, unsigned page, int position, int pool, int groups,
                        int group, float (&x)[4]) {
    const int slot    = position & (((1 << t.page_shift) / pool) - 1);
    const auto offset = std::uint64_t(page) << 8;
    const int g = slot * groups + group, lane = threadIdx.x & 31;
    const int d = g * 128 + lane * 4;
    if (t.scales) {
        float mx = 0;
#pragma unroll
        for (float f : x) mx = fmaxf(mx, fabsf(f));
        const auto s = common::fp8_ue8m0_scale(common::warp_max(mx));
        if (!lane) t.scales[offset + g] = s.scale;
        const unsigned lo = common::fp8_quant_code2(x[0], x[1], s.inverse_scale);
        const unsigned hi = common::fp8_quant_code2(x[2], x[3], s.inverse_scale);
        *reinterpret_cast<unsigned*>(t.data + offset + d) = lo | (hi << 16);
    } else {
        auto* y = reinterpret_cast<BF*>(t.data + offset) + d;
        common::store_vec(
            y, make_uint2(common::pack_bf16x2(x[0], x[1]), common::pack_bf16x2(x[2], x[3])));
    }
}

template <int D, bool Dependent, bool Cp>
__device__ void rms(const Prepare& a, int m, int b, bool live) {
    constexpr bool Q        = D == 1536;
    constexpr int Packs     = D / 512;
    const int tid           = threadIdx.x;
    const std::int64_t base = std::int64_t(m) * D;
    if (!live) {
        // Inert writes may alias producer output.
        if constexpr (Dependent) pdl::wait_for_dependencies();
        if constexpr (Q) {
#pragma unroll
            for (int i = 0; i < Packs; i++)
                common::store_vec(a.query + base + tid * 4 + 512 * i, make_uint2(0, 0));
        } else if (tid < 32 && a.w)
            a.coeff[std::int64_t(m) * 32 + tid] = 0.f;
        return;
    }
    // Static gain loads can overlap the producer. Each 128-wide group is
    // owned by one warp so its FP8 scale needs no cross-warp communication.
    const int position = Q ? 0 : a.b.positions[m];
    if constexpr (!Q && Cp) {
        if (!owns_page<true>(a.latent, position)) {
            if constexpr (Dependent) pdl::wait_for_dependencies();
            if (tid < 32 && a.w)
                a.coeff[std::int64_t(m) * 32 + tid] =
                    __bfloat162float(a.w[std::int64_t(m) * 32 + tid]);
            return;
        }
    }
    const unsigned page = Q ? 0 : record<Cp>(a.latent, a.b.rows[b], position);
    float gain[Packs][4];
#pragma unroll
    for (int i = 0; i < Packs; ++i) (Q ? a.qn : a.cn).load(tid * 4 + 512 * i, gain[i]);
    const auto* in = (Q ? a.q : a.c) + base;
    if constexpr (Dependent) pdl::wait_for_dependencies();
    float x[Packs][4], sum = 0;
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const auto v = common::load_vec<Four>(in + tid * 4 + 512 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[i][j] = __bfloat162float(v.v[j]);
            sum     = fmaf(x[i][j], x[i][j], sum);
        }
    }
    if constexpr (!Q)
        if (tid < 32 && a.w)
            a.coeff[std::int64_t(m) * 32 + tid] = __bfloat162float(a.w[std::int64_t(m) * 32 + tid]);
    __shared__ float reduction[4];
    sum = common::block_reduce_sum<128>(sum, reduction);
    __shared__ float inv;
    if (!tid) inv = rsqrtf(sum / D + a.rms_eps);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) x[i][j] *= inv * gain[i][j];
        if constexpr (Q)
            common::store_vec(a.query + base + tid * 4 + 512 * i,
                              make_uint2(common::pack_bf16x2(x[i][0], x[i][1]),
                                         common::pack_bf16x2(x[i][2], x[i][3])));
        else
            publish(a.latent, page, position, 1, 4, tid / 32, x[i]);
    }
}

__device__ void rotate128(float (&x)[4], int lane) {
#pragma unroll
    for (int step = 1; step < 4; step *= 2) {
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (!(i & step)) {
                const float lo = x[i], hi = x[i + step];
                x[i]        = lo + hi;
                x[i + step] = lo - hi;
            }
    }
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
#pragma unroll
        for (float& v : x) {
            const float peer = __shfl_xor_sync(0xffffffffU, v, step);
            v                = lane & step ? peer - v : peer + v;
        }
    }
#pragma unroll
    for (float& v : x) v *= 0.08838834764831845F;
}

struct alignas(8) Raw {
    BF k[4][128], g[4][128];
};

// Warp r owns one token in this pool. Normalization rounds once, before
// publication to either the pool, the verifier records or the next tail.
template <int Pool>
__device__ void raw(const Prepare& a, Raw* s, int b, int first, int frontier, int end, int start) {
    const int r = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= Pool) return;
    const int p    = start + r;
    const bool old = p < frontier && (s || !a.keys) && a.before.offsets && a.before.offsets[b] >= 0;
    const int m    = first + p - frontier;
    const int d    = lane * 4;
    Four keys{}, gates{};
    if (p >= frontier && p < end) {
        const auto offset = std::int64_t(m) * 128 + d;
        const auto v      = common::load_vec<Four>(a.k + offset);
        gates             = common::load_vec<Four>(a.g + offset);
        float x[4], gain[4], bias[4];
        a.kn.load(d, gain);
        a.bias.load(d, bias);
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = __bfloat162float(v.v[j]);
            sum += x[j];
        }
        const float mean = common::warp_sum(sum) / 128;
        float var        = 0;
#pragma unroll
        for (float& val : x) {
            val -= mean;
            var = fmaf(val, val, var);
        }
        const float inv = rsqrtf(common::warp_sum(var) / 128 + a.index_eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) keys.v[j] = __float2bfloat16_rn(x[j] * inv * gain[j] + bias[j]);
        if (a.keys) {
            const auto col = a.offsets ? std::int64_t(b) * a.width + a.offsets[b] + m - first : m;
            common::store_vec(a.keys + col * 128 + d, keys);
            common::store_vec(a.gates + col * 128 + d, gates);
        }
    } else if (old) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            keys.v[j]  = __ushort_as_bfloat16(tail_words(a.before, 0, b)[r * 128 + d + j]);
            gates.v[j] = __ushort_as_bfloat16(tail_words(a.before, 1, b)[r * 128 + d + j]);
        }
    }
    if (s) {
        common::store_vec(s->k[r] + d, keys);
        common::store_vec(s->g[r] + d, gates);
    } else if (!a.keys && r < 3) {
        // With no completed pool every warp keeps its own column, including
        // a surviving old column on an in-place update.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tail_words(a.after, 0, b)[r * 128 + d + j] =
                p < end ? __bfloat16_as_ushort(keys.v[j]) : 0;
            tail_words(a.after, 1, b)[r * 128 + d + j] =
                p < end ? __bfloat16_as_ushort(gates.v[j]) : 0;
        }
    }
}

template <int Pool, bool Dependent, bool Cp>
__device__ void pool_job(const Prepare& a, int m, int b, int first, int count) {
    const int f = a.b.positions[first], p = a.b.positions[m], end = f + count;
    if (m != first && p % Pool) return;
    const int start = p - p % Pool;
    const bool full = start + Pool <= end;
    // The first CTA alone consumes old tail words. Give it exclusive ownership
    // of the final partial pool too, so exact aliasing needs no grid barrier.
    if (!full && !a.keys && m != first) return;
    if constexpr (Cp) {
        if (full && !owns_page<true>(a.index, start)) {
            if (a.keys) {
                if constexpr (Dependent) pdl::wait_for_dependencies();
                raw<Pool>(a, nullptr, b, first, f, end, start);
            } else if constexpr (Pool == 4) {
                if (m == first) {
                    if constexpr (Dependent) pdl::wait_for_dependencies();
                    raw<4>(a, nullptr, b, first, f, end, end - end % 4);
                }
            }
            return;
        }
    }
    __shared__ Raw s;
    const int tid = threadIdx.x;
    unsigned page = 0;
    Four ape[Pool];
    if (full && tid < 32) {
        page = record<Cp>(a.index, a.b.rows[b], start);
#pragma unroll
        for (int r = 0; r < Pool; ++r) ape[r] = common::load_vec<Four>(a.ape + r * 128 + tid * 4);
    }
    if constexpr (Dependent) pdl::wait_for_dependencies();
    raw<Pool>(a, full ? &s : nullptr, b, first, f, end, start);
    if (!full) return;
    __syncthreads();
    if (tid < 32) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = tid * 4 + i;
            float logits[Pool], mx = -CUDART_INF_F;
#pragma unroll
            for (int r = 0; r < Pool; ++r) {
                logits[r] = __bfloat162float(s.g[r][d]) + __bfloat162float(ape[r].v[i]);
                mx        = fmaxf(mx, logits[r]);
            }
            float den = 0, num = 0;
#pragma unroll
            for (int r = 0; r < Pool; ++r) {
                const float w = __expf(logits[r] - mx);
                den += w;
                num = fmaf(w, __bfloat162float(s.k[r][d]), num);
            }
            x[i] = num / den;
        }
        if (a.rotate) rotate128(x, tid);
        publish(a.index, page, start / Pool, Pool, 1, 0, x);
    }
    if constexpr (Pool == 4) {
        if (!a.keys && m == first) {
            // All old words were consumed before the shared-memory barrier.
            raw<4>(a, nullptr, b, first, f, end, end - end % 4);
        }
    }
}

template <int Pool, bool Dependent, bool Cp>
__global__ __launch_bounds__(128) void prepare_kernel(const __grid_constant__ Prepare a) {
    // Rectangular batches need at most ceil((T+3)/4) pooling jobs per
    // sequence. Map pool ordinals directly instead of scheduling idle CTAs.
    int m = blockIdx.x;
    int b;
    if (!a.b.cu) {
        b = blockIdx.y + blockIdx.z * gridDim.y;
        if (b >= a.b.sequences) return;
        const int first = b * a.b.tokens;
        const int n     = a.b.valid ? a.b.valid[b] : a.b.tokens;
        if (m < a.b.tokens) {
            rms<512, Dependent, Cp>(a, first + m, b, m < n);
        } else if (a.query && m < 2 * a.b.tokens) {
            m -= a.b.tokens;
            rms<1536, Dependent, Cp>(a, first + m, b, m < n);
        } else if (n) {
            const int ordinal = m - (a.query ? 2 : 1) * a.b.tokens;
            const int offset  = ordinal ? ordinal * Pool - a.b.positions[first] % Pool : 0;
            if (offset < n) pool_job<Pool, Dependent, Cp>(a, first + offset, b, first, n);
        }
        return;
    }
    b               = segment(a.b, m);
    const int first = a.b.cu[b], n = a.b.cu[b + 1] - first;
    const bool live = m - first < n;
    if (blockIdx.y == 0)
        rms<512, Dependent, Cp>(a, m, b, live);
    else if (blockIdx.y == 1) {
        if (live) pool_job<Pool, Dependent, Cp>(a, m, b, first, n);
    } else
        rms<1536, Dependent, Cp>(a, m, b, live);
}

void prepare(Batch b, const KpoolMlaPrepareInput& i, const KpoolMlaPrepareParams& p,
             const KpoolTailStateView& before, const KpoolTailStateView& after,
             const PagedKvTrackView& latent, const PagedKvTrackView& index, unsigned layer,
             KpoolRawRecordWriteView r, KpoolMlaPrepareOutput& o, const ExecutionView& e) {
    const int pool = p.pool_ape.ne[1];
    const auto lat = common::kpool::track(latent, layer, 512);
    const auto idx = common::kpool::track(index, layer, 128);
    common::kpool::validate_prepare(b, i, p, r, o, pool, lat, idx);
    auto data = [](const Tensor& t) { return static_cast<BF*>(t.data); };
    const Prepare a{b,
                    lat,
                    idx,
                    pool == 4 ? common::kpool::tail(before, b.sequences, true) : Tail{},
                    pool == 4 && !r.raw_keys.data ? common::kpool::tail(after, b.sequences, false)
                                                  : Tail{},
                    data(i.latent_raw),
                    data(i.index_key_raw),
                    data(i.pool_gate_raw),
                    data(i.query_raw),
                    data(i.head_coeff_raw),
                    data(p.pool_ape),
                    Gain(p.latent_norm),
                    Gain(p.query_norm),
                    Gain(p.index_norm),
                    Gain(p.index_bias),
                    p.rms_epsilon,
                    p.index_epsilon,
                    p.index_hadamard && idx.scales,
                    data(o.query_lowrank),
                    data(r.raw_keys),
                    data(r.raw_gates),
                    static_cast<float*>(o.head_coeff.data),
                    static_cast<const int*>(r.offsets.data),
                    r.raw_keys.ne[1]};
    auto submit = [&]<int Pool, bool Cp>() {
        const int pools = (b.tokens + 2 * (Pool - 1)) / Pool;
        const auto grid = b.cu ? dim3(b.columns, a.query ? 3 : 2)
                               : dim3((a.query ? 2 : 1) * b.tokens + pools,
                                      std::min(b.sequences, 65535), 1 + (b.sequences - 1) / 65535);
        auto stream     = cuda_stream_of(e);
        if (p.pdl_dependent)
            CUDA_CHECK(
                pdl::launch_dependent({grid, 128, 0, stream}, prepare_kernel<Pool, true, Cp>, a));
        else {
            prepare_kernel<Pool, false, Cp><<<grid, 128, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const bool cp = lat.cp_size > 1;
    if (pool == 4) {
        if (cp)
            submit.template operator()<4, true>();
        else
            submit.template operator()<4, false>();
    } else {
        if (cp)
            submit.template operator()<1, true>();
        else
            submit.template operator()<1, false>();
    }
}

struct Words {
    const std::uint16_t* data;
    std::int64_t col, row, layer;
};

struct Extract {
    Tail before, after;
    Words words[2];
    const int *base, *accepted, *live, *cu;
    int sequences;
};

template <bool Packed>
__global__ void extract_kernel(const __grid_constant__ Extract a) {
    const int l = blockIdx.x, d = threadIdx.x % 128, kind = threadIdx.x / 128;
    const auto& src = a.words[kind];
    for (int b = blockIdx.y; b < a.sequences; b += gridDim.y) {
        if (a.live && !a.live[b]) continue;
        const int first = Packed ? a.cu[b] : 0;
        const int n     = Packed ? a.cu[b + 1] - first : a.accepted[b];
        if (!n) continue;
        const int f = a.base[Packed ? first : b], rem = (f + n) % 4;
        const auto* rec = src.data + l * src.layer + (Packed ? first * src.col : b * src.row);
        auto* dst       = tail_words(a.after, kind, b, l);
        // Fetch all surviving columns before issuing any potentially aliasing
        // stores. Negative record columns are the unchanged old tail prefix.
        std::uint16_t words[3]{};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int col = n - rem + j;
            if (j < rem) {
                if (col >= 0)
                    words[j] = rec[col * src.col + d];
                else if (a.before.offsets[b] >= 0)
                    words[j] = tail_words(a.before, kind, b, l)[j * 128 + d];
            }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) dst[j * 128 + d] = words[j];
    }
}

void extract(const KpoolTailStateView& before, const KpoolRawRecordReadView& r,
             const Tensor& accepted, const KpoolTailStateView& after, const Tensor& live,
             const RaggedBatchView* b, const ExecutionView& e) {
    const int axis = common::kpool::validate_extract(r, accepted, live, b);
    const int s = b ? b->num_seqs : accepted.ne[0], layers = r.raw_keys.ne[axis];
    auto words = [axis](const Tensor& t) {
        return Words{static_cast<const std::uint16_t*>(t.data), t.nb[1] / 2, t.nb[2] / 2,
                     t.nb[axis] / 2};
    };
    Extract a{common::kpool::tail(before, s, true, layers),
              common::kpool::tail(after, s, false, layers),
              {words(r.raw_keys), words(r.raw_gates)},
              static_cast<const int*>(b ? b->positions.data : r.base_positions.data),
              static_cast<const int*>(accepted.data),
              static_cast<const int*>(live.data),
              b ? static_cast<const int*>(b->cu_seqlens.data) : nullptr,
              s};
    const dim3 grid(layers, std::min(s, 65535));
    if (b)
        extract_kernel<true><<<grid, 256, 0, cuda_stream_of(e)>>>(a);
    else
        extract_kernel<false><<<grid, 256, 0, cuda_stream_of(e)>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace sm12x_attn::kpool

void kpool_mla_prepare(const KpoolMlaPrepareInput& i, const KpoolMlaPrepareParams& p,
                       const Tensor& pos, const Tensor& valid, const Tensor& table,
                       const KpoolTailStateView& before, const KpoolTailStateView& after,
                       const PagedKvTrackView& latent, const PagedKvTrackView& index,
                       unsigned layer, KpoolRawRecordWriteView r, KpoolMlaPrepareOutput& o,
                       const ExecutionView& e) {
    sm12x_attn::kpool::prepare(common::kpool::batch(pos, valid, table, nullptr), i, p, before,
                               after, latent, index, layer, r, o, e);
}

void kpool_mla_prepare(const KpoolMlaPrepareInput& i, const KpoolMlaPrepareParams& p,
                       const RaggedBatchView& b, const KpoolTailStateView& before,
                       const KpoolTailStateView& after, const PagedKvTrackView& latent,
                       const PagedKvTrackView& index, unsigned layer, KpoolRawRecordWriteView r,
                       KpoolMlaPrepareOutput& o, const ExecutionView& e) {
    sm12x_attn::kpool::prepare(common::kpool::batch(b.positions, {}, b.table_rows, &b), i, p,
                               before, after, latent, index, layer, r, o, e);
}

void kpool_tail_extract(const KpoolTailStateView& before, const KpoolRawRecordReadView& r,
                        const Tensor& accepted, const KpoolTailStateView& after, const Tensor& live,
                        const ExecutionView& e) {
    sm12x_attn::kpool::extract(before, r, accepted, after, live, nullptr, e);
}

void kpool_tail_extract(const KpoolTailStateView& before, const Tensor& keys, const Tensor& gates,
                        const RaggedBatchView& b, const KpoolTailStateView& after,
                        const ExecutionView& e) {
    sm12x_attn::kpool::extract(before, {keys, gates, {}, {}}, {}, after, {}, &b, e);
}
} // namespace ninfer::ops
