#include "compressor_common.cuh"
#include <cmath>

namespace ninfer::ops {
namespace sm12x_attn::csa {
namespace {
struct State {
    Byte *kv, *gate;
    const std::uint64_t* offsets;
};

struct Norm {
    const BF* gain;
    const float *gain32, *freq;
    float eps, log_step, scale;
    bool inverse;
};

struct Prepare {
    Batch batch;
    Pages pages;
    Norm norm;
    State before, after;
    const void* kv;
    const float* gate;
    BF* latent;
    int *positions, *rows, *count;
    int capacity;
    Format format;
    bool readonly;
};

struct alignas(8) Pack {
    BF x[4];
};

struct alignas(16) Values {
    float x[4];
};

template <int D>
__device__ void normalize(const Norm& p, float (&x)[4], int d) {
    float sq = 0;
    for (float f : x) sq = fmaf(f, f, sq);
    Values gain;
    if (p.gain32)
        gain = common::load_vec<Values>(p.gain32 + d);
    else {
        auto v = common::load_vec<Pack>(p.gain + d);
#pragma unroll
        for (int i = 0; i < 4; ++i) gain.x[i] = float(v.x[i]);
    }
    float inv;
    if constexpr (D == 128)
        inv = rsqrtf(common::warp_sum(sq) / D + p.eps);
    else {
        __shared__ float sums[4], inverse;
        sq = common::block_reduce_sum<128>(sq, sums);
        if (!threadIdx.x) inverse = rsqrtf(sq / D + p.eps);
        __syncthreads();
        inv = inverse;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = float(BF(x[i] * inv * gain.x[i]));
}

template <int D>
__device__ void publish(Pages p, Format fmt, Norm norm, int row, int pos, int j, int d,
                        float (&v)[4]) {
    auto off    = p.offset(row, j);
    auto* code  = p.codes + off;
    auto* scale = p.scales + off;
    if (d >= D - 64) {
#pragma unroll
        for (int k = 0; k < 4; k += 2) {
            int pair   = (d + k - D + 64) / 2;
            float freq = norm.freq ? norm.freq[pair] : exp2f(norm.log_step * pair);
            float c, s;
            // Reduce before rounding the phase to FP32, even at the 1M frontier.
            if (pos > 100000) {
                const double phase = double(pos) * freq;
                const float angle =
                    float(phase - nearbyint(phase * 0.159154943091895336) * 6.28318530717958648);
                sincosf(angle, &s, &c);
            } else
                sincosf(float(pos) * freq, &s, &c);
            float a = v[k], b = v[k + 1];
            if (norm.inverse) s = -s;
            v[k]     = float(BF((a * c - b * s) * norm.scale));
            v[k + 1] = float(BF((b * c + a * s) * norm.scale));
        }
    }
    int i = p.slot(j) * D + d;
    if (fmt == Format::None) {
        Pack pack;
#pragma unroll
        for (int k = 0; k < 4; k++) pack.x[k] = BF(v[k]);
        common::store_vec(reinterpret_cast<BF*>(code) + i, pack);
        return;
    }
    float mx = 0;
    for (float f : v) mx = fmaxf(mx, fabsf(f));
    if (fmt == Format::Fp8Group128Ue8m0) {
        auto s = common::fp8_ue8m0_scale(fmaxf(common::warp_max(mx), 1e-4f));
        if (!(i % 128)) scale[i / 128] = s.scale;
        const unsigned lo = common::fp8_quant_code2(v[0], v[1], s.inverse_scale);
        const unsigned hi = common::fp8_quant_code2(v[2], v[3], s.inverse_scale);
        *reinterpret_cast<unsigned*>(code + i) = lo | (hi << 16);
    } else {
        float inv;
        if constexpr (D == 128) {
            const int e = mx_exponent(common::warp_max<8>(mx));
            if (!(i % 32)) scale[i / 32] = e;
            inv = __uint_as_float(unsigned(254 - e) << 23);
        } else {
            const float amax = fmaxf(common::warp_max<4>(mx), 6.f / 512);
            const auto s     = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
            if (!(i % 16)) scale[i / 16] = s;
            float scale_value = common::decode_e4m3(s);
            for (float& x : v) x = __fdiv_rn(x, scale_value);
            inv = 1.f;
        }
        *reinterpret_cast<unsigned short*>(code + i / 2) = fp4_four(v, inv);
    }
}

// Count completed groups before a segment without host reads or scan scratch.
// A segment with an odd frontier contributes one more group for odd lengths.
template <int R>
__device__ int prefix(Batch b, int end) {
    if (!b.cu && !b.valid && (R == 1 || b.t % 2 == 0)) return end * (b.t / R);
    int n = 0;
    for (int i = threadIdx.x % 32; i < end; i += 32) {
        int len = b.length(i);
        if constexpr (R == 2)
            if (len) len += b.pos[b.begin(i)] & 1;
        n += len / R;
    }
    return common::warp_sum(n);
}

__device__ Values read_state(Byte* base, std::uint64_t off, int d) {
    return off == context::kInvalidByteOffset
               ? Values{}
               : common::load_vec<Values>(reinterpret_cast<float*>(base + off) + d);
}

template <int R>
__global__ void compress_kernel(Prepare a) {
    Batch b = a.batch;
    int q = blockIdx.x, s = b.segment(q);
    int start = b.begin(s), len = b.length(s), d = threadIdx.x * 4;
    if (!q) {
        int count = prefix<R>(b, b.b);
        if (a.count && !d) *a.count = count;
        for (int i = count + threadIdx.x; i < a.capacity; i += 128) {
            if (a.positions) a.positions[i] = -1;
            if (a.rows) a.rows[i] = -1;
        }
    }
    if (q >= start + len) return;
    int pos = b.pos[q];
    float x[4];
    if constexpr (R == 2) {
        // Only the first CTA of the sequence can read the previous carry.
        // The same threads replace it after the loads, even for exact alias.
        Values left{}, score{};
        const auto* raw = static_cast<const float*>(a.kv);
        if (q == start) {
            if (pos & 1) {
                auto src = a.before.offsets[s];
                left     = read_state(a.before.kv, src, d);
                score    = read_state(a.before.gate, src, d);
            }
            if ((pos + len) & 1) {
                auto dst    = a.after.offsets[s];
                size_t last = size_t(start + len - 1) * 512 + d;
                common::store_vec(reinterpret_cast<float*>(a.after.kv + dst) + d,
                                  common::load_vec<Values>(raw + last));
                common::store_vec(reinterpret_cast<float*>(a.after.gate + dst) + d,
                                  common::load_vec<Values>(a.gate + last));
            }
        }
        if (!(pos & 1)) return;
        size_t i = size_t(q) * 512 + d;
        if (q != start) {
            left  = common::load_vec<Values>(raw + i - 512);
            score = common::load_vec<Values>(a.gate + i - 512);
        }
        auto right = common::load_vec<Values>(raw + i);
        auto gate  = common::load_vec<Values>(a.gate + i);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float delta = gate.x[k] - score.x[k], w = __expf(-fabsf(delta));
            float hi = delta >= 0 ? right.x[k] : left.x[k],
                  lo = delta >= 0 ? left.x[k] : right.x[k];
            x[k]     = float(BF(fmaf(w, lo, hi) / (1 + w)));
        }
    } else {
        auto v = common::load_vec<Pack>(static_cast<const BF*>(a.kv) + size_t(q) * 512 + d);
#pragma unroll
        for (int k = 0; k < 4; k++) x[k] = float(v.x[k]);
    }
    int j = pos / R, row = b.rows[s];
    int g = prefix<R>(b, s) + j - b.pos[start] / R;
    if (!d) {
        if (a.positions) a.positions[g] = j * R;
        if (a.rows) a.rows[g] = row;
    }
    normalize<512>(a.norm, x, d);
    if (a.latent) {
        Pack v;
#pragma unroll
        for (int k = 0; k < 4; k++) v.x[k] = BF(x[k]);
        common::store_vec(a.latent + size_t(g) * 512 + d, v);
    }
    if (!a.readonly && a.pages.owned(j))
        publish<512>(a.pages, a.format, a.norm, row, j * R, j, d, x);
}

__global__ void key_kernel(Pages pages, Format fmt, Norm norm, const BF* input, const int* pos,
                           const int* rows, const int* count, int ratio, int n) {
    int g = blockIdx.x * 4 + threadIdx.x / 32, d = (threadIdx.x % 32) * 4;
    if (g >= n) return;
    int p = pos[g], row = rows[g], j = ratio == 1 ? p : p / 2;
    if ((count && g >= *count) || p < 0 || !pages.owned(j)) return;
    auto v = common::load_vec<Pack>(input + size_t(g) * 128 + d);
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = float(v.x[i]);
    normalize<128>(norm, x, d);
    publish<128>(pages, fmt, norm, row, p, j, d, x);
}

Norm norm_view(const Tensor& gain, float eps, const RopeSpec& r, int dim, int dev) {
    common::validate_csa2_rope_spec(r, dim, "csa2");
    require(r.rotary_dim == 64 && r.rotary_offset == dim - 64 &&
                r.layout == RopeLayout::Interleaved,
            "csa2: expected adjacent tail-64 RoPE");
    common::check_positive_finite(eps, "epsilon", "csa2");
    bool fp = gain.dtype == DType::FP32;
    check(gain, fp ? DType::FP32 : DType::BF16, dim, dev, "norm");
    if (r.inv_freq) check(*r.inv_freq, DType::FP32, 32, dev, "inv_freq");
    return {fp ? nullptr : ptr<BF>(gain),
            fp ? ptr<float>(gain) : nullptr,
            r.inv_freq ? ptr<float>(*r.inv_freq) : nullptr,
            eps,
            -std::log2(r.theta) / 32,
            r.attention_scale,
            r.inverse};
}

State state_view(const Csa2CaStateView& v, int b, bool src, int dev) {
    common::validate_csa2_ca_state_view(v, 512, 2, b, dev, "csa2");
    const auto& offsets = src ? v.state.src_offsets : v.state.dst_offsets;
    check(offsets, DType::I64, b, dev, "ca_offsets");
    auto base = [&](StateFieldSlice f) {
        require(f.dtype == DType::FP32, "csa2: expected FP32 state");
        return reinterpret_cast<Byte*>(v.state.arena_base.data) + f.offset_bytes +
               f.layer_stride_bytes * v.layer_idx;
    };
    return {base(v.ca_kv_field), base(v.ca_score_field), ptr<std::uint64_t>(offsets)};
}

void compress(const Csa2CompressPrepareInput& in, const RopeSpec& r, Batch b,
              const Csa2CaStateView& prev, const Csa2CaStateView& next,
              const Csa2CompressedTrackBinding& track, const Csa2KvFormat& f,
              Csa2CompressPrepareOutput& out, const ExecutionView& exec) {
    int dev = exec.device_id(), ratio = in.compress_ratio;
    auto kv = pages(track, f, ratio, dev, false);
    check(in.wkv_raw, ratio == 1 ? DType::BF16 : DType::FP32, 512LL * b.n, dev, "wkv_raw");
    State before{}, after{};
    if (ratio == 2) {
        check(in.wgate_raw, DType::FP32, 512LL * b.n, dev, "wgate_raw");
        before = state_view(prev, b.b, true, dev);
        after  = state_view(next, b.b, false, dev);
    }
    const int groups =
        b.cu ? std::min(b.n, (b.n + b.b * (ratio - 1)) / ratio) : b.b * ((b.t + ratio - 1) / ratio);
    const int cap = out.group_positions.data    ? out.group_positions.numel()
                    : out.group_table_rows.data ? out.group_table_rows.numel()
                                                : groups;
    require(cap >= groups, "csa2: group capacity");
    if (out.group_positions.data)
        check(out.group_positions, DType::I32, cap, dev, "group_positions");
    if (out.group_table_rows.data)
        check(out.group_table_rows, DType::I32, cap, dev, "group_table_rows");
    if (out.group_count.data) check(out.group_count, DType::I32, 1, dev, "group_count");
    if (out.unrotated_latent.data) {
        check(out.unrotated_latent, DType::BF16, out.unrotated_latent.numel(), dev, "latent");
        require(out.unrotated_latent.ne[0] == 512 && out.unrotated_latent.ne[1] >= groups,
                "csa2: latent capacity");
    }
    Prepare a{b,
              kv,
              norm_view(in.latent_norm, in.norm_epsilon, r, 512, dev),
              before,
              after,
              in.wkv_raw.data,
              ptr<float>(in.wgate_raw),
              ptr<BF>(out.unrotated_latent),
              ptr<int>(out.group_positions),
              ptr<int>(out.group_table_rows),
              ptr<int>(out.group_count),
              cap,
              f.compressed_kv_quant,
              in.is_kv_readonly_replay};
    if (ratio == 1)
        compress_kernel<1><<<b.n, 128, 0, cuda_stream_of(exec)>>>(a);
    else
        compress_kernel<2><<<b.n, 128, 0, cuda_stream_of(exec)>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace sm12x_attn::csa

void csa2_compress_prepare(const Csa2CompressPrepareInput& in, const RopeSpec& r, const Tensor& p,
                           const Tensor& valid, const Tensor& rows, const Csa2CaStateView& prev,
                           const Csa2CaStateView& next, const Csa2CompressedTrackBinding& track,
                           const Csa2KvFormat& f, Csa2CompressPrepareOutput& out,
                           const ExecutionView& exec) {
    using namespace sm12x_attn::csa;
    compress(in, r, batch_view(p, valid, rows, nullptr, exec.device_id()), prev, next, track, f,
             out, exec);
}

void csa2_compress_prepare(const Csa2CompressPrepareInput& in, const RopeSpec& r,
                           const RaggedBatchView& b, const Csa2CaStateView& prev,
                           const Csa2CaStateView& next, const Csa2CompressedTrackBinding& track,
                           const Csa2KvFormat& f, Csa2CompressPrepareOutput& out,
                           const ExecutionView& exec) {
    using namespace sm12x_attn::csa;
    compress(in, r, batch_view(b.positions, {}, b.table_rows, &b, exec.device_id()), prev, next,
             track, f, out, exec);
}

void csa2_index_key_prepare(const Tensor& raw, const Tensor& norm, float eps, const RopeSpec& r,
                            const Tensor& pos, const Tensor& rows, const Tensor& count, int ratio,
                            bool readonly, const Csa2CompressedTrackBinding& track,
                            const Csa2KvFormat& f, const ExecutionView& exec) {
    using namespace sm12x_attn::csa;
    int dev = exec.device_id(), n = pos.numel();
    auto kv = pages(track, f, ratio, dev, true);
    auto gn = norm_view(norm, eps, r, 128, dev);
    check(pos, DType::I32, n, dev, "group_positions");
    check(rows, DType::I32, n, dev, "group_table_rows");
    if (count.data) check(count, DType::I32, 1, dev, "group_count");
    check(raw, DType::BF16, 128LL * n, dev, "index_k_raw");
    if (readonly) return;
    key_kernel<<<(n + 3) / 4, 128, 0, cuda_stream_of(exec)>>>(kv, f.index_k_quant, gn, ptr<BF>(raw),
                                                              ptr<int>(pos), ptr<int>(rows),
                                                              ptr<int>(count), ratio, n);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
