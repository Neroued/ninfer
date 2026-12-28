#include "compressor_common.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include <bit>
#include <cmath>

namespace ninfer::ops {
namespace sm12x_attn::csa2 {
namespace {

struct State {
    Byte *kv, *gate;
    const std::uint64_t* offsets;
};

struct Norm {
    const BF* gain;
    const float *gain32, *freq;
    // Uniform-broadcast double-word powers pow[k] = theta^(-2^k / 32) for k = 0..4.
    // Eliminates 32-way constant-bank serialization while keeping full 48-bit FP64-exact phase.
    float pow_hi[5];
    float pow_lo[5];
    float eps, scale;
    bool use_host_freq;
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
    int ca_slots;
    int ca_shift;
    int work_ctas;
    bool maybe_cow;
    bool split_cow;
    bool readonly;
};

struct KeyPrepareArgs {
    Pages pages;
    Norm norm;
    const BF* input;
    const int* pos;
    const int* rows;
    const int* count;
    int n;
    float inv_static_scale;
};

template <int N>
struct alignas(N * 2) Pack {
    BF x[N];
};

struct alignas(16) Values {
    float x[4];
};

__device__ __forceinline__ uint4 load_u4_cs(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ Values load_values_ro(const float* p) {
    const uint4 u = load_u4_cs(reinterpret_cast<const uint4*>(p));
    Values v;
    v.x[0] = __uint_as_float(u.x);
    v.x[1] = __uint_as_float(u.y);
    v.x[2] = __uint_as_float(u.z);
    v.x[3] = __uint_as_float(u.w);
    return v;
}

__device__ __forceinline__ Pack<4> load_bf16x4_ro(const BF* p) {
    uint2 u;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];"
        : "=r"(u.x), "=r"(u.y)
        : "l"(reinterpret_cast<const uint2*>(p)));
    Pack<4> out;
    *reinterpret_cast<uint2*>(out.x) = u;
    return out;
}

__device__ __forceinline__ void dw_mul(float a_hi, float a_lo, float b_hi, float b_lo,
                                       float& c_hi, float& c_lo) {
    const float p = a_hi * b_hi;
    const float e = fmaf(a_hi, b_hi, -p);
    const float t = fmaf(a_hi, b_lo, fmaf(a_lo, b_hi, e));
    c_hi          = p + t;
    c_lo          = (p - c_hi) + t;
}

__device__ __forceinline__ float sum_sq_bf16x8(uint4 u) {
    const auto p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const auto p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const auto p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const auto p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    return fmaf(p0.x, p0.x,
                fmaf(p0.y, p0.y,
                     fmaf(p1.x, p1.x,
                          fmaf(p1.y, p1.y,
                               fmaf(p2.x, p2.x,
                                    fmaf(p2.y, p2.y, fmaf(p3.x, p3.x, p3.y * p3.y)))))));
}

__device__ __forceinline__ void unpack_bf16x8(float (&dst)[8], uint4 u) {
    const auto p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const auto p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const auto p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const auto p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    dst[0]        = p0.x;
    dst[1]        = p0.y;
    dst[2]        = p1.x;
    dst[3]        = p1.y;
    dst[4]        = p2.x;
    dst[5]        = p2.y;
    dst[6]        = p3.x;
    dst[7]        = p3.y;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&src)[8]) {
    uint4 u;
    *reinterpret_cast<__nv_bfloat162*>(&u.x) = __floats2bfloat162_rn(src[0], src[1]);
    *reinterpret_cast<__nv_bfloat162*>(&u.y) = __floats2bfloat162_rn(src[2], src[3]);
    *reinterpret_cast<__nv_bfloat162*>(&u.z) = __floats2bfloat162_rn(src[4], src[5]);
    *reinterpret_cast<__nv_bfloat162*>(&u.w) = __floats2bfloat162_rn(src[6], src[7]);
    return u;
}

// One phase per lane. Uniform-broadcast 5-bit double-word binary exponentiation (0 LDC replays)
// with exact Cody-Waite pi/2 reduction and minimax FMA polynomials (< 0.5 ULP vs FP64 up to 16M).
__device__ __forceinline__ float2 phase(const Norm& norm, int pos, int pair) {
    const float fp = static_cast<float>(pos);
    float p, tail;
    if (norm.use_host_freq) {
        float hi = (pair & 1) ? norm.pow_hi[0] : 1.0F;
        float lo = (pair & 1) ? norm.pow_lo[0] : 0.0F;
#pragma unroll
        for (int k = 1; k < 5; ++k) {
            float nh, nl;
            dw_mul(hi, lo, norm.pow_hi[k], norm.pow_lo[k], nh, nl);
            const bool take = (pair & (1 << k)) != 0;
            hi              = take ? nh : hi;
            lo              = take ? nl : lo;
        }
        p    = fp * hi;
        tail = fmaf(fp, lo, fmaf(fp, hi, -p));
    } else {
        const float freq = norm.freq[pair];
        p                = fp * freq;
        tail             = fmaf(fp, freq, -p);
    }
    const float n = nearbyintf(p * 0x1.45f306p-1f);
    float r       = fmaf(n, -0x1.921fb6p+0f, p);
    r             = fmaf(n, 0x1.777a5cp-25f, r);
    r             = fmaf(n, 0x1.ee59dap-50f, r) + tail;
    const float z = r * r;
    const float sp =
        fmaf(fmaf(fmaf(2.60831598e-6f, z, -1.98165761e-4f), z, 8.33331923e-3f), z, -1.66666672e-1f);
    const float cp = fmaf(fmaf(fmaf(2.44331571e-5f, z, -1.38873165e-3f), z, 4.16666456e-2f), z, -0.5f);
    const float sn = fmaf(r * z, sp, r), cs = fmaf(z, cp, 1.f);
    const int q = int(n);
    float s = (q & 1) ? cs : sn, c = (q & 1) ? sn : cs;
    if (bool(q & 2) != norm.inverse) s = -s;
    if ((q + 1) & 2) c = -c;
    return make_float2(c, s);
}

// Both denominators are positive normal numbers (E4M3 scale or 1 + weight).
__device__ __forceinline__ float reciprocal(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <bool Fp32W>
__device__ __forceinline__ void load_gain8(const Norm& p, int d, float (&g)[8]) {
    if constexpr (Fp32W) {
        const float4 v0 = common::load_vec<float4>(p.gain32 + d);
        const float4 v1 = common::load_vec<float4>(p.gain32 + d + 4);
        g[0]            = v0.x;
        g[1]            = v0.y;
        g[2]            = v0.z;
        g[3]            = v0.w;
        g[4]            = v1.x;
        g[5]            = v1.y;
        g[6]            = v1.z;
        g[7]            = v1.w;
    } else {
        const uint4 u = common::load_vec<uint4>(p.gain + d);
        unpack_bf16x8(g, u);
    }
}

template <bool Fp32W>
__device__ __forceinline__ void load_gain4(const Norm& p, int d, float (&g)[4]) {
    if constexpr (Fp32W) {
        const float4 v = common::load_vec<float4>(p.gain32 + d);
        g[0]           = v.x;
        g[1]           = v.y;
        g[2]           = v.z;
        g[3]           = v.w;
    } else {
        const auto v = common::load_vec<Pack<4>>(p.gain + d);
#pragma unroll
        for (int i = 0; i < 4; ++i) g[i] = float(v.x[i]);
    }
}

// Count completed groups before a segment without host reads or scan scratch.
template <int R>
__device__ __forceinline__ int prefix(const Batch& b, int end, int lane) {
    if (!end) return 0;
    if (!b.cu && !b.valid && (R == 1 || (b.t & 1) == 0)) return end * (b.t / R);
    int n = 0;
    for (int i = lane; i < end; i += 32) {
        int len = b.length(i);
        if constexpr (R == 2)
            if (len) len += b.pos[b.begin(i)] & 1;
        n += len / R;
    }
    return common::warp_sum(n);
}

__device__ __forceinline__ void read_state8(Byte* base, std::uint64_t off, int slot, int d,
                                            Values& v0, Values& v1) {
    if (off == context::kInvalidByteOffset) {
        v0 = Values{};
        v1 = Values{};
        return;
    }
    const float* p = reinterpret_cast<const float*>(base + off) + size_t(slot) * 512 + d;
    v0             = load_values_ro(p);
    v1             = load_values_ro(p + 4);
}

__device__ __forceinline__ void write_state8(Byte* base, std::uint64_t off, int slot, int d,
                                             const Values& v0, const Values& v1) {
    float* p = reinterpret_cast<float*>(base + off) + size_t(slot) * 512 + d;
    common::store_vec(p, v0);
    common::store_vec(p + 4, v1);
}

__device__ __forceinline__ void apply_tail64_rope_x8(const Norm& norm, int pos, int lane,
                                                     float (&v)[8]) {
    const float2 cs = phase(norm, pos, lane);
    const int bp    = (lane >= 24) ? ((lane - 24) * 4) : 0;
    const float c0  = __shfl_sync(0xffffffffu, cs.x, bp + 0);
    const float s0  = __shfl_sync(0xffffffffu, cs.y, bp + 0);
    const float c1  = __shfl_sync(0xffffffffu, cs.x, bp + 1);
    const float s1  = __shfl_sync(0xffffffffu, cs.y, bp + 1);
    const float c2  = __shfl_sync(0xffffffffu, cs.x, bp + 2);
    const float s2  = __shfl_sync(0xffffffffu, cs.y, bp + 2);
    const float c3  = __shfl_sync(0xffffffffu, cs.x, bp + 3);
    const float s3  = __shfl_sync(0xffffffffu, cs.y, bp + 3);
    if (lane >= 24) {
        const float sc = norm.scale;
        const float a0 = v[0], b0 = v[1];
        v[0] = float(BF(fmaf(a0, c0, -b0 * s0) * sc));
        v[1] = float(BF(fmaf(b0, c0, a0 * s0) * sc));
        const float a1 = v[2], b1 = v[3];
        v[2] = float(BF(fmaf(a1, c1, -b1 * s1) * sc));
        v[3] = float(BF(fmaf(b1, c1, a1 * s1) * sc));
        const float a2 = v[4], b2 = v[5];
        v[4] = float(BF(fmaf(a2, c2, -b2 * s2) * sc));
        v[5] = float(BF(fmaf(b2, c2, a2 * s2) * sc));
        const float a3 = v[6], b3 = v[7];
        v[6] = float(BF(fmaf(a3, c3, -b3 * s3) * sc));
        v[7] = float(BF(fmaf(b3, c3, a3 * s3) * sc));
    }
}

template <Format Fmt>
__device__ __forceinline__ void publish_512_half(Byte* code, Byte* scale, int slot, int half,
                                                 int lane, float (&v)[8]) {
    const int d_base = half * 256 + lane * 8;
    const int i      = slot * 512 + d_base;
    if constexpr (Fmt == Format::None) {
        *reinterpret_cast<uint4*>(reinterpret_cast<BF*>(code) + i) = pack_bf16x8(v);
        return;
    }
    float mx = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) mx = fmaxf(mx, fabsf(v[k]));
    if constexpr (Fmt == Format::Fp8Group128Ue8m0) {
        const auto s = common::fp8_ue8m0_scale(fmaxf(common::warp_max<16>(mx), 1e-4F));
        const unsigned w0 = common::fp8_quant_code2(v[0], v[1], s.inverse_scale) |
                            (common::fp8_quant_code2(v[2], v[3], s.inverse_scale) << 16);
        const unsigned w1 = common::fp8_quant_code2(v[4], v[5], s.inverse_scale) |
                            (common::fp8_quant_code2(v[6], v[7], s.inverse_scale) << 16);
        *reinterpret_cast<uint2*>(code + i) = make_uint2(w0, w1);
        const unsigned s0 = __shfl_sync(0xffffffffu, static_cast<unsigned>(s.scale), 0);
        const unsigned s1 = __shfl_sync(0xffffffffu, static_cast<unsigned>(s.scale), 16);
        if (lane == 0) {
            *reinterpret_cast<std::uint16_t*>(scale + slot * 4 + half * 2) =
                static_cast<std::uint16_t>(s0 | (s1 << 8));
        }
    } else { // Fp4Group16E4m3
        const float amax = fmaxf(common::warp_max<2>(mx), 6.0F / 512.0F);
        const auto s     = __nv_cvt_float_to_fp8(amax * (1.0F / 6.0F), __NV_SATFINITE, __NV_E4M3);
        const float scale_value = common::decode_e4m3(s);
        const float recip       = reciprocal(scale_value);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float q0 = __fmul_rn(v[k], recip);
            v[k]           = copysignf(fmaf(fmaf(-q0, scale_value, v[k]), recip, q0), v[k]);
        }
        const unsigned c0 = fp4_pair(v[0], v[1], 1.0F);
        const unsigned c1 = fp4_pair(v[2], v[3], 1.0F);
        const unsigned c2 = fp4_pair(v[4], v[5], 1.0F);
        const unsigned c3 = fp4_pair(v[6], v[7], 1.0F);
        *reinterpret_cast<std::uint32_t*>(code + (i >> 1)) =
            c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        const unsigned sb = __shfl_sync(0xffffffffu, static_cast<unsigned>(s), (lane & 15) * 2);
        if (lane < 16) { scale[slot * 32 + half * 16 + lane] = static_cast<Byte>(sb); }
    }
}

// ============================================================================
// Ratio == 1: 1 warp (32 lanes) per token, 16 features/lane, ZERO __syncthreads(), ZERO SMEM!
// ============================================================================
template <Format Fmt, bool Fp32W, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void compress_r1_kernel(
    const __grid_constant__ Prepare a) {
    const Batch& b = a.batch;
    const int warp = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int q    = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    if (q >= b.n) return;

    // Speculatively issue all 4 streaming/gain loads AT CYCLE 0 in parallel with metadata!
    const auto* kv_ptr =
        reinterpret_cast<const uint4*>(static_cast<const BF*>(a.kv) + size_t(q) * 512);
    const uint4 raw0 = load_u4_cs(kv_ptr + lane);
    const uint4 raw1 = load_u4_cs(kv_ptr + 32 + lane);
    uint4 g0_bf{}, g1_bf{};
    float g0_f[8], g1_f[8];
    if constexpr (Fp32W) {
        load_gain8<true>(a.norm, lane * 8, g0_f);
        load_gain8<true>(a.norm, 256 + lane * 8, g1_f);
    } else {
        g0_bf = __ldg(reinterpret_cast<const uint4*>(a.norm.gain + lane * 8));
        g1_bf = __ldg(reinterpret_cast<const uint4*>(a.norm.gain + 256 + lane * 8));
    }

    const int s     = (b.b == 1) ? 0 : b.segment(q);
    const int start = b.begin(s);
    const int len   = b.length(s);
    if (q == 0) {
        const int count = (b.b == 1) ? len : prefix<1>(b, b.b, lane);
        if (a.count && lane == 0) *a.count = count;
        for (int i = count + lane; i < a.capacity; i += 32) {
            if (a.positions) a.positions[i] = -1;
            if (a.rows) a.rows[i] = -1;
        }
    }
    if (q >= start + len) return;

    const int pos = b.pos[q];
    const int row = b.rows[s];
    const int g   = ((b.b == 1) ? 0 : prefix<1>(b, s, lane)) + (q - start);
    if (lane == 0) {
        if (a.positions) a.positions[g] = pos;
        if (a.rows) a.rows[g] = row;
    }

    float sq        = sum_sq_bf16x8(raw0) + sum_sq_bf16x8(raw1);
    sq              = common::warp_sum<32>(sq);
    const float inv = rsqrtf(fmaf(sq, 1.0F / 512.0F, a.norm.eps));

    const unsigned ju   = static_cast<unsigned>(pos);
    const bool do_pub   = (!a.readonly && a.pages.owned(ju));
    Byte* code          = nullptr;
    Byte* scale         = nullptr;
    int slot            = 0;
    if (do_pub) {
        const size_t off = a.pages.offset(row, ju);
        code             = a.pages.codes + off;
        scale            = a.pages.scales + off;
        slot             = static_cast<int>(a.pages.slot(ju));
    }

    // Half 0 ([0..255])
    float x0[8];
    unpack_bf16x8(x0, raw0);
    if constexpr (Fp32W) {
#pragma unroll
        for (int k = 0; k < 8; ++k) x0[k] = float(BF(x0[k] * inv * g0_f[k]));
    } else {
        float g0[8];
        unpack_bf16x8(g0, g0_bf);
#pragma unroll
        for (int k = 0; k < 8; ++k) x0[k] = float(BF(x0[k] * inv * g0[k]));
    }
    if (a.latent) {
        reinterpret_cast<uint4*>(a.latent + size_t(g) * 512)[lane] = pack_bf16x8(x0);
    }
    unsigned fp8_s0_u = 0U;
    if (do_pub) {
        if constexpr (Fmt == Format::Fp8Group128Ue8m0) {
            float mx0 = 0.0F;
#pragma unroll
            for (int k = 0; k < 8; ++k) mx0 = fmaxf(mx0, fabsf(x0[k]));
            const auto s0      = common::fp8_ue8m0_scale(fmaxf(common::warp_max<16>(mx0), 1e-4F));
            fp8_s0_u           = static_cast<unsigned>(s0.scale);
            const unsigned w00 = common::fp8_quant_code2(x0[0], x0[1], s0.inverse_scale) |
                                 (common::fp8_quant_code2(x0[2], x0[3], s0.inverse_scale) << 16);
            const unsigned w01 = common::fp8_quant_code2(x0[4], x0[5], s0.inverse_scale) |
                                 (common::fp8_quant_code2(x0[6], x0[7], s0.inverse_scale) << 16);
            *reinterpret_cast<uint2*>(code + slot * 512 + lane * 8) = make_uint2(w00, w01);
        } else if constexpr (Fmt != Format::Fp8PerTokenFp32) {
            publish_512_half<Fmt>(code, scale, slot, 0, lane, x0);
        }
    }

    // Half 1 ([256..511]) + tail-64 RoPE + packed scale store!
    float x1[8];
    unpack_bf16x8(x1, raw1);
    if constexpr (Fp32W) {
#pragma unroll
        for (int k = 0; k < 8; ++k) x1[k] = float(BF(x1[k] * inv * g1_f[k]));
    } else {
        float g1[8];
        unpack_bf16x8(g1, g1_bf);
#pragma unroll
        for (int k = 0; k < 8; ++k) x1[k] = float(BF(x1[k] * inv * g1[k]));
    }
    if (a.latent) {
        reinterpret_cast<uint4*>(a.latent + size_t(g) * 512)[32 + lane] = pack_bf16x8(x1);
    }
    if (do_pub) {
        apply_tail64_rope_x8(a.norm, pos, lane, x1);
        if constexpr (Fmt == Format::Fp8PerTokenFp32) {
            float mx = 0.0F;
#pragma unroll
            for (int k = 0; k < 8; ++k) mx = fmaxf(mx, fmaxf(fabsf(x0[k]), fabsf(x1[k])));
            const float amax  = fmaxf(common::warp_max<32>(mx), 1e-4F);
            const float sc    = amax * (1.0F / 448.0F);
            const float inv_s = 1.0F / sc;
            const unsigned w00 = common::fp8_quant_code2(x0[0], x0[1], inv_s) |
                                 (common::fp8_quant_code2(x0[2], x0[3], inv_s) << 16);
            const unsigned w01 = common::fp8_quant_code2(x0[4], x0[5], inv_s) |
                                 (common::fp8_quant_code2(x0[6], x0[7], inv_s) << 16);
            const unsigned w10 = common::fp8_quant_code2(x1[0], x1[1], inv_s) |
                                 (common::fp8_quant_code2(x1[2], x1[3], inv_s) << 16);
            const unsigned w11 = common::fp8_quant_code2(x1[4], x1[5], inv_s) |
                                 (common::fp8_quant_code2(x1[6], x1[7], inv_s) << 16);
            *reinterpret_cast<uint2*>(code + slot * 512 + lane * 8)       = make_uint2(w00, w01);
            *reinterpret_cast<uint2*>(code + slot * 512 + 256 + lane * 8) = make_uint2(w10, w11);
            if (lane == 0) { reinterpret_cast<float*>(scale)[slot] = sc; }
        } else if constexpr (Fmt == Format::Fp8Group128Ue8m0) {
            float mx1 = 0.0F;
#pragma unroll
            for (int k = 0; k < 8; ++k) mx1 = fmaxf(mx1, fabsf(x1[k]));
            const auto s1      = common::fp8_ue8m0_scale(fmaxf(common::warp_max<16>(mx1), 1e-4F));
            const unsigned w10 = common::fp8_quant_code2(x1[0], x1[1], s1.inverse_scale) |
                                 (common::fp8_quant_code2(x1[2], x1[3], s1.inverse_scale) << 16);
            const unsigned w11 = common::fp8_quant_code2(x1[4], x1[5], s1.inverse_scale) |
                                 (common::fp8_quant_code2(x1[6], x1[7], s1.inverse_scale) << 16);
            *reinterpret_cast<uint2*>(code + slot * 512 + 256 + lane * 8) = make_uint2(w10, w11);
            const unsigned b0 = __shfl_sync(0xffffffffu, fp8_s0_u, 0);
            const unsigned b1 = __shfl_sync(0xffffffffu, fp8_s0_u, 16);
            const unsigned b2 = __shfl_sync(0xffffffffu, static_cast<unsigned>(s1.scale), 0);
            const unsigned b3 = __shfl_sync(0xffffffffu, static_cast<unsigned>(s1.scale), 16);
            if (lane == 0) {
                *reinterpret_cast<std::uint32_t*>(scale + slot * 4) =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        } else {
            publish_512_half<Fmt>(code, scale, slot, 1, lane, x1);
        }
    }
}

// ============================================================================
// Ratio == 2: 64 threads (2 warps, 8 floats/thread) + dedicated parallel CoW CTAs +
// zero-wasted-CTA single-seq ragged mode + overlapped streaming loads!
// ============================================================================
template <Format Fmt, bool Fp32W, bool SingleSeqRagged>
__global__ __launch_bounds__(64) void compress_r2_kernel(const __grid_constant__ Prepare a) {
    const Batch& b    = a.batch;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int d       = tid * 8;
    const int mask    = a.ca_slots - 1;
    const auto* raw   = static_cast<const float*>(a.kv);
    const int bid     = static_cast<int>(blockIdx.x);

    // Dedicated parallel CoW CTAs: 1 CTA per (seq, slot), eliminates CTA-0 copy straggler!
    if (bid >= a.work_ctas) {
        const int co   = bid - a.work_ctas;
        const int s    = co >> a.ca_shift;
        const int slot = co & mask;
        if (s >= b.b) return;
        const auto dst = a.after.offsets[s];
        if (dst == context::kInvalidByteOffset) return;
        const auto src     = a.before.offsets[s];
        const bool kv_same = (src != context::kInvalidByteOffset) &&
                             (a.before.kv + src == a.after.kv + dst);
        const bool gate_same = (src != context::kInvalidByteOffset) &&
                               (a.before.gate + src == a.after.gate + dst);
        if (kv_same && gate_same) return;

        const int start = b.begin(s);
        const int len   = b.length(s);
        if (b.cu) {
            int skip_slot = -1;
            if (len > 0) {
                const int last_pos = b.pos[start + len - 1];
                if (last_pos >= 0 && (last_pos & 1) == 0) { skip_slot = (last_pos >> 1) & mask; }
            }
            if (slot == skip_slot) {
                const size_t last = size_t(start + len - 1) * 512 + d;
                Values kv0{}, kv1{}, gt0{}, gt1{};
                if (!kv_same) {
                    kv0 = load_values_ro(raw + last);
                    kv1 = load_values_ro(raw + last + 4);
                }
                if (!gate_same) {
                    gt0 = load_values_ro(a.gate + last);
                    gt1 = load_values_ro(a.gate + last + 4);
                }
                if (!kv_same) write_state8(a.after.kv, dst, slot, d, kv0, kv1);
                if (!gate_same) write_state8(a.after.gate, dst, slot, d, gt0, gt1);
                return;
            }
        } else {
            // Batched: skip any slot written by an in-step even token (len <= 2*(ca_slots-1)).
            for (int t = 0; t < len; ++t) {
                const int p = b.pos[start + t];
                if (p >= 0 && (p & 1) == 0 && ((p >> 1) & mask) == slot) return;
            }
        }
        Values kv0{}, kv1{}, gt0{}, gt1{};
        if (!kv_same) read_state8(a.before.kv, src, slot, d, kv0, kv1);
        if (!gate_same) read_state8(a.before.gate, src, slot, d, gt0, gt1);
        if (!kv_same) write_state8(a.after.kv, dst, slot, d, kv0, kv1);
        if (!gate_same) write_state8(a.after.gate, dst, slot, d, gt0, gt1);
        return;
    }

    int q, s, start, len;
    bool is_seg_first;
    if constexpr (SingleSeqRagged) {
        s             = 0;
        start         = 0;
        len           = b.n;
        const int p0  = b.pos[0];
        q             = bid * 2 + (1 - (p0 & 1));
        is_seg_first  = (bid == 0);
        if (bid == 0) {
            const int count = (len + (p0 & 1)) / 2;
            if (a.count && tid == 0) *a.count = count;
            for (int i = count + tid; i < a.capacity; i += 64) {
                if (a.positions) a.positions[i] = -1;
                if (a.rows) a.rows[i] = -1;
            }
        }
    } else {
        q            = bid;
        s            = (b.b == 1) ? 0 : b.segment(q);
        start        = b.begin(s);
        len          = b.length(s);
        is_seg_first = (q == start);
        if (q == 0) {
            const int count =
                (b.b == 1) ? (len + (len ? (b.pos[start] & 1) : 0)) / 2 : prefix<2>(b, b.b, lane);
            if (a.count && tid == 0) *a.count = count;
            for (int i = count + tid; i < a.capacity; i += 64) {
                if (a.positions) a.positions[i] = -1;
                if (a.rows) a.rows[i] = -1;
            }
        }
    }

    // Handle Ragged alias trailing-even write cleanly before checking q >= start + len!
    Values left0{}, left1{}, score0{}, score1{};
    bool loaded_before = false;

    if (is_seg_first && len > 0) {
        const int p_first = b.pos[start];
        if (p_first & 1) {
            const auto src     = a.before.offsets[s];
            const int pre_slot = (p_first >> 1) & mask;
            read_state8(a.before.kv, src, pre_slot, d, left0, left1);
            read_state8(a.before.gate, src, pre_slot, d, score0, score1);
            loaded_before = true;
        }
        if (b.cu && !a.readonly) {
            const int last_pos = b.pos[start + len - 1];
            if (last_pos >= 0 && (last_pos & 1) == 0) {
                const auto dst = a.after.offsets[s];
                if (dst != context::kInvalidByteOffset) {
                    const auto src     = a.before.offsets[s];
                    const bool kv_same = !a.maybe_cow ||
                                         (src != context::kInvalidByteOffset &&
                                          a.before.kv + src == a.after.kv + dst);
                    const bool gate_same = !a.maybe_cow ||
                                           (src != context::kInvalidByteOffset &&
                                            a.before.gate + src == a.after.gate + dst);
                    if (kv_same || gate_same) {
                        const int skip_slot = (last_pos >> 1) & mask;
                        const size_t last   = size_t(start + len - 1) * 512 + d;
                        Values tk0{}, tk1{}, tg0{}, tg1{};
                        if (kv_same) {
                            tk0 = load_values_ro(raw + last);
                            tk1 = load_values_ro(raw + last + 4);
                        }
                        if (gate_same) {
                            tg0 = load_values_ro(a.gate + last);
                            tg1 = load_values_ro(a.gate + last + 4);
                        }
                        if (kv_same) write_state8(a.after.kv, dst, skip_slot, d, tk0, tk1);
                        if (gate_same) write_state8(a.after.gate, dst, skip_slot, d, tg0, tg1);
                    }
                }
            }
        }
    }

    // Inline Batched CoW when B >= 16 (avoids launching B * ca_slots useless CTAs on alias!).
    if constexpr (!SingleSeqRagged) {
        if (is_seg_first && !b.cu && a.maybe_cow && !a.split_cow && !a.readonly) {
            const auto dst = a.after.offsets[s];
            if (dst != context::kInvalidByteOffset) {
                const auto src     = a.before.offsets[s];
                const bool kv_same = (src != context::kInvalidByteOffset) &&
                                     (a.before.kv + src == a.after.kv + dst);
                const bool gate_same = (src != context::kInvalidByteOffset) &&
                                       (a.before.gate + src == a.after.gate + dst);
                if (!kv_same || !gate_same) {
                    std::uint64_t written = 0;
                    for (int t = 0; t < len; ++t) {
                        const int p = b.pos[start + t];
                        if (p >= 0 && (p & 1) == 0) written |= (1ULL << ((p >> 1) & mask));
                    }
                    for (int sl = 0; sl < a.ca_slots; ++sl) {
                        if (a.ca_slots <= 64 && ((written >> sl) & 1ULL)) continue;
                        if (a.ca_slots > 64) {
                            bool touched = false;
                            for (int t = 0; t < len; ++t) {
                                const int p = b.pos[start + t];
                                if (p >= 0 && (p & 1) == 0 && ((p >> 1) & mask) == sl) {
                                    touched = true;
                                    break;
                                }
                            }
                            if (touched) continue;
                        }
                        Values ck0{}, ck1{}, cg0{}, cg1{};
                        if (!kv_same) read_state8(a.before.kv, src, sl, d, ck0, ck1);
                        if (!gate_same) read_state8(a.before.gate, src, sl, d, cg0, cg1);
                        if (!kv_same) write_state8(a.after.kv, dst, sl, d, ck0, ck1);
                        if (!gate_same) write_state8(a.after.gate, dst, sl, d, cg0, cg1);
                    }
                }
            }
        }
    }

    if (q >= start + len) return;

    const int pos = b.pos[q];
    if (!(pos & 1)) {
        if (!b.cu && !a.readonly && pos >= 0) {
            const auto dst = a.after.offsets[s];
            if (dst != context::kInvalidByteOffset) {
                const int slot  = (pos >> 1) & mask;
                const size_t i  = size_t(q) * 512 + d;
                const Values k0 = load_values_ro(raw + i);
                const Values k1 = load_values_ro(raw + i + 4);
                const Values g0 = load_values_ro(a.gate + i);
                const Values g1 = load_values_ro(a.gate + i + 4);
                write_state8(a.after.kv, dst, slot, d, k0, k1);
                write_state8(a.after.gate, dst, slot, d, g0, g1);
            }
        }
        return;
    }

    // Issue all remaining raw/gate loads + gain loads IN PARALLEL!
    const size_t i = size_t(q) * 512 + d;
    if (!loaded_before) {
        left0  = load_values_ro(raw + i - 512);
        left1  = load_values_ro(raw + i - 508);
        score0 = load_values_ro(a.gate + i - 512);
        score1 = load_values_ro(a.gate + i - 508);
    }
    const Values right0 = load_values_ro(raw + i);
    const Values right1 = load_values_ro(raw + i + 4);
    const Values gate0  = load_values_ro(a.gate + i);
    const Values gate1  = load_values_ro(a.gate + i + 4);

    float gn[8];
    load_gain8<Fp32W>(a.norm, d, gn);

    // Overlap prefix<2> metadata computation with DRAM RTT of raw/gate!
    const int j   = pos >> 1;
    const int row = b.rows[s];
    const int g =
        SingleSeqRagged ? bid : (((b.b == 1) ? 0 : prefix<2>(b, s, lane)) + (j - (b.pos[start] >> 1)));
    if (tid == 0) {
        if (a.positions) a.positions[g] = j * 2;
        if (a.rows) a.rows[g] = row;
    }

    float x[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float delta = gate0.x[k] - score0.x[k];
        const float w     = __expf(-fabsf(delta));
        const float hi    = delta >= 0.0F ? right0.x[k] : left0.x[k];
        const float lo    = delta >= 0.0F ? left0.x[k] : right0.x[k];
        const float num   = fmaf(w, lo, hi);
        const float den   = 1.0F + w;
        const float inv   = reciprocal(den);
        const float q0    = __fmul_rn(num, inv);
        x[k]              = float(BF(fmaf(fmaf(-q0, den, num), inv, q0)));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float delta = gate1.x[k] - score1.x[k];
        const float w     = __expf(-fabsf(delta));
        const float hi    = delta >= 0.0F ? right1.x[k] : left1.x[k];
        const float lo    = delta >= 0.0F ? left1.x[k] : right1.x[k];
        const float num   = fmaf(w, lo, hi);
        const float den   = 1.0F + w;
        const float inv   = reciprocal(den);
        const float q0    = __fmul_rn(num, inv);
        x[k + 4]          = float(BF(fmaf(fmaf(-q0, den, num), inv, q0)));
    }

    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq = fmaf(x[k], x[k], sq);
    sq = common::warp_sum<32>(sq);
    __shared__ float sums[2];
    if (lane == 0) sums[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf(fmaf(sums[0] + sums[1], 1.0F / 512.0F, a.norm.eps));
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = float(BF(x[k] * inv * gn[k]));

    if (a.latent) {
        *reinterpret_cast<uint4*>(a.latent + size_t(g) * 512 + d) = pack_bf16x8(x);
    }

    const unsigned ju = static_cast<unsigned>(j);
    if (!a.readonly && a.pages.owned(ju)) {
        const size_t off = a.pages.offset(row, ju);
        Byte* code       = a.pages.codes + off;
        Byte* scale      = a.pages.scales + off;
        const int slot   = static_cast<int>(a.pages.slot(ju));
        if (warp == 1) { apply_tail64_rope_x8(a.norm, j * 2, lane, x); }
        if constexpr (Fmt == Format::Fp8PerTokenFp32) {
            float mx = 0.0F;
#pragma unroll
            for (int k = 0; k < 8; ++k) mx = fmaxf(mx, fabsf(x[k]));
            mx = common::warp_max<32>(mx);
            if (lane == 0) sums[warp] = mx;
            __syncthreads();
            const float amax  = fmaxf(fmaxf(sums[0], sums[1]), 1e-4F);
            const float sc    = amax * (1.0F / 448.0F);
            const float inv_s = 1.0F / sc;
            const unsigned w0 = common::fp8_quant_code2(x[0], x[1], inv_s) |
                                (common::fp8_quant_code2(x[2], x[3], inv_s) << 16);
            const unsigned w1 = common::fp8_quant_code2(x[4], x[5], inv_s) |
                                (common::fp8_quant_code2(x[6], x[7], inv_s) << 16);
            *reinterpret_cast<uint2*>(code + slot * 512 + d) = make_uint2(w0, w1);
            if (tid == 0) { reinterpret_cast<float*>(scale)[slot] = sc; }
        } else {
            publish_512_half<Fmt>(code, scale, slot, warp, lane, x);
        }
    }
}

// ============================================================================
// Index Key Prepare: D = 128, 1 warp (32 lanes) per key, 4 features/lane,
// specialized <Fmt, Fp32W, Ratio1, Cp1, CpPow2, WarpsPerBlock>, packed MXFP4 scale store!
// ============================================================================
template <Format Fmt, bool Fp32W, bool Ratio1, bool Cp1, bool CpPow2, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void key_kernel(
    const __grid_constant__ KeyPrepareArgs a) {
    const int warp = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int g    = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    if (g >= a.n) return;

    const int d = lane * 4;
    // Gain is tiny (256 B, L1/L2 hot): issue immediately for all warps.
    // For cp == 1, also speculatively load input at Cycle 0; for cp > 1, filter by ownership
    // before touching input, then overlap input + rows + count in a single RTT!
    float gn[4];
    load_gain4<Fp32W>(a.norm, d, gn);
    Pack<4> raw_spec{};
    if constexpr (Cp1) { raw_spec = load_bf16x4_ro(a.input + size_t(g) * 128 + d); }

    const int p = __ldg(a.pos + g);
    if (p < 0) return;
    const unsigned j = Ratio1 ? static_cast<unsigned>(p) : static_cast<unsigned>(p >> 1);
    if constexpr (!Cp1) {
        if (!a.pages.owned_fast<false, CpPow2>(j)) return;
        raw_spec = load_bf16x4_ro(a.input + size_t(g) * 128 + d);
    }
    const int row = __ldg(a.rows + g);
    if (a.count && g >= __ldg(a.count)) return;

    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = float(raw_spec.x[i]);

    float sq = fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], x[3] * x[3])));
    sq       = common::warp_sum<32>(sq);
    const float inv = rsqrtf(fmaf(sq, 1.0F / 128.0F, a.norm.eps));
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = float(BF(x[i] * inv * gn[i]));

    // Tail-64 Interleaved RoPE: all 32 lanes compute 1 pair in parallel, lanes 16..31 hold [64..127]!
    const float2 cs = phase(a.norm, p, lane);
    const int bp    = (lane >= 16) ? ((lane - 16) * 2) : 0;
    const float c0  = __shfl_sync(0xffffffffu, cs.x, bp);
    const float s0  = __shfl_sync(0xffffffffu, cs.y, bp);
    const float c1  = __shfl_sync(0xffffffffu, cs.x, bp + 1);
    const float s1  = __shfl_sync(0xffffffffu, cs.y, bp + 1);
    if (lane >= 16) {
        const float sc = a.norm.scale;
        const float a0 = x[0], b0 = x[1];
        x[0] = float(BF(fmaf(a0, c0, -b0 * s0) * sc));
        x[1] = float(BF(fmaf(b0, c0, a0 * s0) * sc));
        const float a1 = x[2], b1 = x[3];
        x[2] = float(BF(fmaf(a1, c1, -b1 * s1) * sc));
        x[3] = float(BF(fmaf(b1, c1, a1 * s1) * sc));
    }

    const size_t off = a.pages.offset_fast<Cp1, CpPow2>(row, j);
    Byte* code       = a.pages.codes + off;
    Byte* scale      = a.pages.scales + off;
    const int slot   = static_cast<int>(a.pages.slot(j));
    const int idx    = slot * 128 + d;

    if constexpr (Fmt == Format::None) {
        Pack<4> out;
#pragma unroll
        for (int k = 0; k < 4; ++k) out.x[k] = BF(x[k]);
        common::store_vec(reinterpret_cast<BF*>(code) + idx, out);
    } else if constexpr (Fmt == Format::Fp8Static) {
        const unsigned w = common::fp8_quant_code2(x[0], x[1], a.inv_static_scale) |
                           (common::fp8_quant_code2(x[2], x[3], a.inv_static_scale) << 16);
        *reinterpret_cast<std::uint32_t*>(code + idx) = w;
    } else if constexpr (Fmt == Format::Fp8Group128Ue8m0) {
        float mx = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        const auto s = common::fp8_ue8m0_scale(fmaxf(common::warp_max<32>(mx), 1e-4F));
        const unsigned w = common::fp8_quant_code2(x[0], x[1], s.inverse_scale) |
                           (common::fp8_quant_code2(x[2], x[3], s.inverse_scale) << 16);
        *reinterpret_cast<std::uint32_t*>(code + idx) = w;
        if (lane == 0) scale[slot] = s.scale;
    } else { // Fp4Group32Ue8m0 (MXFP4)
        float mx = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        const int e = mx_exponent(common::warp_max<8>(mx));
        const float q_inv = __uint_as_float(unsigned(254 - e) << 23);
        const std::uint16_t packed =
            static_cast<std::uint16_t>(fp4_pair(x[0], x[1], q_inv) |
                                       (fp4_pair(x[2], x[3], q_inv) << 8));
        *reinterpret_cast<std::uint16_t*>(code + (idx >> 1)) = packed;
        // Pack all 4 scale bytes into 1 single uint32_t store on lane 0!
        const unsigned e0 = __shfl_sync(0xffffffffu, static_cast<unsigned>(e), 0);
        const unsigned e1 = __shfl_sync(0xffffffffu, static_cast<unsigned>(e), 8);
        const unsigned e2 = __shfl_sync(0xffffffffu, static_cast<unsigned>(e), 16);
        const unsigned e3 = __shfl_sync(0xffffffffu, static_cast<unsigned>(e), 24);
        if (lane == 0) {
            *reinterpret_cast<std::uint32_t*>(scale + slot * 4) =
                e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }
}

Norm norm_view(const Tensor& gain, float eps, const RopeSpec& r, int dim, int dev) {
    common::validate_csa2_rope_spec(r, dim, "csa2");
    require(r.rotary_dim == 64 && r.rotary_offset == dim - 64 &&
                r.layout == RopeLayout::Interleaved,
            "csa2: expected adjacent tail-64 RoPE");
    common::check_positive_finite(eps, "epsilon", "csa2");
    const bool fp = gain.dtype == DType::FP32;
    check(gain, fp ? DType::FP32 : DType::BF16, dim, dev, "norm");
    if (r.inv_freq) check(*r.inv_freq, DType::FP32, 32, dev, "inv_freq");
    Norm n{};
    n.gain          = fp ? nullptr : ptr<BF>(gain);
    n.gain32        = fp ? ptr<float>(gain) : nullptr;
    n.freq          = r.inv_freq ? ptr<float>(*r.inv_freq) : nullptr;
    n.eps           = eps;
    n.scale         = r.attention_scale;
    n.use_host_freq = (r.inv_freq == nullptr);
    n.inverse       = r.inverse;
    if (n.use_host_freq) {
        const double log_theta = std::log(static_cast<double>(r.theta));
        for (int k = 0; k < 5; ++k) {
            const double pw = std::exp(-log_theta * (static_cast<double>(1 << k) / 32.0));
            const float hi  = static_cast<float>(pw);
            n.pow_hi[k]     = hi;
            n.pow_lo[k]     = static_cast<float>(pw - static_cast<double>(hi));
        }
    }
    return n;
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
    int ca_slots = 0, ca_shift = 0;
    if (ratio == 2) {
        check(in.wgate_raw, DType::FP32, 512LL * b.n, dev, "wgate_raw");
        before = state_view(prev, b.b, true, dev);
        after  = state_view(next, b.b, false, dev);
        require(prev.ca_slots == next.ca_slots, "csa2: before_ca/after_ca ca_slots mismatch");
        ca_slots = prev.ca_slots;
        ca_shift = static_cast<int>(std::countr_zero(static_cast<unsigned>(ca_slots)));
        if (!b.cu) {
            common::validate_csa2_ca_batched_tokens(b.t, ratio, ca_slots, "csa2_compress_prepare");
        }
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
    const Norm norm = norm_view(in.latent_norm, in.norm_epsilon, r, 512, dev);
    if (in.is_kv_readonly_replay && !out.unrotated_latent.data && !out.group_positions.data &&
        !out.group_table_rows.data && !out.group_count.data) {
        return;
    }

    const bool maybe_cow = (ratio == 2) && ((before.kv != after.kv) || (before.gate != after.gate) ||
                                            (before.offsets != after.offsets));
    const bool split_cow = maybe_cow && (b.cu != nullptr || b.b < 16);
    const bool single_seq_ragged = (ratio == 2 && b.cu != nullptr && b.b == 1);
    const int work_ctas          = single_seq_ragged ? ((b.n + 1) / 2) : b.n;

    Prepare a{b,
              kv,
              norm,
              before,
              after,
              in.wkv_raw.data,
              ptr<float>(in.wgate_raw),
              ptr<BF>(out.unrotated_latent),
              ptr<int>(out.group_positions),
              ptr<int>(out.group_table_rows),
              ptr<int>(out.group_count),
              cap,
              ca_slots,
              ca_shift,
              work_ctas,
              maybe_cow,
              split_cow,
              in.is_kv_readonly_replay};

    auto stream       = cuda_stream_of(exec);
    const bool fp32_w = (in.latent_norm.dtype == DType::FP32);

    auto launch_fmt = [&]<Format Fmt, bool FW>() {
        if (ratio == 1) {
            if (b.n <= 512) {
                compress_r1_kernel<Fmt, FW, 1><<<static_cast<unsigned>(b.n), 32, 0, stream>>>(a);
            } else {
                compress_r1_kernel<Fmt, FW, 4>
                    <<<static_cast<unsigned>((b.n + 3) / 4), 128, 0, stream>>>(a);
            }
        } else {
            const int cow_ctas = (!in.is_kv_readonly_replay && split_cow) ? (b.b * ca_slots) : 0;
            const unsigned grid = static_cast<unsigned>(work_ctas + cow_ctas);
            if (single_seq_ragged) {
                compress_r2_kernel<Fmt, FW, true><<<grid, 64, 0, stream>>>(a);
            } else {
                compress_r2_kernel<Fmt, FW, false><<<grid, 64, 0, stream>>>(a);
            }
        }
    };

    switch (f.compressed_kv_quant) {
    case Format::None:
        if (fp32_w) launch_fmt.template operator()<Format::None, true>();
        else launch_fmt.template operator()<Format::None, false>();
        break;
    case Format::Fp8PerTokenFp32:
        if (fp32_w) launch_fmt.template operator()<Format::Fp8PerTokenFp32, true>();
        else launch_fmt.template operator()<Format::Fp8PerTokenFp32, false>();
        break;
    case Format::Fp8Group128Ue8m0:
        if (fp32_w) launch_fmt.template operator()<Format::Fp8Group128Ue8m0, true>();
        else launch_fmt.template operator()<Format::Fp8Group128Ue8m0, false>();
        break;
    case Format::Nvfp4Group16Ue4m3:
        if (fp32_w) launch_fmt.template operator()<Format::Nvfp4Group16Ue4m3, true>();
        else launch_fmt.template operator()<Format::Nvfp4Group16Ue4m3, false>();
        break;
    default:
        throw std::invalid_argument("csa2: unsupported compressed_kv_quant");
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace sm12x_attn::csa2

void csa2_compress_prepare(const Csa2CompressPrepareInput& in, const RopeSpec& r, const Tensor& p,
                           const Tensor& valid, const Tensor& rows, const Csa2CaStateView& prev,
                           const Csa2CaStateView& next, const Csa2CompressedTrackBinding& track,
                           const Csa2KvFormat& f, Csa2CompressPrepareOutput& out,
                           const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    compress(in, r, batch_view(p, valid, rows, nullptr, exec.device_id()), prev, next, track, f,
             out, exec);
}

void csa2_compress_prepare(const Csa2CompressPrepareInput& in, const RopeSpec& r,
                           const RaggedBatchView& b, const Csa2CaStateView& prev,
                           const Csa2CaStateView& next, const Csa2CompressedTrackBinding& track,
                           const Csa2KvFormat& f, Csa2CompressPrepareOutput& out,
                           const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    compress(in, r, batch_view(b.positions, {}, b.table_rows, &b, exec.device_id()), prev, next,
             track, f, out, exec);
}

void csa2_index_key_prepare(const Tensor& raw, const Tensor& norm, float eps, const RopeSpec& r,
                            const Tensor& pos, const Tensor& rows, const Tensor& count, int ratio,
                            bool readonly, const Csa2CompressedTrackBinding& track,
                            const Csa2KvFormat& f, const ExecutionView& exec,
                            float index_k_static_scale) {
    using namespace sm12x_attn::csa2;
    const int dev = exec.device_id(), n = pos.numel();
    if (f.index_k_quant == Format::Fp8Static) {
        common::check_positive_finite(index_k_static_scale, "index_k_static_scale",
                                      "csa2_index_key_prepare");
    }
    auto kv = pages(track, f, ratio, dev, true);
    auto gn = norm_view(norm, eps, r, 128, dev);
    check(pos, DType::I32, n, dev, "group_positions");
    check(rows, DType::I32, n, dev, "group_table_rows");
    if (count.data) check(count, DType::I32, 1, dev, "group_count");
    check(raw, DType::BF16, 128LL * n, dev, "index_k_raw");
    if (readonly || n <= 0) return;

    const KeyPrepareArgs args{kv,
                              gn,
                              ptr<BF>(raw),
                              ptr<int>(pos),
                              ptr<int>(rows),
                              ptr<int>(count),
                              n,
                              1.0F / index_k_static_scale};
    auto stream       = cuda_stream_of(exec);
    const bool fp32_w = (norm.dtype == DType::FP32);
    const bool r1     = (ratio == 1);
    const bool cp1    = (kv.cp == 1u);
    const bool cpp2   = (kv.cp_is_pow2 != 0u);

    auto launch_key = [&]<Format Fmt, bool FW, bool R1, bool C1, bool CP2>() {
        if (n <= 1024) {
            key_kernel<Fmt, FW, R1, C1, CP2, 2>
                <<<static_cast<unsigned>((n + 1) / 2), 64, 0, stream>>>(args);
        } else {
            key_kernel<Fmt, FW, R1, C1, CP2, 4>
                <<<static_cast<unsigned>((n + 3) / 4), 128, 0, stream>>>(args);
        }
    };
    auto dispatch_cp = [&]<Format Fmt, bool FW, bool R1>() {
        if (cp1) launch_key.template operator()<Fmt, FW, R1, true, true>();
        else if (cpp2) launch_key.template operator()<Fmt, FW, R1, false, true>();
        else launch_key.template operator()<Fmt, FW, R1, false, false>();
    };
    auto dispatch_r = [&]<Format Fmt, bool FW>() {
        if (r1) dispatch_cp.template operator()<Fmt, FW, true>();
        else dispatch_cp.template operator()<Fmt, FW, false>();
    };

    switch (f.index_k_quant) {
    case Format::None:
        if (fp32_w) dispatch_r.template operator()<Format::None, true>();
        else dispatch_r.template operator()<Format::None, false>();
        break;
    case Format::Fp8Static:
        if (fp32_w) dispatch_r.template operator()<Format::Fp8Static, true>();
        else dispatch_r.template operator()<Format::Fp8Static, false>();
        break;
    case Format::Fp8Group128Ue8m0:
        if (fp32_w) dispatch_r.template operator()<Format::Fp8Group128Ue8m0, true>();
        else dispatch_r.template operator()<Format::Fp8Group128Ue8m0, false>();
        break;
    case Format::Mxfp4Group32Ue8m0:
        if (fp32_w) dispatch_r.template operator()<Format::Mxfp4Group32Ue8m0, true>();
        else dispatch_r.template operator()<Format::Mxfp4Group32Ue8m0, false>();
        break;
    default:
        throw std::invalid_argument("csa2: unsupported index_k_quant");
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
