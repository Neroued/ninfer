#pragma once
#include "compressor_common.cuh"
#include "shared/sm12x/primitives/mma.cuh"

namespace ninfer::ops::sm12x_attn::csa2 {
constexpr Format mx         = Format::Mxfp4Group32Ue8m0;
constexpr Format fp8        = Format::Fp8Group128Ue8m0;
constexpr Format fp8_static = Format::Fp8Static;
constexpr Format bf         = Format::None;

__host__ __device__ constexpr bool is_fp8_code(Format f) noexcept {
    return f == fp8 || f == fp8_static;
}
__host__ __device__ constexpr bool has_fp8_k_scale(Format f) noexcept { return f == fp8; }

struct Query {
    const BF* raw;
    const void* weights;
    Byte* codes;
    float* coeff;
    bool fp32;
    float scale;
};

template <Format F>
__global__ void query_kernel(Query q, Batch b) {
    int head = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = head / 32;
    if (b.valid && row % b.t >= b.valid[row / b.t]) return;
    auto input = q.raw + size_t(head) * 128 + lane * 4;

    struct alignas(8) Four {
        BF x[4];
    };

    auto v = common::load_vec<Four>(input);
    float x[4], amax = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        x[i] = float(v.x[i]);
        amax = fmaxf(amax, fabsf(x[i]));
    }
    float scale = q.scale;
    if constexpr (F == mx) {
        int e     = mx_exponent(common::warp_max<8>(amax));
        auto* dst = q.codes + size_t(head) * 64;
        reinterpret_cast<unsigned short*>(dst)[lane] =
            fp4_four(x, __uint_as_float(unsigned(254 - e) << 23));
        if (!(lane % 8)) q.codes[size_t(b.n) * 32 * 64 + head * 4 + lane / 8] = e;
    } else {
        auto s      = common::fp8_ue8m0_scale(fmaxf(common::warp_max(amax), 1e-4f));
        unsigned lo = common::fp8_quant_code2(x[0], x[1], s.inverse_scale);
        unsigned hi = common::fp8_quant_code2(x[2], x[3], s.inverse_scale);
        reinterpret_cast<unsigned*>(q.codes)[size_t(head) * 32 + lane] = lo | (hi << 16);
        scale *= common::ue8m0_to_float(s.scale);
    }
    if (!lane) {
        auto w        = q.fp32 ? static_cast<const float*>(q.weights)[head]
                               : float(static_cast<const BF*>(q.weights)[head]);
        q.coeff[head] = w * scale;
    }
}

// One quad supplies two rows of K (A) and one head of Q (B).
// Lanes 0/1 contribute the two K scale pairs and lane 0 the Q scale pair.
__device__ inline void mma_mx(float (&c)[4], uint2 a, uint2 b, uint2 q, unsigned sa, unsigned sb) {
    constexpr unsigned short zero = 0;
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%11}, {%12}, {%11,%11};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(q.x), "r"(q.y), "r"(sa), "h"(zero),
                   "r"(sb));
}

// K is laid out as adjacent 8-slot candidate blocks. Two independently
// gathered blocks form one m16n8 tile; four n8 fragments cover all 32 heads.
template <Format F>
struct Tile {
    static constexpr int bytes = F == mx ? 64 : is_fp8_code(F) ? 128 : 256;
    static constexpr int steps = F == mx ? 2 : 4;
    using Fragment             = std::conditional_t<F == bf, uint4, uint2>;
    Fragment query[4][steps];
    unsigned qscale[4];
    float weights[4][2];

    __device__ static Fragment load(const Byte* data, int z) {
        int quad = threadIdx.x % 4;
        if constexpr (F == mx) {
            const auto* p = reinterpret_cast<const unsigned*>(data) + 8 * z + quad;
            return make_uint2(p[0], p[4]);
        } else {
            return common::load_vec<Fragment>(data + sizeof(Fragment) * (z * 4 + quad));
        }
    }

    template <bool Staged = false>
    __device__ void init(Query q, int row, int n) {
        int lane = threadIdx.x % 32;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            size_t head      = size_t(row) * 32 + h * 8 + lane / 4;
            const Byte* base = F == bf ? reinterpret_cast<const Byte*>(q.raw) : q.codes;
#pragma unroll
            for (int z = 0; z < steps; z++) {
                if constexpr (Staged && is_fp8_code(F)) {
                    const auto* p =
                        reinterpret_cast<const unsigned*>(base + head * bytes) + 8 * z + lane % 4;
                    query[h][z] = make_uint2(p[0], p[4]);
                } else
                    query[h][z] = load(base + head * bytes, z);
            }
            if constexpr (F == mx)
                qscale[h] = common::load_vec<unsigned>(q.codes + size_t(n) * 32 * 64 + head * 4);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int i = row * 32 + h * 8 + (lane % 4) * 2 + j;
                if constexpr (F == bf)
                    weights[h][j] =
                        q.scale * (q.fp32 ? static_cast<const float*>(q.weights)[i]
                                          : float(static_cast<const BF*>(q.weights)[i]));
                else
                    weights[h][j] = q.coeff[i];
            }
        }
    }

    __device__ void score(Pages p, int row, int (&block)[2], int visible, float (&values)[2]) {
        int lane = threadIdx.x % 32;
        const Byte* keys[2];
        unsigned scales[2]{};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int slot = block[i] * 8 + lane / 4;
            if (block[i] < 0 || slot >= visible) {
                keys[i] = nullptr;
                continue;
            }
            auto off = p.offset(row, slot);
            keys[i]  = p.codes + off + bytes * p.slot(slot);
            if constexpr (F == mx)
                scales[i] = common::load_vec<unsigned>(p.scales + off + 4 * p.slot(slot));
            if constexpr (has_fp8_k_scale(F)) scales[i] = p.scales[off + p.slot(slot)];
        }
        float acc[4][4]{};
#pragma unroll
        for (int z = 0; z < steps; z++) {
            auto a = keys[0] ? load(keys[0], z) : Fragment{};
            auto b = keys[1] ? load(keys[1], z) : Fragment{};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto q  = query[j][z];
                auto& c = acc[j];
                if constexpr (F == mx) {
                    unsigned sf = (lane & 1) ? scales[1] : scales[0];
                    mma_mx(c, a, b, q, sf >> (16 * z), qscale[j] >> (16 * z));
                } else if constexpr (is_fp8_code(F)) {
                    common::mma_fp8_e4m3(c[0], c[1], c[2], c[3], a.x, b.x, a.y, b.y, q.x, q.y);
                } else {
                    common::mma_bf16(c[0], c[1], c[2], c[3], a.x, b.x, a.y, b.y, q.x, q.y);
                    common::mma_bf16(c[0], c[1], c[2], c[3], a.z, b.z, a.w, b.w, q.z, q.w);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float x = 0;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                x = fmaf(weights[h][0], fmaxf(0, acc[h][2 * r]), x);
                x = fmaf(weights[h][1], fmaxf(0, acc[h][2 * r + 1]), x);
            }
            x = common::warp_sum<4>(x);
            if constexpr (has_fp8_k_scale(F)) x *= common::ue8m0_to_float(scales[r]);
            values[r] = keys[r] ? x : -CUDART_INF_F;
        }
    }
};
} // namespace ninfer::ops::sm12x_attn::csa2
