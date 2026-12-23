#pragma once
#include <cooperative_groups.h>
#include "cluster_sync.cuh"
#include "coefficients.cuh"
#include "residual.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "projection_math.cuh"

namespace ninfer::ops::sm12x::residual::mhc {
template <int D, int Tokens, int Cluster, int BK, int Stages, bool Expand = false>
struct ClusterPreTile {
    static constexpr int kThreads = 512;
    static constexpr int kTokens  = Tokens;
    static constexpr int kSharedBytes =
        (Expand ? 1 : 4) * Tokens * (D / Cluster) * 2 +
        (Stages == 0 ? 8 * Tokens * 32 * sizeof(float) : Stages * kRows * BK * 2);
};

// A cluster owns complete token columns and partitions their hidden dimension.
// Each CTA retains its rounded residual words until collapse, so the complete
// pre/post-pre needs neither a residual reread nor global projection/norm scratch.
template <int D, class Gamma, Form F, int Tokens, int Cluster, int BK, int Stages, bool Tap,
          bool Extended, bool HasAux>
__global__ __launch_bounds__(512, 2) void __cluster_dims__(Cluster, 1, 1)
    pre_cluster_kernel(Operands o, std::int64_t tile_offset) {
    constexpr bool EarlyGamma = F == Form::Pre && !std::is_same_v<Gamma, float>;
    constexpr bool Expand     = F == Form::ExpandPre;
    constexpr int H           = D / Cluster;
    constexpr int Threads     = ClusterPreTile<D, Tokens, Cluster, BK, Stages>::kThreads;
    constexpr int Warps       = Threads / 32;
    constexpr int KParts      = Warps / 2 < BK / 16 ? Warps / 2 : BK / 16;
    constexpr int FirstWorker = Warps - Tokens, V = 4;
    constexpr int Groups = (H + 32 * V - 1) / (32 * V);
    static_assert(Tokens <= Cluster && Cluster == 8);
    static_assert(H % BK == 0 && Stages <= 4 * H / BK);
    static_assert(F == Form::Pre || F == Form::PostPre || Expand);

    static_assert(Stages == 0 || Stages * kRows * BK * 2 >= KParts * Tokens * 32 * sizeof(float));
    extern __shared__ __align__(16) __nv_bfloat16 cluster_memory[];
    auto* x        = cluster_memory;
    auto* a =
        reinterpret_cast<__nv_bfloat16(*)[24 * BK]>(cluster_memory + (Expand ? 1 : 4) * Tokens * H);
    auto* data     = reinterpret_cast<float*>(a);
    auto cluster   = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank(), tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const auto first_tile = tile_offset + blockIdx.x / Cluster;
    __shared__ ClusterBarrier gate_ready[Tokens], norm_ready[Tokens];
    if (tid < Tokens) {
        init_cluster_barrier(gate_ready + tid, 1);
        init_cluster_barrier(norm_ready + tid, Cluster);
    }
    unsigned phase = 0;
    auto tile      = first_tile;
    do {
        const std::int64_t m0 = tile * Tokens;

        if constexpr (F == Form::PostPre) {
            for (int i = tid; i < Tokens * 20; i += Threads) {
                auto m  = m0 + i / 20;
                int c   = i % 20;
                data[i] = m < o.columns ? (c < 4 ? o.post[m * 4 + c] : o.mix[m * 16 + c - 4]) : 0.f;
            }
            __syncthreads();
        }
        if constexpr (F == Form::Pre) {
            if (tile == first_tile) {
                // Let the initial residual tile age normally. The persistent
                // prefetch below streams subsequent tiles, preserving the
                // earliest rows for the following post and the projection for reuse.
                for (int i = tid; i < 4 * Tokens * (H / 8); i += Threads) {
                    const int t = i / (4 * (H / 8)), s = i / (H / 8) % 4, d = i % (H / 8) * 8;
                    const auto m = m0 + t;
                    common::cp_async_zfill<16, Cache::cg>(
                        x + (s * Tokens + t) * H + projection_shared_column(t, d),
                        static_cast<const __nv_bfloat16*>(o.residual) +
                            (m < o.columns ? m : 0) * (4 * D) + s * D + rank * H + d,
                        m < o.columns ? 16 : 0);
                }
                common::cp_commit();
            }
            // The first weight-stage wait also retires the preceding X group.
            // Only the direct projection needs a separate wait before MMA.
            if constexpr (Stages == 0) {
                common::cp_wait<0>();
                __syncthreads();
            }
        } else if constexpr (Expand) {
            // One shared embedding feeds all four projection slices and the
            // rounded branch reduction. A scalar gain cannot reproduce RN_BF16.
            for (int i = tid * 8; i < Tokens * H; i += Threads * 8) {
                const int t = i / H, d = i % H;
                common::Bf16Vector<8> v{};
                if (m0 + t < o.columns) {
                    v = common::Bf16Vector<8>::load(static_cast<const __nv_bfloat16*>(o.residual) +
                                                    (m0 + t) * D + rank * H + d);
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                        v.store(static_cast<__nv_bfloat16*>(o.updated) + ((m0 + t) * 4 + s) * D +
                                rank * H + d);
                }
                v.store(x + t * H + projection_shared_column(t, d));
            }
            __syncthreads();
        } else {
            // The tap adds live mixed vectors to the address and projection
            // state. Use two smaller loads to stay within the dual-CTA budget.
            constexpr int Width = Tap && D == 5120 ? 4 : 8;
            for (int i = tid * Width; i < Tokens * H; i += Threads * Width) {
                int t = i / H, d = i % H;
                common::Bf16Vector<Width> values[4] = {};
                if (m0 + t < o.columns) {
                    mixed_vectors<D, HasAux>(o, m0 + t, rank * H + d, data + t * 20,
                                             data + t * 20 + 4, values);
                    if constexpr (Tap) store_mean_tap(o, m0 + t, rank * H + d, values);
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                        values[s].store(static_cast<__nv_bfloat16*>(o.updated) +
                                        (m0 + t) * (4 * D) + s * D + rank * H + d);
                }
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    values[s].store(x + (s * Tokens + t) * H + projection_shared_column(t, d));
            }
            __syncthreads();
        }
        float accum[4] = {};
        if constexpr (Stages == 0) {
            // Each warp owns one K partition and sixteen rows. The last eight
            // rows reuse the X fragment to accumulate the diagonal of X * X^T.
            // Direct register loads leave the shared memory for X and reduction,
            // avoiding per-stage CTA barriers.
            constexpr int Steps = H / (16 * KParts);
            static_assert(KParts == 8 && Tokens == 8);
            int r0 = (warp & 1) * 16 + (lane >> 2);
            int k0 = (warp / 2) * 16;
#pragma unroll 4
            for (int step = 0; step < 4 * Steps; ++step) {
                int stream = step / Steps, col = (step % Steps) * (16 * KParts) + k0;
                const auto* fp = static_cast<const __nv_bfloat16*>(o.projection) + r0 * (4 * D) +
                                 stream * D + rank * H + col + (lane & 3) * 2;
                const int bt = (lane & 7) % Tokens, bc = col + (((lane >> 3) & 1) * 8);
                const auto* bp = x + ((Expand ? 0 : stream) * Tokens + bt) * H +
                                 projection_shared_column(bt, bc);
                unsigned bf[2];
                common::ldmatrix_x2(bf[0], bf[1], common::smem_addr(bp));
                auto a0 = common::load_vec<unsigned>(fp);
                auto a1 = (warp & 1) ? bf[0] : common::load_vec<unsigned>(fp + 8 * (4 * D));
                auto a2 = common::load_vec<unsigned>(fp + 8);
                auto a3 = (warp & 1) ? bf[1] : common::load_vec<unsigned>(fp + 8 * (4 * D) + 8);
                common::mma_bf16(accum[0], accum[1], accum[2], accum[3], a0, a1, a2, a3, bf[0],
                                 bf[1]);
            }
        } else {
            // Pipeline native F tiles. K partitions distribute the MMA work across warps;
            // the otherwise padded rows compute X*X and supply the coefficient square sum.
            constexpr int Steps = H / BK, Count = 4 * Steps;
            auto load = [&](int step, int slot) {
                int stream = step / Steps, h = (step % Steps) * BK;
                for (int i = tid; i < 24 * (BK / 8); i += Threads) {
                    int r = i / (BK / 8), c = i % (BK / 8) * 8;
                    auto* destination  = a[slot] + r * BK + projection_shared_column(r, c);
                    const auto* source = static_cast<const __nv_bfloat16*>(o.projection) +
                                         r * (4 * D) + stream * D + rank * H + h + c;
                    if constexpr (F == Form::Pre || Expand)
                        common::cp_async_cache_hint<Cache::ca>(destination, source, 16,
                                                               common::l2_retained_policy());
                    else
                        common::cp_async_zfill<16, Cache::ca>(destination, source, 16);
                }
                common::cp_commit();
            };

#pragma unroll
            for (int s = 0; s < Stages; ++s) load(s, s);
            for (int step = 0; step < Count; ++step) {
                int slot = step % Stages, s = step / Steps, h = step % Steps * BK;
                if (step + Stages < Count)
                    common::cp_wait<Stages - 1>();
                else
                    common::cp_wait<0>();
                __syncthreads();
                if (warp < KParts * 2) {
#pragma unroll
                    for (int sub = 0; sub < BK / 16 / KParts; ++sub) {
                        int k  = (warp / 2) * (BK / 16 / KParts) + sub;
                        int ar = (warp % 2) * 16 + (lane & 7) + (((lane >> 3) & 1) * 8),
                            ac = k * 16 + (lane >> 4) * 8;
                        int bt = (lane & 7) % Tokens, bc = h + k * 16 + (((lane >> 3) & 1) * 8),
                            xt = (ar - 24) % Tokens;
                        // Expand has only one shared embedding. Both the diagonal
                        // rows and the RHS must reuse it for all four F slices.
                        const auto* xs = x + (Expand ? 0 : s * Tokens * H);
                        const auto* ap =
                            ar < 24
                                ? a[slot] + ar * BK + projection_shared_column(ar, ac)
                                : xs + xt * H + projection_shared_column(xt, h + ac);
                        const auto* bp =
                            xs + bt * H + projection_shared_column(bt, bc);
                        unsigned af[4], bf[2];
                        common::ldmatrix_x4(af[0], af[1], af[2], af[3], common::smem_addr(ap));
                        common::ldmatrix_x2(bf[0], bf[1], common::smem_addr(bp));
                        common::mma_bf16(accum[0], accum[1], accum[2], accum[3], af[0], af[1],
                                         af[2], af[3], bf[0], bf[1]);
                    }
                }
                __syncthreads();
                if (step + Stages < Count) load(step + Stages, slot);
            }
        }
        if (warp < KParts * 2) {
            int r = (warp % 2) * 16 + (lane >> 2), t = 2 * (lane & 3);
            auto store = [&](int row, int token, float value) {
                if (token < Tokens && (row < 24 || row == 24 + token))
                    data[((warp / 2) * Tokens + token) * 32 + (row < 24 ? row : 24)] = value;
            };
            store(r, t, accum[0]);
            store(r, t + 1, accum[1]);
            store(r + 8, t, accum[2]);
            store(r + 8, t + 1, accum[3]);
        }
        __syncthreads();
        // Reduce K partitions locally, then publish only
        // the first record per token to the other CTAs in this cluster.
        if (warp < Tokens && lane <= 24) {
            float value = 0;
#pragma unroll
            for (int k = 0; k < KParts; ++k) value += data[(k * Tokens + warp) * 32 + lane];
            data[warp * 32 + lane] = value;
        }
        cluster.sync();
        auto* pre  = data + Tokens * 32;
        auto* norm = pre + Tokens * 4;

        // Rank r owns token r: reduce its projection once and publish its four gates.
        float logit = 0;
        if (warp == 0 && rank < Tokens) {
            float value = 0;
            if (lane <= 24) {
#pragma unroll
                for (int c = 0; c < Cluster; ++c)
                    value += cluster.map_shared_rank(data, c)[rank * 32 + lane];
            }
            logit = activate_coefficients<D, Extended>(o, value, m0 + rank, pre + rank * 4,
                                                       m0 + rank < o.columns);
            if (!(Extended && o.external_pre_mix)) {
                __syncwarp();
                const auto gates = common::F32Vector<4>::load(pre + rank * 4);
                __syncwarp();
                if (lane < Cluster) {
                    gates.store(cluster.map_shared_rank(pre, lane) + rank * 4);
                    arrive_cluster_barrier(cluster.map_shared_rank(gate_ready, lane) + rank);
                }
            }
        }
        // The owner finishes Sinkhorn while workers acquire the gates, collapse the
        // retained residual and reduce the branch RMS without waiting for Sinkhorn.
        float values[Groups][V], square = 0;
        const int token = warp - FirstWorker;
        if (warp < FirstWorker) {
            if (warp == 0 && rank < Tokens && m0 + rank < o.columns)
                sinkhorn<0, true>(o, logit, m0 + rank);
        } else {
            // External weights are already available. These workers can start
            // the collapse independently of the distributed projection reduction.
            common::F32Vector<4> gates{};
            if (Extended && o.external_pre_mix) {
                if (m0 + token < o.columns)
                    gates = common::F32Vector<4>::load(o.external_pre_mix + (m0 + token) * 4);
            } else {
                wait_cluster_barrier(gate_ready + token, phase);
                gates = common::F32Vector<4>::load(pre + token * 4);
            }
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                int d = (g * 32 + lane) * V;
                GammaVector<Gamma, V> gamma;
                if constexpr (EarlyGamma)
                    gamma = GammaVector<Gamma, V>::load(static_cast<const Gamma*>(o.gamma) +
                                                        rank * H + d);
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    float value = 0;
                    if (d + v < H) {
#pragma unroll
                        for (int s = 0; s < 4; ++s)
                            value =
                                fmaf(gates.word[s],
                                     __bfloat162float(x[((Expand ? 0 : s) * Tokens + token) * H +
                                                        projection_shared_column(token, d + v)]),
                                     value);
                        value  = branch_input<Extended>(o, value);
                        square = fmaf(value, value, square);
                    }
                    if constexpr (EarlyGamma)
                        values[g][v] = value * float(gamma.word[v]);
                    else
                        values[g][v] = value;
                }
            }
            square = common::warp_reduce_sum(square);
            // One warp owns this token's complete local collapse. Publish it without
            // waiting for the other tokens; each consumer needs only its own norm.
            square = __shfl_sync(0xffffffffu, square, 0);
            if (lane < Cluster) {
                cluster.map_shared_rank(norm, lane)[token * Cluster + rank] = square;
                arrive_cluster_barrier(cluster.map_shared_rank(norm_ready, lane) + token);
            }
            if constexpr (F == Form::Pre) {
                const auto next_m0 = (tile + gridDim.x / Cluster) * Tokens;
                if (next_m0 < o.columns) {
                    __syncwarp();
                    // This warp has finished every read of its token's old residual.
                    // Fill the same shared slice while the current norm/output retires.
                    // The next iteration waits for this copy group before MMA.
                    const auto streaming = common::l2_streaming_policy();
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
#pragma unroll
                        for (int g = 0; g < (H + 255) / 256; ++g) {
                            const int d = (g * 32 + lane) * 8;
                            if (d >= H) continue;
                            const auto m = next_m0 + token;
                            common::cp_async_cache_hint<Cache::cg>(
                                x + (s * Tokens + token) * H + projection_shared_column(token, d),
                                static_cast<const __nv_bfloat16*>(o.residual) +
                                    (m < o.columns ? m : 0) * (4 * D) + s * D + rank * H + d,
                                m < o.columns ? 16 : 0, streaming);
                        }
                    }
                    common::cp_commit();
                }
            }
            wait_cluster_barrier(norm_ready + token, phase);
            float ss      = lane < Cluster ? norm[token * Cluster + lane] : 0.f;
            ss            = common::warp_reduce_sum(ss);
            float inverse = 0;
            if (lane == 0) inverse = rsqrtf(ss / D + o.parameters.branch_epsilon);
            inverse = __shfl_sync(0xffffffffu, inverse, 0);
            if (m0 + token < o.columns) {
#pragma unroll
                for (int g = 0; g < Groups; ++g) {
                    int d = (g * 32 + lane) * V;
                    if (d < H) {
                        GammaVector<Gamma, V> gamma;
                        if constexpr (!EarlyGamma)
                            gamma = GammaVector<Gamma, V>::load(static_cast<const Gamma*>(o.gamma) +
                                                                rank * H + d);
                        common::Bf16Vector<V> output;
#pragma unroll
                        for (int v = 0; v < V; ++v) {
                            float value = values[g][v];
                            if constexpr (!EarlyGamma) value *= float(gamma.word[v]);
                            output.word[v] = __float2bfloat16_rn(value * inverse);
                        }
                        output.store(static_cast<__nv_bfloat16*>(o.output) + (m0 + token) * D +
                                     rank * H + d);
                    }
                }
            }
        }
        // Every DSM publication must complete before any CTA reuses or retires shared memory.
        cluster.sync();
        if constexpr (F != Form::Pre) break;
        phase ^= 1;
        tile += gridDim.x / Cluster;
    } while (tile * Tokens < o.columns);
}
} // namespace ninfer::ops::sm12x::residual::mhc
