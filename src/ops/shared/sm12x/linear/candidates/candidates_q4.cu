#include "shared/sm12x/linear/candidates/candidates_common.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"

namespace ninfer::ops::sm12x::candidates {
namespace {

__device__ __forceinline__ int q4_cand_swizzle(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// Signed 4-bit integers [-8, 7] map exactly to BF16 via (128 + (nibble ^ 8)) - 136.
__device__ __forceinline__ unsigned q4_pair_to_bf16x2(std::uint8_t code) {
    const unsigned lo      = (static_cast<unsigned>(code) & 15U) ^ 8U;
    const unsigned hi      = (static_cast<unsigned>(code) >> 4) ^ 8U;
    const unsigned biased  = (lo | (hi << 16)) | 0x43004300U;
    const unsigned kBias   = 0x43084308U;
    const __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&biased),
                                     *reinterpret_cast<const __nv_bfloat162*>(&kBias));
    return *reinterpret_cast<const unsigned*>(&v);
}

// Generalized runtime-K, arbitrary-T single-pass Q4_G64_FP16 128-row grouped MMA + CTA-end Top-K.
// Warp-local FP32 accumulators keep each row intact up to the FP64 reduction.
// Narrow panels can stage a full 128-byte weight line. K64 instead
// shares an aligned pair of G64 scales across consecutive K steps.
template <int Capacity>
struct Q4CandidateStage {
    static constexpr int kDepth     = Capacity <= 16 ? 256 : Capacity <= 32 ? 128 : 64;
    static constexpr int kScalePack = kDepth == 256 ? 4 : 2;
    static constexpr int kStages    = kDepth == 64 ? 3 : 2;
    alignas(16) std::uint8_t codes[kStages][128][kDepth / 2];
    alignas(16) std::uint16_t scales[2][128][kScalePack];
    alignas(16) __nv_bfloat16 x[kStages][kDepth / 64][Capacity][64];
};

template <int Capacity>
union Q4CandidateStorage {
    Q4CandidateStage<Capacity> staging;
    CandidatesEpilogueStorage<Capacity> epilogue;
};

template <int Capacity, Cache WeightCache>
__global__ __launch_bounds__(256, Capacity == 16 ? 1 : 2) void q4_fused_candidates_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int64_t* __restrict__ out_or_partials,
    CandidateStageParams cp, std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
    std::int32_t tok_tiles, int tok_group_size) {
    constexpr int kWarps         = 8;
    constexpr int kThreads       = kWarps * 32;
    constexpr int kRowsPerWarp   = 16;
    constexpr int kBlockRows     = kWarps * kRowsPerWarp; // 128
    constexpr int kBlockK        = Q4CandidateStage<Capacity>::kDepth;
    constexpr int kScalePack     = Q4CandidateStage<Capacity>::kScalePack;
    constexpr int kGroupsPerStep = kBlockK / 64;
    constexpr int kStages        = Q4CandidateStage<Capacity>::kStages;
    constexpr int kTokenMmas     = Capacity / 8;
    constexpr int kChunks        = kBlockK / 32;
    using ReusableStorage = Q4CandidateStorage<Capacity>;

    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<ReusableStorage*>(shared_bytes);

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const auto [group, tok_tile] = candidate_tile(cp.groups, tok_tiles, tok_group_size);
    const int cta_row0   = group * kBlockRows;
    const int token_base = tok_tile * Capacity;
    const int col_count  = min(Capacity, tokens - token_base);
    if (col_count <= 0) { return; }

    const int k_tiles          = static_cast<unsigned>(k) / kBlockK;
    const std::int64_t code_ld = static_cast<std::int64_t>(padded_k / 2);
    const std::int64_t sc_ld   = static_cast<std::int64_t>(padded_k / 64) * 2LL;

    const auto stage_tile = [&](int slot, int k_tile) {
        const std::int64_t code_col0 = static_cast<std::int64_t>(k_tile) * (kBlockK / 2);
#pragma unroll
        for (int pass = 0; pass < kChunks / 2; ++pass) {
            const int item   = tid + pass * kThreads;
            const int row    = item / kChunks;
            const int chunk  = item % kChunks;
            const int g_row      = cta_row0 + row;
            const bool valid     = g_row < cp.rows;
            const int swiz_chunk = chunk ^ ((row / (8 / kChunks)) % kChunks);
            common::cp_async_zfill<16, WeightCache>(
                &reusable.staging.codes[slot][row][swiz_chunk * 16],
                codes + (valid ? static_cast<std::int64_t>(g_row) * code_ld + code_col0 + chunk * 16
                               : 0),
                valid ? 16 : 0);
        }
        if (tid < kBlockRows && (k_tile * kGroupsPerStep) % kScalePack == 0) {
            const int g_row  = cta_row0 + tid;
            const bool valid = g_row < cp.rows;
            common::cp_async_zfill<2 * kScalePack, Cache::ca>(
                &reusable.staging.scales[(k_tile * kGroupsPerStep / kScalePack) % 2][tid][0],
                scales +
                    (valid ? static_cast<std::int64_t>(g_row) * sc_ld +
                                 static_cast<std::int64_t>(k_tile) * (kGroupsPerStep * 2)
                           : 0),
                valid ? 2 * kScalePack : 0);
        }
        constexpr int kXItems = kGroupsPerStep * Capacity * 8;
        for (int item = tid; item < kXItems; item += kThreads) {
            const int k8             = (item & 7) << 3;
            const int tok_g          = item >> 3;
            const int tok            = tok_g % Capacity;
            const int g              = tok_g / Capacity;
            const bool valid         = tok < col_count;
            const std::int64_t index = valid ? static_cast<std::int64_t>(token_base + tok) * k +
                                                   static_cast<std::int64_t>(k_tile) * kBlockK +
                                                   g * 64 + k8
                                             : 0;
            common::cp_async_zfill<16, (Capacity <= 16 ? Cache::ca : Cache::cg)>(
                &reusable.staging.x[slot][g][tok][q4_cand_swizzle(tok, k8)], hidden + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    stage_tile(0, 0);
    if (k_tiles > 1) { stage_tile(1, 1); }

    float acc[kTokenMmas][4] = {};
    const int row0           = warp * kRowsPerWarp;

#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int slot = k_tile % kStages;
        if (k_tile + 1 < k_tiles) {
            common::cp_wait<1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();
        if constexpr (kStages == 3) {
            if (k_tile + 2 < k_tiles) stage_tile((k_tile + 2) % kStages, k_tile + 2);
        }

#pragma unroll
        for (int g = 0; g < kGroupsPerStep; ++g) {
            float group_acc[kTokenMmas][4] = {};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int byte0     = g * 32 + ks * 8 + lid;
                const int chunk     = byte0 >> 4;
                const int in_chunk  = byte0 & 15;
                const auto load_c   = [&](int r, int add4) -> std::uint8_t {
                    return reusable.staging.codes[slot][r][((chunk ^ ((r / (8 / kChunks)) % kChunks)) << 4) + in_chunk + add4];
                };
                const unsigned a0 = q4_pair_to_bf16x2(load_c(row0 + gid, 0));
                const unsigned a1 = q4_pair_to_bf16x2(load_c(row0 + gid + 8, 0));
                const unsigned a2 = q4_pair_to_bf16x2(load_c(row0 + gid, 4));
                const unsigned a3 = q4_pair_to_bf16x2(load_c(row0 + gid + 8, 4));
#pragma unroll
                for (int ni = 0; ni < kTokenMmas; ++ni) {
                    const int br = ni * 8 + (lane & 7);
                    const int bk = ks * 16 + (((lane >> 3) & 1) << 3);
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &reusable.staging.x[slot][g][br][q4_cand_swizzle(br, bk)]));
                    common::mma_bf16(group_acc[ni][0], group_acc[ni][1], group_acc[ni][2],
                                     group_acc[ni][3], a0, a1, a2, a3, b0, b1);
                }
            }
            const int scale_id = k_tile * kGroupsPerStep + g;
            const auto& scales_tile = reusable.staging.scales[(scale_id / kScalePack) % 2];
            const int col = scale_id % kScalePack;
            const float top = __half2float(__ushort_as_half(scales_tile[row0 + gid][col]));
            const float bottom = __half2float(__ushort_as_half(scales_tile[row0 + gid + 8][col]));
#pragma unroll
            for (int ni = 0; ni < kTokenMmas; ++ni) {
                acc[ni][0] = fmaf(group_acc[ni][0], top, acc[ni][0]);
                acc[ni][1] = fmaf(group_acc[ni][1], top, acc[ni][1]);
                acc[ni][2] = fmaf(group_acc[ni][2], bottom, acc[ni][2]);
                acc[ni][3] = fmaf(group_acc[ni][3], bottom, acc[ni][3]);
            }
        }

        if (kStages == 2 && k_tile + kStages < k_tiles) {
            __syncthreads();
            stage_tile(slot, k_tile + kStages);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int ni = 0; ni < kTokenMmas; ++ni) {
        const int col0                                     = ni * 8 + 2 * lid;
        reusable.epilogue.scores[row0 + gid][col0]         = acc[ni][0];
        reusable.epilogue.scores[row0 + gid][col0 + 1]     = acc[ni][1];
        reusable.epilogue.scores[row0 + gid + 8][col0]     = acc[ni][2];
        reusable.epilogue.scores[row0 + gid + 8][col0 + 1] = acc[ni][3];
    }
    __syncthreads();

    finish_candidates_tile<Capacity>(reusable.epilogue, cp, out_or_partials, cta_row0, group,
                                     token_base, col_count, warp, lane);
}

template <int Capacity>
constexpr int q4_cand_smem_bytes() noexcept {
    return sizeof(Q4CandidateStorage<Capacity>);
}

template <int Capacity, Cache WeightCache>
void launch_q4_impl(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales,
                    std::int64_t* out_keys, std::int64_t* partials, const CandidateStageParams& cp,
                    std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                    int dev, cudaStream_t stream) {
    constexpr int kSmem   = q4_cand_smem_bytes<Capacity>();
    constexpr auto kernel = q4_fused_candidates_kernel<Capacity, WeightCache>;
    if (sm12x::maybe_capture_occ(kernel, 256, kSmem)) { return; }
    (void)common::prepare_shared<kSmem, kernel>(dev);
    const std::int32_t tok_tiles = common::div_up(tokens, Capacity);
    const int width = candidate_token_group_size(common::target_chip_profile(dev), Capacity, k, tok_tiles);
    const dim3 grid(static_cast<unsigned>(cp.groups * tok_tiles));
    std::int64_t* stage1_dst = (cp.groups == 1) ? out_keys : partials;
    kernel<<<grid, 256, kSmem, stream>>>(x, codes, scales, stage1_dst, cp, k, padded_k, tokens,
                                         tok_tiles, width);
    CUDA_CHECK(cudaGetLastError());
    launch_candidates_stage2(cp, partials, out_keys, tokens, stream);
}

} // namespace

void launch_fused_q4_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                const std::uint8_t* scales, const __nv_bfloat16* bias,
                                std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                const CandidateSpec& spec, int dev, cudaStream_t stream) {
    const auto cp     = make_candidate_stage_params(rows, bias, spec);
    auto* partials    = reinterpret_cast<std::int64_t*>(workspace);
    const bool use_cg = common::cached_sm_count(dev) > 64;
    auto run = [&]<int Cap>() {
        if (use_cg)
            launch_q4_impl<Cap, Cache::cg>(x, codes, scales, out_keys, partials, cp, k, padded_k,
                                           tokens, dev, stream);
        else
            launch_q4_impl<Cap, Cache::ca>(x, codes, scales, out_keys, partials, cp, k, padded_k,
                                           tokens, dev, stream);
    };
    if (tokens <= 8) {
        run.template operator()<8>();
    } else if (tokens <= 16) {
        run.template operator()<16>();
    } else if (tokens <= 32) {
        run.template operator()<32>();
    } else {
        run.template operator()<64>();
    }
}


namespace {

// ============================================================================
// PDL-Dependent Stage-2 Merge Kernels (Single-Pass Streaming Threshold-Pruned Top-K)
// ============================================================================

__global__ void candidates_stage2_top1_kernel(const std::int64_t* partials,
                                              std::int64_t* __restrict__ out_keys,
                                              std::int32_t groups, std::int32_t tokens) {
    pdl::wait_for_dependencies();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const std::int64_t* src = partials + static_cast<std::int64_t>(t) * groups;
    std::uint64_t best      = 0ULL;
    for (int i = static_cast<int>(threadIdx.x); i < groups; i += static_cast<int>(blockDim.x)) {
        const std::uint64_t k = static_cast<std::uint64_t>(src[i]);
        if (k > best) { best = k; }
    }
    __shared__ unsigned long long s_keys[32];
    const unsigned long long win =
        common::block_reduce_max_key(static_cast<unsigned long long>(best), s_keys);
    if (threadIdx.x == 0) {
        out_keys[t] = static_cast<std::int64_t>(win);
        pdl::trigger_dependents();
    }
}

__global__ void candidates_stage2_top1_lse_kernel(const std::int64_t* partials,
                                                  std::int64_t* __restrict__ out_keys,
                                                  std::int32_t groups, std::int32_t tokens) {
    pdl::wait_for_dependencies();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const std::int64_t* src = partials + static_cast<std::int64_t>(t) * groups * 2;
    const int tid           = static_cast<int>(threadIdx.x);
    const int warp          = tid >> 5;
    const int lane          = tid & 31;

    std::uint64_t best = 0ULL;
    for (int i = tid; i < groups; i += static_cast<int>(blockDim.x)) {
        const std::uint64_t k = static_cast<std::uint64_t>(src[i * 2]);
        if (k > best) { best = k; }
    }
    __shared__ unsigned long long s_keys[32];
    const unsigned long long win =
        common::block_reduce_max_key(static_cast<unsigned long long>(best), s_keys);

    __shared__ double s_global_max;
    if (tid == 0) {
        const double gmax = (win == 0ULL)
                                ? -CUDART_INF
                                : static_cast<double>(common::score_from_order_key(win));
        s_global_max      = gmax;
        out_keys[static_cast<std::int64_t>(t) * 2] = static_cast<std::int64_t>(win);
    }
    __syncthreads();
    const double global_max = s_global_max;
    if (isinf(global_max)) {
        if (tid == 0) {
            out_keys[static_cast<std::int64_t>(t) * 2 + 1] = __double_as_longlong(global_max);
            pdl::trigger_dependents();
        }
        return;
    }

    double local_sum = 0.0;
    for (int i = tid; i < groups; i += static_cast<int>(blockDim.x)) {
        const std::uint64_t ck = static_cast<std::uint64_t>(src[i * 2]);
        if (ck != 0ULL) {
            const double cmax = static_cast<double>(common::score_from_order_key(ck));
            const double csum = __longlong_as_double(src[i * 2 + 1]);
            local_sum += csum * exp(cmax - global_max);
        }
    }
    local_sum = warp_reduce_sum_f64(local_sum);
    __shared__ double s_sums[32];
    if (lane == 0) { s_sums[warp] = local_sum; }
    __syncthreads();
    if (warp == 0) {
        double v = (lane < static_cast<int>(blockDim.x >> 5)) ? s_sums[lane] : 0.0;
        v        = warp_reduce_sum_f64(v);
        if (lane == 0) {
            const double lse = global_max + log(v);
            out_keys[static_cast<std::int64_t>(t) * 2 + 1] = __double_as_longlong(lse);
            pdl::trigger_dependents();
        }
    }
}

// Each warp keeps its own cutoff. A candidate below the local kth key
// cannot enter the global top k. No shared threshold or atomic polling.
__global__ void candidates_stage2_topk_kernel(const std::int64_t* partials,
                                              std::int64_t* __restrict__ out_keys,
                                              std::int32_t total_partials, std::int32_t tokens,
                                              std::int32_t eff_k) {
    pdl::wait_for_dependencies();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    constexpr int kWarps = 8;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int first = static_cast<int>(blockIdx.y) * kMergeKeys;
    const auto* src = partials + static_cast<std::int64_t>(t) * total_partials + first;
    if (gridDim.y > 1) { total_partials = min(total_partials - first, kMergeKeys); }

    __shared__ std::uint64_t s_q[kWarps][32];
    __shared__ std::uint64_t s_warp_top[kWarps][32];
    std::uint64_t best_k    = 0ULL;
    std::uint64_t local_tau = 0ULL;
    int q_cnt               = 0;

    auto consume = [&](std::uint64_t c) {
        const bool pass         = (c > local_tau);
        const unsigned mask     = __ballot_sync(0xffffffffU, pass);
        if (mask != 0U) {
            const int cnt  = __popc(mask);
            const int rank = __popc(mask & ((1U << lane) - 1U));
            if (q_cnt + cnt < 32) {
                if (pass) { s_q[warp][q_cnt + rank] = c; }
                q_cnt += cnt;
            } else {
                const int rem = 32 - q_cnt;
                if (pass && rank < rem) { s_q[warp][q_cnt + rank] = c; }
                __syncwarp();
                const std::uint64_t batch = s_q[warp][lane];
                best_k                    = warp_bitonic_merge_unsorted_32(best_k, batch, lane);
                local_tau                 = __shfl_sync(0xffffffffU, best_k, eff_k - 1);
                __syncwarp();
                if (pass && rank >= rem) { s_q[warp][rank - rem] = c; }
                q_cnt = cnt - rem;
            }
        }
    };

    // 4x memory-level-parallelism prefetch across L2 so latency hides completely.
    const int stride = kWarps * 32;
    int base         = warp * 32;
    for (; base + 3 * stride < total_partials; base += 4 * stride) {
        const int i0 = base + lane;
        const int i1 = base + stride + lane;
        const int i2 = base + 2 * stride + lane;
        const int i3 = base + 3 * stride + lane;
        const std::uint64_t c0 = static_cast<std::uint64_t>(src[i0]);
        const std::uint64_t c1 = static_cast<std::uint64_t>(src[i1]);
        const std::uint64_t c2 = static_cast<std::uint64_t>(src[i2]);
        const std::uint64_t c3 =
            (i3 < total_partials) ? static_cast<std::uint64_t>(src[i3]) : 0ULL;
        const std::uint64_t mx01 = (c0 > c1) ? c0 : c1;
        const std::uint64_t mx23 = (c2 > c3) ? c2 : c3;
        const std::uint64_t mx   = (mx01 > mx23) ? mx01 : mx23;
        if (__any_sync(0xffffffffU, mx > local_tau)) {
            consume(c0);
            consume(c1);
            consume(c2);
            consume(c3);
        }
    }
    for (; base < total_partials; base += stride) {
        const int idx         = base + lane;
        const std::uint64_t c = (idx < total_partials) ? static_cast<std::uint64_t>(src[idx])
                                                       : 0ULL;
        consume(c);
    }

    if (q_cnt > 0) {
        __syncwarp();
        const std::uint64_t batch = (lane < q_cnt) ? s_q[warp][lane] : 0ULL;
        best_k                    = warp_bitonic_merge_unsorted_32(best_k, batch, lane);
    }

    s_warp_top[warp][lane] = best_k;
    __syncthreads();

    if (warp == 0) {
        std::uint64_t final_top = s_warp_top[0][lane];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            final_top = warp_bitonic_merge_sorted_desc_32(final_top, s_warp_top[w][lane], lane);
        }
        if (lane < eff_k) {
            const auto group = static_cast<std::int64_t>(t) * gridDim.y + blockIdx.y;
            out_keys[group * eff_k + lane] =
                static_cast<std::int64_t>(final_top);
        }
        if (lane == 0) { pdl::trigger_dependents(); }
    }
}

} // namespace

void launch_candidates_stage2(const CandidateStageParams& cp,
                                     std::int64_t* partials, std::int64_t* out_keys,
                                     std::int32_t tokens, cudaStream_t stream) {
    if (cp.groups <= 1) { return; }
    const dim3 grid(static_cast<unsigned>(tokens));
    if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1)) {
        const pdl::LaunchConfig lcfg{grid, dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_dependent(lcfg, candidates_stage2_top1_kernel, partials, out_keys,
                                         cp.groups, tokens));
    } else if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1WithLse)) {
        const pdl::LaunchConfig lcfg{grid, dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_dependent(lcfg, candidates_stage2_top1_lse_kernel, partials,
                                         out_keys, cp.groups, tokens));
    } else {
        int keys = cp.groups * cp.eff_k;
        const int chunks = candidate_merge_chunks(cp.groups, cp.eff_k);
        if (chunks > 1) {
            auto* reduced = partials + static_cast<std::size_t>(tokens) * keys;
            const dim3 chunk_grid(grid.x, static_cast<unsigned>(chunks));
            const pdl::LaunchConfig cfg{chunk_grid, dim3(256), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(cfg, candidates_stage2_topk_kernel, partials, reduced,
                                             keys, tokens, cp.eff_k));
            partials = reduced;
            keys = chunks * cp.eff_k;
        }
        const pdl::LaunchConfig lcfg{grid, dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_dependent(lcfg, candidates_stage2_topk_kernel, partials, out_keys,
                                         keys, tokens, cp.eff_k));
    }
}

void probe_q4_and_stage2_candidates_occ(int dev, std::vector<CandidatesOccInfo>& out) {
    const bool use_cg = common::cached_sm_count(dev) > 64;
    auto probe_q4 = [&]<int Cap>(CandidatesKernelId id, const char* name) {
        constexpr int smem = q4_cand_smem_bytes<Cap>();
        out.push_back(use_cg
                          ? probe_candidates_kernel_attrs(
                                id, name, q4_fused_candidates_kernel<Cap, Cache::cg>, 256, smem)
                          : probe_candidates_kernel_attrs(
                                id, name, q4_fused_candidates_kernel<Cap, Cache::ca>, 256, smem));
    };
    probe_q4.template operator()<8>(CandidatesKernelId::kQ4Grouped128_T8, "cand_q4_grouped_128x8");
    probe_q4.template operator()<16>(CandidatesKernelId::kQ4Grouped128_T16,
                                     "cand_q4_grouped_128x16");
    probe_q4.template operator()<32>(CandidatesKernelId::kQ4Grouped128_T32,
                                     "cand_q4_grouped_128x32");
    probe_q4.template operator()<64>(CandidatesKernelId::kQ4Grouped128_T64,
                                     "cand_q4_grouped_128x64");

    out.push_back(probe_candidates_kernel_attrs(
        CandidatesKernelId::kStage2Top1, "cand_stage2_top1", candidates_stage2_top1_kernel, 256,
        0));
    out.push_back(probe_candidates_kernel_attrs(CandidatesKernelId::kStage2Top1Lse,
                                                "cand_stage2_top1_lse",
                                                candidates_stage2_top1_lse_kernel, 256, 0));
    out.push_back(probe_candidates_kernel_attrs(CandidatesKernelId::kStage2TopK, "cand_stage2_topk",
                                                candidates_stage2_topk_kernel, 256, 0));
}

} // namespace ninfer::ops::sm12x::candidates
