#include "shared/sm12x/linear/candidates/candidates_common.cuh"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/bf16/bf16_gemv.cuh"
#include "shared/sm12x/linear/bf16/bf16_sliced_k.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"
#include "shared/sm12x/linear/q4/q4_sliced_k_launch.cuh"

namespace ninfer::ops::sm12x::candidates {
namespace {

// Complete panels publish all keys without padding or a per-panel sort.
struct KeyOutput {
    CandidateStageParams params;
    std::int64_t* keys;

    __device__ void store(int row, int token, float score) const {
        const int id = params.id(row);
        keys[static_cast<std::int64_t>(token) * params.rows + row] =
            static_cast<std::int64_t>(common::score_id_order_key(params.add_bias(row, score), id));
    }
};

// Keep the dot products in FP32 until the bias and score/id ordering are applied.
// The two producers expose the same panel with different reduction layouts.
struct PanelEpilogue {
    CandidateStageParams params;
    static constexpr bool kSwizzleRowStorage = true;

    template <GemmKernelSpec Spec>
    __device__ void finish_sliced(std::int64_t* out, const float* partial, int row0, int tok0,
                                  int tokens) const {
        constexpr int rows = Spec.tile.m;
        constexpr int cols = Spec.tile.n;
        auto score = [&](int r, int t) {
            float sum = partial[t * rows + r];
#pragma unroll
            for (int kw = 1; kw < Spec.warp.k_warps; ++kw) {
                sum += partial[(kw * cols + t) * rows + r];
            }
            return sum;
        };
        select_candidates<rows, Spec.threads() / 32>(score, params, out, row0, row0 / rows, tok0,
                                                    min(cols, tokens - tok0), threadIdx.x >> 5,
                                                    threadIdx.x & 31);
    }

    template <class Schedule, class Tile>
    __device__ void finish_rows(std::int64_t* out, Tile tile, int row0, int tok0, int,
                                int tokens) const {
        constexpr int rows = Schedule::kBlockRows;
        select_candidates<rows, Schedule::kKWarps>(
            [&](int r, int t) { return tile.at(r, t); }, params, out, row0, row0 / rows, tok0,
            min(Schedule::kBlockTokens, tokens - tok0), threadIdx.x >> 5, threadIdx.x & 31);
    }
};

constexpr GemmKernelSpec kSmallBf16{
    .archetype = KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 16, .k = 32},
    .warp = {.m = 16, .n = 16, .k_warps = 16},
    .pipe = {.stages = 2, .min_blocks = 1},
};

} // namespace

void launch_sliced_candidates(const __nv_bfloat16* x, const Weight& w, const __nv_bfloat16* bias,
                              std::int64_t* out_keys, void* workspace, std::int32_t tokens,
                              const CandidateSpec& spec, int dev, cudaStream_t stream) {
    const int rows = candidate_panel_rows(w.qtype, w.k, tokens, w.n, spec);
    const auto cp = make_candidate_stage_params(w.n, bias, spec, rows);
    auto* partials = static_cast<std::int64_t*>(workspace);
    auto* dst = cp.groups == 1 ? out_keys : partials;
    const PanelEpilogue ep{cp};
    const bool publish_all = tokens == 1 && cp.groups > 1 && cp.eff_k == rows && w.n % rows == 0;
    if (w.qtype == QType::Q4_G64_FP16) {
        using Small = q4::Q4A16SlicedKMmaSchedule<16, 16, 8, 2, Cache::cg, Cache::ca, 2>;
        const q4::Q4LinearOperands operands{
            x, static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales),
            w.n, w.k, tokens, w.padded_shape[1]};
        q4::launch_q4_a16_sliced_k_mma<Small>(operands, KeyOutput{cp, dst},
                                             IdentityEpilogue{}, stream);
    } else if (w.qtype == QType::MXFP8) {
        using namespace fp8_native;
        const mxfp8::Mxfp8A16Operands<> input{x, static_cast<const std::uint8_t*>(w.qdata),
                                               static_cast<const std::uint8_t*>(w.scales),
                                               w.n, w.k, tokens};
        if (publish_all) {
            launch_native_fp8_a16_sliced_k<NativeFp8A16SlicedKSchedule<8, 1, 16, 128, 2>>(
                input, KeyOutput{cp, dst}, IdentityEpilogue{}, dev, stream);
        } else if (rows == 16) {
            launch_native_fp8_a16_sliced_k<NativeFp8A16SlicedKSchedule<16, 16, 8, 256, 1>>(
                input, dst, ep, dev, stream);
        } else {
            launch_native_fp8_a16_sliced_k<NativeFp8A16SlicedKSchedule<32, 32, 4, 128, 1>>(
                input, dst, ep, dev, stream);
        }
    } else if (publish_all && w.k % bf16::kSpecGemv_R2_KW4_V8.tile.k == 0) {
        const auto publish = [&]<GemmKernelSpec S>() {
            bf16::launch_bf16_gemv_simt<S>(
                x, static_cast<const __nv_bfloat16*>(w.qdata), KeyOutput{cp, dst}, IdentityEpilogue{},
                w.n, w.k, tokens, 4, stream);
        };
        if (w.k == bf16::kSpecGemv_R1_KW16_V8.static_k) {
            publish.template operator()<bf16::kSpecGemv_R1_KW16_V8>();
        } else {
            publish.template operator()<bf16::kSpecGemv_R2_KW4_V8>();
        }
    } else {
        auto run = [&]<GemmKernelSpec S>() {
            auto sched = make_runtime_schedule(w.n, tokens, w.k, S.tile.m, S.tile.n, S.tile.k,
                                               {common::RasterOrder::TokenFast, 1}, {}, 7);
            bf16::launch_bf16_sliced_k_mma<S>(x, static_cast<const __nv_bfloat16*>(w.qdata), dst,
                                              ep, sched, w.n, w.k, tokens, dev, stream);
        };
        if (rows == 16) {
            run.template operator()<kSmallBf16>();
        } else {
            run.template operator()<bf16::kSpecSliced_64x32_KW8>();
        }
    }
    launch_candidates_stage2(cp, partials, out_keys, tokens, stream);
}

} // namespace ninfer::ops::sm12x::candidates
