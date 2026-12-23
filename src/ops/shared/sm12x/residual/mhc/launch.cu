#include "projection_mma.cuh"
#include "projection_partition.cuh"
#include "projection_vector.cuh"
#include "pre_finish.cuh"
#include "expand_finish.cuh"
#include "post.cuh"
#include "post_mean_norm.cuh"
#include "post_mean_norm_cluster.cuh"
#include "post_mean_norm_split.cuh"
#include "pre_cluster.cuh"
#include "expand_cluster.cuh"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "shared/cuda/primitives/launch.h"
#include "generic.cuh"
#include <algorithm>

namespace ninfer::ops::sm12x::residual::mhc {
namespace {
constexpr std::int64_t GridLimit = 2147483647;
constexpr int SharedPerSm = 100 * 1024, ReservedPerCta = 1024;

template <int Threads, auto Kernel, class... Args>
void launch_dependent_finish(int columns, const ExecutionView& e, Args... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim  = dim3(columns);
    config.blockDim = dim3(Threads);
    config.stream   = cuda_stream_of(e);
    config.attrs    = &attribute;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, Kernel, args...));
}

template <int D, Form F, int Hidden, int Tokens, bool Tap = false, bool HasAux = false>
void launch_projection(Operands o, float* scratch, const ExecutionView& e) {
    const auto tiles = ((std::int64_t(o.columns) + Tokens - 1) / Tokens) * (D / Hidden);
    for (std::int64_t offset = 0; offset < tiles; offset += GridLimit) {
        const auto count = static_cast<unsigned>(std::min(GridLimit, tiles - offset));
        if constexpr (Hidden == 64 || Tokens == 8) {
            // Stage the whole partition. For a 128-wide pre tile the 32 KiB
            // shared footprint limits residency before the thread count does.
            constexpr int Threads = Hidden == 128 ? 128 : 256;
            projection_partition_kernel<D, F, Hidden, Tokens, Threads, Tap, HasAux>
                <<<count, Threads, 0, cuda_stream_of(e)>>>(o, scratch, offset);
        } else
            projection_mma_kernel<D, F, Hidden, Tokens, Tap, HasAux>
                <<<count, ProjectionSchedule<Tokens>::kThreads, 0, cuda_stream_of(e)>>>(o, scratch,
                                                                                        offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Tile, auto Kernel, bool Persistent = false>
void launch_cluster_tiles(Operands o, const ExecutionView& e) {
    constexpr int Tokens = Tile::kTokens, Cluster = 8;
    constexpr int Shared = Tile::kSharedBytes;
    (void)common::prepare_shared<Shared, Kernel, true>(e.device_id());
    const auto tiles = (std::int64_t(o.columns) + Tokens - 1) / Tokens;
    if constexpr (Persistent) {
        // One persistent wave, bounded by the SM12x shared-memory budget.
        constexpr int blocks_per_sm = SharedPerSm / (Shared + ReservedPerCta);
        const int resident = std::max(1, e.multiprocessor_count() * blocks_per_sm / Cluster);
        const auto count   = static_cast<unsigned>(std::min<std::int64_t>(resident, tiles));
        Kernel<<<count * Cluster, Tile::kThreads, Shared, cuda_stream_of(e)>>>(o, 0);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr auto MaxTiles = GridLimit / Cluster;
    for (std::int64_t offset = 0; offset < tiles; offset += MaxTiles) {
        const auto count = static_cast<unsigned>(std::min(MaxTiles, tiles - offset));
        Kernel<<<count * Cluster, Tile::kThreads, Shared, cuda_stream_of(e)>>>(o, offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int D, class Gamma, Form F, bool Extended, bool Tap = false, bool HasAux = false>
void launch_cluster(Operands o, const ExecutionView& e) {
    if constexpr (F == Form::ExpandPre && !Extended) {
        launch_cluster_tiles<ExpandClusterTile<D, 512, 128>,
                             expand_cluster_kernel<D, Gamma, 512, 128>>(o, e);
    } else {
        // At D=5120 eight columns of X cost 40 KiB. Pre loads weights directly
        // into registers. PostPre uses six columns to leave room for four stages.
        // Interleaved ExpandPre needs only one 10 KiB embedding plus four 6 KiB stages.
        constexpr bool WidePost   = D == 5120 && F == Form::PostPre;
        constexpr bool WideExpand = D == 5120 && F == Form::ExpandPre;
        constexpr int Tokens = WidePost ? 6 : 8, BK = WidePost ? 64 : 128;
        constexpr int Stages = (WidePost || WideExpand) ? 4 : (D == 4096 && F == Form::Pre ? 2 : 0);
        using Tile           = ClusterPreTile<D, Tokens, 8, BK, Stages, F == Form::ExpandPre>;
        static_assert(2 * (Tile::kSharedBytes + ReservedPerCta) <= SharedPerSm);
        launch_cluster_tiles<Tile,
                             pre_cluster_kernel<D, Gamma, F, Tokens, 8, BK, Stages, Tap, Extended, HasAux>,
                             F == Form::Pre>(o, e);
    }
}

template <int D, class Gamma, Form F, bool Extended, bool Tap = false, bool HasAux = false>
void launch_pre(Operands o, Plan p, float* scratch, const ExecutionView& e) {
    if (p.method == Method::VectorProjection) {
        if constexpr (F == Form::Pre || F == Form::ExpandPre) {
            constexpr int Parts = D / 512, Threads = 256;
            projection_vector_kernel<D, F, Parts, Threads>
                <<<dim3(Parts, kRows), Threads, 0, cuda_stream_of(e)>>>(o, scratch);
            CUDA_CHECK(cudaGetLastError());
            if constexpr (F == Form::Pre || Extended)
                launch_dependent_finish<(D / 8 + 32),
                                        pre_finish_kernel<D, Gamma, Extended, F == Form::ExpandPre,
                                                          (D / 8 + 32), 8, Parts, true, true>>(
                    o.columns, e, o, scratch, Parts);
            else
                launch_dependent_finish<
                    (D / 8 + 32), expand_finish_kernel<D, Gamma, (D / 8 + 32), 8, Parts, true>>(
                    o.columns, e, o, scratch, Parts);
        } else {
            throw std::logic_error("mhc: invalid vector projection plan");
        }
        return;
    }
    const int sms = std::max(1, e.multiprocessor_count());
    if constexpr (D == 5120 && F == Form::ExpandPre && Extended) {
        // Keep the full-width finish while the narrower projection needs
        // at most three CTAs per SM. Both tiles emit the same partials.
        constexpr int Parts = D / 256, Threads = D / 8 + 32;
        if (p.hidden_tile == 256 && common::div_up(o.columns, 16) * Parts <= 3 * sms) {
            launch_projection<D, F, 256, 16>(o, scratch, e);
            launch_dependent_finish<Threads, pre_finish_kernel<D, Gamma, true, true, Threads, 8,
                                                               Parts, true, true>>(
                o.columns, e, o, scratch, Parts);
            return;
        }
    }
    if (p.hidden_tile == 64) {
        if constexpr (D == 5120 && F == Form::Pre) {
            // A partition stages 24 weight rows and eight residual columns
            // across four streams. Reuse weights before a third wave, or
            // at two full waves to make room for the wider interleaved finish.
            constexpr int Shared   = (kRows + 8) * 4 * 64 * sizeof(__nv_bfloat16);
            constexpr int Resident = SharedPerSm / (Shared + ReservedPerCta);
            const int blocks       = common::div_up(o.columns, 8) * (D / 64);
            const int limit        = 2 * Resident * sms;
            const bool wide        = Extended ? blocks >= limit : blocks > limit;
            if (Extended && wide) p.output_threads = D / 8 + 32;
            if (wide)
                launch_projection<D, F, 64, 16>(o, scratch, e);
            else
                launch_projection<D, F, 64, 8>(o, scratch, e);
        } else
            launch_projection<D, F, 64, 8, Tap, HasAux>(o, scratch, e);
    } else if constexpr (F == Form::Pre) {
        if (p.output_threads == 128)
            launch_projection<D, F, 128, 8>(o, scratch, e);
        else
            launch_projection<D, F, 128, 16>(o, scratch, e);
    } else if constexpr (F == Form::PostPre)
        launch_projection<D, F, 128, 16, Tap, HasAux>(o, scratch, e);
    else
        launch_projection<D, F, 256, 32>(o, scratch, e);
    if constexpr (F == Form::ExpandPre && !Extended) {
        if (p.output_threads == (D / 8 + 32))
            launch_dependent_finish<
                (D / 8 + 32), expand_finish_kernel<D, Gamma, (D / 8 + 32), 8, D / 64, true>>(
                o.columns, e, o, scratch, D / 64);
        else if (p.output_threads == (D / 16 + 32))
            launch_dependent_finish<
                (D / 16 + 32), expand_finish_kernel<D, Gamma, (D / 16 + 32), 16, D / 64, true>>(
                o.columns, e, o, scratch, D / 64);
        else
            expand_finish_kernel<D, Gamma, 128, 8, D / 256>
                <<<o.columns, 128, 0, cuda_stream_of(e)>>>(o, scratch, p.partials);
    } else {
        if constexpr (F == Form::PostPre) o.residual = o.updated;
        if (p.output_threads == (D / 8 + 32))
            launch_dependent_finish<
                (D / 8 + 32), pre_finish_kernel<D, Gamma, Extended, F == Form::ExpandPre,
                                                (D / 8 + 32), 8, D / 64, true, F != Form::PostPre>>(
                o.columns, e, o, scratch, D / 64);
        else if (p.output_threads == (D / 16 + 32))
            launch_dependent_finish<
                (D / 16 + 32),
                pre_finish_kernel<D, Gamma, Extended, F == Form::ExpandPre, (D / 16 + 32), 16,
                                  D / 64, true, F != Form::PostPre>>(o.columns, e, o, scratch,
                                                                     D / 64);
        else if constexpr (F == Form::ExpandPre)
            pre_finish_kernel<D, Gamma, Extended, true, 128, 8, D / 256>
                <<<o.columns, 128, 0, cuda_stream_of(e)>>>(o, scratch, p.partials);
        else if (p.output_threads == 128)
            pre_finish_kernel<D, Gamma, Extended, F == Form::ExpandPre, 128, 8, D / 128, false,
                              false, true>
                <<<o.columns, 128, 0, cuda_stream_of(e)>>>(o, scratch, D / 128);
        else if (p.output_threads == 512)
            pre_finish_kernel<D, Gamma, Extended, F == Form::ExpandPre, 512, 4, D / 128>
                <<<o.columns, 512, 0, cuda_stream_of(e)>>>(o, scratch, p.partials);
        else
            throw std::logic_error("mhc: invalid pre finish plan");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
bool spills_residual(Form form, const Operands& o, std::size_t l2_bytes) {
    // Reserve 15% for weights, partials and other traffic. Estimate the live
    // working set in complete projection tiles.
    constexpr std::size_t Block = D * sizeof(__nv_bfloat16), Residual = 4 * Block;
    const auto budget = l2_bytes * 85 / 100;
    if (form == Form::Pre) {
        // With immutable X and streaming output, finish the current
        // eight-column tile before charging another tile to the cache.
        return ((o.columns - 1) / 8) * (8 * Residual) > budget;
    }
    // PostPre replaces its input with the updated residual. Average the
    // read and write footprints across the handoff: each has a residual
    // and a block vector, plus the optional auxiliary read or tap write. Switch
    // as soon as a full 16-column tile puts dirty data over budget.
    const auto reads  = Residual + Block + (o.aux ? Block : 0);
    const auto writes = Residual + Block + (o.mean_tap ? Block : 0);
    return (o.columns / 16) * (16 * (reads + writes) / 2) > budget;
}

template <int D, class Gamma, bool Extended, bool HasAux>
void launch_typed(Form form, Operands o, Plan p, void* scratch, const ExecutionView& e) {
    auto* partial = static_cast<float*>(scratch);
    // Both overrides are scratch-free and fit the common capacity plan.
    if (p.method == Method::Projection && (form == Form::Pre || form == Form::PostPre) &&
        spills_residual<D>(form, o, common::target_chip_profile(e.device_id()).l2_bytes))
        p.method = Method::ClusterProjection;
    if (p.method == Method::SplitMean && o.columns * 8 > std::max(1, e.multiprocessor_count()))
        p.method = Method::ClusterMean;
    switch (form) {
    case Form::Pre:
        if (p.method == Method::ClusterProjection)
            launch_cluster<D, Gamma, Form::Pre, Extended>(o, e);
        else
            launch_pre<D, Gamma, Form::Pre, Extended>(o, p, partial, e);
        return;
    case Form::ExpandPre:
        if (p.method == Method::ClusterProjection)
            launch_cluster<D, Gamma, Form::ExpandPre, Extended>(o, e);
        else
            launch_pre<D, Gamma, Form::ExpandPre, Extended>(o, p, partial, e);
        return;
    case Form::PostPre: {
        const auto submit = [&]<bool Tap>() {
            if (p.method == Method::ClusterProjection)
                launch_cluster<D, Gamma, Form::PostPre, Extended, Tap, HasAux>(o, e);
            else
                launch_pre<D, Gamma, Form::PostPre, Extended, Tap, HasAux>(o, p, partial, e);
        };
        if (o.mean_tap)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
        return;
    }
    case Form::PostMeanNorm:
        if (p.method == Method::SplitMean) {
            if (p.partials == D / 128) {
                post_mean_norm_partial_kernel<D, 128, 1, Extended, HasAux>
                    <<<o.columns*(D / 128), 128, 0, cuda_stream_of(e)>>>(o, partial);
                CUDA_CHECK(cudaGetLastError());
                post_mean_norm_finish_kernel<D, Gamma, D / 128, 128, 4>
                    <<<o.columns*(D / 512), 128, 0, cuda_stream_of(e)>>>(o, partial);
            } else {
                post_mean_norm_partial_kernel<D, 128, 2, Extended, HasAux>
                    <<<o.columns*(D / 256), 128, 0, cuda_stream_of(e)>>>(o, partial);
                CUDA_CHECK(cudaGetLastError());
                post_mean_norm_finish_kernel<D, Gamma, D / 256, 128, 4>
                    <<<o.columns*(D / 512), 128, 0, cuda_stream_of(e)>>>(o, partial);
            }
        } else if (p.method == Method::ClusterMean) {
            post_mean_norm_cluster_kernel<D, Gamma, 4, D / 32, 4, Extended, HasAux>
                <<<o.columns * 4, D / 32, 0, cuda_stream_of(e)>>>(o);
        } else if (p.output_vector == 8) {
            post_mean_norm_vector_kernel<D, Gamma, D / 16, 8, Extended, HasAux>
                <<<o.columns, D / 16, 0, cuda_stream_of(e)>>>(o);
        } else {
            post_mean_norm_vector_kernel<D, Gamma, (D == 4096 ? 1024 : 640), 4, Extended, HasAux>
                <<<o.columns, (D == 4096 ? 1024 : 640), 0, cuda_stream_of(e)>>>(o);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    case Form::Post:
        const auto tiles = std::int64_t(o.columns) * (D / p.hidden_tile);
        for (std::int64_t offset = 0; offset < tiles; offset += GridLimit) {
            const auto count = static_cast<unsigned>(std::min(GridLimit, tiles - offset));
            if (p.output_vector == 8) {
                if (p.method == Method::StreamingPost)
                    post_register_kernel<D, HasAux, 128, 8, true>
                        <<<count, 128, 0, cuda_stream_of(e)>>>(o, offset);
                else
                    post_register_kernel<D, HasAux, 128, 8>
                        <<<count, 128, 0, cuda_stream_of(e)>>>(o, offset);
            } else if (p.output_vector == 4) {
                if (p.output_threads == 128)
                    post_vector_kernel<D, HasAux, 128, 4>
                        <<<count, 128, 0, cuda_stream_of(e)>>>(o, offset);
                else if (p.method == Method::StreamingPost)
                    post_vector_kernel<D, HasAux, 256, 4, true>
                        <<<count, 256, 0, cuda_stream_of(e)>>>(o, offset);
                else
                    post_vector_kernel<D, HasAux, 256, 4>
                        <<<count, 256, 0, cuda_stream_of(e)>>>(o, offset);
            } else if (p.output_vector == 2) {
                post_register_kernel<D, HasAux, 128, 2>
                    <<<count, 128, 0, cuda_stream_of(e)>>>(o, offset);
            } else {
                post_kernel<D, HasAux, 512><<<count, 512, 0, cuda_stream_of(e)>>>(o, offset);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace

void launch(Form form, const Dispatch& dispatch, const ExecutionView& e) {
    const auto& [o, p, scratch] = dispatch;
    // Validation requires next_pre whenever external_pre_mix is present.
    const bool extended = o.next_pre || o.parameters.round_pre_collapse_to_bf16 ||
                          o.collapse_pre_mix || o.round_collapse_to_bf16 ||
                          o.collapsed_pre_norm_out;
    auto submit = [&]<bool Extended, bool HasAux>() {
        if (p.method == Method::Generic) {
            launch_generic<Extended, HasAux>(form, o, scratch, e);
            return;
        }
        auto run = [&]<int D>() {
            if (o.gamma_type == DType::FP32)
                launch_typed<D, float, Extended, HasAux>(form, o, p, scratch, e);
            else
                launch_typed<D, __nv_bfloat16, Extended, HasAux>(form, o, p, scratch, e);
        };
        if (o.geometry.hidden == 4096)
            run.template operator()<4096>();
        else
            run.template operator()<5120>();
    };
    if (extended) {
        if (o.aux) submit.template operator()<true, true>();
        else submit.template operator()<true, false>();
    } else {
        if (o.aux) submit.template operator()<false, true>();
        else submit.template operator()<false, false>();
    }
}
} // namespace ninfer::ops::sm12x::residual::mhc
