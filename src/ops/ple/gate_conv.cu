#include "ops/ple/operands.h"
#include "ops/ple/composition.h"
#include "core/platform.h"
#include "core/layout.h"
#include "ops/ple/gate_kernel.cuh"

#include <cooperative_groups.h>

namespace ninfer::ops::detail::ple {
namespace {
bool compact_gate(int features) { return NINFER_TARGET_SPARK && features == kFeatures128; }

bool cluster_window(int features, int tokens, int batch) {
    const auto columns = std::int64_t(tokens) * batch;
    if (compact_gate(features)) return tokens <= 8 && columns <= 32;
    return columns <= 8;
}

struct GateConvWorkspace {
    Tensor gated, scales;
    PleConvRecordWindowView records;
};

template <class Arena>
GateConvWorkspace gate_conv_workspace(Arena& arena, int h, int t, int b, bool update) {
    GateConvWorkspace work{};
    if (!cluster_window(h, t, b)) {
        if (compact_gate(h))
            work.scales = arena.alloc(DType::FP32, {kStreams, t, b});
        else
            work.gated = arena.alloc(DType::BF16, {h, kStreams, t, b});
        if (update) {
            work.records.values = arena.alloc(DType::BF16, {h * kStreams, t, b});
            if (!compact_gate(h)) work.records.offsets = arena.alloc(DType::I32, {b});
        }
    }
    return work;
}

struct FusedArguments {
    GateArguments gate;
    const __nv_bfloat16 *kernel, *history, *weight;
    __nv_bfloat16 *updated, *normalized, *after;
    const std::int64_t *source, *destination;
    const std::int32_t* live;
    float epsilon;
};

// One cluster owns a batch row and stream. Each CTA publishes its token's
// represented N in shared memory for the other convolution taps.
template <int H, int Width, int Cluster, int Block>
__global__
__launch_bounds__(Block) void gate_conv_kernel(const __grid_constant__ FusedArguments a) {
    constexpr int items    = (H + Block * Width - 1) / (Block * Width);
    constexpr int channels = H * kStreams;
    using Vec              = common::Bf16Vector<Width>;
    __shared__ __align__(16) __nv_bfloat16 recent[H];
    __shared__ float sums[Block / 32], inverse;

    const auto cluster = cooperative_groups::this_cluster();
    const int t        = Cluster == 1 ? 0 : cluster.block_rank();
    const int s = blockIdx.x / Cluster, b = blockIdx.y;
    const auto& g   = a.gate;
    const int count = g.valid[b];
    const auto base = (std::int64_t(b) * g.tokens + t) * channels + s * H;

    Vec gated[items], values[items]{};
    if (t < count) {
        gate_column<H, Block, Width>(g, b, t, s, base, [&](int i, int d, Vec u, Vec n) {
            gated[i] = u;
            n.store(recent + d);
            if (g.records)
                n.store(g.records + b * g.record_batch +
                        (std::int64_t(g.offsets[b]) + t) * g.record_token + s * H + d);
        });
    }
    if constexpr (Cluster > 1) cluster.sync();

    const bool update   = a.after && (!a.live || a.live[b]);
    const auto* history = count || update ? a.history + a.source[b] / 2 + s * H : nullptr;
    const auto column   = [&](int pos) -> const __nv_bfloat16* {
        if (pos < 0) return history + (pos + kHistory) * channels;
        if constexpr (Cluster > 1) {
            if (pos != t) return cluster.map_shared_rank(recent, pos);
        }
        return recent;
    };

    float yy = 0.f;
    if (t < count) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const int d = (threadIdx.x + i * Block) * Width;
            if (d >= H) continue;
            float conv[Width]{};
#pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                const auto n = Vec::load(column(t - kHistory + 3 * tap) + d);
                const auto w = Vec::load(a.kernel + tap * channels + s * H + d);
#pragma unroll
                for (int j = 0; j < Width; ++j)
                    conv[j] =
                        fmaf(__bfloat162float(w.word[j]), __bfloat162float(n.word[j]), conv[j]);
            }
            const auto h = Vec::load(g.residual + base + d);
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                values[i].word[j] =
                    __float2bfloat16_rn(__bfloat162float(h.word[j]) +
                                        __bfloat162float(gated[i].word[j]) + common::silu(conv[j]));
                const float y = __bfloat162float(values[i].word[j]);
                yy            = fmaf(y, y, yy);
            }
        }
        if (a.normalized) {
            yy = common::block_reduce_sum<Block>(yy, sums);
            if (threadIdx.x == 0) inverse = rsqrtf(yy / H + a.epsilon);
            __syncthreads();
        }
    }
    if (t < g.tokens) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const int d = (threadIdx.x + i * Block) * Width;
            if (d >= H) continue;
            values[i].store(a.updated + base + d);
            if (a.normalized) {
                Vec z{};
                if (t < count) {
                    const auto w = Vec::load(a.weight + s * H + d);
#pragma unroll
                    for (int j = 0; j < Width; ++j)
                        z.word[j] =
                            __float2bfloat16_rn(__bfloat162float(values[i].word[j]) * inverse *
                                                (1.f + __bfloat162float(w.word[j])));
                }
                z.store(a.normalized + base + d);
            }
        }
    }

    auto* after = update ? a.after + a.destination[b] / 2 + s * H : nullptr;
    if constexpr (Cluster == 1) {
        // Each lane shifts its own features in ascending order for an aliased history.
        if (update) {
            for (int j = 0; j < kHistory; ++j)
                for (int d = threadIdx.x * Width; d < H; d += Block * Width)
                    Vec::load(column(count - kHistory + j) + d).store(after + j * channels + d);
        }
    } else {
        constexpr int columns_per_cta = (kHistory + Cluster - 1) / Cluster;
        Vec tail[columns_per_cta][items];
        if (update) {
#pragma unroll
            for (int c = 0; c < columns_per_cta; ++c) {
                const int j = c * Cluster + t;
                if (j >= kHistory) continue;
                const auto* from = column(count - kHistory + j);
#pragma unroll
                for (int i = 0; i < items; ++i) {
                    const int d = (threadIdx.x + i * Block) * Width;
                    if (d < H) tail[c][i] = Vec::load(from + d);
                }
            }
        }
        // Finish every remote shared read and snapshot aliased source history
        // before any CTA can exit or overwrite a destination column.
        cluster.sync();
        if (update) {
#pragma unroll
            for (int c = 0; c < columns_per_cta; ++c) {
                const int j = c * Cluster + t;
                if (j >= kHistory) continue;
#pragma unroll
                for (int i = 0; i < items; ++i) {
                    const int d = (threadIdx.x + i * Block) * Width;
                    if (d < H) tail[c][i].store(after + j * channels + d);
                }
            }
        }
    }
}

template <int H, int Width, int Cluster, int Block>
void launch_window(const FusedArguments& a, cudaStream_t stream) {
    const dim3 grid(Cluster * kStreams, a.gate.batch);
    if constexpr (Cluster == 1) {
        gate_conv_kernel<H, Width, 1, Block><<<grid, Block, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    } else {
        cudaLaunchAttribute attr{};
        attr.id             = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {Cluster, 1, 1};
        cudaLaunchConfig_t config{};
        config.gridDim  = grid;
        config.blockDim = dim3(Block);
        config.stream   = stream;
        config.attrs    = &attr;
        config.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, gate_conv_kernel<H, Width, Cluster, Block>, a));
    }
}

template <int H>
void launch_fused(const FusedArguments& a, bool wide, cudaStream_t stream) {
    const auto launch = [&]<int Cluster>() {
        if (wide) {
            if constexpr (NINFER_TARGET_SPARK && H == kFeatures128 && Cluster > 1)
                if (a.after) return launch_window<H, 4, Cluster, 512>(a, stream);
            launch_window<H, 8, Cluster, 256>(a, stream);
        } else {
            launch_window<H, 1, Cluster, 256>(a, stream);
        }
    };
    if (a.gate.tokens == 1) return launch.template operator()<1>();
    if (a.gate.tokens == 2) return launch.template operator()<2>();
    if (a.gate.tokens <= 4) return launch.template operator()<4>();
    launch.template operator()<8>();
}
} // namespace
} // namespace ninfer::ops::detail::ple

namespace ninfer::ops {
std::size_t ple_gate_conv_add_workspace_capacity_bytes(int features, int max_tokens, int max_batch,
                                                       bool update_history) {
    using namespace detail::ple;
    if ((features != kFeatures128 && features != kFeatures160) || max_tokens <= 0 || max_batch <= 0)
        throw std::invalid_argument("PLE: invalid gate-convolution workspace geometry");
    WorkspaceLayoutBuilder layout;
    gate_conv_workspace(layout, features, max_tokens, max_batch, update_history);
    return layout.peak_bytes();
}

void ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                       const PleGateParameters& parameters, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const std::variant<PleConvRecordWindowView, PleConvStateUpdate>& destination,
                       Tensor& updated, const PleConvNormOutput* norm, MemoryArena& workspace,
                       CudaExecutionView execution) {
    using namespace detail::ple;
    const auto* records = std::get_if<PleConvRecordWindowView>(&destination);
    const auto* state   = std::get_if<PleConvStateUpdate>(&destination);
    validate_gate_conv(projected, residual, parameters, kernel, batch, before, records, state,
                       updated, norm, execution);
    if (!cluster_window(residual.ne[0], residual.ne[2], residual.ne[3])) {
        common::operand::device(workspace.device(), execution.device(), "ple_gate_conv_add",
                                "workspace");
        auto scope = workspace.scope();
        auto work  = gate_conv_workspace(workspace, residual.ne[0], residual.ne[2], residual.ne[3],
                                         state != nullptr);
        if (records) work.records = *records;
        if (compact_gate(residual.ne[0])) {
            // The private gate scale is enough to reproduce the rounded U.
            // N remains materialized for the causal taps and history update.
            gate_for_conv(projected, residual, parameters, batch, work.records, work.scales,
                          execution);
            conv_from_gate(residual, projected.value, work.scales, kernel, batch, before,
                           work.records, updated, norm, execution);
        } else {
            if (state)
                CUDA_CHECK(cudaMemsetAsync(work.records.offsets.data, 0,
                                           work.records.offsets.bytes(), execution.stream()));
            ple_gate(projected, residual, parameters, batch, work.records, work.gated, execution);
            if (norm) {
                auto z = norm->normalized;
                ple_conv_add_norm(residual, work.gated, kernel, batch, before, work.records,
                                  norm->weight, norm->epsilon, updated, z, execution);
            } else
                ple_conv_add(residual, work.gated, kernel, batch, before, work.records, updated,
                             execution);
        }
        if (state)
            ple_state_extract(before, {work.records.values, batch.valid_columns},
                              batch.valid_columns, state->after, state->live_rows, execution);
        return;
    }
    const FusedArguments args{
        gate_arguments(projected, residual, parameters, batch, records, nullptr),
        static_cast<const __nv_bfloat16*>(kernel.data),
        common::operand::state_field_base<const __nv_bfloat16>(before.history),
        norm ? static_cast<const __nv_bfloat16*>(norm->weight.data) : nullptr,
        static_cast<__nv_bfloat16*>(updated.data),
        norm ? static_cast<__nv_bfloat16*>(norm->normalized.data) : nullptr,
        state ? common::operand::state_field_base<__nv_bfloat16>(state->after.history) : nullptr,
        static_cast<const std::int64_t*>(before.history.records.byte_offsets.data),
        state ? static_cast<const std::int64_t*>(state->after.history.records.byte_offsets.data)
              : nullptr,
        state ? static_cast<const std::int32_t*>(state->live_rows.data) : nullptr,
        norm ? norm->epsilon : 0.f};
    bool wide =
        field_aligned(before.history, 16) && (!state || field_aligned(state->after.history, 16));
    for (const Tensor* tensor :
         {&projected.key, &projected.value, &parameters.norm_key, &parameters.norm_query,
          &parameters.norm_conv, &kernel, norm ? &norm->weight : nullptr,
          records ? &records->values : nullptr}) {
        if (!tensor) continue;
        wide &= vector_aligned(*tensor, 16);
    }
    if (residual.ne[0] == kFeatures128)
        launch_fused<kFeatures128>(args, wide, execution.stream());
    else
        launch_fused<kFeatures160>(args, wide, execution.stream());
}
} // namespace ninfer::ops
