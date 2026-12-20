#pragma once

#include "ninfer/ops/linear.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {

template <class Schedule, int N, int K>
struct Fp8Rtx5090Schedule : Fp8ScheduleInstance<Schedule, K> {};

struct Fp8A8Budget {
    std::size_t partials  = 0;
    std::size_t workspace = 0;
};

template <int N, int K, class Schedule>
Fp8A8Budget fp8_split_k_budget(int first, int last) {
    constexpr int block_tokens = Schedule::kBlockTokens;
    constexpr int row_tiles    = N / Schedule::kBlockRows;
    constexpr int grid_limit   = common::kCudaGridYLimit;
    constexpr int wave         = Schedule::kSplitWaveCtas;
    constexpr int period       = wave / std::gcd(wave, row_tiles);
    static_assert(N % Schedule::kBlockRows == 0);

    Fp8A8Budget budget;
    const auto account = [&](int tiles, int tokens) {
        const auto plan = fp8_tma_split_k_plan<Schedule>(row_tiles * tiles, K);
        const auto bytes =
            std::size_t(plan.split_ctas) * block_tokens * Schedule::kBlockRows * sizeof(float);
        budget.partials = std::max(budget.partials, bytes);
        budget.workspace =
            std::max(budget.workspace, fp8_a8_workspace_capacity_bytes(tokens, K, bytes));
    };
    const auto account_last_period = [&](int slice, int begin, int end) {
        // A later tile count with the same final-wave residue needs at least
        // as much activation storage.
        for (int tiles = std::max(begin, end - period + 1); tiles <= end; ++tiles) {
            const auto tile_end = (std::int64_t(slice) * grid_limit + tiles) * block_tokens;
            account(tiles, static_cast<int>(std::min<std::int64_t>(last, tile_end)));
        }
    };

    const int first_tile  = (first - 1) / block_tokens;
    const int last_tile   = (last - 1) / block_tokens;
    const int first_slice = first_tile / grid_limit;
    const int last_slice  = last_tile / grid_limit;
    const int first_count = first_tile % grid_limit + 1;
    const int last_count  = last_tile % grid_limit + 1;
    if (last_slice > first_slice) {
        const int previous = last_slice - 1;
        account_last_period(previous, previous == first_slice ? first_count : 1, grid_limit);
    }
    account_last_period(last_slice, first_slice == last_slice ? first_count : 1, last_count);
    // Every extent after a full slice reuses its partial storage. Those
    // partials share the activation buffers for the whole call.
    if (last_slice > 0) account(grid_limit, last);
    return budget;
}

template <int N, int K, class Output>
struct Fp8A8Route {
    using OutputType                = Output;
    static constexpr int kInputRows = K;
    static constexpr int kLastToken = std::numeric_limits<int>::max();

    using Launch = void (*)(const Fp8A8Operands&, Output, cudaStream_t, float*);
    using Budget = Fp8A8Budget (*)(int first, int last);
    int last;
    Launch launch;
    Budget split_k_budget = nullptr;

    template <class Schedule>
    static constexpr Fp8A8Route mma(int last) {
        return {last, [](const Fp8A8Operands& p, Output out, cudaStream_t stream, float*) {
                    launch_fp8_a8_mma<Fp8Rtx5090Schedule<Schedule, N, K>>(
                        p, out, LinearIdentityEpilogue{}, stream);
                }};
    }

    template <class Schedule>
    static constexpr Fp8A8Route tma(int last) {
        Budget budget = nullptr;
        if constexpr (Schedule::kSplitWaveCtas > 0) budget = fp8_split_k_budget<N, K, Schedule>;
        return {last,
                [](const Fp8A8Operands& p, Output out, cudaStream_t stream, float* partials) {
                    launch_fp8_a8_tma_mma<Fp8Rtx5090Schedule<Schedule, N, K>>(
                        p, out, LinearIdentityEpilogue{}, stream, partials);
                },
                budget};
    }
};

template <int FirstA8, auto& Routes>
struct Fp8RowwiseDispatch {
    using Route  = std::remove_cvref_t<decltype(Routes[0])>;
    using Output = typename Route::OutputType;

    static bool uses_a8(int, int last) { return last >= FirstA8; }

    static std::size_t partial_capacity(int first, int last) {
        return interval_budget(first, last).partials;
    }

    static std::size_t capacity(LinearPolicy policy, int first, int last) {
        return allows_a8(policy) ? interval_budget(first, last).workspace : 0;
    }

    static void launch_a8(const Tensor& x, const Weight& w, Output out, Fp8A8Workspace scratch,
                          cudaStream_t stream) {
        const auto& route = select(x.ne[1]);
        launch_quantized(route, x, w, out, scratch, stream);
    }

    static void launch_split(const Tensor& x, const Weight& w, LinearPolicy policy,
                             std::span<const Tensor> outputs, MemoryArena* workspace,
                             cudaStream_t stream,
                             void (*a16)(const Fp8A16Operands&, Output, cudaStream_t)) {
        Output out{};
        for (std::size_t i = 0; i < std::size(out.data); ++i)
            out.data[i] = static_cast<__nv_bfloat16*>(outputs[i].data);
        const int tokens = x.ne[1];
        if (!allows_a8(policy) || !uses_a8(tokens, tokens))
            return a16(fp8_a16_operands(x, w), out, stream);

        const auto& route = select(tokens);
        const auto partials =
            route.split_k_budget ? route.split_k_budget(tokens, tokens).partials : 0;
        const auto scratch =
            allocate_fp8_a8_workspace(*workspace, tokens, Route::kInputRows, partials);
        launch_quantized(route, x, w, out, scratch, stream);
    }

private:
    static constexpr std::size_t route_count() { return std::size(Routes); }

    static Fp8A8Budget interval_budget(int first, int last) {
        int begin = std::max(first, FirstA8);
        Fp8A8Budget budget;
        // Index traversal instead of range-for: MSVC cannot deduce the loop variable
        // type when the array arrives through the reference NTTP (C3312).
        for (std::size_t index = 0; index < route_count(); ++index) {
            const Route& route = Routes[index];
            const int end = std::min(last, route.last);
            if (begin <= end) {
                const auto candidate =
                    route.split_k_budget
                        ? route.split_k_budget(begin, end)
                        : Fp8A8Budget{0, fp8_a8_workspace_capacity_bytes(end, Route::kInputRows)};
                budget.partials  = std::max(budget.partials, candidate.partials);
                budget.workspace = std::max(budget.workspace, candidate.workspace);
            }
            if (last <= route.last) break;
            begin = std::max(begin, route.last + 1);
        }
        return budget;
    }

    static const Route& select(int tokens) {
        for (std::size_t index = 0; index < route_count(); ++index)
            if (tokens <= Routes[index].last) return Routes[index];
        throw std::logic_error("FP8 A8 routes do not cover the token extent");
    }

    static void launch_quantized(const Route& route, const Tensor& x, const Weight& w, Output out,
                                 Fp8A8Workspace scratch, cudaStream_t stream) {
        if (x.data) launch_fp8_a8_quantize(x, w, scratch, stream);
        route.launch(fp8_a8_operands(w, scratch, x.ne[1]), out, stream, scratch.partials);
    }
};

} // namespace ninfer::ops::detail
