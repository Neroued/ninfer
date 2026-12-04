#pragma once

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"

#include <algorithm>
#include <cstring>

namespace ninfer::ops::detail::gdn_projected_pairs {

inline constexpr int kTokensPerGroup = 4;

using Pair = __nv_bfloat162;

template <int Pairs>
struct alignas(4 * Pairs) Pack {
    static constexpr int kPairs  = Pairs;
    static constexpr int kValues = 2 * Pairs;
    Pair pairs[Pairs];
};

template <class Word>
struct History {
    Word oldest, previous, newest;

    template <int Channels>
    __device__ __forceinline__ static History load(const Word* row) {
        return {row[0], row[Channels], row[2 * Channels]};
    }
};

template <int Channels, class Word>
struct SnapshotPairs {
    Word* data;
    const std::int32_t* bases;

    struct Row {
        Word* first;

        __device__ __forceinline__ static void store(Word* dst, Word val) {
            if constexpr (Word::kPairs == 2) {
                // Stream the three published columns while the projected input is still in use.
                uint2 bits;
                memcpy(&bits, &val, sizeof(bits));
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(dst), "r"(bits.x),
                             "r"(bits.y)
                             : "memory");
            } else {
                *dst = val;
            }
        }

        __device__ __forceinline__ void write(int token, History<Word> history) const {
            auto* slot = first + std::int64_t(token) * (3 * Channels);
            store(slot, history.oldest);
            store(slot + Channels, history.previous);
            store(slot + 2 * Channels, history.newest);
        }
    };

    __device__ __forceinline__ Row row(int batch, int channel, int valid) const {
        return {valid > 0 ? data + std::int64_t(bases[batch]) * (3 * Channels) + channel : nullptr};
    }
};

struct NoHistoryPairs {
    template <class Word>
    __device__ __forceinline__ void write(int, History<Word>) const {}
};

template <int Channels, bool Full, class Word, class Publish>
__device__ __forceinline__ void convolve_window(const Word* current, History<Word> history, Word w0,
                                                Word w1, Word w2, Word w3,
                                                CausalConvOutputColumn<Word> destination, int first,
                                                int live, int count, Publish publish) {
#pragma unroll
    for (int offset = 0; offset < kTokensPerGroup; ++offset) {
        if constexpr (!Full) {
            if (offset >= count) break;
            if (offset >= live) {
                *destination.at(offset) = Word{};
                continue;
            }
        }
        const Word p = current[std::int64_t(offset) * Channels];
        Word result;
#pragma unroll
        for (int i = 0; i < Word::kPairs; ++i) {
            const Pair a         = w0.pairs[i];
            const Pair b         = w1.pairs[i];
            const Pair c         = w2.pairs[i];
            const Pair d         = w3.pairs[i];
            const Pair oldest    = history.oldest.pairs[i];
            const Pair previous  = history.previous.pairs[i];
            const Pair newest    = history.newest.pairs[i];
            const Pair projected = p.pairs[i];
            const auto low       = causal_conv4_silu(
                __low2float(a), __low2float(b), __low2float(c), __low2float(d), __low2float(oldest),
                __low2float(previous), __low2float(newest), __low2float(projected));
            const auto high =
                causal_conv4_silu(__high2float(a), __high2float(b), __high2float(c),
                                  __high2float(d), __high2float(oldest), __high2float(previous),
                                  __high2float(newest), __high2float(projected));
            result.pairs[i] = __halves2bfloat162(low, high);
        }
        *destination.at(offset) = result;
        history                 = {history.previous, history.newest, p};
        publish.write(first + offset, history);
    }
}

template <class Geometry, int ChannelThreads, int TokenGroups, bool Snapshot, class Word>
__global__ __launch_bounds__(ChannelThreads* TokenGroups) void projected_conv_kernel(
    const Word* projected, const Word* weight, const Word* state,
    const std::int64_t* source_offsets, const std::int32_t* valid_columns, Word* query, Word* key,
    Word* value, int width, std::int64_t work_items,
    SnapshotPairs<Geometry::channels / Word::kValues, Word> snapshots) {
    constexpr int kChannels  = Geometry::channels / Word::kValues;
    constexpr int kTokenTile = TokenGroups * kTokensPerGroup;
    const int group          = threadIdx.x / ChannelThreads;
    const int row            = blockIdx.x * ChannelThreads + threadIdx.x % ChannelThreads;
    const CausalConvSplitOutput3<Word, Geometry::query_rows / Word::kValues,
                                 Geometry::key_rows / Word::kValues,
                                 Geometry::value_rows / Word::kValues>
        output{query, key, value};
    const auto destination  = output.column(row);
    const int tiles_per_row = 1 + (width - 1) / kTokenTile;
    const Word w0           = weight[row];
    const Word w1           = weight[kChannels + row];
    const Word w2           = weight[2 * kChannels + row];
    const Word w3           = weight[3 * kChannels + row];

    for (std::int64_t work = blockIdx.y; work < work_items; work += gridDim.y) {
        const int batch           = Snapshot ? work : work / tiles_per_row;
        const std::int64_t column = std::int64_t(batch) * width;
        const int valid           = valid_columns == nullptr ? width : valid_columns[batch];
        const auto* input         = projected + column * kChannels + row;

        const auto load_initial = [&] {
            return History<Word>::template load<kChannels>(
                state + source_offsets[batch] / std::int64_t(sizeof(Word)) + row);
        };
        const auto run = [&](std::int64_t start, History<Word> initial, auto publish) {
            if (start >= width) return;
            const int first = start;
            const int count = min(kTokensPerGroup, width - first);
            const int live  = min(count, valid - first);
            const CausalConvOutputColumn<Word> output_window{destination.at(column + first),
                                                             destination.rows};
            if (live <= 0) {
                for (int offset = 0; offset < count; ++offset) *output_window.at(offset) = Word{};
                return;
            }
            const auto* current = input + std::int64_t(first) * kChannels;
            const History<Word> history =
                first == 0 ? initial
                           : History<Word>::template load<kChannels>(current - 3 * kChannels);
            if (live == kTokensPerGroup)
                convolve_window<kChannels, true>(current, history, w0, w1, w2, w3, output_window,
                                                 first, live, count, publish);
            else
                convolve_window<kChannels, false>(current, history, w0, w1, w2, w3, output_window,
                                                  first, live, count, publish);
        };

        if constexpr (Snapshot) {
            History<Word> initial{};
            if (!group && valid > 0) initial = load_initial();
            // The source may be any slot in this reservation. Every reader must finish
            // before any token group overwrites a slot for these channels.
            __syncthreads();
            const auto publish = snapshots.row(batch, row, valid);
            if constexpr (Word::kPairs == 2) {
                if (valid == width && width % kTokensPerGroup == 0) {
                    for (std::int64_t first = group * kTokensPerGroup; first < width;
                         first += kTokenTile) {
                        const auto* current = input + first * kChannels;
                        const auto history =
                            first == 0
                                ? initial
                                : History<Word>::template load<kChannels>(current - 3 * kChannels);
                        convolve_window<kChannels, true>(
                            current, history, w0, w1, w2, w3,
                            {destination.at(column + first), destination.rows}, int(first),
                            kTokensPerGroup, kTokensPerGroup, publish);
                    }
                    continue;
                }
            }
            for (std::int64_t first = group * kTokensPerGroup; first < width; first += kTokenTile)
                run(first, initial, publish);
        } else {
            const auto first = (work % tiles_per_row) * kTokenTile + group * kTokensPerGroup;
            History<Word> initial{};
            if (first == 0 && valid > 0) initial = load_initial();
            run(first, initial, NoHistoryPairs{});
        }
    }
}

struct SnapshotDestination {
    void* data;
    const std::int32_t* bases;
};

template <class Geometry, int ChannelThreads, int TokenGroups, bool Snapshot, int Pairs = 1>
void launch(const Tensor& projected, const Tensor& weight, const ConstStateFieldView& state,
            const Tensor& valid, Tensor& query, Tensor& key, Tensor& value,
            SnapshotDestination snapshots, cudaStream_t stream) {
    using Word = Pack<Pairs>;
    static_assert(Geometry::channels % (Word::kValues * ChannelThreads) == 0);
    constexpr int kThreads   = ChannelThreads * TokenGroups;
    constexpr int kTokenTile = TokenGroups * kTokensPerGroup;
    const int width          = projected.ne[1];
    const auto work_items =
        std::int64_t(projected.ne[2]) * (Snapshot ? 1 : 1 + (width - 1) / kTokenTile);
    const dim3 grid(Geometry::channels / (Word::kValues * ChannelThreads),
                    std::min<std::int64_t>(work_items, 65535));
    projected_conv_kernel<Geometry, ChannelThreads, TokenGroups, Snapshot, Word>
        <<<grid, kThreads, 0, stream>>>(
            static_cast<const Word*>(projected.data), static_cast<const Word*>(weight.data),
            reinterpret_cast<const Word*>(
                static_cast<const std::byte*>(state.records.storage.data) +
                state.field.tensor.region.offset),
            static_cast<const std::int64_t*>(state.records.byte_offsets.data),
            static_cast<const std::int32_t*>(valid.data), static_cast<Word*>(query.data),
            static_cast<Word*>(key.data), static_cast<Word*>(value.data), width, work_items,
            {static_cast<Word*>(snapshots.data), snapshots.bases});
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::gdn_projected_pairs
