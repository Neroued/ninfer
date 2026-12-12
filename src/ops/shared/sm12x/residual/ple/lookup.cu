#include "shared/sm12x/residual/ple/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "ninfer/core/weight_view.h"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::sm12x::residual::ple {
namespace {

constexpr int kHeads     = kPleNgramHeads;
constexpr int kMaxShards = 128;

enum class FormatKind : std::uint8_t {
    Nf4PagedG16 = 0,
    Q8PagedG32  = 1,
    Q8RowSplit  = 2,
    Bf16Contig  = 3,
};

struct ShardDesc {
    const std::uint8_t* data;
    const std::uint16_t* aux; // NF4 decode LUT [16, 128] or Q8 RowSplit FP16 scales
    std::uint32_t begin;
    std::uint32_t rows;
};

struct HashHead {
    std::uint64_t reciprocal;
    std::uint32_t vocab;
    std::uint32_t offset;
    int first;
    int last;
};

struct LookupArgs {
    const std::int32_t* ids;
    const std::int32_t* valid;
    const std::uint8_t* tail_base;
    const std::int64_t* state_offsets;
    const std::int32_t* cu_seqlens;
    std::uint32_t* out;
    std::int64_t id_stride;
    int tokens;
    int batch;
    int num_seqs;
    int width;
    int code_row_stride;
    int scale_row_stride;
    int eos;
    std::uint64_t multipliers[3];
    HashHead heads[kHeads];
    ShardDesc shards[kMaxShards];
    std::uint32_t shard_rows;
    std::uint32_t shard_reciprocal;
};

static_assert(sizeof(LookupArgs) <= 4096);

__device__ __forceinline__ std::uint32_t hash_row_dev(std::uint64_t word, const HashHead& head) {
    const bool negative     = (word >> 63) != 0;
    const auto magnitude    = negative ? (0ULL - word) : word;
    std::uint64_t remainder = 0;
    if (head.vocab != 1U) {
        const auto quotient = __umul64hi(magnitude, head.reciprocal);
        remainder           = magnitude - quotient * head.vocab;
        if (remainder >= head.vocab) { remainder -= head.vocab; }
        if (negative && remainder != 0U) { remainder = head.vocab - remainder; }
    }
    return head.offset + static_cast<std::uint32_t>(remainder);
}

__device__ __forceinline__ int find_seq_from_cu(const std::int32_t* cu, int num_seqs, int col) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= col) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ int locate_shard(const LookupArgs& a, const HashHead& head,
                                            std::uint32_t row) {
    if (a.shard_rows > 0U) {
        if (row >= a.shards[0].begin) {
            const std::uint32_t relative = row - a.shards[0].begin;
            std::uint32_t candidate      = __umulhi(relative, a.shard_reciprocal);
            candidate += (relative - candidate * a.shard_rows >= a.shard_rows) ? 1U : 0U;
            if (candidate < static_cast<std::uint32_t>(head.last) &&
                candidate >= static_cast<std::uint32_t>(head.first) &&
                row - a.shards[candidate].begin < a.shards[candidate].rows) {
                return static_cast<int>(candidate);
            }
        }
        return -1;
    }
    int first = head.first;
    int last  = head.last;
    while (first < last) {
        const int mid = (first + last) >> 1;
        if (a.shards[mid].begin <= row) {
            first = mid + 1;
        } else {
            last = mid;
        }
    }
    const int candidate = first - 1;
    if (candidate >= head.first && row - a.shards[candidate].begin < a.shards[candidate].rows) {
        return candidate;
    }
    return -1;
}

__device__ __forceinline__ uint2 decode_q8x4_to_bf16x4(std::uint32_t q4, float sc) {
    const auto c0 = static_cast<std::int8_t>(q4 & 0xFFU);
    const auto c1 = static_cast<std::int8_t>((q4 >> 8) & 0xFFU);
    const auto c2 = static_cast<std::int8_t>((q4 >> 16) & 0xFFU);
    const auto c3 = static_cast<std::int8_t>((q4 >> 24) & 0xFFU);
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(c0) * sc,
                                                    static_cast<float>(c1) * sc);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(c2) * sc,
                                                    static_cast<float>(c3) * sc);
    uint2 out;
    out.x = *reinterpret_cast<const std::uint32_t*>(&p0);
    out.y = *reinterpret_cast<const std::uint32_t*>(&p1);
    return out;
}

template <FormatKind Fmt, int StaticWidth, int Warps, bool Ragged>
__global__ __launch_bounds__(Warps * 32) void lookup_kernel(const __grid_constant__ LookupArgs a) {
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int W          = StaticWidth > 0 ? StaticWidth : a.width;
    const std::int64_t tasks = static_cast<std::int64_t>(a.tokens) * a.batch * kHeads;

    for (std::int64_t task = static_cast<std::int64_t>(blockIdx.x) * Warps + warp; task < tasks;
         task += static_cast<std::int64_t>(gridDim.x) * Warps) {
        const int head_index   = static_cast<int>(task % kHeads);
        const std::int64_t col = task / kHeads;
        const auto& head       = a.heads[head_index];

        int owner         = -1;
        std::uint32_t row = 0U;
        if (lane == 0 && head.first < head.last) {
            int b = 0;
            int t = 0;
            bool active = true;
            const std::int32_t* ids = nullptr;
            if constexpr (Ragged) {
                b   = find_seq_from_cu(a.cu_seqlens, a.num_seqs, static_cast<int>(col));
                t   = static_cast<int>(col) - a.cu_seqlens[b];
                ids = a.ids + a.cu_seqlens[b];
            } else {
                b      = static_cast<int>(col / a.tokens);
                t      = static_cast<int>(col % a.tokens);
                active = (t < a.valid[b]);
                ids    = a.ids + static_cast<std::int64_t>(b) * a.id_stride;
            }
            if (active) {
                const std::int32_t x_i = ids[t];
                std::int32_t p_i = t >= 1 ? ids[t - 1] : a.eos;
                std::int32_t o_i = t >= 2 ? ids[t - 2] : a.eos;
                if (t < 2) {
                    const auto offset = a.state_offsets[b];
                    if (offset != static_cast<std::int64_t>(context::kInvalidByteOffset)) {
                        const auto* tail = reinterpret_cast<const std::int32_t*>(a.tail_base + offset);
                        if (t == 0) { p_i = tail[1]; }
                        o_i = tail[t];
                    }
                }
                if (p_i == a.eos) { o_i = a.eos; }
                std::uint64_t word =
                    (static_cast<std::uint64_t>(static_cast<std::int64_t>(x_i)) * a.multipliers[0]) ^
                    (static_cast<std::uint64_t>(static_cast<std::int64_t>(p_i)) * a.multipliers[1]);
                if (head_index >= 8) {
                    word ^= static_cast<std::uint64_t>(static_cast<std::int64_t>(o_i)) *
                            a.multipliers[2];
                }
                row   = hash_row_dev(word, head);
                owner = locate_shard(a, head, row);
            }
        }

        owner = __shfl_sync(0xFFFFFFFFU, owner, 0);
        row   = __shfl_sync(0xFFFFFFFFU, row, 0);

        if constexpr (Fmt == FormatKind::Nf4PagedG16) {
            const int row_bytes     = (W * 9) / 16;
            const int rows_per_page = 4096 / row_bytes;
            const std::uint8_t* encoded  = nullptr;
            const std::uint16_t* decode  = nullptr;
            if (owner >= 0) {
                const auto& sh         = a.shards[owner];
                const std::uint32_t lr = row - sh.begin;
                encoded = sh.data + static_cast<std::uint64_t>(lr / rows_per_page) * 4096ULL +
                          static_cast<std::uint64_t>(lr % rows_per_page) *
                              static_cast<std::uint64_t>(row_bytes);
                decode = sh.aux;
            }
            if constexpr (StaticWidth == 128) {
                uint2 words{0U, 0U};
                if (decode != nullptr) {
                    const std::uint16_t codes =
                        (reinterpret_cast<std::uintptr_t>(encoded) & 1U)
                            ? static_cast<std::uint16_t>((int(encoded[2 * lane + 1]) << 8) |
                                                         encoded[2 * lane])
                            : reinterpret_cast<const std::uint16_t*>(encoded)[lane];
                    const std::uint16_t* lut = decode + static_cast<int>(encoded[64 + (lane >> 2)]) * 16;
                    words.x = static_cast<std::uint32_t>(lut[codes & 15U]) |
                              (static_cast<std::uint32_t>(lut[(codes >> 4) & 15U]) << 16);
                    words.y = static_cast<std::uint32_t>(lut[(codes >> 8) & 15U]) |
                              (static_cast<std::uint32_t>(lut[codes >> 12]) << 16);
                }
                reinterpret_cast<uint2*>(a.out)[task * 32 + lane] = words;
            } else {
                const int pairs = W / 2;
                for (int pair = lane; pair < pairs; pair += 32) {
                    std::uint32_t value = 0U;
                    if (decode != nullptr) {
                        const std::uint8_t c  = encoded[pair];
                        const std::uint8_t sc = encoded[pairs + (pair >> 3)];
                        const std::uint16_t* lut = decode + static_cast<int>(sc) * 16;
                        value = static_cast<std::uint32_t>(lut[c & 15U]) |
                                (static_cast<std::uint32_t>(lut[c >> 4]) << 16);
                    }
                    a.out[task * pairs + pair] = value;
                }
            }
        } else if constexpr (Fmt == FormatKind::Q8PagedG32) {
            const int row_bytes     = W + (W / 32) * 2;
            const int rows_per_page = 4096 / row_bytes;
            const std::uint8_t* codes    = nullptr;
            const std::uint16_t* scales  = nullptr;
            if (owner >= 0) {
                const auto& sh         = a.shards[owner];
                const std::uint32_t lr = row - sh.begin;
                const std::uint8_t* base =
                    sh.data + static_cast<std::uint64_t>(lr / rows_per_page) * 4096ULL +
                    static_cast<std::uint64_t>(lr % rows_per_page) *
                        static_cast<std::uint64_t>(row_bytes);
                codes  = base;
                scales = reinterpret_cast<const std::uint16_t*>(base + W);
            }
            const int quads = W / 4;
            const bool aligned4 = (reinterpret_cast<std::uintptr_t>(codes) & 3U) == 0U;
            for (int q = lane; q < quads; q += 32) {
                uint2 words{0U, 0U};
                if (codes != nullptr) {
                    std::uint32_t q4 = 0U;
                    if (aligned4) {
                        q4 = common::load_ldg<std::uint32_t>(codes + q * 4);
                    } else {
                        const auto lo = common::load_ldg<std::uint16_t>(codes + q * 4);
                        const auto hi = common::load_ldg<std::uint16_t>(codes + q * 4 + 2);
                        q4            = static_cast<std::uint32_t>(lo) |
                                        (static_cast<std::uint32_t>(hi) << 16);
                    }
                    const __half hsc =
                        __ushort_as_half(common::load_ldg<std::uint16_t>(scales + (q >> 3)));
                    words = decode_q8x4_to_bf16x4(q4, __half2float(hsc));
                }
                reinterpret_cast<uint2*>(a.out)[task * quads + q] = words;
            }
        } else if constexpr (Fmt == FormatKind::Q8RowSplit) {
            const std::uint8_t* codes   = nullptr;
            const std::uint16_t* scales = nullptr;
            if (owner >= 0) {
                const auto& sh         = a.shards[owner];
                const std::uint32_t lr = row - sh.begin;
                codes  = sh.data + static_cast<std::uint64_t>(lr) *
                                       static_cast<std::uint64_t>(a.code_row_stride);
                scales = sh.aux + static_cast<std::uint64_t>(lr) *
                                      static_cast<std::uint64_t>(a.scale_row_stride);
            }
            const int quads = W / 4;
            for (int q = lane; q < quads; q += 32) {
                uint2 words{0U, 0U};
                if (codes != nullptr) {
                    const std::uint32_t q4 = common::load_ldg<std::uint32_t>(codes + q * 4);
                    const __half hsc =
                        __ushort_as_half(common::load_ldg<std::uint16_t>(scales + (q >> 3)));
                    words = decode_q8x4_to_bf16x4(q4, __half2float(hsc));
                }
                reinterpret_cast<uint2*>(a.out)[task * quads + q] = words;
            }
        } else { // FormatKind::Bf16Contig
            const std::uint8_t* src = nullptr;
            if (owner >= 0) {
                const auto& sh         = a.shards[owner];
                const std::uint32_t lr = row - sh.begin;
                src = sh.data + static_cast<std::uint64_t>(lr) * static_cast<std::uint64_t>(W) * 2ULL;
            }
            const int quads = W / 4;
            for (int q = lane; q < quads; q += 32) {
                uint2 words{0U, 0U};
                if (src != nullptr) {
                    words = common::load_ldg<uint2>(src + q * 8);
                }
                reinterpret_cast<uint2*>(a.out)[task * quads + q] = words;
            }
        }
    }
}

template <FormatKind Fmt, int StaticWidth, bool Ragged>
void dispatch_warps(const LookupArgs& a, const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const std::int64_t columns = static_cast<std::int64_t>(a.tokens) * a.batch;
    const std::int64_t tasks   = columns * kHeads;
    const auto launch          = [&]<int Warps>() {
        const int blocks = static_cast<int>(std::min<std::int64_t>(
            (tasks + Warps - 1) / Warps, static_cast<std::int64_t>(hw.sm_count) * 16));
        lookup_kernel<Fmt, StaticWidth, Warps, Ragged>
            <<<blocks, Warps * 32, 0, stream>>>(a);
    };
    if (columns <= 8) {
        launch.template operator()<1>();
    } else if (columns < 1024) {
        launch.template operator()<4>();
    } else {
        launch.template operator()<8>();
    }
    CUDA_CHECK(cudaGetLastError());
}

template <FormatKind Fmt, bool Ragged>
void dispatch_width(const LookupArgs& a, const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    if (a.width == 128) {
        dispatch_warps<Fmt, 128, Ragged>(a, hw, stream);
    } else if (a.width == 160) {
        dispatch_warps<Fmt, 160, Ragged>(a, hw, stream);
    } else {
        dispatch_warps<Fmt, 0, Ragged>(a, hw, stream);
    }
}

std::uint8_t* token_tail_base(const PleTokenTailView& tail) {
    const auto& field = tail.token_ids_field;
    return reinterpret_cast<std::uint8_t*>(tail.state.arena_base.data) + field.offset_bytes +
           tail.layer_idx * field.layer_stride_bytes;
}

struct TokenTailArgs {
    const std::int32_t* ids;
    const std::int32_t* columns; // accepted_columns or cu_seqlens
    const std::int32_t* live;
    const std::uint8_t* before;
    std::uint8_t* after;
    const std::int64_t* source;
    const std::int64_t* destination;
    std::int64_t id_stride;
    int tokens;
    int num_seqs;
    std::int32_t eos;
};

template <bool Ragged>
__global__ void token_tail_extract_kernel(TokenTailArgs a) {
    constexpr auto invalid = static_cast<std::int64_t>(context::kInvalidByteOffset);
    const int s = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= a.num_seqs || (a.live && !a.live[s])) { return; }
    const auto dst = a.destination[s];
    if (dst == invalid) { return; }

    std::int64_t begin;
    int n;
    if constexpr (Ragged) {
        begin = a.columns[s];
        n     = max(0, a.columns[s + 1] - a.columns[s]);
    } else {
        begin = s * a.id_stride;
        n     = min(a.tokens, max(0, a.columns[s]));
    }

    // One thread owns both words. Finish all reads before either in-place store.
    std::int32_t first = a.eos, last = a.eos;
    if (n >= 2) {
        first = a.ids[begin + n - 2];
        last  = a.ids[begin + n - 1];
    } else {
        const auto src = a.source[s];
        if (src != invalid) {
            const auto* tail = reinterpret_cast<const std::int32_t*>(a.before + src);
            first = tail[0];
            last  = tail[1];
        }
        if (n == 1) {
            first = last;
            last  = a.ids[begin];
        }
    }
    auto* out = reinterpret_cast<std::int32_t*>(a.after + dst);
    out[0] = first;
    out[1] = last;
}

} // namespace

void launch_ngram_embedding_lookup(const Tensor& token_ids, const Tensor* valid_columns,
                                   const RaggedBatchView* ragged, const PleTokenTailView& before,
                                   const NgramHashParameters& hash, std::int32_t eos,
                                   std::span<const PleTableShard> shards, Tensor& embedding,
                                   const common::ValidatedPleLookupOperands& v,
                                   const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    LookupArgs a{};
    a.ids       = static_cast<const std::int32_t*>(token_ids.data);
    a.valid     = valid_columns ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr;
    a.tail_base = token_tail_base(before);
    a.state_offsets = static_cast<const std::int64_t*>(before.state.src_offsets.data);
    a.cu_seqlens    = ragged ? static_cast<const std::int32_t*>(ragged->cu_seqlens.data) : nullptr;
    a.out           = static_cast<std::uint32_t*>(embedding.data);
    a.id_stride     = v.is_ragged ? 0 : (token_ids.nb[1] / 4);
    a.tokens        = v.tokens;
    a.batch         = v.batch;
    a.num_seqs      = v.num_seqs;
    a.width            = v.width;
    a.code_row_stride  = v.width;
    a.scale_row_stride = v.width / 32;
    a.eos              = eos;
    for (int i = 0; i < 3; ++i) { a.multipliers[i] = hash.multipliers[i]; }

    FormatKind fmt = FormatKind::Nf4PagedG16;
    if (v.format == QType::NF4_G16_E4M3FN) {
        fmt = FormatKind::Nf4PagedG16;
    } else if (v.format == QType::Q8_G32_FP16) {
        fmt = (v.layout == QuantLayout::RowPagedG32_4K) ? FormatKind::Q8PagedG32
                                                        : FormatKind::Q8RowSplit;
    } else {
        fmt = FormatKind::Bf16Contig;
    }

    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto& sh = shards[i];
        const std::uint16_t* aux = nullptr;
        if (fmt == FormatKind::Nf4PagedG16) {
            aux = static_cast<const std::uint16_t*>(sh.nf4_decode_lut.data);
        } else if (fmt == FormatKind::Q8RowSplit) {
            const std::uint64_t shape[2]{sh.rows, sh.width};
            const auto geom    = weight_geometry(sh.format, sh.layout, shape);
            a.code_row_stride  = static_cast<int>(geom.code_bytes_per_row);
            a.scale_row_stride = static_cast<int>(geom.scale_row_bytes / 2U);
            aux                = reinterpret_cast<const std::uint16_t*>(
                reinterpret_cast<const std::uint8_t*>(sh.data.data) + geom.scale_offset);
        }
        a.shards[i] = {reinterpret_cast<const std::uint8_t*>(sh.data.data), aux, sh.row_begin,
                       sh.rows};
    }

    if (!shards.empty() && shards.front().rows > 1U) {
        const std::uint32_t count = shards.front().rows;
        const std::uint64_t first = shards.front().row_begin;
        bool consecutive          = true;
        for (std::size_t i = 1; i < shards.size(); ++i) {
            consecutive &=
                (shards[i].rows == count) && (shards[i].row_begin == first + i * count);
        }
        if (consecutive) {
            a.shard_rows       = count;
            a.shard_reciprocal = static_cast<std::uint32_t>((1ULL << 32) / count);
        }
    }

    const auto u64_max = std::numeric_limits<std::uint64_t>::max();
    for (int h = 0; h < kHeads; ++h) {
        const std::uint32_t vocab  = hash.vocab_sizes[h];
        const std::uint32_t offset = hash.offsets[h];
        const std::uint64_t end    = static_cast<std::uint64_t>(offset) + vocab;
        auto& head                 = a.heads[h];
        head.vocab                 = vocab;
        head.offset                = offset;
        head.reciprocal =
            (vocab == 1U) ? 0ULL : (u64_max / vocab + ((u64_max % vocab == vocab - 1U) ? 1ULL : 0ULL));
        head.first = static_cast<int>(shards.size());
        head.last  = head.first;
        for (int i = 0; i < static_cast<int>(shards.size()); ++i) {
            const auto& sh = a.shards[i];
            if (static_cast<std::uint64_t>(sh.begin) + sh.rows > offset && sh.begin < end) {
                head.first = std::min(head.first, i);
                head.last  = i + 1;
            }
        }
    }

    const auto run = [&]<bool Ragged>() {
        switch (fmt) {
        case FormatKind::Nf4PagedG16:
            dispatch_width<FormatKind::Nf4PagedG16, Ragged>(a, hw, stream);
            break;
        case FormatKind::Q8PagedG32:
            dispatch_width<FormatKind::Q8PagedG32, Ragged>(a, hw, stream);
            break;
        case FormatKind::Q8RowSplit:
            dispatch_width<FormatKind::Q8RowSplit, Ragged>(a, hw, stream);
            break;
        case FormatKind::Bf16Contig:
            dispatch_width<FormatKind::Bf16Contig, Ragged>(a, hw, stream);
            break;
        }
    };

    if (v.is_ragged && v.num_seqs > 1) {
        run.template operator()<true>();
    } else if (v.is_ragged && v.num_seqs == 1) {
        // Single ragged sequence: contiguous from column 0, valid = all tokens (no binary search).
        run.template operator()<true>();
    } else {
        run.template operator()<false>();
    }
}

void launch_ple_token_tail_extract(const Tensor& token_ids, const Tensor& columns,
                                   const PleTokenTailView& before, std::int32_t eos,
                                   const PleTokenTailView& after, const Tensor* live_rows,
                                   const common::PleTokenTailExtractShape& shape, cudaStream_t stream) {
    const TokenTailArgs args{
        static_cast<const std::int32_t*>(token_ids.data),
        static_cast<const std::int32_t*>(columns.data),
        live_rows ? static_cast<const std::int32_t*>(live_rows->data) : nullptr,
        token_tail_base(before), token_tail_base(after),
        static_cast<const std::int64_t*>(before.state.src_offsets.data),
        static_cast<const std::int64_t*>(after.state.dst_offsets.data),
        token_ids.nb[1] / 4, shape.tokens, shape.num_seqs, eos};
    constexpr int threads = 256;
    const int blocks = 1 + (shape.num_seqs - 1) / threads;
    if (shape.is_ragged) {
        token_tail_extract_kernel<true><<<blocks, threads, 0, stream>>>(args);
    } else {
        token_tail_extract_kernel<false><<<blocks, threads, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::residual::ple
