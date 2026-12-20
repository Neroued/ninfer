#include "launch.h"
#include "ninfer/core/execution_arena.h"
#include "factor.cuh"
#include "attention_fp8.cuh"
#include "shared/cuda/primitives/launch.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x_attn::kpool {
namespace {
enum class MlaFactorSchedule { Small, Medium, Bulk };

CUtensorMap latent_map(const Arguments& a, bool fp8) {
    CUtensorMap map{};
    // Nonmonotonic strides transpose Kpool4 into 128-byte chunks in shared
    // memory. Z addresses 128-byte sectors of the native page arena;
    // page offsets need only the public 256-byte alignment, not a 4-KiB alignment.
    const cuuint64_t dimensions[]{fp8 ? 128u : 64u, 4, a.latent_bytes / 128},
        strides[]{fp8 ? 512u : 1024u, 128};
    const unsigned box[]{fp8 ? 128u : 64u, 4, fp8 ? 4u : 8u}, step[]{1, 1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &map, fp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
        fp8 ? static_cast<void*>(const_cast<std::uint8_t*>(a.latent_fp8))
            : static_cast<void*>(const_cast<__nv_bfloat16*>(a.latent)),
        dimensions, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("Sparse MLA latent TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return map;
}

template <bool Key, int Queries, int Rows, int K, bool Merge, bool Fp8, bool Mxfp8>
void factor_format(Arguments a, cudaStream_t stream) {
    constexpr auto kernel = mla_factor_kernel<Key, Queries, Rows, K, Merge, Fp8, Mxfp8>;
    constexpr int stages  = K == (Key ? 256 : 512) ? 1 : 2;
    constexpr int bytes   = stages * (Rows + Queries) * K * 2;
    const int shared      = common::prepare_shared<bytes, kernel, true>(a.device);
    const dim3 grid(((a.width + Queries - 1) / Queries) * ((Key ? 512 : 256) / Rows), 64);
    constexpr int threads = Rows > 128 ? 512 : Rows > 64 ? 256 : 128;
    kernel<<<grid, threads, shared, stream>>>(a);
}

template <bool Key, int Queries, int Rows, int K, bool Merge = false, bool Fp8 = false>
void factor(Arguments a, cudaStream_t stream) {
    if (Key ? a.key_mxfp8 : a.value_mxfp8)
        factor_format<Key, Queries, Rows, K, Merge, Fp8, true>(a, stream);
    else
        factor_format<Key, Queries, Rows, K, Merge, Fp8, false>(a, stream);
}

template <bool Key>
void factor(Arguments a, MlaFactorSchedule schedule, cudaStream_t stream) {
    if constexpr (Key) {
        if (a.key_mxfp8 && a.width >= 9 && a.width <= 32) {
            factor<Key, 32, 128, 64>(a, stream);
            return;
        }
        if (a.key_mxfp8 && a.width >= 33 && a.width <= 64) {
            factor<Key, 64, 128, 64>(a, stream);
            return;
        }
    }
    if (!Key && a.value_mxfp8 && a.width >= 25 && a.width <= 32) {
        factor<Key, 32, 64, 64>(a, stream);
        return;
    }
    if (!Key && a.value_mxfp8 &&
        ((a.width >= 9 && a.width <= 16) || (a.width >= 33 && a.width <= 48))) {
        factor<Key, 16, 64, 64>(a, stream);
        return;
    }
    if ((Key ? a.key_mxfp8 : a.value_mxfp8) && a.width <= 8) {
        factor<Key, 8, 64, 128>(a, stream);
        return;
    }
    if (!Key && a.value_mxfp8 && a.width >= 33 && a.width <= 64) {
        factor<Key, 64, 128, 64>(a, stream);
        return;
    }
    switch (schedule) {
    case MlaFactorSchedule::Small:
        factor<Key, 16, 32, 256>(a, stream);
        break;
    case MlaFactorSchedule::Medium:
        factor<Key, 32, 64, Key ? 128 : 512>(a, stream);
        break;
    case MlaFactorSchedule::Bulk:
        factor<Key, 64, 128, 64>(a, stream);
        break;
    }
}

template <int Tokens, int HeadGroups, bool Gather, bool Cp, bool Direct = false,
          bool Independent = Tokens == 32>
void attention(Arguments a, const CUtensorMap& map, cudaStream_t stream) {

    constexpr auto kernel =
        mla_attention_kernel<Tokens, HeadGroups, Independent, Gather, Direct, Cp>;
    const int shared =
        common::prepare_shared<sizeof(MlaAttentionStorage<Tokens, HeadGroups, Independent>), kernel,
                               true>(a.device);
    const dim3 grid = dim3(a.width * (4 / HeadGroups), a.splits);
    kernel<<<grid, 64 * HeadGroups, shared, stream>>>(a, map);
}

template <bool Gather, bool Cp>
void attend(Arguments a, const CUtensorMap& map, cudaStream_t stream) {
    if (a.latent_fp8) {
        const auto submit = [&]<int Tokens, int HeadGroups>() {
            constexpr auto kernel = mla_attention_fp8_kernel<Tokens, HeadGroups, Gather, Cp>;
            const int shared =
                common::prepare_shared<sizeof(MlaFp8Storage<Tokens, HeadGroups>), kernel, true>(
                    a.device);
            const dim3 grid = dim3(a.width * (4 / HeadGroups), a.splits);
            kernel<<<grid, 64 * HeadGroups, shared, stream>>>(a, map);
        };
        if (a.tile == 64) {
            submit.template operator()<64, 4>();
            if (!Gather && a.width >= 128) submit.template operator()<32, 4>();
        } else if (a.tile == 16)
            submit.template operator()<16, 2>();
        else
            submit.template operator()<32, 4>();
    } else if (a.splits == 1 && !Gather) {
        // Reuse probability buffers across the streaming pass. A short
        // wave benefits from independent producers and two probability buffers.
        if (a.tile == 16)
            attention<16, 2, false, Cp, true, true>(a, map, stream);
        else if (a.width >= 128)
            attention<16, 2, false, Cp, true>(a, map, stream);
        attention<32, 4, false, Cp, true>(a, map, stream);
    } else if (a.tile == 16)
        attention<16, 2, Gather, Cp>(a, map, stream);
    else
        attention<32, 4, Gather, Cp>(a, map, stream);
}
} // namespace

void sparse(common::kpool::Batch batch, const Tensor& query, const KpoolMlaFactors& f,
            const PagedKvTrackView& latent, unsigned layer, const SparseBlockSelection& sel,
            const Tensor& rows, KpoolMlaGeometry g, WorkspaceArena& ws, Tensor& out,
            const ExecutionView& exec, KpoolSparseMlaOptions opts, int sms) {
    const auto t = common::kpool::track(latent, layer, 512);
    common::kpool::validate_sparse(batch, query, f, sel, rows, g, out, opts, t);
    const bool fp8 = t.scales != nullptr;
    Arguments a{};
    a.batch           = batch;
    a.query           = static_cast<const __nv_bfloat16*>(query.data);
    a.key_up          = f.key_up.qdata;
    a.value_up        = f.value_up.qdata;
    a.key_scales      = static_cast<const std::uint8_t*>(f.key_up.scales);
    a.value_scales    = static_cast<const std::uint8_t*>(f.value_up.scales);
    a.key_mxfp8       = f.key_up.qtype == QType::MXFP8;
    a.value_mxfp8     = f.value_up.qtype == QType::MXFP8;
    a.latent          = reinterpret_cast<const __nv_bfloat16*>(t.data);
    a.latent_fp8      = fp8 ? t.data : nullptr;
    a.latent_scales   = t.scales;
    a.latent_bytes    = t.bytes;
    a.tables          = t.pages;
    a.table_stride    = t.stride;
    a.selection_rows  = static_cast<const int*>(rows.data);
    a.ids             = static_cast<const int*>(sel.block_ids.data);
    a.counts          = static_cast<const int*>(sel.block_counts.data);
    a.ends            = static_cast<const int*>(sel.selection_end.data);
    a.pool            = g.block_tokens;
    a.top             = g.selected_blocks;
    a.shift           = t.page_shift;
    a.cp_rank         = t.cp_rank;
    a.cp_size         = t.cp_size;
    a.device          = exec.device_id();
    a.out             = static_cast<__nv_bfloat16*>(out.data);
    a.lse             = opts.lse_out ? static_cast<float*>(opts.lse_out->data) : nullptr;
    a.scale           = opts.scale ? opts.scale : 1.f / 16;
    const bool gather = a.pool != 4 || a.top > 512 || a.shift != 6;
    const auto map    = gather ? CUtensorMap{} : latent_map(a, fp8);
    const auto stream = cuda_stream_of(exec);
    for (a.begin = 0; a.begin < batch.columns; a.begin += common::kpool::kWindow) {
        const int n = std::min<std::int64_t>(common::kpool::kWindow, batch.columns - a.begin);
        a.width     = n;
        auto scope  = ws.scope();
        auto alloc  = [&](std::size_t bytes) -> void* { return ws.alloc_bytes(bytes, 256).data; };
        a.mapped    = static_cast<__nv_bfloat16*>(alloc(n * 64 * 1024));
        a.splits    = common::kpool::split_capacity(n, sms);
        a.streaming_splits = a.splits;
        // Two head groups already provide two CTAs per split. On tiny
        // batches trade excess wavefronts against factor merge traffic.
        // A packed window contains only live tokens, so it can fill the
        // same wave as a single contiguous sequence across segment boundaries.
        const bool contiguous = batch.cu || batch.sequences == 1;
        if (n <= 8) {
            const int narrow = std::clamp((n <= 4 ? sms : sms * 4 / 3) / (2 * n), 1, 32);
            if (!fp8 && a.value_mxfp8 && !batch.cu && batch.sequences == 1 && n >= 5)
                a.splits = std::clamp(sms / (2 * n), 1, 32);
            else if (!fp8 || !contiguous || n <= 4)
                a.splits = narrow;
            a.streaming_splits = fp8 && n >= 5 && n <= 6 && !a.value_mxfp8 ? narrow : a.splits;
        }
        // A single partial second wave amortizes better across two half-head CTAs.
        const bool short_wave = !fp8 && contiguous && n > sms && n <= sms * 4 / 3;
        a.tile = n <= 4 || short_wave ? 16 : (fp8 && n >= 49 && a.splits == 1 ? 64 : 32);
        if (a.splits > 1) {
            const int count = n * a.splits * 64;
            a.numerator     = static_cast<float*>(alloc(count * 512 * sizeof(float)));
            a.maximum       = static_cast<float*>(alloc(count * sizeof(float)));
            a.denominator   = static_cast<float*>(alloc(count * sizeof(float)));
        }
        const auto schedule = n <= 32   ? MlaFactorSchedule::Small
                              : n <= 64 ? MlaFactorSchedule::Medium
                                        : MlaFactorSchedule::Bulk;
        if (fp8) {
            a.query_fp8    = static_cast<std::uint8_t*>(alloc(n * 64 * 512));
            a.query_scales = static_cast<std::uint8_t*>(alloc(n * 64 * 4));
            if (n <= 8) {
                if (a.key_mxfp8)
                    factor<true, 8, 128, 64, false, true>(a, stream);
                else
                    factor<true, 16, 128, 128, false, true>(a, stream);
            } else if (n <= 64 && !a.key_mxfp8)
                factor<true, 32, 128, 128, false, true>(a, stream);
            else
                factor<true, 32, 128, 64, false, true>(a, stream);
        } else
            factor<true>(a, schedule, stream);
        const bool cp = t.cp_size > 1;
        if (gather) {
            if (cp)
                attend<true, true>(a, map, stream);
            else
                attend<true, false>(a, map, stream);
        } else {
            if (cp)
                attend<false, true>(a, map, stream);
            else
                attend<false, false>(a, map, stream);
        }
        const bool merge_value =
            (a.value_mxfp8 && n >= 5 && n <= 8 && a.splits > 1) || (n > 16 && a.splits == 2);
        // When LSE is requested the dedicated merge owns its publication.
        // This keeps all value-map CTAs free of redundant statistics writes.
        if (merge_value && !a.lse) {
            if (n <= 8)
                factor<false, 8, 256, 64, true>(a, stream);
            else if (fp8 && a.value_mxfp8)
                factor<false, 32, 128, 64, true>(a, stream);
            else
                factor<false, 8, 64, 128, true>(a, stream);
        } else {
            if (a.splits > 1) {
                if (cp)
                    mla_merge_kernel<true><<<n * 64, 128, 0, stream>>>(a);
                else
                    mla_merge_kernel<false><<<n * 64, 128, 0, stream>>>(a);
            }
            factor<false>(a, schedule, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::sm12x_attn::kpool
