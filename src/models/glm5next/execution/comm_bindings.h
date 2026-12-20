#pragma once

#include "common/stage_program.h"
#include "glm5next/context_schema.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/kpool_mla.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

inline constexpr std::int64_t mtp_history_frontier(std::int64_t frontier) noexcept {
    return frontier > 0 ? frontier - 1 : 0;
}

// Per-row scratch KPool tail layout for MTP autoregressive propose_chain (layer 0 only).
// Matches L1 KPool MLA 3-slot raw tail: BF16 [128, 3] keys (768 B) + BF16 [128, 3] gates (768 B).
inline constexpr std::size_t kMtpTailKeysBytes  = 128U * 3U * sizeof(std::uint16_t);
inline constexpr std::size_t kMtpTailGatesBytes = 128U * 3U * sizeof(std::uint16_t);
inline constexpr std::size_t kMtpTailStride     = kMtpTailKeysBytes + kMtpTailGatesBytes; // 1536 B

// Shared ragged / rectangular step metadata consumed by KDA, MLA, and MTP sub-blocks.
// For ragged steps, width == total_tokens, batch == 1, and ragged != nullptr.
struct TextBatch {
    std::int32_t width = 0;
    std::int32_t batch = 0;
    const ops::RaggedBatchView* ragged = nullptr;
    Tensor positions{};      // [N] or [W, B]
    Tensor table_rows{};     // [S] or [B]
    Tensor valid_columns{};  // empty for ragged, [B] for batched
    Tensor base_positions{}; // [B] (batched)
    Tensor offsets{};        // [B] (batched)

    [[nodiscard]] std::int32_t tokens() const noexcept { return width * batch; }
};

struct ParallelCommBindings {
    comm::CollectiveGroup* tp_group       = nullptr;
    comm::CollectiveGroup* pcp_group      = nullptr;
    comm::CollectiveGroup* dcp_group      = nullptr;
    comm::CollectiveGroup* kv_cp_group    = nullptr;
    comm::CollectiveGroup* sp_group       = nullptr;
    comm::CollectiveGroup* ep_group       = nullptr;
    comm::CollectiveGroup* etp_group      = nullptr;
    comm::CollectiveGroup* vtp_group      = nullptr;
    common::StageProgramRuntime* stage_rt = nullptr;
    const ExecutionView* pipeline_exec    = nullptr;
    comm::MoeBackend* moe_backend         = nullptr;
    comm::MoeBackend* mtp_moe_backend     = nullptr;
    std::vector<comm::MoeBackend*> layer_moe_backends;
    std::vector<comm::MoeBackend*> layer_moe_decode_backends;
    std::vector<comm::MoeBackend*> layer_moe_prefill_backends;

    [[nodiscard]] comm::MoeBackend* moe_backend_for_layer(std::size_t local_idx,
                                                          comm::MoeRegime regime) const noexcept {
        const auto& backends = regime == comm::MoeRegime::Decode    ? layer_moe_decode_backends
                               : regime == comm::MoeRegime::Prefill ? layer_moe_prefill_backends
                                                                    : layer_moe_backends;
        if (local_idx < backends.size() && backends[local_idx] != nullptr) {
            return backends[local_idx];
        }
        if (local_idx < layer_moe_backends.size() && layer_moe_backends[local_idx] != nullptr) {
            return layer_moe_backends[local_idx];
        }
        return moe_backend;
    }
};

struct Glm5NextContextViews {
    ops::PagedKvTrackView main_latent{};
    ops::PagedKvTrackView main_index{};
    ops::PagedKvTrackView mtp_latent{};
    ops::PagedKvTrackView mtp_index{};

    MemorySpan state_base{};
    std::size_t state_image_bytes = 0;

    ops::StateFieldSlice kda_recurrent{};
    ops::StateFieldSlice kda_conv{};
    ops::StateFieldSlice main_kpool_raw_keys{};
    ops::StateFieldSlice main_kpool_raw_gates{};
    ops::StateFieldSlice sample_hidden{};
    ops::StateFieldSlice mtp_conditioning{};
    ops::StateFieldSlice mtp_kpool_raw_keys{};
    ops::StateFieldSlice mtp_kpool_raw_gates{};
    ops::StateFieldSlice dflash_swa_k{};
    ops::StateFieldSlice dflash_swa_v{};

    [[nodiscard]] ops::StateImageBatchView state(const Tensor& src_offsets,
                                                 const Tensor& dst_offsets) const noexcept {
        return ops::StateImageBatchView{state_base, src_offsets, dst_offsets, state_image_bytes,
                                        src_offsets.ne[0]};
    }

    [[nodiscard]] ops::KpoolTailStateView
    main_kpool_tail(const ops::StateImageBatchView& st, std::uint32_t layer_idx) const noexcept {
        return ops::KpoolTailStateView{st, main_kpool_raw_keys, main_kpool_raw_gates, layer_idx};
    }

    [[nodiscard]] ops::KpoolTailStateView
    mtp_kpool_tail(const ops::StateImageBatchView& st) const noexcept {
        return ops::KpoolTailStateView{st, mtp_kpool_raw_keys, mtp_kpool_raw_gates, 0U};
    }
};

[[nodiscard]] inline Glm5NextContextViews
bind_glm5next_context(const Glm5NextContextLayout& layout, MemorySpan arena_span,
                      const FixedAuxPool& aux_pool, std::uint32_t kv_cp_rank = 0U,
                      std::uint32_t kv_cp_size = 0U) {
    const std::uint32_t resolved_cp_size =
        (kv_cp_size > 0U) ? kv_cp_size : std::max<std::uint32_t>(1U, aux_pool.plan().cp_size);
    if (kv_cp_rank >= resolved_cp_size) {
        throw std::invalid_argument("glm5next: kv_cp_rank out of range for kv_cp_size");
    }
    const auto bind_track = [&](std::uint32_t id) {
        return id == UINT32_MAX
                   ? ops::PagedKvTrackView{}
                   : layout.bind_paged_track(id, arena_span, aux_pool, kv_cp_rank,
                                             resolved_cp_size);
    };
    const auto bind_field = [&](std::uint32_t id) {
        return id == UINT32_MAX ? ops::StateFieldSlice{.layers = 0U} : layout.state_field(id);
    };
    return Glm5NextContextViews{
        .main_latent          = bind_track(layout.main_latent_track_id),
        .main_index           = bind_track(layout.main_index_track_id),
        .mtp_latent           = bind_track(layout.mtp_latent_track_id),
        .mtp_index            = bind_track(layout.mtp_index_track_id),
        .state_base           = arena_span,
        .state_image_bytes    = layout.compiled.device_state_bytes,
        .kda_recurrent        = bind_field(layout.kda_recurrent_field_idx),
        .kda_conv             = bind_field(layout.kda_conv_field_idx),
        .main_kpool_raw_keys  = bind_field(layout.main_kpool_raw_keys_field_idx),
        .main_kpool_raw_gates = bind_field(layout.main_kpool_raw_gates_field_idx),
        .sample_hidden        = bind_field(layout.sample_hidden_field_idx),
        .mtp_conditioning     = bind_field(layout.mtp_conditioning_field_idx),
        .mtp_kpool_raw_keys   = bind_field(layout.mtp_kpool_raw_keys_field_idx),
        .mtp_kpool_raw_gates  = bind_field(layout.mtp_kpool_raw_gates_field_idx),
        .dflash_swa_k         = bind_field(layout.dflash_swa_k_field_idx),
        .dflash_swa_v         = bind_field(layout.dflash_swa_v_field_idx),
    };
}

inline void group_all_reduce_sum(comm::CollectiveGroup* group, Tensor& tensor,
                                 const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || tensor.numel() <= 0) { return; }
    group->enqueue({comm::Collective::AllReduce, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum, 0U},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

inline void group_all_gather(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                             const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || src.numel() <= 0) { return; }
    group->enqueue({comm::Collective::AllGather, src.dtype, static_cast<std::size_t>(src.numel()),
                    comm::Reduction::Sum, 0U},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

inline void group_all_to_all(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                             std::size_t elems_per_peer, const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || elems_per_peer == 0U) { return; }
    group->enqueue({comm::Collective::AllToAll, src.dtype, elems_per_peer, comm::Reduction::Sum,
                    0U},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

} // namespace ninfer::models::glm5next
