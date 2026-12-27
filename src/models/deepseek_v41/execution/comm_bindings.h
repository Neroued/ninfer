#pragma once

#include "common/stage_program.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/device.h"
#include "ninfer/core/tensor.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {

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

    // Per-layer main MoE backends (indexed by global layer id in [0, num_hidden_layers)).
    std::vector<comm::MoeBackend*> moe_decode_backends;
    std::vector<comm::MoeBackend*> moe_prefill_backends;
    // Primary fallback pointer (first loaded main layer, e.g., for EPLB backend name query).
    comm::MoeBackend* moe_backend = nullptr;

    // Per-layer DSpark MoE backends (indexed by draft layer id in [0, num_draft_layers)).
    std::vector<comm::MoeBackend*> dspark_moe_backends;

    // Pre-filled Device I32 [max_batch] with 0x3fffffff for PCP > 1 rank > 0 SWA skip.
    Tensor pcp_skip_swa_floor{};

    [[nodiscard]] comm::MoeBackend* main_moe_for(std::uint32_t layer_idx,
                                                 comm::MoeRegime regime) const noexcept {
        if (regime == comm::MoeRegime::Prefill && layer_idx < moe_prefill_backends.size() &&
            moe_prefill_backends[layer_idx] != nullptr) {
            return moe_prefill_backends[layer_idx];
        }
        if (layer_idx < moe_decode_backends.size() && moe_decode_backends[layer_idx] != nullptr) {
            return moe_decode_backends[layer_idx];
        }
        return moe_backend;
    }

    [[nodiscard]] comm::MoeBackend* dspark_moe_for(std::uint32_t draft_idx) const noexcept {
        if (draft_idx < dspark_moe_backends.size()) { return dspark_moe_backends[draft_idx]; }
        return nullptr;
    }
};

inline void group_all_reduce_sum(comm::CollectiveGroup* group, Tensor& tensor,
                                 const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || tensor.numel() == 0) { return; }
    group->enqueue({comm::Collective::AllReduce, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

inline void group_all_gather(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                             const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || src.numel() == 0) { return; }
    group->enqueue(
        {comm::Collective::AllGather, src.dtype, static_cast<std::size_t>(src.numel())},
        src.const_memory_span(), dst.memory_span(), &exec);
}

inline void group_all_to_all(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                             std::size_t count_per_peer, const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || count_per_peer == 0U) { return; }
    group->enqueue({comm::Collective::AllToAll, src.dtype, count_per_peer},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

inline void group_broadcast(comm::CollectiveGroup* group, Tensor& tensor, std::uint32_t root,
                            const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || tensor.numel() == 0) { return; }
    group->enqueue({comm::Collective::Broadcast, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum, root},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

} // namespace ninfer::models::deepseek_v41
