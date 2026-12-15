#pragma once

#include "ninfer/comm/moe.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#if NINFER_HAS_GPU
#include "cuda_bridge.h"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::comm::moe_detail {

inline constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

inline ops::RoutedMoeSpec make_routed_spec(const MoeTopologySpec& spec) {
    ops::RoutedMoeSpec r{};
    r.ffn.hidden          = static_cast<std::int32_t>(spec.hidden_size);
    r.ffn.intermediate    = static_cast<std::int32_t>(spec.intermediate_size);
    r.ffn.gate_up_qtype   = spec.weight_qtype;
    r.ffn.down_qtype      = spec.down_weight_qtype;
    r.ffn.gate_up_layout  = spec.weight_layout;
    r.ffn.down_layout     = spec.down_weight_layout;
    r.ffn.gate_up_policy  = spec.gate_up_policy;
    r.ffn.down_policy     = spec.down_policy;
    r.ffn.activation      = spec.activation;
    r.experts             = static_cast<std::int32_t>(spec.num_global_experts);
    r.top_k               = static_cast<std::int32_t>(spec.top_k);
    return r;
}

inline ops::MoeRoutingSpec make_routing_spec(const MoeTopologySpec& spec) {
    ops::MoeRoutingSpec rt = spec.routing;
    if (rt.experts == 0) { rt.experts = static_cast<std::int32_t>(spec.num_global_experts); }
    if (rt.hidden == 0) { rt.hidden = static_cast<std::int32_t>(spec.hidden_size); }
    if (rt.top_k == 0) { rt.top_k = static_cast<std::int32_t>(spec.top_k); }
    return rt;
}

inline ops::FusedMoeSpec make_fused_spec(const MoeTopologySpec& spec) {
    ops::FusedMoeSpec f{};
    f.routing = make_routing_spec(spec);
    f.routed  = make_routed_spec(spec);
    f.shared  = spec.shared;
    return f;
}

inline ops::SharedExpertTerm make_shared_expert_term(const MoeTopologySpec& spec,
                                                     const MoeDispatchInput& input,
                                                     const Tensor& shared_coeff = {}) {
    ops::SharedExpertTerm sh{};
    sh.kind = spec.shared.kind;
    if (sh.kind == ops::SharedExpertKind::None) { return sh; }
    sh.gate_up_policy = spec.shared.ffn.gate_up_policy;
    sh.down_policy    = spec.shared.ffn.down_policy;
    if (input.shared_weights.has_value()) { sh.weights = *input.shared_weights; }
    if (shared_coeff.data != nullptr) { sh.coefficients = shared_coeff; }
    return sh;
}

inline std::pair<std::int32_t, std::int32_t> token_range(const MoeTopologySpec& spec) {
    const std::int32_t min_t = static_cast<std::int32_t>(std::max<std::uint32_t>(1U, spec.min_tokens_per_step));
    const std::int32_t max_t =
        static_cast<std::int32_t>(std::max<std::uint32_t>(static_cast<std::uint32_t>(min_t),
                                                          spec.max_tokens_per_step));
    return {min_t, max_t};
}

// Matches src/model_contract/sharding.cpp default contiguous ExpertSharded partition.
inline std::vector<std::int32_t> make_default_ep_owners(std::uint32_t num_experts,
                                                        std::uint32_t ep_size) {
    std::vector<std::int32_t> owners(num_experts, 0);
    if (ep_size <= 1U || num_experts == 0U) { return owners; }
    const std::uint32_t base = num_experts / ep_size;
    const std::uint32_t rem  = num_experts % ep_size;
    std::uint32_t cursor     = 0U;
    for (std::uint32_t r = 0U; r < ep_size; ++r) {
        const std::uint32_t cnt = base + (r < rem ? 1U : 0U);
        for (std::uint32_t i = 0U; i < cnt && cursor < num_experts; ++i) {
            owners[cursor++] = static_cast<std::int32_t>(r);
        }
    }
    return owners;
}

// Replicated-input token ownership partition across ep_size ranks.
inline std::pair<std::uint32_t, std::uint32_t>
partition_replicated_tokens(std::uint32_t total_tokens, std::uint32_t ep_rank,
                            std::uint32_t ep_size) noexcept {
    if (ep_size <= 1U) { return {0U, total_tokens}; }
    const std::uint32_t base  = total_tokens / ep_size;
    const std::uint32_t rem   = total_tokens % ep_size;
    const std::uint32_t begin = ep_rank * base + std::min(ep_rank, rem);
    const std::uint32_t count = base + (ep_rank < rem ? 1U : 0U);
    return {begin, count};
}


inline Tensor make_1d_tensor(void* data, DType dtype, std::uint32_t n0, MemoryKind kind,
                             std::int32_t device_id) {
    return Tensor(data, kind, device_id, dtype, {static_cast<std::int32_t>(n0)});
}

inline Tensor make_2d_tensor(void* data, DType dtype, std::uint32_t n0, std::uint32_t n1,
                             MemoryKind kind, std::int32_t device_id) {
    return Tensor(data, kind, device_id, dtype,
                  {static_cast<std::int32_t>(n0), static_cast<std::int32_t>(n1)});
}

inline Tensor alloc_1d(WorkspaceArena& arena, DType dtype, std::uint32_t n0) {
    return arena.alloc_tensor(dtype, {static_cast<std::int32_t>(n0)});
}

inline Tensor alloc_2d(WorkspaceArena& arena, DType dtype, std::uint32_t n0, std::uint32_t n1) {
    return arena.alloc_tensor(dtype,
                              {static_cast<std::int32_t>(n0), static_cast<std::int32_t>(n1)});
}

#if NINFER_HAS_GPU
// Exception-safe scope guard joining a forked auxiliary shared-expert stream back onto the main
// stream before returning or unwinding workspace/borrowed validity masks.
class SharedExpertJoin {
public:
    SharedExpertJoin(const ExecutionView& main, CompletionEvent& done) : main_(main), done_(done) {}
    SharedExpertJoin(const SharedExpertJoin&) = delete;
    SharedExpertJoin& operator=(const SharedExpertJoin&) = delete;

    void fork(CompletionEvent& ready, const ExecutionView& aux) {
        ready.record(main_);
        ready.wait(aux);
        aux_ = &aux;
    }

    void record() {
        if (!aux_) { return; }
        done_.record(*aux_);
        recorded_ = true;
    }

    void join() {
        if (!aux_) { return; }
        if (!recorded_) { record(); }
        done_.wait(main_);
        aux_ = nullptr;
    }

    ~SharedExpertJoin() {
        try {
            join();
        } catch (...) {
            if (!aux_) { return; }
            const auto stream = cuda_stream_of(*aux_);
            cudaStreamCaptureStatus capture{};
            if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
                capture == cudaStreamCaptureStatusNone) {
                (void)cudaStreamSynchronize(stream);
            }
        }
    }

private:
    const ExecutionView& main_;
    CompletionEvent& done_;
    const ExecutionView* aux_ = nullptr;
    bool recorded_            = false;
};
#endif

} // namespace ninfer::comm::moe_detail
