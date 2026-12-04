#pragma once

#include "ninfer/ops/context_kv_materialize.h"

#include <span>

namespace ninfer::ops::detail {

namespace context_kv {
inline constexpr int kHeadDim  = 128;
inline constexpr int kCapacity = 2048;
} // namespace context_kv

struct ContextKVMaterializeImplementation {
    std::int32_t last_column;
    void (*launch)(const Tensor& context, const Tensor& positions, const Tensor& counts,
                   const Tensor* token_to_seq,
                   const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>&,
                   const ContextKVMaterializeProfile&, ContextKVMaterializeExecutionEnvelope,
                   const Tensor& key_scratch, cudaStream_t stream);
    bool key_scratch;
};

using ContextKVMaterializeSchedule = std::span<const ContextKVMaterializeImplementation>;

// Routes are ordered by their inclusive upper bound on live prefix capacity.
ContextKVMaterializeSchedule context_kv_materialize_schedule(const ContextKVMaterializeProfile&);
ContextKVMaterializeSchedule bf16_context_kv_materialize_schedule();

} // namespace ninfer::ops::detail
