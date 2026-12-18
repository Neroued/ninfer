#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// Describes one contiguous row range [row_offset, row_offset + rows) inside destination tensor dst.
// With zero offset, rows == 0 denotes the entire destination. BF16 row counts, leading
// dimensions and offsets must be multiples of eight. Destination addresses must be 16B aligned.
struct SplitOutputSlice {
    Tensor dst;
    std::int32_t row_offset = 0;
    std::int32_t rows       = 0;
};

[[nodiscard]] std::size_t
linear_split_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                      std::span<const std::int32_t> segment_rows,
                                      std::int32_t k, ActivationPolicy policy,
                                      std::int32_t min_tokens, std::int32_t max_tokens,
                                      bool has_bias = false);

void linear_split(const Tensor& x, const Weight& w, std::span<const SplitOutputSlice> outputs,
                  ActivationPolicy policy, WorkspaceArena& workspace,
                  const ExecutionView& exec, const Tensor* bias = nullptr);

void linear_split(const ActivationPacket& x, const Weight& w,
                  std::span<const SplitOutputSlice> outputs, ActivationPolicy policy,
                  WorkspaceArena& workspace, const ExecutionView& exec,
                  const Tensor* bias = nullptr);

} // namespace ninfer::ops
