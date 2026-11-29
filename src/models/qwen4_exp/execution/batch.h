#pragma once

#include "models/common/vision/execution.h"

#include "core/tensor.h"
#include "core/linear_replay_records.h"
#include "ninfer/ops/ragged.h"

#include <variant>
#include <vector>

namespace ninfer::models::qwen4_exp::execution {

struct BatchView {
    std::int32_t tokens, batch;
    Tensor ids, positions, rope_positions, valid_columns;
    Tensor source_offsets, destination_offsets, table_rows;
    Tensor base_positions, record_offsets;
    std::uint32_t max_visible_tokens;
    Tensor live_rows;
    std::uint32_t active_tokens = 0;
};

struct SequenceState {
    std::int64_t source, destination;
};

struct PackedPrefillState {
    ops::RaggedSequenceView ragged;
};

struct StepUpdate {};

struct VerifyRecords {
    const GdnReplayRecords& gdn;
};

using StateUpdate = std::variant<SequenceState, StepUpdate, VerifyRecords, PackedPrefillState>;

inline bool sequence_update(const StateUpdate& update) {
    return std::holds_alternative<SequenceState>(update) ||
           std::holds_alternative<PackedPrefillState>(update);
}

struct TextOutputs {
    Tensor sample;
    Tensor conditioning;
};

} // namespace ninfer::models::qwen4_exp::execution
