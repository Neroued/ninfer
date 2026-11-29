#pragma once

#include "models/common/batch.h"
#include "models/common/parallel.h"
#include "models/common/token_input.h"
#include "models/common/work.h"
#include "distributed/wire.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace ninfer::models {

template <class T>
void encode_int32_vec(distributed::wire::Encoder& out, std::span<const T> values) {
    out.u64(values.size());
    for (auto value : values) {
        if constexpr (std::is_signed_v<T>)
            out.i32(value);
        else
            out.u32(value);
    }
}

template <class T>
[[nodiscard]] std::vector<T> decode_int32_vec(distributed::wire::Decoder& in) {
    std::vector<T> out(in.count(4));
    for (auto& value : out) {
        if constexpr (std::is_signed_v<T>)
            value = in.i32();
        else
            value = in.u32();
    }
    return out;
}

void encode_residency(distributed::wire::Encoder&, runtime::ResidencyId);
[[nodiscard]] runtime::ResidencyId decode_residency(distributed::wire::Decoder&);

void encode_execution_member(distributed::wire::Encoder&, const runtime::ExecutionMember&);
[[nodiscard]] runtime::ExecutionMember decode_execution_member(distributed::wire::Decoder&);

void encode_state_selectors(distributed::wire::Encoder&, context::StateSelectors);
[[nodiscard]] context::StateSelectors decode_state_selectors(distributed::wire::Decoder&);

void encode_table_row(distributed::wire::Encoder&, context::TableRow);
[[nodiscard]] context::TableRow decode_table_row(distributed::wire::Decoder&);

void encode_sampling_parameters(distributed::wire::Encoder&, const ResolvedSamplingParameters&);
[[nodiscard]] ResolvedSamplingParameters decode_sampling_parameters(distributed::wire::Decoder&);

void encode_batch_plan(distributed::wire::Encoder&, const BatchPlan&);
[[nodiscard]] BatchPlan decode_batch_plan(distributed::wire::Decoder&);

void encode_result(distributed::wire::Encoder&, const Result&);
[[nodiscard]] Result decode_result(distributed::wire::Decoder&);

void encode_batch_execution_spec(distributed::wire::Encoder&, const BatchExecutionSpec&);
[[nodiscard]] BatchExecutionSpec decode_batch_execution_spec(distributed::wire::Decoder&);

void encode_token_counts(distributed::wire::Encoder&, const TokenCounts&);
[[nodiscard]] TokenCounts decode_token_counts(distributed::wire::Decoder&);

void encode_expert_partitions(distributed::wire::Encoder&, std::span<const ExpertPartition>);
[[nodiscard]] std::vector<ExpertPartition> decode_expert_partitions(distributed::wire::Decoder&);

void encode_assemblies(distributed::wire::Encoder&, std::span<const ParameterAssembly>);
[[nodiscard]] std::vector<ParameterAssembly> decode_assemblies(distributed::wire::Decoder&);

// Only options consumed by rank preparation/execution cross this boundary. Frontend,
// deployment and coordinator capacity policy remain with their owners.
void encode_rank_options(distributed::wire::Encoder&, const EngineOptions&);
[[nodiscard]] EngineOptions decode_rank_options(distributed::wire::Decoder&);

} // namespace ninfer::models
