#pragma once

#include "ninfer/ops/attention/csa2.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

[[nodiscard]] bool is_valid_csa2_kv_format(const Csa2KvFormat& fmt,
                                           std::int32_t head_dim,
                                           std::int32_t index_dim) noexcept;

void validate_csa2_compressed_track(const Csa2CompressedTrackBinding& binding,
                                    const Csa2KvFormat& kv_format, std::int32_t head_dim,
                                    std::int32_t index_dim, std::int32_t compress_ratio,
                                    std::int32_t exec_device, const char* op_name);

void validate_csa2_swa_ring_view(const Csa2SwaRingStateView& swa, std::int32_t expected_batch,
                                 std::int32_t exec_device, const char* op_name);

void validate_csa2_temp_swa_buffer(const Csa2TempSwaBuffer& buf, bool is_ragged,
                                   std::int32_t tokens_or_t, std::int32_t batch_or_1,
                                   std::int32_t exec_device, const char* op_name);

void validate_csa2_ca_state_view(const Csa2CaStateView& ca, std::int32_t head_dim,
                                 std::int32_t compress_ratio, std::int32_t expected_batch,
                                 std::int32_t exec_device, const char* op_name);

void validate_csa2_ca_batched_tokens(std::int32_t tokens_per_seq, std::int32_t compress_ratio,
                                     std::int32_t ca_slots, const char* op_name);

void validate_csa2_attention_options(const Csa2AttentionOptions& opts,
                                     const Csa2Geometry& geometry, std::int32_t total_q,
                                     const Tensor& out, std::int32_t exec_device,
                                     const char* op_name);

void validate_csa2_rope_spec(const RopeSpec& spec, std::int32_t head_dim, const char* op_name);

// O(1) workspace capacity helpers strictly independent of sequence length L.
[[nodiscard]] std::size_t compute_csa2_indexer_workspace_bytes(
    Csa2IndexerGeometry geometry, context::KvQuantFormat index_k_quant, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t sm_count);

[[nodiscard]] std::size_t compute_csa2_attention_workspace_bytes(
    Csa2Geometry geometry, const Csa2KvFormat& kv_format, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t sm_count);

} // namespace ninfer::ops::common
