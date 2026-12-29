#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/csa2.h"

namespace ninfer::ops::sm12x_attn::csa2 {

void run_swa_prepare_batched(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                             const RopeSpec& rope_spec, const Tensor& positions,
                             const Tensor& valid_columns, Csa2TempSwaBuffer& temp_swa,
                             const ExecutionView& exec);

void run_swa_prepare_ragged(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                            const RopeSpec& rope_spec, const RaggedBatchView& batch,
                            Csa2TempSwaBuffer& temp_swa, const ExecutionView& exec);

void run_swa_commit_batched(const Csa2SwaRingStateView& before_swa,
                            const Csa2TempSwaBuffer& temp_swa, const Tensor& positions,
                            const Tensor& accepted_columns, const Tensor& live_rows,
                            const Csa2SwaRingStateView& after_swa, const ExecutionView& exec);

void run_swa_commit_ragged(const Csa2SwaRingStateView& before_swa,
                           const Csa2TempSwaBuffer& temp_swa, const RaggedBatchView& batch,
                           const Csa2SwaRingStateView& after_swa, const ExecutionView& exec);

void run_swa_ring_pack(const Csa2SwaRingStateView& before_swa, Tensor& packed_out,
                       const ExecutionView& exec, std::uint32_t num_layers = 1U);

void run_swa_ring_unpack_interleave(const Tensor& gathered_packed,
                                    const Csa2SwaRingStateView& before_swa,
                                    std::size_t unpacked_seq_stride_bytes,
                                    Tensor& unpacked_rings_out,
                                    Tensor& unpacked_offsets_out,
                                    const ExecutionView& exec, std::uint32_t num_layers = 1U);

void run_comp_kv_pack(const Csa2CompressedTrackBinding& src_track, const Csa2KvFormat& kv_format,
                      std::int32_t head_dim, std::int32_t compress_ratio,
                      const Tensor& table_rows, const Tensor& seq_end_positions,
                      Tensor& packed_out, const ExecutionView& exec);

void run_comp_kv_build_page_table(const Tensor& seq_end_positions, std::int32_t compress_ratio,
                                  std::uint32_t page_tokens, std::size_t page_kv_stride,
                                  std::int32_t total_local_pages, std::uint32_t cp_size,
                                  Tensor& gathered_page_table_out,
                                  Tensor& gathered_table_rows_out, const ExecutionView& exec);

void run_comp_kv_pack_sparse(const Csa2CompressedTrackBinding& src_track,
                             const Csa2KvFormat& kv_format, std::int32_t head_dim,
                             std::int32_t compress_ratio, const Tensor& table_rows,
                             const Tensor& slot_ids, const Tensor& slot_counts,
                             std::int32_t batch_size, std::int32_t width, Tensor& packed_out,
                             Tensor& remapped_slot_ids_out, Tensor& gathered_page_table_out,
                             Tensor& gathered_table_rows_out, const ExecutionView& exec);

} // namespace ninfer::ops::sm12x_attn::csa2
