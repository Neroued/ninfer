#pragma once

#include "ninfer/ops/ragged.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/record_view.h"
#include "core/weight.h"

#include <array>
#include <span>
#include <variant>

namespace ninfer::ops {

struct NgramHashParameters {
    std::array<std::uint64_t, 3> multipliers{};
    std::array<std::uint32_t, 16> vocab_sizes{}, offsets{};
};

struct NgramTokenTailView {
    ConstStateFieldView token_ids; // I32 [2] per record, oldest first; missing history is EOS.
};

struct PleEmbeddingShard {
    ConstMemorySpan pages;
    Tensor decode; // Contiguous BF16 [16,128] for NF4; empty for Q8_G32_FP16 and BF16.
    std::uint32_t row_begin = 0, rows = 0;
    QType format       = QType::NF4_G16_E4M3FN;
    QuantLayout layout = QuantLayout::RowPagedG16_4K;
};
using Nf4EmbeddingShard = PleEmbeddingShard;

/**
 * Concatenate sixteen exact n-gram row lookups into BF16 embedding [H,T,B].
 * For each live (t,b), x=token_ids[t,b], p is the preceding ID and o the ID before p;
 * IDs before t=0 come from before.token_ids[b][:]. If p==eos, replace o by eos.
 * All products/XOR use U64 wrap. Let u=x*m[0] XOR p*m[1], extended by XOR o*m[2] for heads
 * 8..15. Head h selects offsets[h] + positive_mod(signed_I64_bits(u), vocab_sizes[h]).
 * Each head contributes W=128 or W=160 features in head order, giving H=16*W. A row absent
 * from all shards contributes exact +0 words. Shards are a Host descriptor list of up to 128
 * disjoint, sorted global row ranges sharing one format/layout; they may cover only part of the
 * table. Each positive vocabulary and its offset fit the U32 row domain. eos and the consumed
 * token IDs are nonnegative I32.
 *
 * Supported shard encodings:
 * - NF4_G16_E4M3FN / RowPagedG16_4K: 4096-byte pages of floor(4096/(9*W/16)) rows (W/2 low-even
 *   NF4 code bytes + W/16 nonnegative E4M3 scales); decode supplies the BF16 [16,128] LUT from
 *   make_nf4_bf16_lut().
 * - Q8_G32_FP16 / RowPagedG32_4K: 4096-byte pages of floor(4096/(W+W/16)) rows (W int8 codes +
 *   W/32 finite FP16 scales), 4-byte aligned; decode is empty. Dequantizes via RNE to BF16.
 * - BF16 / Contiguous: packed row-major BF16 rows of W words, 8-byte aligned; decode is empty.
 * Exclusive row ownership permits combining partial outputs as packed I32/U32 words;
 * the Op itself performs no communication.
 *
 * T>0, B>=1. token_ids is Device I32 [T,B] with contiguous dimension zero and a
 * non-overlapping, naturally aligned outer stride. before.token_ids selects dense I32 [2]
 * records with contiguous Device I64 [B] byte offsets. valid_columns is Device I32 [B].
 * For n=valid_columns[b], 0<=n<=T; live rows select valid, naturally aligned records. Output is
 * contiguous, 16-byte-aligned BF16 [H,T,B]. Columns t>=n are exact +0 and read no token IDs or
 * tail. All storage belongs to execution.device(). The page span must cover all shard rows in
 * whole pages (or full row bytes for Contiguous) and decode (if NF4) is naturally aligned. Output
 * overlaps no addressed input, page span or decode table. Inputs are preserved. No state, frontier
 * or count is changed. No workspace, hidden allocation or Host readback is required. CUDA Graph
 * replay consumes current Device IDs, tails and metadata; descriptor and hash values are captured
 * by value, and their referenced storage outlives every consumer.
 */
void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleEmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution);

/**
 * Shared PLE domain and view conventions:
 *
 * H=2048 or 2560 features per stream, C=4 streams, and D=H*C channels. Channel c=d+H*s
 * identifies feature d of stream s. B is positive; T (physical columns per batch row), R
 * (record columns) are positive. Every positive T representable by the views and available
 * storage is supported. Matching axes agree across operands.
 *
 * All tensors refer to Device storage. Tensor dimension zero is fastest; nb[] contains byte
 * strides. Residual, gated_value, updated_residual and normalized are contiguous BF16
 * [H,C,T,B], with at least 16-byte-aligned bases. Norm weights are contiguous BF16 [H,C];
 * the convolution kernel is contiguous BF16 [D,4], with channel c fastest. Device metadata
 * is contiguous, naturally aligned I32 [B]. Other BF16 views have naturally aligned bases
 * and positive, element-aligned strides over their used axes, with no overlapping elements:
 *   - key [H,C,T,B] has contiguous feature/stream axes; value [H,T,B] has a contiguous
 *     feature axis. Their token/batch strides are explicit, including packed-parent gaps.
 *   - history selects dense BF16 [D,9] fields with contiguous Device I64 [B] byte offsets.
 *     Each selected field satisfies its declared alignment. Columns are oldest to newest.
 *   - records [D,R,B] have contiguous features and positive column/batch strides.
 *
 * Every view is non-owning. Constness of a Tensor descriptor does not grant write access to
 * its data; each Op below specifies the writable regions. Host-visible shape, dtype, stride,
 * alignment and scalar requirements are checked without reading Device metadata back to Host.
 * The caller guarantees the count/index values and their alias constraints at execution time.
 *
 * Numeric convention:
 *   Norm(x,w,eps)[d] = x[d] * (1+w[d]) / sqrt(sum_i x[i]^2/H + eps).
 * Each stream has its own H-element norm and affine weights. Epsilons are positive and finite;
 * floating-point values used by the active computation are finite. The unit-offset gain is
 * interpreted from the stored weights without an additional public BF16 cast of 1+w.
 *
 * Workspace / execution:
 * Only the combined gate/convolution entry borrows caller-owned global workspace. The entries
 * allocate no hidden Device storage. They
 * submit to execution.stream(), with execution.multiprocessor_count() positive. They support CUDA
 * Graph capture/replay; Device metadata is consumed at execution time. Multiple ordered kernels are
 * permitted. The caller supplies ready inputs, writable output ranges and storage lifetimes through
 * the last consumer, including graph replay. Ops do not reserve records, advance
 * counters/frontiers, publish state, perform I/O or synchronize Host to inspect Device
 * counts/indices.
 */

struct PleBatchView {
    Tensor valid_columns; // I32 [B], n[b] in [0,T].
};

struct PleProjectionView {
    Tensor key;   // BF16 [H,C,T,B], feature/stream contiguous.
    Tensor value; // BF16 [H,T,B], feature contiguous; shared by all C streams.
};

struct PleGateParameters {
    Tensor norm_key;   // BF16 [H,C], offset weights.
    Tensor norm_query; // BF16 [H,C], offset weights.
    Tensor norm_conv;  // BF16 [H,C], offset weights.
    float rms_epsilon = 1e-6F;
};

struct PleConvStateView {
    StateFieldView history; // BF16 [D,9] per record, nine preceding normalized columns.
};

struct ConstPleConvStateView {
    ConstStateFieldView history;

    ConstPleConvStateView() = default;

    ConstPleConvStateView(ConstStateFieldView history) : history(history) {}

    ConstPleConvStateView(const PleConvStateView& view) : history(view.history) {}
};

struct PleConvRecordWindowView {
    Tensor values;  // BF16 [D,R,B], written by Gate and read by Conv.
    Tensor offsets; // I32 [B], record column corresponding to local input column t=0.
};

struct PleConvRecordReadView {
    Tensor values;        // BF16 [D,R,B], column 0 immediately follows the before history.
    Tensor valid_columns; // I32 [B], recorded contiguous prefix u[b] in [0,R].
};

/**
 * Gated PLE projection.
 *
 * For each active (t,b), 0<=t<n[b], and stream s, with eps=parameters.rms_epsilon:
 *   k_s = Norm(projected.key[:,s,t,b], parameters.norm_key[:,s], eps)
 *   q_s = Norm(residual[:,s,t,b], parameters.norm_query[:,s], eps)
 *   a_s = sum_d k_s[d]*q_s[d] / sqrt(H)
 *   v_s = sign(a_s) * sqrt(max(abs(a_s), 1e-6))
 *   g_s = 1 / (1+exp(-v_s))
 *   ideal_U[d,s,t,b] = g_s * projected.value[d,t,b]
 *   ideal_N[:,s,t,b] = Norm(U[:,s,t,b], parameters.norm_conv[:,s], eps).
 * sign(0)=0, hence g_s=0.5 at zero. The fixed gate floor 1e-6 is independent of eps.
 * U is the represented value of the actual BF16 gated_value output. NormConv must consume
 * exactly those U words, including when U is retained privately rather than reloaded.
 *
 * The shared domain applies. residual and gated_value are BF16 [H,C,T,B]; projected,
 * parameters, batch and records use the views above. For every row,
 *   0<=records.offsets[b] and records.offsets[b]+n[b]<=R.
 *
 * Writes gated_value as BF16 ideal_U and, for c=d+H*s, writes BF16 ideal_N to
 * records.values[c,records.offsets[b]+t,b]. There are no public BF16 intermediates for
 * k/q, their products, the dot, or g. For t>=n[b], gated_value is exact BF16 +0; the
 * corresponding projected/residual values are not read and no records are written.
 * All records outside the active write ranges and all inputs/metadata remain unchanged.
 * gated_value and the record write ranges are mutually disjoint and overlap no input.
 * No convolution history is read or written. Shared workspace/execution rules apply.
 */
void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const PleBatchView& batch,
              PleConvRecordWindowView records, Tensor& gated_value, CudaExecutionView execution);

/**
 * Dilated causal convolution, SiLU and residual addition, optionally followed by norm.
 *
 * For each active row b, before.history[b][:,0..8] holds the nine columns
 * immediately preceding local t=0; current.offsets[b] selects the first current N column.
 * Define the represented BF16 input to convolution as
 *   N[c,k,b] = before.history[b][c,9+k]                          for -9<=k<0,
 *              current.values[c,current.offsets[b]+k,b]        for 0<=k<n[b].
 * For 0<=t<n[b], c=d+H*s:
 *   v[c,t,b] = sum_{j=0..3} kernel[c,j] * N[c,t-9+3*j,b]
 *   ideal_Y[d,s,t,b] = residual[d,s,t,b] + gated_value[d,s,t,b] + SiLU(v[c,t,b]),
 * where SiLU(x)=x/(1+exp(-x)). Tap 0 reads t-9 and tap 3 reads t; there is no bias.
 * Both entries store Y in BF16 updated_residual. The norm entry additionally computes
 *   ideal_Z[:,s,t,b] = Norm(Y[:,s,t,b], next_hc_norm_weight[:,s], next_hc_epsilon)
 * and stores BF16 normalized. This norm consumes the actual updated_residual words.
 *
 * Shared domain applies. residual, gated_value and each output are BF16 [H,C,T,B];
 * kernel is BF16 [D,4]; next_hc_norm_weight is BF16 [H,C]. For every row,
 *   0<=current.offsets[b] and current.offsets[b]+n[b]<=R.
 * For n[b]>0, before.history selects a valid record. Rows with n[b]=0 need no valid offset.
 * Every required N word must be ready before this call; current is read-only.
 *
 * There is no public intermediate rounding between convolution, SiLU and the residual sum.
 * For t>=n[b], every output is exact BF16 +0 and the corresponding residual, gated_value,
 * records and history are not read. History and records are never mutated by these entries.
 * All inputs are preserved except when residual is the permitted in-place destination.
 * updated_residual may exactly alias residual (same address, shape and strides), or be
 * disjoint; partial overlap is forbidden. Every output is disjoint from all other inputs,
 * including weights and metadata. normalized is also disjoint from residual and updated_residual.
 * These constraints concern the tensor regions, not unrelated slices of a shared allocation.
 * Shared workspace/execution rules apply.
 */
void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  CudaExecutionView execution);

void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const PleConvRecordWindowView& current, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution);

struct PleConvStateUpdate {
    PleConvStateView after;
    Tensor live_rows; // Optional I32 [B], as in ple_state_extract.
};

struct PleConvNormOutput {
    Tensor weight; // BF16 [H,C], unit-offset gain.
    float epsilon;
    Tensor normalized;
};

/**
 * Compose ple_gate and ple_conv_add, optionally applying the next stream norm.
 * U, N and updated_residual retain their BF16 representation boundaries. A record
 * destination receives N at the gate's record offsets. A state destination extracts
 * the trailing nine columns after valid_columns[b], with the alias and live-row rules
 * of ple_state_extract. An inactive state row must have zero valid columns.
 * Empty live_rows selects all rows, including a live zero-length prefix.
 * updated_residual may exactly alias residual. Other output regions must be mutually
 * disjoint and disjoint from addressed inputs, except for permitted in-place history.
 * The shared PLE tensor and execution rules apply. Supply a 256-byte-aligned workspace
 * of the queried capacity. max_tokens and max_batch cover all smaller positive extents.
 * A state destination consumes the entire live prefix. Scratch is borrowed on the
 * execution stream and must be disjoint from all operands.
 */
[[nodiscard]] std::size_t ple_gate_conv_add_workspace_capacity_bytes(int features, int max_tokens,
                                                                       int max_batch, bool update_history);
void ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                       const PleGateParameters& parameters, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const std::variant<PleConvRecordWindowView, PleConvStateUpdate>& destination,
                       Tensor& updated_residual, const PleConvNormOutput* norm,
                       MemoryArena& workspace, CudaExecutionView execution);

/**
 * Extract the trailing nine columns after an accepted prefix.
 *
 * For row b, let a=accepted_columns[b]. For every channel c and j in [0,9), let k=a-9+j and copy
 * the BF16 word after.history[b][c,j] = before.history[b][c,9+k]  if k<0, records.values[c,k,b]
 * otherwise. Record column zero is the first column after the nine-column before history. a=0
 * copies the complete before history to after, including when source and destination are distinct;
 * a>=9 uses only the trailing nine words of the accepted record prefix.
 *
 * Shared view rules apply. before/after may use different backing arenas.
 * accepted_columns is contiguous Device I32 [B]. For each b, 0<=a<=records.valid_columns[b]<=R.
 * live_rows is empty for dense rows or contiguous Device I32 [B] with values 0/1. Inactive
 * rows read no accepted count, offset, State or record data and preserve destination.
 * Every live source/destination byte offset selects a valid field, including for a=0.
 *
 * This is exact BF16 word copying, preserving every bit including zero signs. No numerical
 * evaluation or finite-value requirement is imposed on the copied words. Only the nine columns
 * in the selected destination records are written; other records and metadata remain
 * unchanged. Destinations are mutually disjoint and cannot overlap another row's source.
 * Read-only source records may be shared. A row's destination may exactly alias its own source
 * region with identical layout; it must otherwise be disjoint from every source, records and
 * metadata. When in-place, the result uses the original source words, not earlier writes of
 * this call. Aliasing is defined on addressed regions even when pool descriptors differ.
 * The Op changes no counts/offsets and does not adopt or publish the new state.
 * Shared workspace/execution rules apply.
 */
void ple_state_extract(const ConstPleConvStateView& before, const PleConvRecordReadView& records,
                       const Tensor& accepted_columns, PleConvStateView after,
                       const Tensor& live_rows, CudaExecutionView execution);


// Packed PLE forms reset history at segment boundaries and use no workspace. Each segment
// selects one token tail or convolution history. x-like tensors keep their feature axes
// with a flat N-column token axis. Extraction publishes the complete segment's final history.
void ngram_embedding_lookup(const Tensor& token_ids, const RaggedSequenceView& ragged,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleEmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution);
void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                  const Tensor& current_values, Tensor& updated_residual,
                  CudaExecutionView execution);
void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                       const Tensor& current_values, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution);
void ple_state_extract(const ConstPleConvStateView& before, const Tensor& record_values,
                       const RaggedSequenceView& ragged, PleConvStateView after,
                       CudaExecutionView execution);

} // namespace ninfer::ops
