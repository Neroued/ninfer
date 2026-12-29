#include "common/step_meta.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::common {

ShardedPenaltyState::ShardedPenaltyState(const DeviceContext& ctx,
                                         std::int32_t max_seqs_per_replica,
                                         std::int32_t vtp_replicas, std::int32_t shard_begin,
                                         std::int32_t shard_rows, bool enable_output_counts,
                                         std::int32_t token_domain)
    : max_seqs_(max_seqs_per_replica),
      seed_rows_(token_domain ? std::min(shard_rows, token_domain - shard_begin) : shard_rows) {
    if (max_seqs_ <= 0 || vtp_replicas <= 0 || shard_rows <= 0 || shard_begin < 0) {
        throw std::invalid_argument("invalid sharded penalty table geometry");
    }
    const auto slots = max_seqs_ * vtp_replicas;
    const auto words = (shard_rows + 31) / 32;
    storage_         = DeviceBuffer(
        ctx.device_id(), device_bytes(max_seqs_, vtp_replicas, shard_rows, enable_output_counts));
    auto* output     = reinterpret_cast<std::uint32_t*>(storage_.data());
    const auto plane = static_cast<std::size_t>(words) * slots;
    auto* counts =
        enable_output_counts ? reinterpret_cast<std::uint16_t*>(output + 2 * plane) : nullptr;
    table_ = {output,     output + plane, counts, shard_begin,
              shard_rows, words,          slots,  ctx.device_id()};
    slot_zeroed_.resize(slots);
    for (auto& buf : uploads_) {
        buf.host   = PinnedHostBuffer(std::max(kChunkBytes, words * sizeof(std::uint32_t)));
        buf.copied = CompletionEvent(ctx);
    }
}

std::size_t ShardedPenaltyState::pinned_bytes() const noexcept {
    return uploads_.size() * uploads_.front().host.size();
}

void ShardedPenaltyState::clear(const ExecutionView& exec) {
    zero_device_bytes_kernel_async(storage_.span(), exec);
    std::fill(slot_zeroed_.begin(), slot_zeroed_.end(), true);
}

ShardedPenaltyState::Upload& ShardedPenaltyState::acquire_upload() {
    auto& buf    = uploads_[next_upload_];
    next_upload_ = (next_upload_ + 1) % uploads_.size();
    if (buf.in_use) {
        buf.copied.synchronize();
        buf.in_use = false;
    }
    return buf;
}

void ShardedPenaltyState::upload(Upload& src, MemorySpan dst, const ExecutionView& exec) {
    copy_bytes_async(dst, src.host.span().subspan(0, dst.bytes), exec);
    src.copied.record(exec);
    src.in_use = true;
}

void ShardedPenaltyState::prepare_penalty_slots(const model::CollectiveEnvelope& env,
                                                std::span<const std::uint32_t> distinct_dp_ranks,
                                                WorkspaceArena& ws, const ExecutionView& exec) {
    for (const auto& cmd : env.replica_commands) {
        if (cmd.work.empty()) continue;
        const auto it = std::ranges::lower_bound(distinct_dp_ranks, cmd.replica_id);
        if (it == distinct_dp_ranks.end() || *it != cmd.replica_id) continue;
        prepare_penalty_slots(cmd.work, ws, exec,
                              static_cast<std::uint32_t>(it - distinct_dp_ranks.begin()));
    }
}

void ShardedPenaltyState::prepare_penalty_slots(std::span<const model::SequenceStepWork> rows,
                                                WorkspaceArena& ws, const ExecutionView& exec,
                                                std::uint32_t peer_replica_idx) {
    const auto bitmap_bytes = table_.shard_words * sizeof(std::uint32_t);
    const auto plane_bytes  = table_.max_slots * bitmap_bytes;
    const auto count_bytes  = table_.shard_rows * sizeof(std::uint16_t);
    const auto base_slot    = peer_replica_idx * max_seqs_;
    for (const auto& w : rows) {
        if (w.table_row == context::kInvalidIndex) continue;
        const auto slot = static_cast<std::int32_t>(base_slot + w.table_row);
        if (w.reset_penalties) slot_zeroed_[slot] = false;
        if (slot_zeroed_[slot]) continue;
        const bool repetition = w.sampling.repetition_penalty != 1.0F;
        if (!repetition && w.sampling.presence_penalty == 0.0F &&
            w.sampling.frequency_penalty == 0.0F)
            continue;

        auto storage = storage_.span();
        zero_device_bytes_kernel_async(storage.subspan(slot * bitmap_bytes, bitmap_bytes), exec);
        if (table_.output_counts) {
            zero_device_bytes_kernel_async(
                storage.subspan(2 * plane_bytes + slot * count_bytes, count_bytes), exec);
        }
        if (repetition) {
            auto dst                      = storage.subspan(plane_bytes + slot * bitmap_bytes, bitmap_bytes);
            const std::int64_t shard_word = static_cast<std::int64_t>(table_.shard_begin / 32);
            const std::int64_t src_begin  = static_cast<std::int64_t>(w.prompt_bitmap_word_begin);
            const std::int64_t src_end =
                src_begin + static_cast<std::int64_t>(w.prompt_bitmap.size());
            const std::int64_t need_end =
                shard_word + static_cast<std::int64_t>(table_.shard_words) +
                ((table_.shard_begin & 31) != 0 ? 1 : 0);
            if (w.prompt_bitmap.empty() || src_end <= shard_word || src_begin >= need_end) {
                zero_device_bytes_kernel_async(dst, exec);
            } else {
                auto& buf = acquire_upload();
                std::span<std::uint32_t> out_words(
                    reinterpret_cast<std::uint32_t*>(buf.host.data()),
                    static_cast<std::size_t>(table_.shard_words));
                (void)pack_sharded_prompt_bitmap_words(w.prompt_bitmap, w.prompt_bitmap_word_begin,
                                                       table_.shard_begin, table_.shard_rows,
                                                       out_words);
                upload(buf, dst, exec);
            }
        }

        // Only local IDs cross the device boundary. The stream orders each seed
        // before the next upload reuses the same workspace.
        if (!w.generated_tokens.empty()) {
            auto scope          = ws.scope();
            const auto capacity = std::min(kChunkTokens, w.generated_tokens.size());
            const auto chunk    = ws.alloc_bytes(capacity * sizeof(std::int32_t));
            Upload* buf         = nullptr;
            std::size_t size    = 0;
            const auto flush    = [&] {
                auto dst = chunk.subspan(0, size * sizeof(std::int32_t));
                upload(*buf, dst, exec);
                Tensor ids(dst, DType::I32, {static_cast<std::int32_t>(size)});
                ops::seed_sharded_output_penalties(ids, slot, table_, exec);
                buf  = nullptr;
                size = 0;
            };
            for (const auto token : w.generated_tokens) {
                const auto local = token - table_.shard_begin;
                if (local < 0 || local >= seed_rows_) continue;
                if (!buf) buf = &acquire_upload();
                reinterpret_cast<std::int32_t*>(buf->host.data())[size++] = local;
                if (size == capacity) flush();
            }
            if (size) flush();
        }
        slot_zeroed_[slot] = true;
    }
}

bool SamplingDecisions::collect(const model::DecisionBatch& reply) {
    if (!std::ranges::binary_search(expected, reply.replica_id) ||
        std::ranges::find(replies, reply.replica_id, &model::DecisionBatch::replica_id) !=
            replies.end()) {
        throw std::logic_error("Unexpected or duplicate vocabulary decision");
    }
    replies.push_back(reply);
    aborted |= reply.abort_discard;
    return replies.size() == expected.size();
}

SamplingDecisions SamplingStage::decisions(const model::StepCommand& cmd, bool split_head) const {
    SamplingDecisions pending;
    if (envelope && peers) {
        pending.expected =
            vtp_expected_decision_replicas(*envelope, peers->distinct_dp_ranks, split_head);
    } else if (cmd.split_head_decision == split_head && cmd.needs_local_decision()) {
        pending.expected.push_back(cmd.replica_id);
    }
    return pending;
}

namespace {

StagedSampling pack_rows(const StepMetaLayout& l, std::byte* host, MemorySpan device,
                         std::span<const model::SequenceStepWork> local_rows, int batch, int width,
                         const SamplingStage& stage, std::span<const TokenId> eos,
                         std::span<const model::DecisionBatch> replies) {
    const bool decision = !replies.empty();
    const bool ragged   = width == 0;
    const auto position = [&](const model::SequenceStepWork& w) {
        if (w.kind != model::SequenceWorkKind::Prefill) return static_cast<int>(w.token_offset);
        if (stage.prefill_position) return stage.prefill_position(w);
        return static_cast<int>(w.token_offset + w.input_tokens.size()) - 1;
    };
    if (ragged) {
        const int sampled = std::ranges::count_if(
            local_rows, [&](const auto& w) { return w.sample && position(w) >= 0; });
        batch = std::max(sampled, stage.padded_samples);
    }
    if (!batch) return {};
    const auto base = decision ? l.decision_begin_off : 0U;
    const auto i32  = [&](std::size_t off) {
        return reinterpret_cast<std::int32_t*>(host + (off - base));
    };
    auto* descs  = reinterpret_cast<ops::SamplingRowDesc*>(host + (l.sampling_descs_off - base));
    auto* nonces = reinterpret_cast<std::uint64_t*>(host + (l.all_nonces_off - base));
    auto* masks  = reinterpret_cast<std::uint32_t*>(
        host + ((decision ? l.header_bytes : l.grammar_masks_off) - base));
    const auto local = l.vtp_peer_count == 1 ? 0 : static_cast<int>(stage.rank);
    const auto slots = stage.peers ? stage.penalties.max_slots /
                                         static_cast<int>(stage.peers->distinct_dp_ranks.size())
                                   : 0;
    StagedSampling result;
    std::int32_t cursor = 0;
    for (int p = 0; p < l.vtp_peer_count; ++p) {
        const auto id = stage.peers ? stage.peers->peer_dp_ranks[p] : 0U;
        auto rows     = local_rows;
        if (p != local) {
            const auto& cmds = stage.envelope->replica_commands;
            const auto it    = std::ranges::find(cmds, id, &model::StepCommand::replica_id);
            if (it == cmds.end()) throw std::logic_error("Missing vocabulary peer command");
            rows = it->work;
        }
        const auto reply     = std::ranges::find(replies, id, &model::DecisionBatch::replica_id);
        const auto slot_base = stage.peers ? stage.peers->peer_replica_ordinal[p] * slots : 0;
        int b                = 0;
        for (const auto& w : rows) {
            const bool prefill = w.kind == model::SequenceWorkKind::Prefill;
            const int pos      = position(w);
            if ((ragged || prefill) && (!w.sample || pos < 0)) continue;
            const int i                               = p * batch + b++;
            const model::SequenceDecisionInput* input = nullptr;
            if (reply != replies.end()) {
                const auto it = std::ranges::find(reply->inputs, w.seq_id,
                                                  &model::SequenceDecisionInput::seq_id);
                if (it != reply->inputs.end()) input = &*it;
            }
            if (input && input->dead_end) continue;
            int extent = width > 1 ? std::min<int>(w.draft_budget, width - 1) : 0;
            if (input) extent = std::min<int>(extent, input->approved_drafts.size());
            const int cols = extent + 1;
            auto& desc     = descs[i];
            desc = build_sampling_row_desc(w, static_cast<int>(slot_base + w.table_row), -1, false,
                                           input && input->grammar_rejected_proposal, eos);
            if (input && input->mask_active) {
                pack_compact_grammar_mask_row(l, desc, input->grammar_mask, cols, masks, cursor,
                                              input->grammar_mask_word_begin);
            } else if (!input && (decision || !stage.defer_masks) && !w.grammar_mask.empty()) {
                pack_compact_grammar_mask_row(l, desc, w.grammar_mask, cols, masks, cursor,
                                              w.grammar_mask_word_begin);
            }
            i32(l.all_positions_off)[i]  = pos;
            nonces[i]                    = stage.nonce_base ? stage.nonce_base + b - 1 : 0;
            i32(l.all_live_rows_off)[i]  = 1;
            i32(l.all_valid_cols_off)[i] = cols;
            if (p == local) {
                if (decision) {
                    i32(l.live_rows_off)[b - 1]  = 1;
                    i32(l.extents_off)[b - 1]    = extent;
                    i32(l.valid_cols_off)[b - 1] = cols;
                }
                result.any_logprobs |= w.sampling.return_logprobs;
                result.max_top_logprobs = std::max(result.max_top_logprobs, desc.logprob_top_k);
            }
        }
    }
    result.mask_bytes =
        static_cast<std::size_t>(cursor) * l.shard_mask_words * sizeof(std::uint32_t);
    result.batch = l.sampling_view(device, batch, stage.rank, stage.penalties);
    return result;
}

} // namespace

StagedSampling pack_sampling_rows(const StepMetaLayout& layout, std::byte* host, MemorySpan device,
                                  std::span<const model::SequenceStepWork> rows, int batch,
                                  int width, const SamplingStage& stage,
                                  std::span<const TokenId> eos) {
    return pack_rows(layout, host, device, rows, batch, width, stage, eos, {});
}

void upload_sampling_decisions(const StepMetaLayout& l, PinnedHostBuffer& pinned, MemorySpan device,
                               std::span<const model::SequenceStepWork> rows, int batch, int width,
                               const SamplingStage& stage,
                               std::span<const model::DecisionBatch> replies,
                               std::span<const TokenId> eos, const ExecutionView& exec) {
    const auto header = l.header_bytes - l.decision_begin_off;
    std::memset(pinned.data(), 0, header);
    const auto packed =
        pack_rows(l, pinned.data(), device, rows, batch, width, stage, eos, replies);
    const auto contiguous = l.grammar_masks_off == l.header_bytes;
    const auto bytes      = header + (contiguous ? packed.mask_bytes : 0U);
    copy_bytes_async(device.subspan(l.decision_begin_off, bytes), pinned.span().subspan(0, bytes),
                     exec);
    if (!contiguous && packed.mask_bytes) {
        copy_bytes_async(device.subspan(l.grammar_masks_off, packed.mask_bytes),
                         pinned.span().subspan(header, packed.mask_bytes), exec);
    }
}

} // namespace ninfer::models::common
