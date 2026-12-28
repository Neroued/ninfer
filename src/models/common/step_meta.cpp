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
                                         std::int32_t shard_rows, bool enable_output_counts)
    : max_seqs_(max_seqs_per_replica) {
    if (max_seqs_ <= 0 || vtp_replicas <= 0 || shard_rows <= 0 || shard_begin < 0 ||
        shard_begin % 32 != 0) {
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
    const auto shard_word   = static_cast<std::uint32_t>(table_.shard_begin / 32);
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
            auto dst          = storage.subspan(plane_bytes + slot * bitmap_bytes, bitmap_bytes);
            const auto offset = shard_word - w.prompt_bitmap_word_begin;
            if (offset >= w.prompt_bitmap.size()) {
                zero_device_bytes_kernel_async(dst, exec);
            } else {
                auto& buf        = acquire_upload();
                const auto bytes = std::min(bitmap_bytes, (w.prompt_bitmap.size() - offset) *
                                                              sizeof(std::uint32_t));
                std::memcpy(buf.host.data(), w.prompt_bitmap.data() + offset, bytes);
                std::memset(buf.host.data() + bytes, 0, bitmap_bytes - bytes);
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
                if (local < 0 || local >= table_.shard_rows) continue;
                if (!buf) buf = &acquire_upload();
                reinterpret_cast<std::int32_t*>(buf->host.data())[size++] = local;
                if (size == capacity) flush();
            }
            if (size) flush();
        }
        slot_zeroed_[slot] = true;
    }
}

} // namespace ninfer::models::common
