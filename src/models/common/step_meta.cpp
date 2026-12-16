#include "common/step_meta.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ranges>
#include <stdexcept>
#include <string>

namespace ninfer::models::common {

PenaltySeedStaging::PenaltySeedStaging(const DeviceContext& ctx, std::size_t max_rows,
                                       std::uint32_t token_domain, std::uint32_t row_width)
    : token_domain_(token_domain), row_width_(row_width) {
    rebuilds_.reserve(max_rows);
    for (std::size_t i = 0; i < kSlots; ++i) {
        pinned_[i] = PinnedHostBuffer(kChunkBytes);
        events_[i] = CompletionEvent(ctx);
    }
}

void PenaltySeedStaging::prepare_penalty_rows(std::span<const model::SequenceStepWork> rows,
                                              MemorySpan counts,
                                              std::vector<bool>& row_penalties_zeroed,
                                              WorkspaceArena& ws, const ExecutionView& exec) {
    const auto valid = [this](TokenId id) {
        return id >= 0 && static_cast<std::uint32_t>(id) < token_domain_;
    };
    rebuilds_.clear();
    std::size_t max_seed = 0;
    for (const auto& w : rows) {
        if (w.table_row >= row_penalties_zeroed.size()) { continue; }
        if (w.reset_penalties) { row_penalties_zeroed[w.table_row] = false; }
        const bool enabled = w.sampling.presence_penalty != 0.0F ||
                             w.sampling.frequency_penalty != 0.0F ||
                             w.sampling.repetition_penalty != 1.0F;
        if (!enabled || row_penalties_zeroed[w.table_row]) { continue; }
        const auto n = static_cast<std::size_t>(std::ranges::count_if(w.generated_tokens, valid));
        max_seed = std::max(max_seed, n);
        rebuilds_.push_back({w.table_row, w.generated_tokens, n});
        row_penalties_zeroed[w.table_row] = true;
    }
    if (rebuilds_.empty()) { return; }

    const auto row_span = [&](std::uint32_t row) {
        const auto bytes = row_width_ * sizeof(std::int32_t);
        return counts.subspan(row * bytes, bytes);
    };
    for (const auto& r : rebuilds_) {
        zero_device_bytes_kernel_async(row_span(r.table_row), exec);
    }
    if (max_seed == 0) { return; }

    // One stream orders every upload and increment, including reuse of this workspace.
    auto scope = ws.scope();
    const auto dev_chunk = ws.alloc_bytes(std::min(max_seed, kChunkTokens) * sizeof(std::int32_t));
    for (const auto& r : rebuilds_) {
        if (r.seed_count == 0) { continue; }
        Tensor row(row_span(r.table_row), DType::I32, {static_cast<std::int32_t>(row_width_)});
        auto it = r.history.begin();
        for (auto remaining = r.seed_count; remaining > 0;) {
            const auto s = next_slot_;
            next_slot_ ^= 1U;
            if (slot_in_use_[s]) {
                events_[s].synchronize();
                slot_in_use_[s] = false;
            }
            auto* out = reinterpret_cast<std::int32_t*>(pinned_[s].data());
            const auto n = std::min(remaining, kChunkTokens);
            for (std::size_t i = 0; i < n; ++it) {
                if (valid(*it)) { out[i++] = *it; }
            }
            const auto bytes = n * sizeof(std::int32_t);
            const auto chunk = dev_chunk.subspan(0, bytes);
            copy_bytes_async(chunk, pinned_[s].span().subspan(0, bytes), exec);
            events_[s].record(exec);
            slot_in_use_[s] = true;
            Tensor ids(chunk, DType::I32, {static_cast<std::int32_t>(n)});
            ops::increment_token_counts(ids, row, exec);
            remaining -= n;
        }
    }
}

StepMetaLayout StepMetaLayout::build(std::int32_t max_b, std::int32_t max_width,
                                     std::int32_t vocab_size, std::int32_t vocab_shard_begin,
                                     std::int32_t vocab_shard_rows) {
    StepMetaLayout l{};
    l.max_batch        = std::max<std::int32_t>(1, max_b);
    l.max_w            = std::max<std::int32_t>(1, max_width);
    l.mask_words       = (vocab_size + 31) / 32;
    l.shard_word_begin = vocab_shard_begin / 32;
    const std::int32_t shard_word_end =
        (vocab_shard_begin + std::max<std::int32_t>(1, vocab_shard_rows) + 31) / 32;
    l.shard_mask_words   = std::max<std::int32_t>(1, shard_word_end - l.shard_word_begin);
    l.shard_vocab_origin = l.shard_word_begin * 32;

    std::size_t cur = 0;
    auto alloc      = [&](std::size_t bytes, std::size_t align = 64) {
        cur             = align_up(cur, align);
        std::size_t off = cur;
        cur += bytes;
        return off;
    };
    const auto b = static_cast<std::size_t>(l.max_batch);
    const auto w = static_cast<std::size_t>(l.max_w);

    // Body-immutable fields
    l.tokens_off       = alloc(b * sizeof(std::int32_t));
    l.positions_off      = alloc(b * sizeof(std::int32_t));
    l.prev_pos_off       = alloc(b * sizeof(std::int32_t));
    l.rope_positions_off = alloc(b * sizeof(std::int32_t));
    l.prev_rope_pos_off  = alloc(b * sizeof(std::int32_t));
    l.table_rows_off   = alloc(b * sizeof(std::int32_t));
    l.use_gpu_prev_off = alloc(b * sizeof(std::int32_t));
    l.state_src_off    = alloc(b * sizeof(std::int64_t));
    l.state_dst_off    = alloc(b * sizeof(std::int64_t));
    l.emb_enabled_off  = alloc(b * w * sizeof(std::int32_t));

    l.draft_valid_off = alloc(b * (w - 1) * sizeof(std::int32_t));

    // Decision-mutable contiguous suffix (updated in 1 async DMA during on_decision_batch)
    cur                  = align_up(cur, 64);
    l.decision_begin_off = cur;
    l.live_rows_off      = alloc(b * sizeof(std::int32_t));
    l.extents_off        = alloc(b * sizeof(std::int32_t));
    l.valid_cols_off     = alloc(b * sizeof(std::int32_t));
    l.sampling_cfgs_off  = alloc(b * sizeof(ops::SamplingConfig), alignof(ops::SamplingConfig));
    l.header_bytes       = align_up(cur, 64);
    l.grammar_masks_off  = alloc(b * w * static_cast<std::size_t>(l.shard_mask_words) *
                                 sizeof(std::uint32_t));
    l.total_bytes        = align_up(cur, 256);
    l.decision_bytes     = l.total_bytes - l.decision_begin_off;
    return l;
}

OutputStagingLayout OutputStagingLayout::compute(std::int32_t rows, std::int32_t width,
                                                 bool has_counts, bool has_logprobs,
                                                 std::int32_t top_lp_k) noexcept {
    OutputStagingLayout l{};
    l.rows         = std::max<std::int32_t>(0, rows);
    l.width        = std::max<std::int32_t>(1, width);
    l.has_counts   = has_counts;
    l.has_logprobs = has_logprobs;
    l.top_lp_k     = has_logprobs ? std::clamp(top_lp_k, 0, kMaxTopLogprobs) : 0;
    if (l.rows <= 0) { return l; }

    const std::size_t r = static_cast<std::size_t>(l.rows);
    const std::size_t w = static_cast<std::size_t>(l.width);
    std::size_t cur     = 0;

    l.tok_off   = cur;
    l.tok_bytes = r * w * sizeof(std::int32_t);
    cur += l.tok_bytes;

    if (has_counts) {
        cur         = align_up(cur, 64);
        l.cnt_off   = cur;
        l.cnt_bytes = r * sizeof(std::int32_t);
        cur += l.cnt_bytes;
    }

    if (has_logprobs) {
        cur         = align_up(cur, 64);
        l.slp_off   = cur;
        l.slp_bytes = r * w * sizeof(float);
        cur += l.slp_bytes;
        if (l.top_lp_k > 0) {
            const std::size_t k = static_cast<std::size_t>(l.top_lp_k);
            cur                 = align_up(cur, 64);
            l.tid_off           = cur;
            l.tid_bytes         = r * w * k * sizeof(std::int32_t);
            cur += l.tid_bytes;

            cur         = align_up(cur, 64);
            l.tlp_off   = cur;
            l.tlp_bytes = r * w * k * sizeof(float);
            cur += l.tlp_bytes;
        }
    }
    l.total_bytes = align_up(cur, 64);
    return l;
}

bool is_ragged_step(const model::StepCommand& cmd) noexcept {
    if (cmd.mode == model::StepMode::Prefill) { return true; }
    for (const auto& w : cmd.work) {
        if (w.kind == model::SequenceWorkKind::Prefill) { return true; }
    }
    return false;
}

void compute_adp_slot_plan(const model::StepCommand& cmd, std::span<std::int32_t> lane_counts,
                           std::int32_t min_slot, std::span<const std::uint32_t> graph_buckets,
                           AdpSlotPlan& plan) {
    std::ranges::fill(lane_counts, 0);
    plan.work_to_slot.clear();
    for (const auto& w : cmd.work) {
        const auto lane = w.seq_id % lane_counts.size();
        plan.work_to_slot.push_back(static_cast<std::int32_t>(lane));
        ++lane_counts[lane];
    }
    plan.B_slot = std::max(min_slot, std::ranges::max(lane_counts));
    const auto bucket =
        std::ranges::lower_bound(graph_buckets, static_cast<std::uint32_t>(plan.B_slot));
    plan.use_graph = bucket != graph_buckets.end();
    if (plan.use_graph) plan.B_slot = static_cast<std::int32_t>(*bucket);

    // Assign ordinals backwards so the histogram doubles as the remaining counts.
    for (auto& lane : std::views::reverse(plan.work_to_slot)) {
        lane = lane * plan.B_slot + --lane_counts[lane];
    }
}

EnvelopeSyncInfo analyze_envelope_sync(const model::CollectiveEnvelope* envelope,
                                       bool is_coupled_dp,
                                       std::span<std::int32_t> adp_counts) noexcept {
    EnvelopeSyncInfo si{};
    if (!is_coupled_dp || envelope == nullptr) { return si; }
    si.coupled = true;
    for (const auto& rc : envelope->replica_commands) {
        if (rc.mode != model::StepMode::Idle && !rc.use_graph) si.domain_use_graph = false;
        if (rc.split_head_decision) { si.domain_any_split_head = true; }
        if (rc.mode == model::StepMode::ZeroSource || rc.mode == model::StepMode::Idle ||
            rc.work.empty()) {
            continue;
        }
        if (rc.mode == model::StepMode::SpeculativeVerify) {
            si.domain_is_spec = true;
            si.verify_w       = std::max(si.verify_w, static_cast<std::int32_t>(rc.verify_width));
        }
        std::int32_t rc_toks = 0, rc_samp = 0, rc_pairs = 0;
        const bool rc_ragged = is_ragged_step(rc);
        if (rc_ragged) { si.domain_any_ragged = true; }
        const std::int32_t rc_w =
            (rc.mode == model::StepMode::SpeculativeVerify)
                ? static_cast<std::int32_t>(rc.verify_width)
                : 1;
        // The scheduler bucket covers the entire replica. ADP collectives instead
        // need the busiest single lane across all replicas, including skewed IDs.
        const bool count_lanes = !rc_ragged && !adp_counts.empty();
        if (count_lanes) std::ranges::fill(adp_counts, 0);
        for (const auto& w : rc.work) {
            if (count_lanes) ++adp_counts[w.seq_id % adp_counts.size()];
            if (w.sampling.return_logprobs) {
                si.domain_any_lp = true;
                si.domain_any_ms = true;
            }
            if (w.sampling.temperature > 0.0F || w.sampling.presence_penalty != 0.0F ||
                w.sampling.frequency_penalty != 0.0F || w.sampling.repetition_penalty != 1.0F ||
                w.min_tokens_remaining > 0U || w.has_grammar_mask || !w.grammar_mask.empty()) {
                si.domain_any_ms = true;
            }
            if (rc_ragged) {
                const std::int32_t n = (w.kind == model::SequenceWorkKind::Prefill)
                                           ? static_cast<std::int32_t>(w.input_tokens.size())
                                           : 1;
                rc_toks += n;
                if (w.sample && n > 0) { ++rc_samp; }
                rc_pairs += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            }
        }
        if (!rc_ragged) {
            const auto rows =
                rc.use_graph && rc.graph_bucket_rows ? rc.graph_bucket_rows : rc.work.size();
            const auto rc_b =
                count_lanes ? std::ranges::max(adp_counts) : static_cast<std::int32_t>(rows);
            si.max_batch = std::max(si.max_batch, rc_b);
            rc_toks      = rc_b * rc_w;
            if (rc.mode == model::StepMode::Decode) {
                rc_samp  = rc_b;
                rc_pairs = rc_b;
            }
        }
        si.max_tokens    = std::max(si.max_tokens, rc_toks);
        si.max_samp      = std::max(si.max_samp, rc_samp);
        si.max_mtp_pairs = std::max(si.max_mtp_pairs, rc_pairs);
    }
    // An all-idle graph warmup has no live rows from which to infer geometry.
    if (!si.max_batch && !si.domain_any_ragged && !envelope->replica_commands.empty()) {
        const auto& cmd = envelope->replica_commands.front();
        if (cmd.mode == model::StepMode::ZeroSource && cmd.use_graph) {
            si.max_batch      = static_cast<std::int32_t>(cmd.graph_bucket_rows);
            si.max_tokens     = static_cast<std::int32_t>(cmd.collective.domain_max_tokens);
            si.verify_w       = static_cast<std::int32_t>(cmd.verify_width);
            si.domain_is_spec = si.verify_w > 1;
            if (!si.domain_is_spec) si.max_mtp_pairs = si.max_samp = si.max_batch;
        }
    }
    return si;
}

std::size_t pack_compact_grammar_mask_row(const StepMetaLayout& layout,
                                          const std::byte* fixed_meta_dev_base,
                                          ops::SamplingConfig& scfg,
                                          std::span<const std::uint32_t> full_mask,
                                          std::int32_t active_cols,
                                          std::uint32_t* dst_pinned_words,
                                          std::size_t& compact_words_cursor,
                                          std::uint32_t mask_word_begin) {
    if (full_mask.empty() || active_cols <= 0) {
        scfg.mask = ops::SamplingMask{};
        return compact_words_cursor;
    }
    const std::size_t cols_u = static_cast<std::size_t>(active_cols);
    const std::size_t src_col_words =
        (cols_u > 0U && (full_mask.size() % cols_u) == 0U && full_mask.size() >= cols_u)
            ? (full_mask.size() / cols_u)
            : static_cast<std::size_t>(layout.mask_words);
    const std::size_t sw_beg = static_cast<std::size_t>(layout.shard_word_begin);
    const std::size_t sw_cnt = static_cast<std::size_t>(layout.shard_mask_words);
    if (mask_word_begin > sw_beg) {
        throw std::runtime_error("pack_compact_grammar_mask_row: mask_word_begin (" +
                                 std::to_string(mask_word_begin) + ") exceeds shard_word_begin (" +
                                 std::to_string(sw_beg) + ")");
    }
    const std::size_t rel_sw_beg  = sw_beg - static_cast<std::size_t>(mask_word_begin);
    const std::size_t max_storage = static_cast<std::size_t>(layout.max_batch) *
                                    static_cast<std::size_t>(layout.max_w) * sw_cnt;
    if (compact_words_cursor + cols_u * sw_cnt > max_storage) {
        throw std::runtime_error(
            "pack_compact_grammar_mask_row: compact grammar mask buffer overflow (need " +
            std::to_string(compact_words_cursor + cols_u * sw_cnt) + " words > capacity " +
            std::to_string(max_storage) + ")");
    }
    const std::size_t row_start = compact_words_cursor;
    for (std::size_t c = 0; c < cols_u; ++c) {
        const std::size_t col_beg = c * src_col_words;
        const std::size_t col_end = std::min(full_mask.size(), col_beg + src_col_words);
        const std::size_t src_off = col_beg + rel_sw_beg;
        std::uint32_t* dst        = dst_pinned_words + compact_words_cursor;
        const std::size_t avail   = (src_off < col_end) ? std::min(sw_cnt, col_end - src_off) : 0U;
        if (avail > 0U) {
            std::memcpy(dst, full_mask.data() + src_off, avail * sizeof(std::uint32_t));
        }
        if (avail < sw_cnt) {
            std::memset(dst + avail, 0, (sw_cnt - avail) * sizeof(std::uint32_t));
        }
        compact_words_cursor += sw_cnt;
    }
    const auto* dev_base = reinterpret_cast<const std::uint32_t*>(
        fixed_meta_dev_base + layout.grammar_masks_off);
    scfg.mask.words       = dev_base + row_start;
    scfg.mask.stride      = static_cast<std::int32_t>(sw_cnt);
    scfg.mask.vocab_begin = layout.shard_vocab_origin;
    return compact_words_cursor;
}

model::TokenLogprob unpack_token_logprob(const model::SequenceStepWork& w,
                                         const OutputStagingLayout& sl, ConstMemorySpan staging,
                                         std::size_t flat_idx, TokenId tok_id) {
    model::TokenLogprob tlp{};
    tlp.token_id     = tok_id;
    const auto* slps = reinterpret_cast<const float*>(staging.data + sl.slp_off);
    tlp.logprob      = slps[flat_idx];
    const std::int32_t want_k = std::clamp<std::int32_t>(
        static_cast<std::int32_t>(w.sampling.top_logprobs), 0, sl.top_lp_k);
    if (want_k > 0 && sl.tid_bytes > 0U) {
        const auto* tids = reinterpret_cast<const std::int32_t*>(staging.data + sl.tid_off);
        const auto* tlps = reinterpret_cast<const float*>(staging.data + sl.tlp_off);
        const std::size_t base = flat_idx * static_cast<std::size_t>(sl.top_lp_k);
        tlp.top_logprobs.reserve(static_cast<std::size_t>(want_k));
        for (std::int32_t k = 0; k < want_k; ++k) {
            const std::int32_t tid = tids[base + static_cast<std::size_t>(k)];
            const float lp         = tlps[base + static_cast<std::size_t>(k)];
            if (tid >= 0 && std::isfinite(lp)) {
                tlp.top_logprobs.emplace_back(static_cast<TokenId>(tid), lp);
            }
        }
    }
    return tlp;
}

} // namespace ninfer::models::common
