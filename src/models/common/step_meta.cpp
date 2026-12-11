#include "common/step_meta.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::common {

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

RaggedGraphMetaLayout RaggedGraphMetaLayout::build(std::int32_t max_graph_tokens,
                                                   std::int32_t max_b) {
    RaggedGraphMetaLayout l{};
    l.max_tokens    = std::max<std::int32_t>(1, max_graph_tokens);
    l.max_seqs      = std::max<std::int32_t>(2, max_b);
    std::size_t cur = 0;
    auto alloc      = [&](std::size_t bytes) {
        cur             = align_up(cur, 64);
        std::size_t off = cur;
        cur += bytes;
        return off;
    };
    const auto nt = static_cast<std::size_t>(l.max_tokens);
    const auto ns = static_cast<std::size_t>(l.max_seqs);
    l.p1d_off     = alloc(nt * sizeof(std::int32_t));
    l.p3d_off     = alloc(nt * 3U * sizeof(std::int32_t));
    l.cu_off      = alloc((ns + 1U) * sizeof(std::int32_t));
    l.row_off     = alloc(ns * sizeof(std::int32_t));
    l.sst_off     = alloc(ns * sizeof(std::int64_t));
    l.dst_off     = alloc(ns * sizeof(std::int64_t));
    l.total_bytes = align_up(cur, 256);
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

AdpSlotPlan compute_adp_slot_plan(const model::StepCommand& cmd, std::uint32_t adp_size,
                                  std::uint32_t adp_rank, bool use_graph,
                                  std::span<const std::uint32_t> graph_buckets,
                                  std::uint32_t forced_b_slot) {
    if (adp_size > 64U) {
        throw std::invalid_argument("compute_adp_slot_plan: adp_size exceeds supported limit (64)");
    }
    if (cmd.work.size() > static_cast<std::size_t>(kMaxAdpStackBatch)) {
        throw std::invalid_argument("compute_adp_slot_plan: batch exceeds kMaxAdpStackBatch (" +
                                    std::to_string(kMaxAdpStackBatch) + ")");
    }
    AdpSlotPlan plan{};
    plan.adp_size = std::max<std::int32_t>(1, static_cast<std::int32_t>(adp_size));
    plan.adp_rank = static_cast<std::int32_t>(adp_rank);
    plan.B_all    = static_cast<std::int32_t>(cmd.work.size());
    std::array<std::int32_t, kMaxAdpStackBatch> owners{};
    std::array<std::int32_t, kMaxAdpStackBatch> ords{};

    for (std::int32_t i = 0; i < plan.B_all; ++i) {
        const std::int32_t ow =
            static_cast<std::int32_t>(cmd.work[static_cast<std::size_t>(i)].seq_id % adp_size);
        owners[static_cast<std::size_t>(i)] = ow;
        ords[static_cast<std::size_t>(i)]   = plan.per_lane[static_cast<std::size_t>(ow)]++;
    }
    plan.B_loc            = plan.per_lane[static_cast<std::size_t>(plan.adp_rank)];
    std::int32_t max_lane = 1;
    for (std::int32_t r = 0; r < plan.adp_size; ++r) {
        max_lane = std::max(max_lane, plan.per_lane[static_cast<std::size_t>(r)]);
    }

    std::int32_t b_slot = max_lane;
    if (forced_b_slot > 0U) {
        b_slot = std::max(b_slot, static_cast<std::int32_t>(forced_b_slot));
    } else if (use_graph && !graph_buckets.empty()) {
        for (const std::uint32_t gb : graph_buckets) {
            if (static_cast<std::int32_t>(gb) >= max_lane) {
                b_slot = static_cast<std::int32_t>(gb);
                break;
            }
        }
    }
    plan.B_slot    = std::max<std::int32_t>(1, b_slot);
    plan.B_all_pad = plan.adp_size * plan.B_slot;
    for (std::int32_t i = 0; i < plan.B_all; ++i) {
        plan.work_to_slot[static_cast<std::size_t>(i)] =
            owners[static_cast<std::size_t>(i)] * plan.B_slot + ords[static_cast<std::size_t>(i)];
    }
    return plan;
}

EnvelopeSyncInfo analyze_envelope_sync(const model::CollectiveEnvelope* envelope,
                                       bool is_coupled_dp) noexcept {
    EnvelopeSyncInfo si{};
    if (!is_coupled_dp || envelope == nullptr) { return si; }
    si.coupled = true;
    for (const auto& rc : envelope->replica_commands) {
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
        const std::int32_t rc_w =
            (rc.mode == model::StepMode::SpeculativeVerify)
                ? static_cast<std::int32_t>(rc.verify_width)
                : 1;
        const std::int32_t rc_b =
            (!rc_ragged && rc.use_graph && rc.graph_bucket_rows > 0U)
                ? static_cast<std::int32_t>(rc.graph_bucket_rows)
                : static_cast<std::int32_t>(rc.work.size());
        if (!rc_ragged) { si.max_batch = std::max(si.max_batch, rc_b); }
        for (const auto& w : rc.work) {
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
                const std::int32_t n =
                    (w.kind == model::SequenceWorkKind::Prefill)
                        ? static_cast<std::int32_t>(w.input_tokens.size())
                        : 1;
                rc_toks += n;
                if (w.sample && n > 0) { ++rc_samp; }
                rc_pairs += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            }
        }
        if (!rc_ragged) {
            rc_toks = rc_b * rc_w;
            if (rc.mode == model::StepMode::Decode) {
                rc_samp  = rc_b;
                rc_pairs = rc_b;
            }
        }
        si.max_tokens    = std::max(si.max_tokens, rc_toks);
        si.max_samp      = std::max(si.max_samp, rc_samp);
        si.max_mtp_pairs = std::max(si.max_mtp_pairs, rc_pairs);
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
