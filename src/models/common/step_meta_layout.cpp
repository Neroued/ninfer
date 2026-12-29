#include "common/step_meta.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::common {

StepMetaLayout StepMetaLayout::build(std::int32_t max_b, std::int32_t max_width,
                                     std::int32_t vocab_size, std::int32_t vocab_shard_begin,
                                     std::int32_t vocab_shard_rows, std::int32_t vtp_peer_count) {
    StepMetaLayout l{};
    l.max_batch        = std::max<std::int32_t>(1, max_b);
    l.vtp_peer_count   = vtp_peer_count;
    l.max_eff_batch    = l.max_batch * l.vtp_peer_count;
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
    l.tokens_off         = alloc(b * sizeof(std::int32_t));
    l.positions_off      = alloc(b * sizeof(std::int32_t));
    l.prev_pos_off       = alloc(b * sizeof(std::int32_t));
    l.rope_positions_off = alloc(b * sizeof(std::int32_t));
    l.prev_rope_pos_off  = alloc(b * sizeof(std::int32_t));
    l.table_rows_off     = alloc(b * sizeof(std::int32_t));
    l.use_gpu_prev_off   = alloc(b * sizeof(std::int32_t));
    l.state_src_off      = alloc(b * sizeof(std::int64_t));
    l.state_dst_off      = alloc(b * sizeof(std::int64_t));
    l.emb_enabled_off    = alloc(b * w * sizeof(std::int32_t));

    l.draft_valid_off = alloc(b * (w - 1) * sizeof(std::int32_t));

    // Decision-mutable contiguous suffix (updated in 1 async DMA during on_decision_batch)
    cur                  = align_up(cur, 64);
    l.decision_begin_off = cur;
    l.live_rows_off      = alloc(b * sizeof(std::int32_t));
    l.extents_off        = alloc(b * sizeof(std::int32_t));
    l.valid_cols_off     = alloc(b * sizeof(std::int32_t));
    const auto eff       = static_cast<std::size_t>(l.max_eff_batch);
    l.sampling_descs_off = alloc(eff * sizeof(ops::SamplingRowDesc), alignof(ops::SamplingRowDesc));
    l.all_positions_off  = alloc(eff * sizeof(std::int32_t));
    l.all_nonces_off     = alloc(eff * sizeof(std::uint64_t));
    l.all_live_rows_off  = alloc(eff * sizeof(std::int32_t));
    l.all_valid_cols_off = alloc(eff * sizeof(std::int32_t));
    l.header_bytes       = align_up(cur, 64);
    l.grammar_masks_off =
        alloc(eff * w * static_cast<std::size_t>(l.shard_mask_words) * sizeof(std::uint32_t));
    l.total_bytes    = align_up(cur, 256);
    l.decision_bytes = l.total_bytes - l.decision_begin_off;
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

EnvelopeSyncInfo analyze_envelope_sync(const model::CollectiveEnvelope* envelope,
                                       bool is_coupled_dp) noexcept {
    EnvelopeSyncInfo si{};
    if (!is_coupled_dp || envelope == nullptr) { return si; }
    si.coupled = true;
    for (const auto& rc : envelope->replica_commands) {
        if (rc.mode != model::StepMode::Idle && !rc.use_graph) si.domain_use_graph = false;
    }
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
        if (rc_ragged) { si.domain_any_ragged = true; }
        const std::int32_t rc_w = (rc.mode == model::StepMode::SpeculativeVerify)
                                      ? static_cast<std::int32_t>(rc.verify_width)
                                      : 1;
        if (rc_ragged) {
            for (const auto& w : rc.work) {
                const std::int32_t n = (w.kind == model::SequenceWorkKind::Prefill)
                                           ? static_cast<std::int32_t>(w.input_tokens.size())
                                           : 1;
                rc_toks += n;
                if (w.sample && n > 0) { ++rc_samp; }
                rc_pairs += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            }
        }
        if (!rc_ragged) {
            const auto rows = (si.domain_use_graph && rc.use_graph && rc.graph_bucket_rows)
                                  ? rc.graph_bucket_rows
                                  : rc.work.size();
            const auto rc_b = static_cast<std::int32_t>(rows);
            si.max_batch    = std::max(si.max_batch, rc_b);
            rc_toks         = rc_b * rc_w;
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

ops::ShardedGrammarMaskTable StepMetaLayout::mask_table(const std::byte* dev_base,
                                                        std::int32_t total_cols,
                                                        std::int32_t device_id) const noexcept {
    if (!total_cols) return {};
    return {reinterpret_cast<const std::uint32_t*>(dev_base + grammar_masks_off), shard_mask_words,
            shard_vocab_origin, total_cols, device_id};
}

SamplingBatchView StepMetaLayout::sampling_view(MemorySpan meta, std::int32_t batch,
                                                std::uint32_t vtp_rank,
                                                const ops::ShardedPenaltyTable& penalties) const {
    const auto rows  = batch * vtp_peer_count;
    const auto local = vtp_peer_count == 1 ? 0 : static_cast<std::int32_t>(vtp_rank) * batch;
    const auto bind  = [&](std::size_t off, DType type) {
        return Tensor(meta.subspan(off, rows * dtype_size(type)), type, {rows});
    };
    SamplingBatchView v;
    v.rows_all_dev = reinterpret_cast<const ops::SamplingRowDesc*>(meta.data + sampling_descs_off);
    v.rows_local_dev    = v.rows_all_dev + local;
    v.penalties         = penalties;
    v.masks             = mask_table(meta.data, max_eff_batch * max_w, meta.device_id);
    v.positions_all     = bind(all_positions_off, DType::I32);
    v.nonces_all        = bind(all_nonces_off, DType::U64);
    v.live_rows_all     = bind(all_live_rows_off, DType::I32);
    v.valid_columns_all = bind(all_valid_cols_off, DType::I32);
    v.positions_local   = v.positions_all.slice(0, local, batch);
    v.nonces_local      = v.nonces_all.slice(0, local, batch);
    v.live_rows_local   = v.live_rows_all.slice(0, local, batch);
    return v;
}

std::size_t ShardedPenaltyState::device_bytes(std::int32_t max_seqs_per_replica,
                                              std::int32_t vtp_replicas, std::int32_t shard_rows,
                                              bool enable_output_counts) noexcept {
    const auto slots  = static_cast<std::size_t>(max_seqs_per_replica) * vtp_replicas;
    const auto words  = (shard_rows + 31) / 32;
    const auto counts = enable_output_counts ? shard_rows * sizeof(std::uint16_t) : 0U;
    return slots * (2 * words * sizeof(std::uint32_t) + counts);
}

VtpPeerTopology resolve_vtp_peer_replicas(const model::ExecutionTopology& topo,
                                          std::uint32_t rank) {
    const auto& local = topo.rank(rank);
    VtpPeerTopology peers;
    peers.is_replica_token_authority = local.tp.rank == 0 && local.pcp.rank == 0;
    if (const auto gid = topo.role_group("vocab_tp", rank)) {
        for (auto member : topo.group(*gid).members) {
            peers.peer_dp_ranks.push_back(topo.rank(member).dp.rank);
        }
    } else {
        peers.peer_dp_ranks.push_back(local.dp.rank);
    }
    auto& ids = peers.distinct_dp_ranks;
    ids       = peers.peer_dp_ranks;
    std::ranges::sort(ids);
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (auto id : peers.peer_dp_ranks) {
        peers.peer_replica_ordinal.push_back(
            static_cast<std::uint32_t>(std::ranges::lower_bound(ids, id) - ids.begin()));
    }
    return peers;
}

std::vector<std::uint32_t>
vtp_expected_decision_replicas(const model::CollectiveEnvelope& env,
                               std::span<const std::uint32_t> distinct_dp_ranks,
                               bool is_split_head) {
    std::vector<std::uint32_t> expected;
    for (const auto& cmd : env.replica_commands) {
        if (cmd.split_head_decision == is_split_head && cmd.needs_local_decision() &&
            std::ranges::binary_search(distinct_dp_ranks, cmd.replica_id)) {
            expected.push_back(cmd.replica_id);
        }
    }
    std::ranges::sort(expected);
    return expected;
}

ops::SamplingRowDesc build_sampling_row_desc(const model::SequenceStepWork& w,
                                             std::int32_t penalty_slot, std::int32_t mask_slot,
                                             bool want_top1_prob, bool reject_at_extent,
                                             std::span<const TokenId> eos_token_ids) noexcept {
    using Row     = ops::SamplingRowDesc;
    const auto& s = w.sampling;
    Row desc{};
    desc.temperature        = s.temperature;
    desc.top_k              = std::max(0, s.top_k);
    desc.top_p              = std::min(1.0F, s.top_p);
    desc.min_p              = std::max(0.0F, s.min_p);
    desc.presence_penalty   = s.presence_penalty;
    desc.frequency_penalty  = s.frequency_penalty;
    desc.repetition_penalty = s.repetition_penalty;
    desc.seed               = s.seed;
    desc.penalty_slot       = penalty_slot;
    desc.mask_slot          = mask_slot;
    if (s.presence_penalty != 0.0F || s.frequency_penalty != 0.0F)
        desc.flags |= Row::kFlagHasOutputPen;
    if (s.frequency_penalty != 0.0F) desc.flags |= Row::kFlagHasFreqPen;
    if (s.repetition_penalty != 1.0F) desc.flags |= Row::kFlagHasRepPen;
    if (mask_slot >= 0) desc.flags |= Row::kFlagHasMask;
    if (want_top1_prob) desc.flags |= Row::kFlagTop1Prob;
    if (reject_at_extent) desc.flags |= Row::kFlagRejectAtExtent;
    if (s.return_logprobs) {
        desc.flags |= Row::kFlagWantLogprobs;
        desc.logprob_top_k = std::min<std::uint32_t>(s.top_logprobs, ops::kMaxTopLogprobs);
    }
    if (!s.ignore_eos && w.min_tokens_remaining) {
        desc.min_tokens_remaining = std::min<std::uint32_t>(
            w.min_tokens_remaining, std::numeric_limits<std::int32_t>::max());
        const auto ban = [&](TokenId id) {
            if (id < 0 || desc.num_banned_tokens == Row::kMaxBannedTokens) return;
            const auto end = desc.banned_tokens + desc.num_banned_tokens;
            if (std::find(desc.banned_tokens, end, id) == end) {
                desc.banned_tokens[desc.num_banned_tokens++] = id;
            }
        };
        for (auto id : eos_token_ids) ban(id);
        for (auto id : s.stop_token_ids) ban(id);
    }
    return desc;
}

void pack_compact_grammar_mask_row(const StepMetaLayout& layout, ops::SamplingRowDesc& desc,
                                   std::span<const std::uint32_t> mask, std::int32_t active_cols,
                                   std::uint32_t* dst_pinned_words,
                                   std::int32_t& compact_cols_cursor,
                                   std::uint32_t mask_word_begin) {
    if (mask.empty() || active_cols <= 0) {
        desc.mask_slot = -1;
        desc.flags &= ~ops::SamplingRowDesc::kFlagHasMask;
        return;
    }
    const auto origin = static_cast<std::uint32_t>(layout.shard_word_begin);
    if (mask_word_begin > origin || mask.size() % active_cols != 0) {
        throw std::invalid_argument("invalid grammar mask origin or column stride");
    }
    if (compact_cols_cursor + active_cols > layout.max_eff_batch * layout.max_w) {
        throw std::length_error("compact grammar masks exceed step capacity");
    }
    const auto stride = mask.size() / active_cols;
    const auto offset = std::min<std::size_t>(origin - mask_word_begin, stride);
    const auto words  = static_cast<std::size_t>(layout.shard_mask_words);
    const auto avail  = std::min(words, stride - offset);
    auto* dst         = dst_pinned_words + compact_cols_cursor * words;
    for (int c = 0; c < active_cols; ++c) {
        std::copy_n(mask.data() + c * stride + offset, avail, dst);
        std::fill(dst + avail, dst + words, 0U);
        dst += words;
    }
    desc.mask_slot = compact_cols_cursor;
    desc.flags |= ops::SamplingRowDesc::kFlagHasMask;
    compact_cols_cursor += active_cols;
}

bool pack_sharded_prompt_bitmap_words(std::span<const std::uint32_t> prompt_bitmap,
                                      std::uint32_t bitmap_word_begin, std::int32_t shard_begin,
                                      std::int32_t shard_rows,
                                      std::span<std::uint32_t> dst_words) noexcept {
    const std::size_t out_n = dst_words.size();
    if (out_n == 0U || shard_rows <= 0 || shard_begin < 0 || prompt_bitmap.empty()) {
        std::fill(dst_words.begin(), dst_words.end(), 0U);
        return false;
    }
    const std::int64_t shard_word = static_cast<std::int64_t>(shard_begin / 32);
    const unsigned bit_shift      = static_cast<unsigned>(shard_begin & 31);
    const std::int64_t src_begin  = static_cast<std::int64_t>(bitmap_word_begin);
    const std::int64_t src_end    = src_begin + static_cast<std::int64_t>(prompt_bitmap.size());
    const std::int64_t need_end =
        shard_word + static_cast<std::int64_t>(out_n) + (bit_shift != 0U ? 1 : 0);
    if (src_end <= shard_word || src_begin >= need_end) {
        std::fill(dst_words.begin(), dst_words.end(), 0U);
        return false;
    }
    if (bit_shift == 0U && src_begin <= shard_word) {
        const std::size_t offset     = static_cast<std::size_t>(shard_word - src_begin);
        const std::size_t copy_words = std::min(out_n, prompt_bitmap.size() - offset);
        std::copy_n(prompt_bitmap.data() + offset, copy_words, dst_words.data());
        std::fill(dst_words.data() + copy_words, dst_words.data() + out_n, 0U);
    } else {
        const unsigned hi_shift = 32U - bit_shift;
        const auto fetch        = [&](std::int64_t global_word) noexcept -> std::uint32_t {
            if (global_word < src_begin || global_word >= src_end) return 0U;
            return prompt_bitmap[static_cast<std::size_t>(global_word - src_begin)];
        };
        for (std::size_t i = 0; i < out_n; ++i) {
            const std::int64_t gw  = shard_word + static_cast<std::int64_t>(i);
            const std::uint32_t lo = fetch(gw);
            dst_words[i] =
                bit_shift != 0U ? ((lo >> bit_shift) | (fetch(gw + 1) << hi_shift)) : lo;
        }
    }
    if (const unsigned rem = static_cast<unsigned>(shard_rows & 31); rem != 0U) {
        dst_words.back() &= (1U << rem) - 1U;
    }
    return true;
}

model::TokenLogprob unpack_token_logprob(const model::SequenceStepWork& w,
                                         const OutputStagingLayout& sl, ConstMemorySpan staging,
                                         std::size_t flat_idx, TokenId tok_id) {
    model::TokenLogprob tlp{};
    tlp.token_id              = tok_id;
    const auto* slps          = reinterpret_cast<const float*>(staging.data + sl.slp_off);
    tlp.logprob               = slps[flat_idx];
    const std::int32_t want_k = std::clamp<std::int32_t>(
        static_cast<std::int32_t>(w.sampling.top_logprobs), 0, sl.top_lp_k);
    if (want_k > 0 && sl.tid_bytes > 0U) {
        const auto* tids       = reinterpret_cast<const std::int32_t*>(staging.data + sl.tid_off);
        const auto* tlps       = reinterpret_cast<const float*>(staging.data + sl.tlp_off);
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
