#include "glm5next/program/step_meta.h"

#include "glm5next/weights.h"
#include "ninfer/core/layout.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::glm5next {

ops::StateImageBatchView Glm5NextStepView::state(const Glm5NextContextViews& ctx) const noexcept {
    return ctx.state(src_state_offsets, dst_state_offsets);
}

ops::RaggedBatchView Glm5NextStepView::ragged() const {
    if (width != 0) {
        throw std::logic_error("glm5next: batched step view has no ragged batch view");
    }
    return ops::RaggedBatchView{cu_seqlens, table_rows, positions, batch, tokens, max_seqlen};
}

namespace {

// Common header holds row metadata; variable token payload precedes compact grammar masks
// so a single async H2D DMA transfers only the active shape and mask words.
struct Payload {
    LayoutBuilder builder;

    std::size_t add(std::size_t count, std::size_t element = sizeof(std::int32_t)) {
        if (count == 0U) { return 0U; }
        return builder.add(count * element, 64U, "glm5next step").offset;
    }

    std::size_t ids            = 0;
    std::size_t positions      = 0;
    std::size_t cu             = 0;
    std::size_t pair_cu        = 0;
    std::size_t skip           = 0;
    std::size_t last           = 0;
    std::size_t sample_cols    = 0;
    std::size_t draft_pos      = 0;
    std::size_t draft_valid    = 0;
    std::size_t working        = 0;
    std::size_t cap            = 0;
    std::size_t raw_cap        = 0;
    std::size_t cap_source     = 0;
    std::size_t cap_destination = 0;
    std::size_t masks          = 0;

    Payload(std::size_t header, std::size_t n, std::size_t b, std::size_t drafts,
            std::size_t caps) {
        (void)add(header, 1U);
        ids             = add(n);
        positions       = add(n);
        cu              = add(b + 1U);
        pair_cu         = add(b + 1U);
        skip            = add(b);
        last            = add(b);
        sample_cols     = add(b);
        draft_pos       = add(drafts);
        draft_valid     = add(drafts);
        working         = add(b, sizeof(std::int64_t));
        cap             = add(caps);
        raw_cap         = add(caps);
        cap_source      = add(caps, sizeof(std::int64_t));
        cap_destination = add(caps, sizeof(std::int64_t));
        masks           = builder.finish(64U);
    }
};

ops::SamplingConfig build_sampling_config(const model::SequenceStepWork& row, const Tensor& counts,
                                          std::span<const TokenId> eos,
                                          Glm5NextSamplingFlags& flags) {
    const auto& s = row.sampling;
    ops::SamplingConfig sc{};
    sc.temperature        = s.temperature;
    sc.top_k              = (s.top_k > 0) ? std::min(s.top_k, ops::kSamplerCandidateCap)
                                          : ops::kSamplerCandidateCap;
    sc.top_p              = s.top_p;
    sc.min_p              = s.min_p;
    sc.presence_penalty   = s.presence_penalty;
    sc.frequency_penalty  = s.frequency_penalty;
    sc.repetition_penalty = s.repetition_penalty;
    sc.seed               = s.seed;
    if (s.return_logprobs) {
        sc.logprob_top_k = std::min<std::int32_t>(static_cast<std::int32_t>(s.top_logprobs),
                                                  common::kMaxTopLogprobs);
        flags.any_logprobs     = true;
        flags.max_top_logprobs = std::max(flags.max_top_logprobs, sc.logprob_top_k);
    }
    const bool has_pen = (sc.presence_penalty != 0.0F || sc.frequency_penalty != 0.0F ||
                          sc.repetition_penalty != 1.0F);
    if (has_pen) {
        if (!counts.data || counts.dtype != DType::I32 ||
            row.table_row >= static_cast<std::uint32_t>(counts.ne[1])) {
            throw std::invalid_argument("glm5next: sampling penalties require row token counts");
        }
        sc.token_counts =
            static_cast<const std::int32_t*>(counts.slice(1, static_cast<int>(row.table_row), 1).data);
        flags.any_penalties = true;
    }
    if (!s.ignore_eos && row.min_tokens_remaining > 0U) {
        sc.min_tokens_remaining = static_cast<std::int32_t>(
            std::min<std::uint32_t>(row.min_tokens_remaining, 65536U));
        const auto ban = [&](TokenId id) {
            const auto end = sc.banned_tokens + sc.num_banned_tokens;
            if (id < 0 || std::find(sc.banned_tokens, end, id) != end) { return; }
            if (sc.num_banned_tokens == ops::SamplingConfig::kMaxBannedTokens) {
                throw std::invalid_argument("glm5next: too many minimum-length stop tokens");
            }
            sc.banned_tokens[sc.num_banned_tokens++] = id;
        };
        for (const auto id : eos) { ban(id); }
        for (const auto id : s.stop_token_ids) { ban(id); }
    }
    if (sc.temperature > 0.0F || has_pen || s.return_logprobs || sc.num_banned_tokens > 0) {
        flags.any_masked_or_stochastic = true;
    }
    return sc;
}

} // namespace

Glm5NextStepMeta::Glm5NextStepMeta(const Glm5NextConfig& cfg, const Glm5NextWeights& weights,
                                   std::int32_t max_tokens, std::int32_t max_batch,
                                   std::int32_t max_width, std::int32_t device_id,
                                   std::uint32_t max_flight_slots, bool force_full_vocab_mask,
                                   std::uint32_t public_vocab_size)
    : layout_([&] {
          const std::uint32_t eff_vocab =
              (public_vocab_size > 0U && public_vocab_size <= cfg.text.vocab_size)
                  ? public_vocab_size
                  : cfg.text.vocab_size;
          const std::int32_t sb = force_full_vocab_mask ? 0 : weights.vocab_shard_begin;
          std::int32_t sr       = (force_full_vocab_mask || weights.vocab_shard_rows <= 0)
                                      ? static_cast<std::int32_t>(eff_vocab)
                                      : weights.vocab_shard_rows;
          if (!force_full_vocab_mask) {
              const std::int32_t rem = std::max<std::int32_t>(0, static_cast<std::int32_t>(eff_vocab) - sb);
              sr                     = std::min(sr, rem);
          }
          return common::StepMetaLayout::build(max_batch, max_width,
                                               static_cast<std::int32_t>(eff_vocab), sb,
                                               std::max<std::int32_t>(1, sr));
      }()),
      eos_(cfg.eos_token_ids), max_tokens_(max_tokens) {
    if (max_tokens <= 0 || max_batch <= 0 || max_width <= 0 || max_flight_slots == 0U) {
        throw std::invalid_argument("glm5next: invalid step metadata capacity");
    }
    const auto drafts = static_cast<std::size_t>(max_batch) * static_cast<std::size_t>(max_width - 1);
    const Payload p(layout_.header_bytes, static_cast<std::size_t>(max_tokens),
                    static_cast<std::size_t>(max_batch), drafts,
                    static_cast<std::size_t>(max_tokens));
    const std::size_t mask_bytes = layout_.total_bytes - layout_.grammar_masks_off;
    const std::size_t bytes      = p.masks + mask_bytes;
    const std::size_t dec_bytes  = (layout_.header_bytes - layout_.decision_begin_off) + mask_bytes;

    pinned_slots_.reserve(max_flight_slots);
    decision_slots_.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        pinned_slots_.emplace_back(bytes);
        decision_slots_.emplace_back(dec_bytes);
    }
    device_ = DeviceBuffer(device_id, bytes);
}

std::size_t Glm5NextStepMeta::pinned_bytes_total() const noexcept {
    std::size_t sum = 0;
    for (const auto& b : pinned_slots_) { sum += b.size(); }
    for (const auto& b : decision_slots_) { sum += b.size(); }
    return sum;
}

Glm5NextStepView Glm5NextStepMeta::stage_ragged(std::span<const model::SequenceStepWork> rows,
                                                const ExecutionView& exec,
                                                const Glm5NextStageOptions& opts) {
    return stage(rows, 0, exec, opts);
}

Glm5NextStepView Glm5NextStepMeta::stage_batched(std::span<const model::SequenceStepWork> rows,
                                                 std::int32_t width, const ExecutionView& exec,
                                                 const Glm5NextStageOptions& opts) {
    if (width <= 0) { throw std::invalid_argument("glm5next: invalid batched step width"); }
    return stage(rows, width, exec, opts);
}

Glm5NextStepView Glm5NextStepMeta::stage(std::span<const model::SequenceStepWork> rows,
                                         std::int32_t width, const ExecutionView& exec,
                                         const Glm5NextStageOptions& opts) {
    const bool ragged = (width == 0);
    if (rows.size() > static_cast<std::size_t>(layout_.max_batch) || width > layout_.max_w ||
        opts.padded_rows > layout_.max_batch || (ragged && opts.padded_rows > 0) ||
        opts.flight_slot >= pinned_slots_.size()) {
        throw std::invalid_argument("glm5next: invalid physical step shape or flight slot");
    }
    const std::int32_t b = std::max(static_cast<std::int32_t>(rows.size()), opts.padded_rows);
    std::size_t total    = static_cast<std::size_t>(b) * static_cast<std::size_t>(width);
    if (ragged) {
        for (const auto& row : rows) {
            if (row.input_tokens.empty()) {
                throw std::invalid_argument("glm5next: empty ragged row in stage_ragged");
            }
            total += row.input_tokens.size();
        }
    }
    if (total == 0U || total > static_cast<std::size_t>(max_tokens_) ||
        opts.captures.size() > total) {
        throw std::invalid_argument("glm5next: staged step exceeds pre-allocated capacity");
    }

    const auto n = static_cast<std::int32_t>(total);
    const auto k = std::max<std::int32_t>(0, width - 1);
    auto l       = layout_;
    const Payload p(l.header_bytes, static_cast<std::size_t>(n), static_cast<std::size_t>(b),
                    static_cast<std::size_t>(k) * static_cast<std::size_t>(b),
                    opts.captures.size());
    l.grammar_masks_off = p.masks;

    auto& pinned = pinned_slots_[opts.flight_slot];
    auto* host   = pinned.data();
    std::memset(host, 0, p.masks);

    const auto i32 = [&](std::size_t off) { return reinterpret_cast<std::int32_t*>(host + off); };
    const auto i64 = [&](std::size_t off) { return reinterpret_cast<std::int64_t*>(host + off); };
    const auto tensor = [&](std::size_t off, std::initializer_list<std::int32_t> shape,
                            DType dtype = DType::I32) {
        return Tensor(device_.span().subspan(off, device_.size() - off), dtype, shape);
    };

    auto* configs          = reinterpret_cast<ops::SamplingConfig*>(host + l.sampling_cfgs_off);
    auto* cu               = i32(p.cu);
    auto* pair_cu          = i32(p.pair_cu);
    std::size_t mask_words = 0U;

    Glm5NextStepView v{};
    v.batch             = b;
    v.width             = width;
    v.tokens            = n;
    v.grammar_masks_off = p.masks;

    // Inactive / padded defaults so CUDA Graph replay stays branchless.
    for (std::int32_t r = 0; r < b; ++r) {
        i64(p.working)[r]       = static_cast<std::int64_t>(r) * static_cast<std::int64_t>(kMtpTailStride);
        i64(l.state_src_off)[r] = -1;
        i64(l.state_dst_off)[r] = -1;
        i32(p.last)[r]          = -1;
        i32(p.sample_cols)[r]   = -1;
        configs[r]              = {};
    }

    for (std::size_t wi = 0; wi < rows.size(); ++wi) {
        const auto r     = static_cast<std::int32_t>(wi);
        const auto& row  = rows[wi];
        const auto extent = static_cast<std::int32_t>(
            std::min<std::uint32_t>(row.draft_budget, static_cast<std::uint32_t>(k)));
        const std::int32_t count =
            ragged ? static_cast<std::int32_t>(row.input_tokens.size())
                   : (row.kind == model::SequenceWorkKind::Prefill
                          ? static_cast<std::int32_t>(row.input_tokens.size())
                          : 1 + extent);
        if (count <= 0 || (!ragged && count > width) ||
            row.token_offset > static_cast<std::uint32_t>(INT32_MAX - count)) {
            throw std::invalid_argument("glm5next: invalid row length or token_offset");
        }
        const auto start      = static_cast<std::int32_t>(row.token_offset);
        const std::int32_t skip = (start == 0) ? 1 : 0;
        const auto pair_start = static_cast<std::int32_t>(mtp_history_frontier(start));

        cu[r + 1]                  = cu[r] + count;
        pair_cu[r + 1]             = pair_cu[r] + count - skip;
        v.max_seqlen               = std::max(v.max_seqlen, count);
        v.max_pairs                = std::max(v.max_pairs, count - skip);
        i32(p.skip)[r]             = skip;
        i32(p.last)[r]             = count - 1;
        i32(p.sample_cols)[r]      = (ragged ? cu[r] : width * r) + count - 1;
        i32(l.tokens_off)[r]       = row.input_tokens.empty() ? 0 : row.input_tokens.front();
        i32(l.positions_off)[r]    = start;
        i32(l.prev_pos_off)[r]     = pair_start;
        i32(l.table_rows_off)[r]   = static_cast<std::int32_t>(row.table_row);
        i32(l.use_gpu_prev_off)[r] = row.use_gpu_prev_token ? 1 : 0;
        i32(l.live_rows_off)[r]    = 1;
        i32(l.extents_off)[r]      = extent;
        i32(l.valid_cols_off)[r]   = count;
        i64(l.state_src_off)[r] =
            row.zero_init_state ? -1 : static_cast<std::int64_t>(row.src_state_offset);
        i64(l.state_dst_off)[r] = static_cast<std::int64_t>(row.dst_state_offset);

        const std::int32_t row_cols = ragged ? count : width;
        for (std::int32_t j = 0; j < row_cols; ++j) {
            const std::int32_t col      = (ragged ? cu[r] : width * r) + j;
            const std::int32_t position = start + std::min(j, count - 1);
            if (static_cast<std::size_t>(j) < row.input_tokens.size()) {
                i32(p.ids)[col] = row.input_tokens[static_cast<std::size_t>(j)];
            } else if (j > 0 && static_cast<std::size_t>(j) <= row.draft_tokens.size()) {
                i32(p.ids)[col] = row.draft_tokens[static_cast<std::size_t>(j - 1)];
            }
            i32(p.positions)[col] = position;
        }
        for (std::int32_t j = 0; j < k; ++j) {
            const std::int32_t slot  = j * b + r;
            i32(p.draft_valid)[slot] = (j < extent) ? 1 : 0;
            i32(p.draft_pos)[slot]   = pair_start + std::min(j, extent);
        }

        configs[r] = build_sampling_config(row, opts.token_counts, eos_, v.sampling_flags);
        if (!opts.skip_sampling_configs && row.has_grammar_mask && !row.grammar_mask.empty()) {
            (void)common::pack_compact_grammar_mask_row(
                l, device_.data(), configs[r], row.grammar_mask, ragged ? 1 : 1 + extent,
                reinterpret_cast<std::uint32_t*>(host + p.masks), mask_words,
                row.grammar_mask_word_begin);
            v.sampling_flags.any_masked_or_stochastic = true;
        }
    }

    if (ragged) {
        for (std::int32_t r = static_cast<std::int32_t>(rows.size()); r < b; ++r) {
            cu[r + 1]      = cu[r];
            pair_cu[r + 1] = pair_cu[r];
        }
    }

    v.pairs             = pair_cu[b];
    v.token_ids         = ragged ? tensor(p.ids, {n}) : tensor(p.ids, {width, b});
    v.positions         = ragged ? tensor(p.positions, {n}) : tensor(p.positions, {width, b});
    v.cu_seqlens        = tensor(p.cu, {b + 1});
    v.pair_cu_seqlens   = tensor(p.pair_cu, {b + 1});
    v.table_rows        = tensor(l.table_rows_off, {b});
    v.valid_columns     = tensor(l.valid_cols_off, {b});
    v.live_rows         = tensor(l.live_rows_off, {b});
    v.src_state_offsets = tensor(l.state_src_off, {b}, DType::I64);
    v.dst_state_offsets = tensor(l.state_dst_off, {b}, DType::I64);
    v.anchors           = tensor(l.tokens_off, {b});
    v.use_gpu_prev      = tensor(l.use_gpu_prev_off, {b});
    v.base_positions    = tensor(l.positions_off, {b});
    v.history_base      = tensor(l.prev_pos_off, {b});
    v.skip_first        = tensor(p.skip, {b});
    v.extents           = tensor(l.extents_off, {b});
    v.last_columns      = tensor(p.last, {b});
    v.sample_cols       = tensor(p.sample_cols, {b});
    v.working_offsets   = tensor(p.working, {b}, DType::I64);
    v.sampling_configs =
        reinterpret_cast<const ops::SamplingConfig*>(device_.data() + l.sampling_cfgs_off);
    if (k > 0) {
        v.draft_positions = tensor(p.draft_pos, {b, k});
        v.draft_valid     = tensor(p.draft_valid, {b, k});
    }

    v.captures.reserve(opts.captures.size());
    for (const auto& cap : opts.captures) {
        if (cap.work_index >= rows.size()) {
            throw std::invalid_argument("glm5next: invalid SpecCaptureTarget work_index");
        }
        const auto r       = static_cast<std::int32_t>(cap.work_index);
        const auto row_len = i32(l.valid_cols_off)[r];
        if (cap.cap_cols == 0U || cap.cap_cols > static_cast<std::uint32_t>(row_len) ||
            (!ragged && cap.cap_cols >= static_cast<std::uint32_t>(width))) {
            throw std::invalid_argument("glm5next: invalid SpecCaptureTarget cap_cols");
        }
        const std::size_t idx     = v.captures.size();
        const auto cols           = static_cast<std::int32_t>(cap.cap_cols);
        const auto src_st         = static_cast<std::int64_t>(cap.src_state_offset);
        const auto dst_st         = static_cast<std::int64_t>(cap.dst_state_offset);
        const auto liv_st         = static_cast<std::int64_t>(cap.live_state_offset);
        i32(p.cap)[idx]           = cols - i32(p.skip)[r];
        i32(p.raw_cap)[idx]       = cols;
        i64(p.cap_source)[idx]    = src_st;
        i64(p.cap_destination)[idx] = dst_st;
        v.captures.push_back(Glm5NextCapture{
            .row                    = r,
            .conditioning_column    = (ragged ? cu[r] : width * r) + cols - 1,
            .pair_begin             = ragged ? pair_cu[r] : width * r,
            .pair_count             = ragged ? (pair_cu[r + 1] - pair_cu[r]) : width,
            .raw_cap_cols_host      = cols,
            .src_state_offset_host  = src_st,
            .dst_state_offset_host  = dst_st,
            .live_state_offset_host = liv_st,
            .cap_cols               = tensor(p.cap + sizeof(std::int32_t) * idx, {1}),
            .raw_cap_cols           = tensor(p.raw_cap + sizeof(std::int32_t) * idx, {1}),
            .source                 = tensor(p.cap_source + sizeof(std::int64_t) * idx, {1},
                                             DType::I64),
            .destination            = tensor(p.cap_destination + sizeof(std::int64_t) * idx, {1},
                                             DType::I64),
        });
    }

    const std::size_t bytes = p.masks + mask_words * sizeof(std::uint32_t);
    copy_bytes_async(device_.span().subspan(0U, bytes), pinned.span().subspan(0U, bytes), exec);
    return v;
}

Glm5NextSamplingFlags Glm5NextStepMeta::stage_decision(
    std::span<const model::SequenceStepWork> rows, const Glm5NextStepView& view,
    const model::DecisionBatch& batch, bool is_spec, const Tensor& token_counts,
    std::uint32_t flight_slot, const ExecutionView& exec) {
    if (flight_slot >= decision_slots_.size()) {
        throw std::invalid_argument("glm5next: invalid decision flight_slot");
    }
    auto l                     = layout_;
    l.grammar_masks_off        = view.grammar_masks_off;
    const std::size_t base_off = l.decision_begin_off;
    const std::size_t hdr_sz   = l.header_bytes - base_off;
    auto& dpin                 = decision_slots_[flight_slot];
    auto* base                 = dpin.data();
    std::memset(base, 0, hdr_sz);

    auto* h_live  = reinterpret_cast<std::int32_t*>(base + (l.live_rows_off - base_off));
    auto* h_ext   = reinterpret_cast<std::int32_t*>(base + (l.extents_off - base_off));
    auto* h_vcol  = reinterpret_cast<std::int32_t*>(base + (l.valid_cols_off - base_off));
    auto* h_scfg  = reinterpret_cast<ops::SamplingConfig*>(base + (l.sampling_cfgs_off - base_off));
    auto* h_gmask = reinterpret_cast<std::uint32_t*>(base + hdr_sz);

    for (std::int32_t s = 0; s < view.batch; ++s) { h_scfg[s] = ops::SamplingConfig{}; }

    auto find_decision = [&](context::SequenceId seq_id) -> const model::SequenceDecisionInput* {
        for (const auto& inp : batch.inputs) {
            if (inp.seq_id == seq_id) { return &inp; }
        }
        return nullptr;
    };

    Glm5NextSamplingFlags flags{};
    std::size_t compact_words = 0U;
    const std::int32_t k_max  = std::max<std::int32_t>(0, view.width - 1);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& w        = rows[i];
        const auto s         = static_cast<std::int32_t>(i);
        const auto* dec      = find_decision(w.seq_id);
        if (dec != nullptr && dec->dead_end) {
            h_live[s] = 0;
            h_ext[s]  = 0;
            h_vcol[s] = 0;
            h_scfg[s] = ops::SamplingConfig{};
            continue;
        }
        h_live[s]          = 1;
        std::int32_t k_eff = 0;
        if (is_spec) {
            const auto k_bud =
                std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), k_max);
            k_eff = (dec != nullptr)
                        ? std::min<std::int32_t>(
                              static_cast<std::int32_t>(dec->approved_drafts.size()), k_bud)
                        : k_bud;
        }
        h_ext[s]                   = k_eff;
        h_vcol[s]                  = 1 + k_eff;
        h_scfg[s]                  = build_sampling_config(w, token_counts, eos_, flags);
        h_scfg[s].reject_at_extent = (dec != nullptr) && dec->grammar_rejected_proposal;
        if (dec != nullptr && dec->mask_active && !dec->grammar_mask.empty()) {
            (void)common::pack_compact_grammar_mask_row(
                l, device_.data(), h_scfg[s], dec->grammar_mask, 1 + k_eff, h_gmask, compact_words,
                dec->grammar_mask_word_begin);
            flags.any_masked_or_stochastic = true;
        }
    }

    copy_bytes_async(device_.span().subspan(base_off, hdr_sz), dpin.span().subspan(0U, hdr_sz),
                     exec);
    if (compact_words > 0U) {
        const std::size_t gm_bytes = compact_words * sizeof(std::uint32_t);
        copy_bytes_async(device_.span().subspan(view.grammar_masks_off, gm_bytes),
                         dpin.span().subspan(hdr_sz, gm_bytes), exec);
    }
    return flags;
}

} // namespace ninfer::models::glm5next
