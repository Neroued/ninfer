#include "qwen4/program/step_meta.h"

#include "ninfer/core/transfer.h"
#include "qwen4/execution/mtp.h"
#include "qwen4/program/vision.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::qwen4 {

Qwen4ContextViews bind_qwen4_context(const Qwen4ContextLayout& layout, MemorySpan arena,
                                     const FixedAuxPool& aux, std::uint32_t cp_rank) {
    const auto track = [&](std::uint32_t id) {
        return id == UINT32_MAX
                   ? ops::PagedKvTrackView{}
                   : layout.bind_paged_track(id, arena, aux, cp_rank, aux.plan().cp_size);
    };
    const auto field = [&](std::uint32_t id) {
        return id == UINT32_MAX ? ops::StateFieldSlice{.layers = 0} : layout.state_field(id);
    };
    return {
        .main_kv             = track(layout.main_kv_track_id),
        .main_qsa_index      = track(layout.main_qsa_index_track_id),
        .mtp_kv              = track(layout.mtp_kv_track_id),
        .mtp_qsa_index       = track(layout.mtp_qsa_index_track_id),
        .gdn_recurrent       = field(layout.gdn_recurrent_field_idx),
        .gdn_conv            = field(layout.gdn_conv_field_idx),
        .main_qsa_raw_keys   = field(layout.main_qsa_raw_keys_field_idx),
        .main_qsa_first_rope = field(layout.main_qsa_first_rope_field_idx),
        .ple_conv_history    = field(layout.ple_conv_history_field_idx),
        .ple_raw_tail        = field(layout.ple_raw_tail_field_idx),
        .sample_hidden       = field(layout.sample_hidden_field_idx),
        .mtp_conditioning    = field(layout.mtp_conditioning_field_idx),
        .mtp_qsa_raw_keys    = field(layout.mtp_qsa_raw_keys_field_idx),
        .mtp_qsa_first_rope  = field(layout.mtp_qsa_first_rope_field_idx),
        .dflash_swa_k        = field(layout.dflash_swa_k_field_idx),
        .dflash_swa_v        = field(layout.dflash_swa_v_field_idx),
        .arena               = arena,
        .image_bytes         = layout.compiled.device_state_bytes,
    };
}

ops::StateImageBatchView Qwen4ContextViews::state(const Tensor& src, const Tensor& dst) const {
    return {arena, src, dst, image_bytes, src.ne[0]};
}

ops::QsaTailStateView Qwen4ContextViews::mtp_tail(const ops::StateImageBatchView& state) const {
    return {state, mtp_qsa_raw_keys, mtp_qsa_first_rope, 0};
}

ops::StateImageBatchView Qwen4StepView::state(const Qwen4ContextViews& ctx) const {
    return ctx.state(src_state_offsets, dst_state_offsets);
}

ops::RaggedBatchView Qwen4StepView::ragged() const {
    if (width != 0) throw std::logic_error("Batched Qwen4 step has no ragged view");
    return {cu_seqlens, table_rows, positions, batch, tokens, max_seqlen};
}

namespace {

// The common header holds row metadata. Place the variable token payload before compact
// grammar masks so a single DMA transfers just the current shape and active mask words.
struct Payload {
    LayoutBuilder builder;

    std::size_t add(std::size_t count, std::size_t element = sizeof(std::int32_t)) {
        if (!count) return 0;
        return builder.add(count * element, 64, "Qwen4 step").offset;
    }

    std::size_t ids, positions, rope, cu, pair_cu, skip, previous_rope, ple, last;
    std::size_t draft_pos, draft_rope, draft_valid, working;
    std::size_t cap, raw_cap, cap_source, cap_destination, masks;

    Payload(std::size_t header, std::size_t n, std::size_t b, std::size_t drafts,
            std::size_t caps) {
        (void)add(header, 1);
        ids             = add(n);
        positions       = add(n);
        rope            = add(3 * n);
        cu              = add(b + 1);
        pair_cu         = add(b + 1);
        skip            = add(b);
        previous_rope   = add(3 * b);
        ple             = add(2 * b);
        last            = add(b);
        draft_pos       = add(drafts);
        draft_rope      = add(3 * drafts);
        draft_valid     = add(drafts);
        working         = add(b, sizeof(std::int64_t));
        cap             = add(caps);
        raw_cap         = add(caps);
        cap_source      = add(caps, sizeof(std::int64_t));
        cap_destination = add(caps, sizeof(std::int64_t));
        masks           = builder.finish(64);
    }
};

ops::SamplingConfig sampling(const model::SequenceStepWork& row, const Tensor& counts,
                             std::span<const TokenId> eos, Qwen4SamplingFlags& flags) {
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
            row.table_row >= static_cast<std::uint32_t>(counts.ne[1]))
            throw std::invalid_argument("Qwen4 sampling penalties require row token counts");
        sc.token_counts     = static_cast<const std::int32_t*>(counts.slice(1, row.table_row, 1).data);
        flags.any_penalties = true;
    }
    if (!s.ignore_eos && row.min_tokens_remaining) {
        sc.min_tokens_remaining = static_cast<std::int32_t>(
            std::min<std::uint32_t>(row.min_tokens_remaining, 65536U));
        const auto ban = [&](TokenId id) {
            const auto end = sc.banned_tokens + sc.num_banned_tokens;
            if (id < 0 || std::find(sc.banned_tokens, end, id) != end) return;
            if (sc.num_banned_tokens == ops::SamplingConfig::kMaxBannedTokens)
                throw std::invalid_argument("Too many Qwen4 minimum-length stop tokens");
            sc.banned_tokens[sc.num_banned_tokens++] = id;
        };
        for (auto id : eos) ban(id);
        for (auto id : s.stop_token_ids) ban(id);
    }
    if (sc.temperature > 0.0F || has_pen || s.return_logprobs || sc.num_banned_tokens > 0) {
        flags.any_masked_or_stochastic = true;
    }
    return sc;
}

} // namespace

Qwen4StepMeta::Qwen4StepMeta(const Qwen4Config& cfg, const Qwen4Weights& weights,
                             std::int32_t max_tokens, std::int32_t max_batch,
                             std::int32_t max_width, std::int32_t device_id,
                             std::uint32_t max_flight_slots, bool force_full_vocab_mask,
                             std::uint32_t public_vocab_size)
    : layout_([&] {
          const std::uint32_t eff_vocab =
              (public_vocab_size > 0U && public_vocab_size <= cfg.text.vocab_size)
                  ? public_vocab_size
                  : cfg.text.vocab_size;
          const int sb = force_full_vocab_mask ? 0 : weights.vocab_shard_begin;
          int sr       = (force_full_vocab_mask || weights.vocab_shard_rows <= 0)
                             ? static_cast<int>(eff_vocab)
                             : weights.vocab_shard_rows;
          if (!force_full_vocab_mask) {
              const int rem = std::max(0, static_cast<int>(eff_vocab) - sb);
              sr            = std::min(sr, rem);
          }
          return common::StepMetaLayout::build(max_batch, max_width, eff_vocab, sb,
                                               std::max(1, sr));
      }()),
      eos_(cfg.eos_token_ids), max_tokens_(max_tokens) {
    if (max_tokens <= 0 || max_batch <= 0 || max_width <= 0 || max_flight_slots == 0U)
        throw std::invalid_argument("Invalid Qwen4 step capacity");
    const auto drafts = static_cast<std::size_t>(max_batch) * (max_width - 1);
    const Payload p(layout_.header_bytes, max_tokens, max_batch, drafts, max_tokens);
    const std::size_t mask_bytes = layout_.total_bytes - layout_.grammar_masks_off;
    const auto bytes             = p.masks + mask_bytes;
    const std::size_t dec_bytes  = (layout_.header_bytes - layout_.decision_begin_off) + mask_bytes;
    pinned_slots_.reserve(max_flight_slots);
    decision_slots_.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        pinned_slots_.emplace_back(bytes);
        decision_slots_.emplace_back(dec_bytes);
    }
    device_ = DeviceBuffer(device_id, bytes);
}

std::size_t Qwen4StepMeta::pinned_bytes_total() const noexcept {
    std::size_t sum = 0;
    for (const auto& b : pinned_slots_) sum += b.size();
    for (const auto& b : decision_slots_) sum += b.size();
    return sum;
}

Qwen4StepView Qwen4StepMeta::stage_ragged(std::span<const model::SequenceStepWork> rows,
                                          const ExecutionView& exec,
                                          const Qwen4StageOptions& opts) {
    return stage(rows, 0, exec, opts);
}

Qwen4StepView Qwen4StepMeta::stage_batched(std::span<const model::SequenceStepWork> rows,
                                           std::int32_t width, const ExecutionView& exec,
                                           const Qwen4StageOptions& opts) {
    if (width <= 0) throw std::invalid_argument("Invalid Qwen4 batch width");
    return stage(rows, width, exec, opts);
}

Qwen4StepView Qwen4StepMeta::stage(std::span<const model::SequenceStepWork> rows,
                                   std::int32_t width, const ExecutionView& exec,
                                   const Qwen4StageOptions& opts) {
    const bool ragged = width == 0;
    if (rows.size() > static_cast<std::size_t>(layout_.max_batch) || width > layout_.max_w ||
        opts.padded_rows > layout_.max_batch || (ragged && opts.padded_rows) ||
        opts.flight_slot >= pinned_slots_.size())
        throw std::invalid_argument("Invalid Qwen4 physical step shape");
    if (!opts.work_to_slot.empty() && opts.work_to_slot.size() != rows.size())
        throw std::invalid_argument("Invalid Qwen4 work_to_slot size");
    const int b       = std::max(static_cast<int>(rows.size()), opts.padded_rows);
    std::size_t total = static_cast<std::size_t>(b) * width;
    if (ragged) {
        for (const auto& row : rows) {
            if (row.input_tokens.empty()) throw std::invalid_argument("Empty Qwen4 ragged row");
            total += row.input_tokens.size();
        }
    }
    if (!total || total > static_cast<std::size_t>(max_tokens_) || opts.captures.size() > total)
        throw std::invalid_argument("Qwen4 step exceeds staged token capacity");
    const int n = static_cast<int>(total);
    const int k = std::max(0, width - 1);
    auto l      = layout_;
    const Payload p(l.header_bytes, n, b, static_cast<std::size_t>(k) * b, opts.captures.size());
    l.grammar_masks_off = p.masks;
    auto& pinned        = pinned_slots_[opts.flight_slot];
    auto* host          = pinned.data();
    std::memset(host, 0, p.masks);
    const auto i32 = [&](std::size_t off) { return reinterpret_cast<std::int32_t*>(host + off); };
    const auto i64 = [&](std::size_t off) { return reinterpret_cast<std::int64_t*>(host + off); };
    const auto tensor = [&](std::size_t off, std::initializer_list<int> shape,
                            DType dtype = DType::I32) {
        return Tensor(device_.span().subspan(off, device_.size() - off), dtype, shape);
    };
    auto* configs          = reinterpret_cast<ops::SamplingConfig*>(host + l.sampling_cfgs_off);
    auto* cu               = i32(p.cu);
    auto* pair_cu          = i32(p.pair_cu);
    std::size_t mask_words = 0;
    Qwen4StepView v{};
    v.batch             = b;
    v.width             = width;
    v.tokens            = n;
    v.grammar_masks_off = p.masks;

    // Initialize every slot to inactive/cold defaults first so work_to_slot gaps stay branchless.
    for (int r = 0; r < b; ++r) {
        i64(p.working)[r]       = static_cast<std::int64_t>(r) * static_cast<std::int64_t>(mtp_tail_stride);
        i32(p.ple)[2 * r]       = -1;
        i32(p.ple)[2 * r + 1]   = -1;
        i64(l.state_src_off)[r] = -1;
        i64(l.state_dst_off)[r] = -1;
        i32(p.last)[r]          = -1;
        configs[r]              = {};
    }

    for (std::size_t wi = 0; wi < rows.size(); ++wi) {
        const int r = opts.work_to_slot.empty() ? static_cast<int>(wi) : opts.work_to_slot[wi];
        if (r < 0 || r >= b) throw std::invalid_argument("Invalid Qwen4 remapped row slot");
        const auto& row  = rows[wi];
        const int extent = std::min<std::uint32_t>(row.draft_budget, k);
        const int count  = ragged ? static_cast<int>(row.input_tokens.size())
                                  : (row.kind == model::SequenceWorkKind::Prefill
                                         ? static_cast<int>(row.input_tokens.size())
                                         : 1 + extent);
        if (count <= 0 || (!ragged && count > width) ||
            row.token_offset > static_cast<std::uint32_t>(INT32_MAX - count))
            throw std::invalid_argument("Invalid Qwen4 row length or position");
        const int start            = static_cast<int>(row.token_offset);
        const int skip             = start == 0;
        const int pair_start       = static_cast<int>(mtp_history_frontier(start));
        cu[r + 1]                  = cu[r] + count;
        pair_cu[r + 1]             = pair_cu[r] + count - skip;
        v.max_seqlen               = std::max(v.max_seqlen, count);
        v.max_pairs                = std::max(v.max_pairs, count - skip);
        i32(p.skip)[r]             = skip;
        i32(p.last)[r]             = count - 1;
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
        if (!row.ple_token_ids.empty()) {
            if (row.ple_token_ids.size() != 2)
                throw std::invalid_argument("Invalid Qwen4 PLE tail");
            std::copy(row.ple_token_ids.begin(), row.ple_token_ids.end(), i32(p.ple) + 2 * r);
        }

        const auto& delta = row.mrope;
        const auto entry  = opts.vision && delta.host_positions_handle
                                ? opts.vision->find(delta.host_positions_handle)
                                : nullptr;
        if (opts.vision && delta.host_positions_handle && (!entry || entry->mrope_positions.empty()))
            throw std::invalid_argument("Missing Qwen4 M-RoPE prompt positions");
        const std::array deltas{delta.t_delta, delta.h_delta, delta.w_delta};
        const auto rope = [&](int axis, int position) {
            if (entry) {
                const auto length = entry->mrope_positions.size() / 3;
                if (static_cast<std::size_t>(position) < length)
                    return entry->mrope_positions[length * axis + position];
            }
            return position + (delta.enabled ? deltas[axis] : 0);
        };
        for (int axis = 0; axis < 3; ++axis)
            i32(p.previous_rope)[3 * r + axis] = rope(axis, pair_start);
        // Match the last live token's coordinates on the masked suffix.
        for (int j = 0; j < (ragged ? count : width); ++j) {
            const int col      = (ragged ? cu[r] : width * r) + j;
            const int position = start + std::min(j, count - 1);
            if (static_cast<std::size_t>(j) < row.input_tokens.size())
                i32(p.ids)[col] = row.input_tokens[j];
            else if (j > 0 && static_cast<std::size_t>(j) <= row.draft_tokens.size())
                i32(p.ids)[col] = row.draft_tokens[j - 1];
            i32(p.positions)[col] = position;
            for (int axis = 0; axis < 3; ++axis) {
                const int idx    = ragged ? axis * n + col : (3 * r + axis) * width + j;
                i32(p.rope)[idx] = rope(axis, position);
            }
        }
        for (int j = 0; j < k; ++j) {
            const int slot           = j * b + r;
            const int position       = pair_start + std::min(j, extent);
            i32(p.draft_valid)[slot] = j < extent;
            i32(p.draft_pos)[slot]   = position;
            for (int axis = 0; axis < 3; ++axis)
                i32(p.draft_rope)[3 * slot + axis] = rope(axis, position);
        }

        // Always stage immutable sampling parameters (temperature, seed, top_p/k, penalties) so
        // DFlash2 proposal honors stochastic rows even when another row defers its grammar mask.
        configs[r] = sampling(row, opts.token_counts, eos_, v.sampling_flags);
        if (!opts.skip_sampling_configs && row.has_grammar_mask && !row.grammar_mask.empty()) {
            (void)common::pack_compact_grammar_mask_row(
                l, device_.data(), configs[r], row.grammar_mask, ragged ? 1 : 1 + extent,
                reinterpret_cast<std::uint32_t*>(host + p.masks), mask_words,
                row.grammar_mask_word_begin);
            v.sampling_flags.any_masked_or_stochastic = true;
        }
    }
    if (ragged) {
        for (int r = static_cast<int>(rows.size()); r < b; ++r) {
            cu[r + 1]      = cu[r];
            pair_cu[r + 1] = pair_cu[r];
        }
    }
    v.pairs             = pair_cu[b];
    v.token_ids         = ragged ? tensor(p.ids, {n}) : tensor(p.ids, {width, b});
    v.ple_token_ids     = v.token_ids;
    v.positions         = ragged ? tensor(p.positions, {n}) : tensor(p.positions, {width, b});
    v.rope_positions    = ragged ? tensor(p.rope, {n, 3}) : tensor(p.rope, {width, 3, b});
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
    v.previous_rope     = tensor(p.previous_rope, {3, b});
    v.ple_prev_tails    = tensor(p.ple, {2, b});
    v.extents           = tensor(l.extents_off, {b});
    v.last_columns      = tensor(p.last, {b});
    v.working_offsets   = tensor(p.working, {b}, DType::I64);
    v.sampling_configs =
        reinterpret_cast<const ops::SamplingConfig*>(device_.data() + l.sampling_cfgs_off);
    if (k) {
        v.draft_positions = tensor(p.draft_pos, {b, k});
        v.draft_rope      = tensor(p.draft_rope, {3, b, k});
        v.draft_valid     = tensor(p.draft_valid, {b, k});
    }
    std::vector<std::uint64_t> seen_cap_dsts;
    seen_cap_dsts.reserve(opts.captures.size());
    for (const auto& cap : opts.captures) {
        if (cap.work_index >= rows.size())
            throw std::invalid_argument("Invalid Qwen4 checkpoint work_index");
        const auto& row = rows[cap.work_index];
        const int r     = opts.work_to_slot.empty() ? static_cast<int>(cap.work_index)
                                                    : opts.work_to_slot[cap.work_index];
        const int row_len = i32(l.valid_cols_off)[r];
        if (!cap.cap_cols || cap.cap_cols > static_cast<std::uint32_t>(row_len) ||
            (!ragged && cap.cap_cols >= static_cast<std::uint32_t>(width)))
            throw std::invalid_argument("Invalid Qwen4 checkpoint prefix");
        if (cap.dst_state_offset == context::kInvalidByteOffset)
            throw std::invalid_argument("Invalid Qwen4 checkpoint destination offset");
        const std::uint64_t expected_src =
            row.zero_init_state ? context::kInvalidByteOffset : row.src_state_offset;
        if (cap.src_state_offset != expected_src)
            throw std::invalid_argument("Qwen4 checkpoint src_state_offset disagrees with work row");
        if (cap.dst_state_offset == cap.live_state_offset)
            throw std::invalid_argument("Qwen4 checkpoint dst_state_offset aliases live state");
        for (const auto& other : rows) {
            if ((!other.zero_init_state && other.src_state_offset == cap.dst_state_offset) ||
                other.dst_state_offset == cap.dst_state_offset) {
                throw std::invalid_argument(
                    "Qwen4 checkpoint dst_state_offset aliases active row state");
            }
        }
        if (std::ranges::find(seen_cap_dsts, cap.dst_state_offset) != seen_cap_dsts.end()) {
            throw std::invalid_argument("Qwen4 duplicate checkpoint dst_state_offset");
        }
        seen_cap_dsts.push_back(cap.dst_state_offset);
        const auto i              = v.captures.size();
        const int cols            = static_cast<int>(cap.cap_cols);
        const std::int64_t src_st = static_cast<std::int64_t>(cap.src_state_offset);
        const std::int64_t dst_st = static_cast<std::int64_t>(cap.dst_state_offset);
        const std::int64_t liv_st = static_cast<std::int64_t>(cap.live_state_offset);
        i32(p.cap)[i]             = cols - i32(p.skip)[r];
        i32(p.raw_cap)[i]         = cols;
        i64(p.cap_source)[i]      = src_st;
        i64(p.cap_destination)[i] = dst_st;
        v.captures.push_back(Qwen4Capture{
            .row                    = r,
            .conditioning_column    = (ragged ? cu[r] : width * r) + cols - 1,
            .pair_begin             = ragged ? pair_cu[r] : width * r,
            .pair_count             = ragged ? pair_cu[r + 1] - pair_cu[r] : width,
            .raw_cap_cols_host      = cols,
            .src_state_offset_host  = src_st,
            .dst_state_offset_host  = dst_st,
            .live_state_offset_host = liv_st,
            .cap_cols               = tensor(p.cap + sizeof(std::int32_t) * i, {1}),
            .raw_cap_cols           = tensor(p.raw_cap + sizeof(std::int32_t) * i, {1}),
            .source                 = tensor(p.cap_source + sizeof(std::int64_t) * i, {1}, DType::I64),
            .destination            = tensor(p.cap_destination + sizeof(std::int64_t) * i, {1}, DType::I64),
        });
    }
    const auto bytes = p.masks + mask_words * sizeof(std::uint32_t);
    copy_bytes_async(device_.span().subspan(0, bytes), pinned.span().subspan(0, bytes), exec);
    return v;
}

Qwen4SamplingFlags Qwen4StepMeta::stage_decision(
    std::span<const model::SequenceStepWork> rows, const Qwen4StepView& view,
    const model::DecisionBatch& batch, bool is_spec, const Tensor& token_counts,
    std::uint32_t flight_slot, const ExecutionView& exec,
    std::span<const std::int32_t> work_to_slot) {
    if (flight_slot >= decision_slots_.size())
        throw std::invalid_argument("Invalid Qwen4 decision flight_slot");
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

    for (std::int32_t s = 0; s < view.batch; ++s) {
        h_scfg[s] = ops::SamplingConfig{};
    }

    auto find_decision = [&](context::SequenceId seq_id) -> const model::SequenceDecisionInput* {
        for (const auto& inp : batch.inputs) {
            if (inp.seq_id == seq_id) return &inp;
        }
        return nullptr;
    };

    Qwen4SamplingFlags flags{};
    std::size_t compact_words = 0;
    const std::int32_t k_max  = std::max<std::int32_t>(0, view.width - 1);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& w       = rows[i];
        const std::int32_t s = work_to_slot.empty() ? static_cast<std::int32_t>(i) : work_to_slot[i];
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
            const std::int32_t k_bud =
                std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), k_max);
            k_eff = (dec != nullptr)
                        ? std::min<std::int32_t>(
                              static_cast<std::int32_t>(dec->approved_drafts.size()), k_bud)
                        : k_bud;
        }
        h_ext[s]  = k_eff;
        h_vcol[s] = 1 + k_eff;
        h_scfg[s] = sampling(w, token_counts, eos_, flags);
        if (dec != nullptr && dec->mask_active && !dec->grammar_mask.empty()) {
            (void)common::pack_compact_grammar_mask_row(
                l, device_.data(), h_scfg[s], dec->grammar_mask, 1 + k_eff, h_gmask, compact_words,
                dec->grammar_mask_word_begin);
            flags.any_masked_or_stochastic = true;
        }
    }

    copy_bytes_async(device_.span().subspan(base_off, hdr_sz), dpin.span().subspan(0, hdr_sz), exec);
    if (compact_words > 0U) {
        const std::size_t gm_bytes = compact_words * sizeof(std::uint32_t);
        copy_bytes_async(device_.span().subspan(view.grammar_masks_off, gm_bytes),
                         dpin.span().subspan(hdr_sz, gm_bytes), exec);
    }
    return flags;
}

} // namespace ninfer::models::qwen4
