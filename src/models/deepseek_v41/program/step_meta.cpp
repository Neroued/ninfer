#include "deepseek_v41/program/step_meta.h"

#include "ninfer/core/transfer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

using common::align_up;

int projected_position(const model::SequenceStepWork& row) {
    if (row.start_layer) return static_cast<int>(row.decoder_start_pos + row.token_count) - 1;
    const int len = row.input_tokens.empty() ? static_cast<int>(row.token_count)
                                             : static_cast<int>(row.input_tokens.size());
    const int end = static_cast<int>(row.token_offset) + len;
    if (!len || (!row.require_exact_swa && end <= static_cast<int>(row.decoder_start_pos)))
        return -1;
    return end - 1;
}

} // namespace

DeepSeekV41StepMeta::DeepSeekV41StepMeta(const DeepSeekV41Config& cfg,
                                         const DeepSeekV41Weights& weights, std::int32_t max_tokens,
                                         std::int32_t max_batch, std::int32_t max_width,
                                         std::int32_t device_id, std::uint32_t max_flight_slots,
                                         std::int32_t peer_count, std::uint32_t public_vocab_size)
    : cfg_(cfg), eos_(cfg.eos_token_ids), max_tokens_(std::max<std::int32_t>(1, max_tokens)),
      max_batch_(std::max<std::int32_t>(1, max_batch)),
      max_width_(std::max<std::int32_t>(1, max_width)) {
    const std::int32_t vocab =
        public_vocab_size > 0U ? static_cast<std::int32_t>(public_vocab_size)
                               : static_cast<std::int32_t>(cfg.text.vocab_size);
    const std::int32_t shard_begin = weights.owns_output_head ? weights.vocab_shard_begin : 0;
    const std::int32_t shard_rows  = weights.owns_output_head ? weights.vocab_shard_rows : vocab;

    base_layout_ = common::StepMetaLayout::build(max_batch_, max_width_, vocab, shard_begin,
                                                 shard_rows, peer_count);

    const auto mask_bytes = base_layout_.total_bytes - base_layout_.grammar_masks_off;
    std::size_t off       = base_layout_.header_bytes;
    auto place      = [&](std::size_t bytes, std::size_t align = 64U) {
        off                 = align_up(off, align);
        const std::size_t r = off;
        off += bytes;
        return r;
    };

    extra_.enc_floor_off      = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.dec_floor_off      = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.dspark_floor_off   = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.dspark_valid_off   = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    // Batched masks overlap the ragged payload. Both layouts place masks last.
    base_layout_.grammar_masks_off = align_up(off, 64U);
    base_layout_.total_bytes       = base_layout_.grammar_masks_off + mask_bytes;
    extra_.ragged_cu_off      = place(static_cast<std::size_t>(max_batch_ + 1) * sizeof(std::int32_t));
    extra_.ragged_toks_off    = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::int32_t));
    extra_.ragged_pos_off     = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::int32_t));
    extra_.dec_keep_cols_off  = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::int32_t));
    extra_.dec_cu_off         = place(static_cast<std::size_t>(max_batch_ + 1) * sizeof(std::int32_t));
    extra_.dec_pos_off        = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::int32_t));
    extra_.dec_rows_off       = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.dec_src_state_off  = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int64_t));
    extra_.dec_dst_state_off  = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int64_t));
    extra_.dec_floor_comp_off = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.dec_img_mask_off   = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::uint8_t));
    extra_.enc_img_mask_off   = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::uint8_t));
    extra_.eng_act_mask_off   = place(static_cast<std::size_t>(max_tokens_) * sizeof(std::uint8_t));
    extra_.enc_seq_end_off    = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.dec_seq_end_off    = place(static_cast<std::size_t>(max_batch_) * sizeof(std::int32_t));
    extra_.ragged_masks_off   = align_up(off, 64U);
    extra_.total_bytes        = align_up(extra_.ragged_masks_off + mask_bytes, 256U);

    device_ = DeviceBuffer(device_id, extra_.total_bytes);
    const std::uint32_t slots = std::max<std::uint32_t>(1U, max_flight_slots);
    pinned_slots_.reserve(slots);
    decision_slots_.reserve(slots);
    for (std::uint32_t i = 0U; i < slots; ++i) {
        pinned_slots_.emplace_back(extra_.total_bytes);
        decision_slots_.emplace_back(align_up(base_layout_.decision_bytes + 64U, 256U));
    }
}

std::size_t DeepSeekV41StepMeta::pinned_bytes_total() const noexcept {
    std::size_t total = 0U;
    for (const auto& b : pinned_slots_) { total += b.size(); }
    for (const auto& b : decision_slots_) { total += b.size(); }
    return total;
}

DeepSeekV41StepView DeepSeekV41StepMeta::stage_ragged(
    std::span<const model::SequenceStepWork> rows, const ExecutionView& exec,
    const DeepSeekV41StageOptions& opts) {
    const std::int32_t B = static_cast<std::int32_t>(rows.size());
    if (B <= 0 || B > max_batch_) {
        throw std::invalid_argument("DeepSeekV41StepMeta::stage_ragged: invalid batch size");
    }

    auto& pin       = pinned_slots_.at(opts.flight_slot % pinned_slots_.size());
    std::byte* h    = pin.data();
    std::byte* d    = device_.span().data;
    const auto d_id = device_.device_id();

    auto h_i32 = [&](std::size_t off) { return reinterpret_cast<std::int32_t*>(h + off); };
    auto h_i64 = [&](std::size_t off) { return reinterpret_cast<std::int64_t*>(h + off); };
    std::memset(h, 0, base_layout_.header_bytes);
    auto h_u8  = [&](std::size_t off) { return reinterpret_cast<std::uint8_t*>(h + off); };
    auto d_span = [&](std::size_t off, std::size_t bytes) {
        return MemorySpan{d + off, bytes, MemoryKind::Device, d_id};
    };

    const std::uint32_t dec_start_layer  = cfg_.text.csa2.decoder_start_layer;
    const std::uint32_t step_start_layer = rows.front().start_layer;
    const bool step_readonly_replay      = rows.front().is_kv_readonly_replay;
    for (const auto& r : rows) {
        if (r.start_layer != step_start_layer) {
            throw std::invalid_argument(
                "DeepSeekV41StepMeta: mixed start_layer within a single ragged step is unsupported");
        }
        if (r.is_kv_readonly_replay != step_readonly_replay) {
            throw std::invalid_argument(
                "DeepSeekV41StepMeta: mixed readonly-replay and new-prefill rows in one ragged "
                "step are forbidden");
        }
    }
    const bool form2_d_entry = (step_start_layer == dec_start_layer);

    auto* p_cu       = h_i32(extra_.ragged_cu_off);
    auto* p_toks     = h_i32(extra_.ragged_toks_off);
    auto* p_pos      = h_i32(extra_.ragged_pos_off);
    auto* p_rows     = h_i32(base_layout_.table_rows_off);
    auto* p_live     = h_i32(base_layout_.live_rows_off);
    auto* p_src_off  = h_i64(base_layout_.state_src_off);
    auto* p_dst_off  = h_i64(base_layout_.state_dst_off);
    auto* p_enc_fl   = h_i32(extra_.enc_floor_off);
    auto* p_dec_fl   = h_i32(extra_.dec_floor_off);
    auto* p_dsp_fl   = h_i32(extra_.dspark_floor_off);
    auto* p_enc_end  = h_i32(extra_.enc_seq_end_off);
    DeepSeekV41StepView view{};
    view.batch                 = B;
    view.width                 = 0;
    view.start_layer           = step_start_layer;
    view.is_kv_readonly_replay = step_readonly_replay;
    view.seq_end_positions_host.resize(static_cast<std::size_t>(B), 0);

    p_cu[0]                  = 0;
    std::int32_t total_toks  = 0;
    std::int32_t max_seqlen  = 0;
    bool any_yoco_compaction = false;

    for (std::int32_t i = 0; i < B; ++i) {
        const auto& r = rows[static_cast<std::size_t>(i)];
        const std::int32_t len =
            form2_d_entry
                ? static_cast<std::int32_t>(r.token_count)
                : static_cast<std::int32_t>(
                      r.input_tokens.empty() ? r.token_count : r.input_tokens.size());
        if (total_toks + len > max_tokens_) {
            throw std::invalid_argument("DeepSeekV41StepMeta: ragged step exceeds max_tokens");
        }

        const std::int32_t base_pos =
            form2_d_entry ? static_cast<std::int32_t>(r.decoder_start_pos)
                          : static_cast<std::int32_t>(r.token_offset);
        for (std::int32_t j = 0; j < len; ++j) {
            p_toks[total_toks + j] =
                (!form2_d_entry && static_cast<std::size_t>(j) < r.input_tokens.size())
                    ? r.input_tokens[static_cast<std::size_t>(j)]
                    : 0;
            p_pos[total_toks + j] = base_pos + j;
        }

        if (form2_d_entry) {
            view.bridge_ranges.push_back(BridgeSeqRange{
                .bridge_arena_offset = r.bridge_arena_offset,
                .src_tok_begin       = total_toks,
                .dst_row_offset      = 0,
                .bridge_rows         = len,
            });
        } else if (opts.encoder_only_prefill) {
            const std::uint32_t tail_beg = r.decoder_start_pos;
            const std::uint32_t seq_beg  = r.token_offset;
            const std::uint32_t seq_end  = seq_beg + static_cast<std::uint32_t>(len);
            const std::uint32_t keep_beg = std::max(seq_beg, tail_beg);
            if (keep_beg < seq_end) {
                view.bridge_ranges.push_back(BridgeSeqRange{
                    .bridge_arena_offset = r.bridge_arena_offset,
                    .src_tok_begin = total_toks + static_cast<std::int32_t>(keep_beg - seq_beg),
                    .dst_row_offset = static_cast<std::int32_t>(keep_beg - tail_beg),
                    .bridge_rows    = static_cast<std::int32_t>(seq_end - keep_beg),
                });
            }
        }

        if (!form2_d_entry && !opts.encoder_only_prefill && !r.require_exact_swa &&
            r.decoder_start_pos > r.token_offset) {
            any_yoco_compaction = true;
        }

        total_toks += len;
        p_cu[i + 1] = total_toks;
        max_seqlen  = std::max(max_seqlen, len);

        p_rows[i] = static_cast<std::int32_t>(r.table_row);
        p_live[i] = 1;
        p_src_off[i] =
            r.zero_init_state ? -1LL : static_cast<std::int64_t>(r.src_state_offset);
        p_dst_off[i] = static_cast<std::int64_t>(r.dst_state_offset);
        p_enc_fl[i]  = static_cast<std::int32_t>(r.encoder_swa_valid_floor);
        p_dec_fl[i]  = static_cast<std::int32_t>(r.decoder_swa_valid_floor);
        p_dsp_fl[i]  = static_cast<std::int32_t>(r.dspark_swa_valid_floor);
        p_enc_end[i] = base_pos + len;
        view.seq_end_positions_host[static_cast<std::size_t>(i)] = base_pos + len;
    }

    view.tokens     = total_toks;
    view.max_seqlen = std::max(1, max_seqlen);

    // Stage vision active_mask (1 = active text for Engram, 0 = vision) and encoder image_mask
    // (1 = vision, 0 = text for MoE bias_vl across ALL stages, including PP Stage > 0 and RaggedSuffix).
    const bool has_vis_mask =
        !form2_d_entry && !opts.vision_mask_host.empty() &&
        opts.vision_mask_host.size() == static_cast<std::size_t>(total_toks);
    if (has_vis_mask) {
        auto* p_eng = h_u8(extra_.eng_act_mask_off);
        auto* p_img = h_u8(extra_.enc_img_mask_off);
        for (std::int32_t t = 0; t < total_toks; ++t) {
            const std::uint8_t is_vis = opts.vision_mask_host[static_cast<std::size_t>(t)] ? 1U : 0U;
            p_eng[t]                  = is_vis ? 0U : 1U;
            p_img[t]                  = is_vis;
        }
        view.engram_active_mask =
            Tensor(d_span(extra_.eng_act_mask_off, static_cast<std::size_t>(total_toks)),
                   DType::U8, {total_toks});
        view.image_mask =
            Tensor(d_span(extra_.enc_img_mask_off, static_cast<std::size_t>(total_toks)),
                   DType::U8, {total_toks});
    }

    // Expand Form II D 17-byte tail_image_mask into Device U8 [total_toks] when any bit is set.
    if (form2_d_entry) {
        bool any_img        = false;
        auto* p_img         = h_u8(extra_.dec_img_mask_off);
        std::int32_t cursor = 0;
        for (std::int32_t i = 0; i < B; ++i) {
            const auto& r        = rows[static_cast<std::size_t>(i)];
            const std::int32_t n = static_cast<std::int32_t>(r.token_count);
            for (std::int32_t j = 0; j < n; ++j) {
                const std::size_t byte_idx = static_cast<std::size_t>(j) >> 3U;
                const bool bit =
                    (byte_idx < r.tail_image_mask.size()) &&
                    ((r.tail_image_mask[byte_idx] >> (static_cast<std::uint32_t>(j) & 7U)) & 1U) !=
                        0U;
                p_img[cursor + j] = bit ? 1U : 0U;
                if (bit) { any_img = true; }
            }
            cursor += n;
        }
        if (any_img) {
            view.form2_tail_image_mask =
                Tensor(d_span(extra_.dec_img_mask_off, static_cast<std::size_t>(total_toks)),
                       DType::U8, {total_toks});
            view.image_mask = view.form2_tail_image_mask;
        }
    }

    // Build YoCo Decoder compaction plan (when !form2_d_entry && !encoder_only_prefill && any_yoco_compaction).
    if (any_yoco_compaction) {
        auto* p_keep   = h_i32(extra_.dec_keep_cols_off);
        auto* p_dcu    = h_i32(extra_.dec_cu_off);
        auto* p_dpos   = h_i32(extra_.dec_pos_off);
        auto* p_drows  = h_i32(extra_.dec_rows_off);
        auto* p_dsrc   = h_i64(extra_.dec_src_state_off);
        auto* p_ddst   = h_i64(extra_.dec_dst_state_off);
        auto* p_dfloor = h_i32(extra_.dec_floor_comp_off);
        auto* p_dimg   = h_u8(extra_.dec_img_mask_off);
        auto* p_dend   = h_i32(extra_.dec_seq_end_off);
        view.compaction.dec_seq_end_positions_host.clear();

        p_dcu[0]                = 0;
        std::int32_t dec_seqs   = 0;
        std::int32_t dec_toks   = 0;
        std::int32_t dec_maxlen = 0;
        bool dec_any_img        = false;

        for (std::int32_t i = 0; i < B; ++i) {
            const auto& r               = rows[static_cast<std::size_t>(i)];
            const std::int32_t enc_0    = p_cu[i];
            const std::int32_t enc_n    = p_cu[i + 1] - enc_0;
            const std::uint32_t seq_beg = r.token_offset;
            const std::uint32_t seq_end = r.token_offset + static_cast<std::uint32_t>(enc_n);
            const std::uint32_t keep_beg =
                r.require_exact_swa ? seq_beg : std::max(seq_beg, r.decoder_start_pos);
            if (keep_beg >= seq_end) { continue; }

            const std::int32_t local_start = static_cast<std::int32_t>(keep_beg - seq_beg);
            const std::int32_t keep_n      = static_cast<std::int32_t>(seq_end - keep_beg);
            for (std::int32_t j = 0; j < keep_n; ++j) {
                const std::int32_t src_col = enc_0 + local_start + j;
                p_keep[dec_toks + j]       = src_col;
                p_dpos[dec_toks + j]       = static_cast<std::int32_t>(keep_beg) + j;
                if (has_vis_mask) {
                    const std::uint8_t v =
                        opts.vision_mask_host[static_cast<std::size_t>(src_col)];
                    p_dimg[dec_toks + j] = v;
                    if (v != 0U) { dec_any_img = true; }
                }
            }
            p_drows[dec_seqs]  = static_cast<std::int32_t>(r.table_row);
            p_dsrc[dec_seqs]   = p_src_off[i];
            p_ddst[dec_seqs]   = p_dst_off[i];
            p_dfloor[dec_seqs] = static_cast<std::int32_t>(r.decoder_swa_valid_floor);
            p_dend[dec_seqs]   = static_cast<std::int32_t>(seq_end);
            view.compaction.dec_seq_end_positions_host.push_back(static_cast<std::int32_t>(seq_end));
            if (r.sample && keep_n > 0) {
                view.samp_dec_cols.push_back(dec_toks + keep_n - 1);
                view.samp_table_rows.push_back(static_cast<std::int32_t>(r.table_row));
            }
            dec_toks += keep_n;
            dec_maxlen = std::max(dec_maxlen, keep_n);
            ++dec_seqs;
            p_dcu[dec_seqs] = dec_toks;
        }

        auto& cp                     = view.compaction;
        cp.active                    = true;
        cp.dec_tokens                = dec_toks;
        cp.decoder_domain_max_tokens = std::max(dec_toks, opts.decoder_domain_max);
        if (dec_toks > 0 && dec_seqs > 0) {
            cp.keep_cols =
                Tensor(d_span(extra_.dec_keep_cols_off,
                              static_cast<std::size_t>(dec_toks) * sizeof(std::int32_t)),
                       DType::I32, {dec_toks});
            cp.dec_batch.cu_seqlens =
                Tensor(d_span(extra_.dec_cu_off,
                              static_cast<std::size_t>(dec_seqs + 1) * sizeof(std::int32_t)),
                       DType::I32, {dec_seqs + 1});
            cp.dec_batch.positions =
                Tensor(d_span(extra_.dec_pos_off,
                              static_cast<std::size_t>(dec_toks) * sizeof(std::int32_t)),
                       DType::I32, {dec_toks});
            cp.dec_batch.table_rows =
                Tensor(d_span(extra_.dec_rows_off,
                              static_cast<std::size_t>(dec_seqs) * sizeof(std::int32_t)),
                       DType::I32, {dec_seqs});
            cp.dec_batch.num_seqs     = dec_seqs;
            cp.dec_batch.total_tokens = dec_toks;
            cp.dec_batch.max_seqlen   = dec_maxlen;
            cp.dec_src_state_offsets =
                Tensor(d_span(extra_.dec_src_state_off,
                              static_cast<std::size_t>(dec_seqs) * sizeof(std::int64_t)),
                       DType::I64, {dec_seqs});
            cp.dec_dst_state_offsets =
                Tensor(d_span(extra_.dec_dst_state_off,
                              static_cast<std::size_t>(dec_seqs) * sizeof(std::int64_t)),
                       DType::I64, {dec_seqs});
            cp.decoder_swa_valid_floor =
                Tensor(d_span(extra_.dec_floor_comp_off,
                              static_cast<std::size_t>(dec_seqs) * sizeof(std::int32_t)),
                       DType::I32, {dec_seqs});
            cp.dec_seq_end_positions =
                Tensor(d_span(extra_.dec_seq_end_off,
                              static_cast<std::size_t>(dec_seqs) * sizeof(std::int32_t)),
                       DType::I32, {dec_seqs});
            if (dec_any_img) {
                cp.dec_image_mask =
                    Tensor(d_span(extra_.dec_img_mask_off, static_cast<std::size_t>(dec_toks)),
                           DType::U8, {dec_toks});
            }
        }
    } else if (!opts.encoder_only_prefill) {
        // Uncompacted ragged (Exact or Form II D): sample columns live in [0, total_toks).
        for (std::int32_t i = 0; i < B; ++i) {
            const auto& r      = rows[static_cast<std::size_t>(i)];
            const std::int32_t len = p_cu[i + 1] - p_cu[i];
            if (r.sample && len > 0) {
                view.samp_dec_cols.push_back(p_cu[i + 1] - 1);
                view.samp_table_rows.push_back(static_cast<std::int32_t>(r.table_row));
            }
        }
    }

    auto layout              = base_layout_;
    layout.grammar_masks_off = extra_.ragged_masks_off;
    auto stage               = opts.sampling;
    stage.prefill_position   = projected_position;
    if (!opts.encoder_only_prefill) {
        view.sampling =
            common::pack_sampling_rows(layout, h, device_.span(), rows, B, 0, stage, eos_);
    }
    const auto bytes = layout.grammar_masks_off + view.sampling.mask_bytes;
    copy_bytes_async(device_.span().subspan(0, bytes), pin.span().subspan(0, bytes), exec);

    view.token_ids =
        Tensor(d_span(extra_.ragged_toks_off,
                      static_cast<std::size_t>(total_toks) * sizeof(std::int32_t)),
               DType::I32, {total_toks});
    view.positions =
        Tensor(d_span(extra_.ragged_pos_off,
                      static_cast<std::size_t>(total_toks) * sizeof(std::int32_t)),
               DType::I32, {total_toks});
    view.cu_seqlens =
        Tensor(d_span(extra_.ragged_cu_off,
                      static_cast<std::size_t>(B + 1) * sizeof(std::int32_t)),
               DType::I32, {B + 1});
    view.table_rows =
        Tensor(d_span(base_layout_.table_rows_off,
                      static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.live_rows =
        Tensor(d_span(base_layout_.live_rows_off,
                      static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.src_state_offsets =
        Tensor(d_span(base_layout_.state_src_off,
                      static_cast<std::size_t>(B) * sizeof(std::int64_t)),
               DType::I64, {B});
    view.dst_state_offsets =
        Tensor(d_span(base_layout_.state_dst_off,
                      static_cast<std::size_t>(B) * sizeof(std::int64_t)),
               DType::I64, {B});
    view.encoder_swa_valid_floor =
        Tensor(d_span(extra_.enc_floor_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.decoder_swa_valid_floor =
        Tensor(d_span(extra_.dec_floor_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.dspark_swa_valid_floor =
        Tensor(d_span(extra_.dspark_floor_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.seq_end_positions =
        Tensor(d_span(extra_.enc_seq_end_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    return view;
}

DeepSeekV41StepView DeepSeekV41StepMeta::stage_batched(
    std::span<const model::SequenceStepWork> rows, std::int32_t width, const ExecutionView& exec,
    const DeepSeekV41StageOptions& opts) {
    const std::int32_t B_act = static_cast<std::int32_t>(rows.size());
    const std::int32_t B     = std::max(B_act, std::max<std::int32_t>(1, opts.padded_rows));
    if (B > max_batch_ || width < 1 || width > max_width_) {
        throw std::invalid_argument("DeepSeekV41StepMeta::stage_batched: invalid batch/width");
    }

    auto& pin       = pinned_slots_.at(opts.flight_slot % pinned_slots_.size());
    std::byte* h    = pin.data();
    std::byte* d    = device_.span().data;
    const auto d_id = device_.device_id();

    auto h_i32 = [&](std::size_t off) { return reinterpret_cast<std::int32_t*>(h + off); };
    auto h_i64 = [&](std::size_t off) { return reinterpret_cast<std::int64_t*>(h + off); };
    std::memset(h, 0, base_layout_.header_bytes);
    auto d_span = [&](std::size_t off, std::size_t bytes) {
        return MemorySpan{d + off, bytes, MemoryKind::Device, d_id};
    };

    auto* p_toks      = h_i32(base_layout_.tokens_off);
    auto* p_pos       = h_i32(base_layout_.positions_off);
    auto* p_base_pos  = h_i32(base_layout_.prev_pos_off);
    auto* p_rows      = h_i32(base_layout_.table_rows_off);
    auto* p_gpu_prev  = h_i32(base_layout_.use_gpu_prev_off);
    auto* p_src_off   = h_i64(base_layout_.state_src_off);
    auto* p_dst_off   = h_i64(base_layout_.state_dst_off);
    auto* p_live      = h_i32(base_layout_.live_rows_off);
    auto* p_extents   = h_i32(base_layout_.extents_off);
    auto* p_valid     = h_i32(base_layout_.valid_cols_off);
    auto* p_enc_fl    = h_i32(extra_.enc_floor_off);
    auto* p_dec_fl    = h_i32(extra_.dec_floor_off);
    auto* p_dsp_fl    = h_i32(extra_.dspark_floor_off);
    auto* p_dsp_val   = h_i32(extra_.dspark_valid_off);
    const std::int32_t dspark_blk =
        static_cast<std::int32_t>(std::max<std::uint32_t>(1U, cfg_.dspark.block_size));

    DeepSeekV41StepView view{};
    view.batch      = B;
    view.width      = width;
    view.tokens     = B * width;
    view.max_seqlen = width;

    for (std::int32_t i = 0; i < B; ++i) {
        if (i < B_act) {
            const auto& r            = rows[static_cast<std::size_t>(i)];
            const std::int32_t bpos  = static_cast<std::int32_t>(r.token_offset);
            const std::int32_t k_bud = (width > 1)
                                           ? std::min<std::int32_t>(
                                                 static_cast<std::int32_t>(r.draft_budget),
                                                 width - 1)
                                           : 0;
            const std::int32_t vcols = 1 + k_bud;
            p_toks[i]                = r.input_tokens.empty() ? 0 : r.input_tokens[0];
            p_base_pos[i]            = bpos;
            p_pos[i]                 = bpos;
            p_rows[i]     = static_cast<std::int32_t>(r.table_row);
            p_gpu_prev[i] = r.use_gpu_prev_token ? 1 : 0;
            p_src_off[i] =
                r.zero_init_state ? -1LL : static_cast<std::int64_t>(r.src_state_offset);
            p_dst_off[i] = static_cast<std::int64_t>(r.dst_state_offset);
            p_live[i]    = 1;
            p_extents[i] = k_bud;
            p_valid[i]   = vcols;
            p_enc_fl[i]  = static_cast<std::int32_t>(r.encoder_swa_valid_floor);
            p_dec_fl[i]  = static_cast<std::int32_t>(r.decoder_swa_valid_floor);
            p_dsp_fl[i]  = static_cast<std::int32_t>(r.dspark_swa_valid_floor);
            p_dsp_val[i] = dspark_blk;
        } else {
            p_toks[i]     = 0;
            p_base_pos[i] = 0;
            p_pos[i]      = 0;
            p_rows[i]     = 0;
            p_gpu_prev[i] = 0;
            p_src_off[i]  = -1LL;
            p_dst_off[i]  = -1LL;
            p_live[i]     = 0;
            p_extents[i]  = 0;
            p_valid[i]    = 0;
            p_enc_fl[i]   = 0;
            p_dec_fl[i]   = 0;
            p_dsp_fl[i]   = 0;
            p_dsp_val[i]  = 0;
        }
    }
    auto stage             = opts.sampling;
    stage.prefill_position = projected_position;
    view.sampling =
        common::pack_sampling_rows(base_layout_, h, device_.span(), rows, B, width, stage, eos_);
    const auto bytes = base_layout_.grammar_masks_off + view.sampling.mask_bytes;
    copy_bytes_async(device_.span().subspan(0, bytes), pin.span().subspan(0, bytes), exec);

    view.anchors =
        Tensor(d_span(base_layout_.tokens_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.token_ids =
        Tensor(d_span(base_layout_.tokens_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {1, B});
    view.positions = Tensor(
        d_span(base_layout_.positions_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
        DType::I32, {1, B});
    view.base_positions =
        Tensor(d_span(base_layout_.prev_pos_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.table_rows =
        Tensor(d_span(base_layout_.table_rows_off,
                      static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.use_gpu_prev =
        Tensor(d_span(base_layout_.use_gpu_prev_off,
                      static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.src_state_offsets =
        Tensor(d_span(base_layout_.state_src_off,
                      static_cast<std::size_t>(B) * sizeof(std::int64_t)),
               DType::I64, {B});
    view.dst_state_offsets =
        Tensor(d_span(base_layout_.state_dst_off,
                      static_cast<std::size_t>(B) * sizeof(std::int64_t)),
               DType::I64, {B});
    view.live_rows =
        Tensor(d_span(base_layout_.live_rows_off,
                      static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.extents =
        Tensor(d_span(base_layout_.extents_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.valid_columns =
        Tensor(d_span(base_layout_.valid_cols_off,
                      static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.encoder_swa_valid_floor =
        Tensor(d_span(extra_.enc_floor_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.decoder_swa_valid_floor =
        Tensor(d_span(extra_.dec_floor_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.dspark_swa_valid_floor =
        Tensor(d_span(extra_.dspark_floor_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    view.dspark_valid_columns =
        Tensor(d_span(extra_.dspark_valid_off, static_cast<std::size_t>(B) * sizeof(std::int32_t)),
               DType::I32, {B});
    return view;
}

void DeepSeekV41StepMeta::stage_decision(std::span<const model::SequenceStepWork> rows,
                                         const DeepSeekV41StepView& view,
                                         const common::SamplingStage& stage,
                                         std::span<const model::DecisionBatch> replies,
                                         std::uint32_t flight_slot, const ExecutionView& exec) {
    common::upload_sampling_decisions(base_layout_, decision_slots_.at(flight_slot), device_.span(),
                                      rows, view.batch, view.width, stage, replies, eos_, exec);
}

} // namespace ninfer::models::deepseek_v41
