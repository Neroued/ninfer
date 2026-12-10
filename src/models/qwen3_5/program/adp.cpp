#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

bool Qwen35StepExecutor::execute_adp_decode(const GpuStepContext& ctx) {
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t B_all = static_cast<std::int32_t>(cmd.work.size());
    if (B_all <= 0) { return false; }

    std::vector<std::size_t> owned;
    std::vector<std::int32_t> per_lane_b(rid.adp.size, 0);
    std::vector<std::int32_t> global_owner(B_all, 0);
    std::vector<std::int32_t> global_ord(B_all, 0);
    for (std::int32_t i = 0; i < B_all; ++i) {
        const std::uint32_t ow = static_cast<std::uint32_t>(cmd.work[i].seq_id % rid.adp.size);
        global_owner[i]        = static_cast<std::int32_t>(ow);
        global_ord[i]          = per_lane_b[ow]++;
        if (ow == rid.adp.rank) { owned.push_back(static_cast<std::size_t>(i)); }
    }
    std::int32_t B_slot = 1;
    for (std::uint32_t r = 0; r < rid.adp.size; ++r) {
        B_slot = std::max(B_slot, per_lane_b[r]);
    }
    const std::int32_t B_loc = static_cast<std::int32_t>(owned.size());

    auto sc = ws.scope();
    Tensor norm_loc = ws.alloc_tensor(DType::BF16, {H, B_slot});
    zero_device_bytes_kernel_async(norm_loc.memory_span(), exec);

    if (B_loc == 0) {
        BatchedTextStepInput bin{};
        bin.slot_tokens   = B_slot;
        bin.zero_source   = true;
        bin.microbatch_id = cmd.microbatch_id;
        st.text_exec->forward_batched(bin, norm_loc, ws, exec);
    } else {
        auto* pin    = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
        auto* h_tok  = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.tokens_off);
        auto* h_pos  = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.positions_off);
        auto* h_rows = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.table_rows_off);
        auto* h_live = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.live_rows_off);
        auto* h_gpup = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.use_gpu_prev_off);
        auto* h_sst  = reinterpret_cast<std::int64_t*>(pin + st.meta_layout.state_src_off);
        auto* h_dst  = reinterpret_cast<std::int64_t*>(pin + st.meta_layout.state_dst_off);
        const std::int32_t fb_row = static_cast<std::int32_t>(cmd.work[owned[0]].table_row);
        const std::int64_t fb_dst = static_cast<std::int64_t>(cmd.work[owned[0]].dst_state_offset);
        for (std::int32_t b = 0; b < B_slot; ++b) {
            if (b < B_loc) {
                const auto& w = cmd.work[owned[b]];
                const std::int32_t pe =
                    static_cast<std::int32_t>(w.token_offset) + (w.mrope.enabled ? w.mrope.t_delta : 0);
                h_tok[b]  = w.input_tokens.empty() ? 0 : w.input_tokens[0];
                h_pos[b]  = pe;
                h_rows[b] = static_cast<std::int32_t>(w.table_row);
                h_live[b] = 1;
                h_gpup[b] = w.use_gpu_prev_token ? 1 : 0;
                h_sst[b]  = w.zero_init_state
                                ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                                : static_cast<std::int64_t>(w.src_state_offset);
                h_dst[b]  = static_cast<std::int64_t>(w.dst_state_offset);
            } else {
                h_tok[b]  = 0;
                h_pos[b]  = 0;
                h_rows[b] = fb_row;
                h_live[b] = 0;
                h_gpup[b] = 0;
                h_sst[b]  = static_cast<std::int64_t>(context::kInvalidByteOffset);
                h_dst[b]  = fb_dst;
            }
        }
        copy_bytes_async(st.fixed_meta_dev.span().subspan(0, st.meta_layout.header_bytes),
                         st.slot_meta_pinned[cmd.flight_slot].span().subspan(0, st.meta_layout.header_bytes),
                         exec);
        Tensor d_tok  = meta_tensor(st.meta_layout.tokens_off, DType::I32, {B_slot});
        Tensor d_pos  = meta_tensor(st.meta_layout.positions_off, DType::I32, {B_slot});
        Tensor d_rows = meta_tensor(st.meta_layout.table_rows_off, DType::I32, {B_slot});
        Tensor d_live = meta_tensor(st.meta_layout.live_rows_off, DType::I32, {B_slot});
        Tensor d_gpup = meta_tensor(st.meta_layout.use_gpu_prev_off, DType::I32, {B_slot});
        Tensor d_sst  = meta_tensor(st.meta_layout.state_src_off, DType::I64, {B_slot});
        Tensor d_dst  = meta_tensor(st.meta_layout.state_dst_off, DType::I64, {B_slot});

        Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
        Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B_slot});
        ops::resolve_prev_tokens(d_tok, ltok_t, d_rows, d_gpup, tok_b, exec);

        ops::StateImageBatchView sv{};
        sv.arena_base  = arena_span(ctx.device_arena);
        sv.src_offsets = d_sst;
        sv.dst_offsets = d_dst;
        sv.image_bytes = st.ctx_layout.compiled.device_state_bytes;
        sv.num_seqs    = B_slot;
        auto main_kv   = st.ctx_layout.bind_paged_track(st.ctx_layout.main_kv_track_id,
                                                     arena_span(ctx.device_arena), ctx.aux_pool,
                                                     local_cp_rank, local_cp_size);
        BatchedTextStepInput bin{};
        bin.token_ids     = tok_b.view({1, B_slot});
        bin.positions     = d_pos.view({1, B_slot});
        bin.valid_columns = d_live;
        bin.table_rows    = d_rows;
        bin.main_kv       = main_kv;
        bin.state         = sv;
        bin.microbatch_id = cmd.microbatch_id;
        bin.slot_tokens   = B_slot;
        st.text_exec->forward_batched(bin, norm_loc, ws, exec);
    }

    if (st.weights.owns_lm_head) {
        Tensor norm_all = ws.alloc_tensor(
            DType::BF16, {H, B_slot * static_cast<std::int32_t>(rid.adp.size)});
        group_all_gather(st.comm_bindings.adp_group, norm_loc, norm_all, exec);

        Tensor norm_glob = ws.alloc_tensor(DType::BF16, {H, B_all});
        const std::size_t col_bytes = static_cast<std::size_t>(H) * 2U;
        std::vector<std::int32_t> g_pos(B_all, 0), g_rows(B_all, 0), g_live(B_all, 1);
        for (std::int32_t i = 0; i < B_all; ++i) {
            const std::size_t src_col =
                static_cast<std::size_t>(global_owner[i]) * static_cast<std::size_t>(B_slot) +
                static_cast<std::size_t>(global_ord[i]);
            copy_bytes_async(
                norm_glob.memory_span().subspan(static_cast<std::size_t>(i) * col_bytes, col_bytes),
                norm_all.const_memory_span().subspan(src_col * col_bytes, col_bytes), exec);
            const auto& w = cmd.work[i];
            g_pos[i]      = static_cast<std::int32_t>(w.token_offset) +
                            (w.mrope.enabled ? w.mrope.t_delta : 0);
            g_rows[i]     = static_cast<std::int32_t>(w.table_row);
        }
        Tensor d_gpos  = ws.alloc_tensor(DType::I32, {B_all});
        Tensor d_grows = ws.alloc_tensor(DType::I32, {B_all});
        Tensor d_glive = ws.alloc_tensor(DType::I32, {B_all});
        Tensor d_gout  = ws.alloc_tensor(DType::I32, {B_all});
        copy_bytes(d_gpos.memory_span(),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(g_pos.data()),
                                   g_pos.size() * 4U, MemoryKind::Cpu),
                   exec);
        copy_bytes(d_grows.memory_span(),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(g_rows.data()),
                                   g_rows.size() * 4U, MemoryKind::Cpu),
                   exec);
        copy_bytes(d_glive.memory_span(),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(g_live.data()),
                                   g_live.size() * 4U, MemoryKind::Cpu),
                   exec);

        auto* pin   = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
        auto* scfgs = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
        auto* gmask = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);
        bool any_pen = false, any_ms = false, any_gm = false;
        for (std::int32_t i = 0; i < B_all; ++i) {
            const auto& w = cmd.work[i];
            scfgs[i]      = build_row_sampling(w, i, 1, any_pen, any_ms, exec);
            if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                any_gm = true;
                const std::size_t rwo =
                    static_cast<std::size_t>(i) * static_cast<std::size_t>(st.meta_layout.max_w) *
                    static_cast<std::size_t>(st.meta_layout.mask_words);
                const std::size_t cp =
                    std::min<std::size_t>(w.grammar_mask.size(), st.meta_layout.mask_words);
                std::memcpy(gmask + rwo, w.grammar_mask.data(), cp * sizeof(std::uint32_t));
            }
        }
        const std::size_t sc_bytes = static_cast<std::size_t>(B_all) * sizeof(ops::SamplingConfig);
        copy_bytes_async(st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                         st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                             st.meta_layout.sampling_cfgs_off, sc_bytes),
                         exec);
        if (any_gm) {
            const std::size_t gm_bytes =
                static_cast<std::size_t>(B_all) * static_cast<std::size_t>(st.meta_layout.max_w) *
                static_cast<std::size_t>(st.meta_layout.mask_words) * sizeof(std::uint32_t);
            copy_bytes_async(
                st.fixed_meta_dev.span().subspan(st.meta_layout.grammar_masks_off, gm_bytes),
                st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                    st.meta_layout.grammar_masks_off, gm_bytes),
                exec);
        }
        const auto* d_scfg = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
            st.meta_layout.sampling_cfgs_off);
        st.vocab_exec->sample_step(norm_glob, st.weights.output_head.weight, any_ms ? d_scfg : nullptr,
                               d_gpos, d_glive, Tensor{}, Tensor{}, !any_ms,
                               ops::kSamplePurposeDecode, d_gout, Tensor{}, ws, exec);
        Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
        Tensor tcnt_t = any_pen
                            ? Tensor(st.token_counts_dev.span(), DType::I32,
                                     {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                      max_active_seqs})
                            : Tensor{};
        ops::commit_row_tokens(d_gout, Tensor{}, d_grows, d_glive, ltok_t, tcnt_t, Tensor{},
                               Tensor{}, exec);
        copy_bytes_async(
            ctx.output_staging.subspan(0, static_cast<std::size_t>(B_all) * sizeof(std::int32_t)),
            d_gout.const_memory_span(), exec);
    }
    return false;
}



bool Qwen35StepExecutor::execute_adp_spec_decode(const GpuStepContext& ctx) {
    const auto& cmd          = ctx.command;
    const auto& exec         = ctx.compute_stream;
    auto& ws                 = ctx.workspace;
    const auto& rid          = st.topo.rank(st.config.rank);
    const std::int32_t H     = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t B_all = static_cast<std::int32_t>(cmd.work.size());
    const std::int32_t W     = static_cast<std::int32_t>(cmd.verify_width);
    const std::int32_t K     = W - 1;
    if (B_all <= 0 || W < 2) { return false; }

    std::vector<std::size_t> owned;
    std::vector<std::int32_t> per_lane_b(rid.adp.size, 0);
    std::vector<std::int32_t> global_owner(static_cast<std::size_t>(B_all), 0);
    std::vector<std::int32_t> global_ord(static_cast<std::size_t>(B_all), 0);
    for (std::int32_t i = 0; i < B_all; ++i) {
        const std::uint32_t ow = static_cast<std::uint32_t>(cmd.work[i].seq_id % rid.adp.size);
        global_owner[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(ow);
        global_ord[static_cast<std::size_t>(i)]   = per_lane_b[ow]++;
        if (ow == rid.adp.rank) { owned.push_back(static_cast<std::size_t>(i)); }
    }
    std::int32_t B_slot = 1;
    for (std::uint32_t r = 0; r < rid.adp.size; ++r) {
        B_slot = std::max(B_slot, per_lane_b[r]);
    }
    const std::int32_t B_loc  = static_cast<std::int32_t>(owned.size());
    const std::int32_t T_slot = W * B_slot;
    const std::int32_t T_all  = W * B_all;

    auto sc = ws.scope();
    auto upload_i32 = [&](const std::vector<std::int32_t>& v,
                          std::initializer_list<std::int32_t> dims) {
        Tensor t = ws.alloc_tensor(DType::I32, dims);
        if (!v.empty()) {
            copy_bytes(t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(v.data()),
                                       v.size() * sizeof(std::int32_t), MemoryKind::Cpu),
                       exec);
        }
        return t;
    };
    auto upload_i64 = [&](const std::vector<std::int64_t>& v,
                          std::initializer_list<std::int32_t> dims) {
        Tensor t = ws.alloc_tensor(DType::I64, dims);
        if (!v.empty()) {
            copy_bytes(t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(v.data()),
                                       v.size() * sizeof(std::int64_t), MemoryKind::Cpu),
                       exec);
        }
        return t;
    };

    std::vector<std::int32_t> g_tok(B_all), g_pos(B_all), g_ppos(B_all), g_ext(B_all),
        g_rows(B_all), g_live(B_all, 1), g_vcol(B_all), g_gpup(B_all);
    for (std::int32_t i = 0; i < B_all; ++i) {
        const auto& w = cmd.work[i];
        const std::int32_t pe =
            static_cast<std::int32_t>(w.token_offset) + (w.mrope.enabled ? w.mrope.t_delta : 0);
        g_tok[i]  = w.input_tokens.empty() ? 0 : w.input_tokens[0];
        g_pos[i]  = pe;
        g_ppos[i] = std::max(0, pe - 1);
        const std::int32_t k_bud =
            std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), W - 1);
        g_ext[i]  = k_bud;
        g_rows[i] = static_cast<std::int32_t>(w.table_row);
        g_vcol[i] = 1 + k_bud;
        g_gpup[i] = w.use_gpu_prev_token ? 1 : 0;
    }

    std::vector<std::int32_t> l_tok(B_slot, 0), l_pos(B_slot, 0), l_ppos(B_slot, 0),
        l_ext(B_slot, 0), l_rows(B_slot, 0), l_live(B_slot, 0), l_vcol(B_slot, 0),
        l_gpup(B_slot, 0), l_emben_b(B_slot, 0), l_emben_kb(K * B_slot, 0);
    std::vector<std::int64_t> l_sst(B_slot, static_cast<std::int64_t>(context::kInvalidByteOffset));
    std::vector<std::int64_t> l_dst(B_slot, static_cast<std::int64_t>(context::kInvalidByteOffset));
    const std::int32_t fb_row =
        (B_loc > 0) ? static_cast<std::int32_t>(cmd.work[owned[0]].table_row) : 0;
    const std::int64_t fb_dst =
        (B_loc > 0) ? static_cast<std::int64_t>(cmd.work[owned[0]].dst_state_offset) : 0;
    for (std::int32_t b = 0; b < B_slot; ++b) {
        if (b < B_loc) {
            const std::size_t wi = owned[static_cast<std::size_t>(b)];
            const auto& w        = cmd.work[wi];
            l_tok[b]             = g_tok[wi];
            l_pos[b]             = g_pos[wi];
            l_ppos[b]            = g_ppos[wi];
            l_ext[b]             = g_ext[wi];
            l_rows[b]            = g_rows[wi];
            l_live[b]            = 1;
            l_vcol[b]            = g_vcol[wi];
            l_gpup[b]            = g_gpup[wi];
            l_emben_b[b]         = 1;
            for (std::int32_t k = 0; k < K; ++k) { l_emben_kb[b * K + k] = 1; }
            l_sst[b] = w.zero_init_state
                           ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                           : static_cast<std::int64_t>(w.src_state_offset);
            l_dst[b] = static_cast<std::int64_t>(w.dst_state_offset);
        } else {
            l_rows[b] = fb_row;
            l_dst[b]  = fb_dst;
        }
    }

    Tensor d_gpos  = upload_i32(g_pos, {B_all});
    Tensor d_gext  = upload_i32(g_ext, {B_all});
    Tensor d_grows = upload_i32(g_rows, {B_all});
    Tensor d_glive = upload_i32(g_live, {B_all});
    Tensor d_gvcol = upload_i32(g_vcol, {B_all});

    Tensor d_ltok  = upload_i32(l_tok, {B_slot});
    Tensor d_lpos  = upload_i32(l_pos, {B_slot});
    Tensor d_lext  = upload_i32(l_ext, {B_slot});
    Tensor d_lrows = upload_i32(l_rows, {B_slot});
    Tensor d_llive = upload_i32(l_live, {B_slot});
    Tensor d_lvcol = upload_i32(l_vcol, {B_slot});
    Tensor d_lgpup = upload_i32(l_gpup, {B_slot});
    Tensor d_lemb1 = upload_i32(l_emben_b, {B_slot});
    Tensor d_lembk = upload_i32(l_emben_kb, {K * B_slot});
    Tensor d_lsst  = upload_i64(l_sst, {B_slot});
    Tensor d_ldst  = upload_i64(l_dst, {B_slot});

    Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    Tensor anc_loc = ws.alloc_tensor(DType::I32, {B_slot});
    if (B_loc > 0) {
        ops::resolve_prev_tokens(d_ltok, ltok_t, d_lrows, d_lgpup, anc_loc, exec);
    }

    ops::StateImageBatchView state_view_loc{};
    state_view_loc.arena_base  = arena_span(ctx.device_arena);
    state_view_loc.src_offsets = d_lsst;
    state_view_loc.dst_offsets = d_ldst;
    state_view_loc.image_bytes = st.ctx_layout.compiled.device_state_bytes;
    state_view_loc.num_seqs    = B_slot;

    const auto main_kv = st.ctx_layout.bind_paged_track(
        st.ctx_layout.main_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
        local_cp_rank, local_cp_size);
    const auto mtp_kv = st.ctx_layout.bind_paged_track(
        st.ctx_layout.mtp_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
        local_cp_rank, local_cp_size);

    // Step A: Autoregressive MTP3 Propose (d = 0..K-1) with ADP AllGather before vocab head!
    const std::size_t col_bytes = static_cast<std::size_t>(H) * 2U;
    Tensor drafts_glob          = ws.alloc_tensor(DType::I32, {K, B_all});
    Tensor drafts_loc           = ws.alloc_tensor(DType::I32, {K, B_slot});
    Tensor cond_a               = ws.alloc_tensor(DType::BF16, {H, B_slot});
    Tensor raw_a                = ws.alloc_tensor(DType::BF16, {H, B_slot});
    Tensor raw_b                = ws.alloc_tensor(DType::BF16, {H, B_slot});
    Tensor mnorm_loc            = ws.alloc_tensor(DType::BF16, {H, B_slot});
    Tensor mnorm_all =
        ws.alloc_tensor(DType::BF16, {H, B_slot * static_cast<std::int32_t>(rid.adp.size)});
    Tensor mnorm_glob    = ws.alloc_tensor(DType::BF16, {H, B_all});
    Tensor step_tok_glob = ws.alloc_tensor(DType::I32, {B_all});
    Tensor step_tok_loc  = ws.alloc_tensor(DType::I32, {B_slot});
    if (B_loc > 0) {
        ops::gather_state_field(state_view_loc,
                                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0,
                                d_llive, cond_a, exec);
    }

    for (std::int32_t d = 0; d < K; ++d) {
        std::vector<std::int32_t> lp_d(B_slot, 0), gp_d(B_all, 0);
        for (std::int32_t i = 0; i < B_all; ++i) {
            gp_d[i] = (d == 0) ? g_ppos[i] : (g_pos[i] + d - 1);
        }
        for (std::int32_t b = 0; b < B_loc; ++b) {
            lp_d[b] = (d == 0) ? l_ppos[b] : (l_pos[b] + d - 1);
        }
        Tensor d_lpos_d = upload_i32(lp_d, {1, B_slot});
        Tensor d_gpos_d = upload_i32(gp_d, {B_all});

        zero_device_bytes_kernel_async(mnorm_loc.memory_span(), exec);
        MtpStepInput min{};
        min.token_ids         = (d == 0) ? anc_loc.view({1, B_slot}) : step_tok_loc.view({1, B_slot});
        min.conditioning      = (d == 0) ? cond_a : ((d % 2 == 1) ? raw_a : raw_b);
        min.embedding_enabled = d_lemb1;
        min.positions         = d_lpos_d;
        min.valid_columns     = d_llive;
        min.table_rows        = d_lrows;
        min.mtp_kv            = mtp_kv;
        min.slot_tokens       = B_slot;
        min.zero_source       = (B_loc == 0);
        Tensor& next_raw      = (d % 2 == 0) ? raw_a : raw_b;
        st.mtp_exec->forward_batched(min, mnorm_loc, &next_raw, ws, exec);

        group_all_gather(st.comm_bindings.adp_group, mnorm_loc, mnorm_all, exec);
        for (std::int32_t i = 0; i < B_all; ++i) {
            const std::size_t src_col =
                static_cast<std::size_t>(global_owner[static_cast<std::size_t>(i)]) *
                    static_cast<std::size_t>(B_slot) +
                static_cast<std::size_t>(global_ord[static_cast<std::size_t>(i)]);
            copy_bytes_async(
                mnorm_glob.memory_span().subspan(static_cast<std::size_t>(i) * col_bytes, col_bytes),
                mnorm_all.const_memory_span().subspan(src_col * col_bytes, col_bytes), exec);
        }
        st.mtp_exec->propose_top1(mnorm_glob, (*st.vocab_exec), d_gpos_d, d_glive,
                               st.config.use_indexed_proposal, step_tok_glob, ws, exec);
        copy_rows_async(drafts_glob.memory_span().subspan(static_cast<std::size_t>(d) * 4U,
                                                          drafts_glob.bytes() -
                                                              static_cast<std::size_t>(d) * 4U),
                        static_cast<std::size_t>(K) * 4U, step_tok_glob.const_memory_span(), 4U,
                        4U, static_cast<std::size_t>(B_all), exec);
        for (std::int32_t b = 0; b < B_loc; ++b) {
            const std::size_t wi = owned[static_cast<std::size_t>(b)];
            copy_bytes_async(step_tok_loc.memory_span().subspan(static_cast<std::size_t>(b) * 4U, 4U),
                             step_tok_glob.const_memory_span().subspan(wi * 4U, 4U), exec);
            copy_bytes_async(
                drafts_loc.memory_span().subspan(
                    (static_cast<std::size_t>(b) * static_cast<std::size_t>(K) +
                     static_cast<std::size_t>(d)) *
                        4U,
                    4U),
                step_tok_glob.const_memory_span().subspan(wi * 4U, 4U), exec);
        }
    }

    // Step B: Target Verify Forward (W = 1 + K) on local owned sequences!
    Tensor v_ids_loc = ws.alloc_tensor(DType::I32, {W, B_slot});
    Tensor v_pos_loc = ws.alloc_tensor(DType::I32, {W, B_slot});
    if (B_loc > 0) {
        ops::prepare_verify_inputs(anc_loc, drafts_loc, d_lpos, d_lext, v_ids_loc, v_pos_loc, exec);
    }
    Tensor norm_loc = ws.alloc_tensor(DType::BF16, {H, T_slot});
    Tensor raw_loc  = ws.alloc_tensor(DType::BF16, {H, T_slot});
    zero_device_bytes_kernel_async(norm_loc.memory_span(), exec);

    ops::LinearReplayRecordView replay_view{};
    const ops::LinearReplayRecordView* replay_ptr = nullptr;
    if (B_loc > 0 && st.replay_layout.total_bytes > 0U &&
        st.replay_backing.size() >= st.replay_layout.total_bytes) {
        replay_view = ops::bind_linear_replay_records(st.replay_backing.span(),
                                                      st.replay_layout.with_width(W));
        replay_ptr  = &replay_view;
    }
    BatchedTextStepInput bin{};
    bin.token_ids      = v_ids_loc;
    bin.positions      = v_pos_loc;
    bin.valid_columns  = d_lvcol;
    bin.table_rows     = d_lrows;
    bin.main_kv        = main_kv;
    bin.state          = state_view_loc;
    bin.replay_records = replay_ptr;
    bin.residual_out   = raw_loc;
    bin.slot_tokens    = T_slot;
    bin.microbatch_id  = cmd.microbatch_id;
    bin.zero_source    = (B_loc == 0);
    st.text_exec->forward_batched(bin, norm_loc, ws, exec);

    // Gather verified target hidden states across ADP group -> global verify_and_accept!
    Tensor norm_all = ws.alloc_tensor(
        DType::BF16, {H, T_slot * static_cast<std::int32_t>(rid.adp.size)});
    group_all_gather(st.comm_bindings.adp_group, norm_loc, norm_all, exec);
    Tensor norm_glob            = ws.alloc_tensor(DType::BF16, {H, T_all});
    const std::size_t w_cbytes  = static_cast<std::size_t>(W) * col_bytes;
    for (std::int32_t i = 0; i < B_all; ++i) {
        const std::size_t src_blk =
            static_cast<std::size_t>(global_owner[static_cast<std::size_t>(i)]) *
                static_cast<std::size_t>(B_slot) +
            static_cast<std::size_t>(global_ord[static_cast<std::size_t>(i)]);
        copy_bytes_async(
            norm_glob.memory_span().subspan(static_cast<std::size_t>(i) * w_cbytes, w_cbytes),
            norm_all.const_memory_span().subspan(src_blk * w_cbytes, w_cbytes), exec);
    }

    auto* pin    = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
    auto* scfgs  = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
    bool any_pen = false, any_ms = false;
    for (std::int32_t i = 0; i < B_all; ++i) {
        scfgs[i] = build_row_sampling(cmd.work[i], i, W, any_pen, any_ms, exec);
    }
    const std::size_t sc_bytes = static_cast<std::size_t>(B_all) * sizeof(ops::SamplingConfig);
    copy_bytes_async(st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                     st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                         st.meta_layout.sampling_cfgs_off, sc_bytes),
                     exec);
    const auto* d_scfg = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const std::byte*>(st.fixed_meta_dev.data()) + st.meta_layout.sampling_cfgs_off);

    Tensor lic_tok_glob = ws.alloc_tensor(DType::I32, {W, B_all});
    Tensor lic_cnt_glob = ws.alloc_tensor(DType::I32, {B_all});
    st.vocab_exec->verify_and_accept(norm_glob, st.weights.output_head.weight, d_scfg, drafts_glob,
                                 d_gext, d_gpos, d_gvcol, d_glive, lic_tok_glob, lic_cnt_glob,
                                 ws, exec, nullptr, nullptr, !any_ms);

    // Step C: Fold local ReplaySSM state + commit global tokens + MTP accept align!
    Tensor lic_cnt_loc = ws.alloc_tensor(DType::I32, {B_slot});
    zero_device_bytes_kernel_async(lic_cnt_loc.memory_span(), exec);
    for (std::int32_t b = 0; b < B_loc; ++b) {
        const std::size_t wi = owned[static_cast<std::size_t>(b)];
        copy_bytes_async(lic_cnt_loc.memory_span().subspan(static_cast<std::size_t>(b) * 4U, 4U),
                         lic_cnt_glob.const_memory_span().subspan(wi * 4U, 4U), exec);
    }
    if (B_loc > 0 && replay_ptr != nullptr) {
        st.text_exec->fold_speculative_state(*replay_ptr, state_view_loc, lic_cnt_loc, exec);
    }

    Tensor tcnt_t = any_pen
                        ? Tensor(st.token_counts_dev.span(), DType::I32,
                                 {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs})
                        : Tensor{};
    Tensor commit_col_glob = ws.alloc_tensor(DType::I32, {B_all});
    Tensor accept_cnt_glob = ws.alloc_tensor(DType::I32, {B_all});
    ops::commit_row_tokens(lic_tok_glob, lic_cnt_glob, d_grows, d_glive, ltok_t, tcnt_t,
                           commit_col_glob, accept_cnt_glob, exec);

    Tensor commit_col_loc = ws.alloc_tensor(DType::I32, {B_slot});
    Tensor accept_cnt_loc = ws.alloc_tensor(DType::I32, {B_slot});
    zero_device_bytes_kernel_async(commit_col_loc.memory_span(), exec);
    zero_device_bytes_kernel_async(accept_cnt_loc.memory_span(), exec);
    for (std::int32_t b = 0; b < B_loc; ++b) {
        const std::size_t wi = owned[static_cast<std::size_t>(b)];
        copy_bytes_async(commit_col_loc.memory_span().subspan(static_cast<std::size_t>(b) * 4U, 4U),
                         commit_col_glob.const_memory_span().subspan(wi * 4U, 4U), exec);
        copy_bytes_async(accept_cnt_loc.memory_span().subspan(static_cast<std::size_t>(b) * 4U, 4U),
                         accept_cnt_glob.const_memory_span().subspan(wi * 4U, 4U), exec);
    }

    Tensor align_cond = ws.alloc_tensor(DType::BF16, {H, K * B_slot});
    Tensor align_pos  = ws.alloc_tensor(DType::I32, {K, B_slot});
    if (B_loc > 0) {
        ops::scatter_state_batch_columns(
            raw_loc.view({H, W, B_slot}), commit_col_loc, state_view_loc,
            st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, exec);
        const std::size_t k_cb = static_cast<std::size_t>(K) * col_bytes;
        copy_rows_async(align_cond.memory_span(), k_cb, raw_loc.const_memory_span(), w_cbytes,
                        k_cb, static_cast<std::size_t>(B_slot), exec);
        copy_rows_async(align_pos.memory_span(), static_cast<std::size_t>(K) * 4U,
                        v_pos_loc.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                        static_cast<std::size_t>(K) * 4U, static_cast<std::size_t>(B_slot), exec);
    }
    MtpStepInput ain{};
    ain.token_ids         = drafts_loc;
    ain.conditioning      = align_cond;
    ain.embedding_enabled = d_lembk;
    ain.positions         = align_pos;
    ain.valid_columns     = accept_cnt_loc;
    ain.table_rows        = d_lrows;
    ain.mtp_kv            = mtp_kv;
    ain.slot_tokens       = K * B_slot;
    ain.zero_source       = (B_loc == 0);
    Tensor dummy_norm{};
    st.mtp_exec->forward_batched(ain, dummy_norm, nullptr, ws, exec);

    slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && B_all > 0);
    if (st.weights.owns_lm_head && B_all > 0) {
        const std::size_t tok_bytes =
            static_cast<std::size_t>(W) * static_cast<std::size_t>(B_all) * sizeof(std::int32_t);
        const std::size_t cnt_bytes = static_cast<std::size_t>(B_all) * sizeof(std::int32_t);
        copy_bytes_async(ctx.output_staging.subspan(0, tok_bytes),
                         lic_tok_glob.const_memory_span(), exec);
        copy_bytes_async(ctx.output_staging.subspan(tok_bytes, cnt_bytes),
                         lic_cnt_glob.const_memory_span(), exec);
    }
    return false;
}


} // namespace ninfer::models::qwen3_5
