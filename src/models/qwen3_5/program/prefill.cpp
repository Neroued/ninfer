#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

bool Qwen35StepExecutor::execute_prefill(const GpuStepContext& ctx, const EnvelopeSyncInfo& si) {
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t S_all = static_cast<std::int32_t>(cmd.work.size());
    if (S_all <= 0) { return false; }

    // ADP2 sequence-owner partitioning: each ADP lane executes attention/GDN ONLY on owned seq_ids!
    const bool use_adp = (rid.adp.size > 1U && st.comm_bindings.adp_group != nullptr);
    std::vector<std::size_t> active_indices;
    std::int32_t adp_n_slot        = 0;
    std::int32_t adp_samp_slot     = 0;
    std::int32_t adp_max_mtp_pairs = 0;
    std::vector<std::size_t> global_samp_work_idx;
    std::vector<std::int32_t> global_samp_owner;
    std::vector<std::int32_t> global_samp_local_ord;
    if (use_adp) {
        std::vector<std::int32_t> per_lane_n(rid.adp.size, 0);
        std::vector<std::int32_t> per_lane_s(rid.adp.size, 0);
        std::vector<std::int32_t> per_lane_mtp(rid.adp.size, 0);
        for (std::size_t idx = 0; idx < cmd.work.size(); ++idx) {
            const auto& w          = cmd.work[idx];
            const std::uint32_t ow = static_cast<std::uint32_t>(w.seq_id % rid.adp.size);
            const std::int32_t n   = static_cast<std::int32_t>(w.input_tokens.size());
            per_lane_n[ow] += n;
            per_lane_mtp[ow] += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            if (w.sample && n > 0) {
                global_samp_work_idx.push_back(idx);
                global_samp_owner.push_back(static_cast<std::int32_t>(ow));
                global_samp_local_ord.push_back(per_lane_s[ow]);
                per_lane_s[ow] += 1;
            }
            if (ow == rid.adp.rank) { active_indices.push_back(idx); }
        }
        for (std::uint32_t r = 0; r < rid.adp.size; ++r) {
            adp_n_slot        = std::max(adp_n_slot, per_lane_n[r]);
            adp_samp_slot     = std::max(adp_samp_slot, per_lane_s[r]);
            adp_max_mtp_pairs = std::max(adp_max_mtp_pairs, per_lane_mtp[r]);
        }
    } else {
        active_indices.resize(cmd.work.size());
        for (std::size_t idx = 0; idx < cmd.work.size(); ++idx) { active_indices[idx] = idx; }
    }
    const std::int32_t S = static_cast<std::int32_t>(active_indices.size());

    std::vector<std::int32_t> h_tokens;
    std::vector<std::int32_t> h_pos_1d;
    std::vector<std::int32_t> h_cu(static_cast<std::size_t>(S + 1), 0);
    std::vector<std::int32_t> h_rows(static_cast<std::size_t>(S), 0);
    std::vector<std::int64_t> h_src_st(static_cast<std::size_t>(S),
                                       static_cast<std::int64_t>(context::kInvalidByteOffset));
    std::vector<std::int64_t> h_dst_st(static_cast<std::size_t>(S),
                                       static_cast<std::int64_t>(context::kInvalidByteOffset));
    std::vector<std::int32_t> h_sample_cols;
    std::vector<std::int32_t> h_sample_rows;
    std::vector<std::int32_t> h_sample_pos;
    std::vector<std::int32_t> h_sample_live;
    std::vector<std::size_t> h_sample_work_idx;

    bool any_mrope = false;
    for (const auto& w : cmd.work) {
        if (w.table_row < static_cast<std::uint32_t>(max_active_seqs) && w.token_offset == 0U) {
            st.row_penalties_zeroed[w.table_row] = false;
        }
    }
    for (std::int32_t s = 0; s < S; ++s) {
        const std::size_t widx = active_indices[static_cast<std::size_t>(s)];
        const auto& w          = cmd.work[widx];
        if (w.mrope.enabled || !w.multimodal_slices.empty()) { any_mrope = true; }
        const std::int32_t n = static_cast<std::int32_t>(w.input_tokens.size());
        h_cu[static_cast<std::size_t>(s + 1)] = h_cu[static_cast<std::size_t>(s)] + n;
        h_rows[static_cast<std::size_t>(s)]   = static_cast<std::int32_t>(w.table_row);
        h_src_st[static_cast<std::size_t>(s)] =
            w.zero_init_state ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                              : static_cast<std::int64_t>(w.src_state_offset);
        h_dst_st[static_cast<std::size_t>(s)] = static_cast<std::int64_t>(w.dst_state_offset);
        for (std::int32_t i = 0; i < n; ++i) {
            h_tokens.push_back(w.input_tokens[static_cast<std::size_t>(i)]);
            h_pos_1d.push_back(static_cast<std::int32_t>(w.token_offset) + i);
        }
        if (w.sample && n > 0) {
            h_sample_cols.push_back(h_cu[static_cast<std::size_t>(s + 1)] - 1);
            h_sample_rows.push_back(static_cast<std::int32_t>(w.table_row));
            h_sample_pos.push_back(static_cast<std::int32_t>(w.token_offset) + n - 1);
            h_sample_live.push_back(1);
            h_sample_work_idx.push_back(widx);
        }
    }
    const std::int32_t N = static_cast<std::int32_t>(h_tokens.size());
    const bool adp_zero_local = (use_adp && N <= 0);
    if (N <= 0 && !adp_zero_local) { return false; }

    std::int32_t max_seqlen = 0;
    for (std::int32_t s = 0; s < S; ++s) {
        max_seqlen = std::max(max_seqlen, h_cu[static_cast<std::size_t>(s + 1)] -
                                              h_cu[static_cast<std::size_t>(s)]);
    }


    auto vis_art       = prepare_vision_and_mrope(ctx, active_indices, h_cu, S, N, H, any_mrope,
                                                  adp_zero_local, use_adp);
    auto& h_pos_3d     = vis_art.h_pos_3d;
    Tensor vis_feats_t = vis_art.vis_feats_t;
    Tensor vis_cols_t  = vis_art.vis_cols_t;

    Tensor norm_h{};
    Tensor raw_h{};
    ops::StateImageBatchView state_view{};
    RaggedTextStepInput rin{};
    std::vector<std::int32_t> h_skip_first(static_cast<std::size_t>(S), 1);

    if (adp_zero_local) {
        rin.slot_tokens   = adp_n_slot;
        rin.zero_source   = true;
        rin.microbatch_id = cmd.microbatch_id;
        st.text_exec->forward_ragged(rin, norm_h, nullptr, ws, exec);
        if (st.weights.owns_lm_head && st.mtp_exec != nullptr &&
            st.ctx_layout.mtp_kv_track_id != UINT32_MAX && adp_max_mtp_pairs > 0) {
            ops::RaggedBatchView empty_rb{};
            ops::PagedKvTrackView empty_kv{};
            st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                             empty_kv, ws, exec, adp_max_mtp_pairs, true);
        }
    } else {
        // Pack ragged host metadata into pinned buffer -> 1 async H2D copy
        auto* pbase     = static_cast<std::byte*>(st.slot_ragged_meta_pinned[cmd.flight_slot].data());
        std::size_t cur = 0;
        auto pack       = [&](const void* src, std::size_t bytes) -> std::size_t {
            cur             = align_up(cur, 64);
            std::size_t off = cur;
            if (bytes > 0) { std::memcpy(pbase + off, src, bytes); }
            cur += bytes;
            return off;
        };
        const std::size_t tok_off = pack(h_tokens.data(), h_tokens.size() * sizeof(std::int32_t));
        const std::size_t p1d_off = pack(h_pos_1d.data(), h_pos_1d.size() * sizeof(std::int32_t));
        const std::size_t p3d_off =
            any_mrope ? pack(h_pos_3d.data(), h_pos_3d.size() * sizeof(std::int32_t)) : 0U;
        const std::size_t cu_off  = pack(h_cu.data(), h_cu.size() * sizeof(std::int32_t));
        const std::size_t row_off = pack(h_rows.data(), h_rows.size() * sizeof(std::int32_t));
        const std::size_t sst_off = pack(h_src_st.data(), h_src_st.size() * sizeof(std::int64_t));
        const std::size_t dst_off = pack(h_dst_st.data(), h_dst_st.size() * sizeof(std::int64_t));
        copy_bytes_async(st.ragged_meta_dev.span().subspan(0, cur),
                         st.slot_ragged_meta_pinned[cmd.flight_slot].span().subspan(0, cur), exec);

        auto rdev = [&](std::size_t off, DType dt, std::initializer_list<std::int32_t> dims) {
            return Tensor(st.ragged_meta_dev.span().subspan(off, st.ragged_meta_dev.size() - off), dt,
                          dims);
        };

        state_view.arena_base  = arena_span(ctx.device_arena);
        state_view.src_offsets = rdev(sst_off, DType::I64, {S});
        state_view.dst_offsets = rdev(dst_off, DType::I64, {S});
        state_view.image_bytes = st.ctx_layout.compiled.device_state_bytes;
        state_view.num_seqs    = S;

        Tensor pos_t =
            any_mrope ? rdev(p3d_off, DType::I32, {N, 3}) : rdev(p1d_off, DType::I32, {N});
        if (any_mrope) {
            if (st.comm_bindings.tp_group != nullptr && !use_adp) {
                group_broadcast(st.comm_bindings.tp_group, pos_t, 0U, exec);
            }
            if (st.comm_bindings.pcp_group != nullptr) {
                group_broadcast(st.comm_bindings.pcp_group, pos_t, 0U, exec);
            }
            if (rid.pp.size > 1U) { pp_ctrl_broadcast_forward(pos_t, exec); }
        }

        rin.token_ids          = rdev(tok_off, DType::I32, {N});
        rin.positions          = pos_t;
        rin.batch.cu_seqlens   = rdev(cu_off, DType::I32, {S + 1});
        rin.batch.table_rows   = rdev(row_off, DType::I32, {S});
        rin.batch.positions    = rdev(p1d_off, DType::I32, {N});
        rin.batch.num_seqs     = S;
        rin.batch.total_tokens = N;
        rin.batch.max_seqlen   = max_seqlen;
        rin.main_kv            = st.ctx_layout.bind_paged_track(
            st.ctx_layout.main_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
            local_cp_rank, local_cp_size);
        rin.state           = state_view;
        rin.vision_features = vis_feats_t;
        rin.vision_dst_cols = vis_cols_t;
        rin.microbatch_id   = cmd.microbatch_id;
        rin.slot_tokens     = use_adp ? adp_n_slot : (si.coupled ? si.max_tokens : N);

        norm_h = ws.alloc_tensor(DType::BF16, {H, N});
        raw_h  = (st.mtp_exec != nullptr) ? ws.alloc_tensor(DType::BF16, {H, N}) : Tensor{};
        if (st.dflash_exec != nullptr && st.model_cfg.dflash.present) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            rin.dflash_captures = ws.alloc_tensor(DType::BF16, {nt * H, N});
        }

        // Capture previous chunk's continuation_hidden BEFORE forward_ragged overwrites it
        Tensor mtp_prev_h{};
        std::vector<std::int32_t> h_prev_active(static_cast<std::size_t>(S), 0);
        if (st.weights.owns_lm_head && st.mtp_exec != nullptr) {
            for (std::int32_t s = 0; s < S; ++s) {
                if (cmd.work[active_indices[static_cast<std::size_t>(s)]].token_offset > 0U) {
                    h_skip_first[static_cast<std::size_t>(s)]  = 0;
                    h_prev_active[static_cast<std::size_t>(s)] = 1;
                }
            }
            mtp_prev_h   = ws.alloc_tensor(DType::BF16, {H, S});
            Tensor act_t = ws.alloc_tensor(DType::I32, {S});
            copy_bytes(act_t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(h_prev_active.data()),
                                       h_prev_active.size() * sizeof(std::int32_t),
                                       MemoryKind::Cpu),
                       exec);
            ops::gather_state_field(state_view,
                                    st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                                    0, act_t, mtp_prev_h, exec);
        }

        st.text_exec->forward_ragged(rin, norm_h, raw_h.data != nullptr ? &raw_h : nullptr, ws, exec);

        if (!st.weights.owns_lm_head) {
            slot_had_output[cmd.flight_slot] = false;
            return false;
        }

        // MTP ragged history population via Wave 1 prepare_causal_pairs!
        if (st.mtp_exec != nullptr && st.ctx_layout.mtp_kv_track_id != UINT32_MAX) {
            std::int32_t n_pairs         = 0;
            std::int32_t pair_max_seqlen = 0;
            std::vector<std::int32_t> h_pair_cu(static_cast<std::size_t>(S + 1), 0);
            for (std::int32_t s = 0; s < S; ++s) {
                const std::int32_t len = h_cu[static_cast<std::size_t>(s + 1)] -
                                         h_cu[static_cast<std::size_t>(s)];
                const std::int32_t cnt =
                    std::max(0, len - h_skip_first[static_cast<std::size_t>(s)]);
                n_pairs += cnt;
                pair_max_seqlen = std::max(pair_max_seqlen, cnt);
                h_pair_cu[static_cast<std::size_t>(s + 1)] = n_pairs;
            }
            if (n_pairs > 0) {
                auto msc      = ws.scope();
                Tensor skip_t = ws.alloc_tensor(DType::I32, {S});
                Tensor pcu_t  = ws.alloc_tensor(DType::I32, {S + 1});
                Tensor phid_t = ws.alloc_tensor(DType::BF16, {H, n_pairs});
                Tensor pids_t = ws.alloc_tensor(DType::I32, {n_pairs});
                Tensor ppos_t = ws.alloc_tensor(DType::I32, {n_pairs});
                Tensor pen_t  = ws.alloc_tensor(DType::I32, {n_pairs});
                std::vector<std::int32_t> ones(static_cast<std::size_t>(n_pairs), 1);
                copy_bytes(skip_t.memory_span(),
                           ConstMemorySpan(reinterpret_cast<const std::byte*>(h_skip_first.data()),
                                           h_skip_first.size() * sizeof(std::int32_t),
                                           MemoryKind::Cpu),
                           exec);
                copy_bytes(pcu_t.memory_span(),
                           ConstMemorySpan(reinterpret_cast<const std::byte*>(h_pair_cu.data()),
                                           h_pair_cu.size() * sizeof(std::int32_t),
                                           MemoryKind::Cpu),
                           exec);
                copy_bytes(pen_t.memory_span(),
                           ConstMemorySpan(reinterpret_cast<const std::byte*>(ones.data()),
                                           ones.size() * sizeof(std::int32_t), MemoryKind::Cpu),
                           exec);
                ops::RaggedCausalPairInputs cpin{};
                cpin.ragged          = rin.batch;
                cpin.hidden          = raw_h;
                cpin.previous_hidden = mtp_prev_h;
                cpin.ids             = rin.token_ids;
                cpin.positions       = rin.batch.positions;
                cpin.skip_first      = skip_t;

                ops::RaggedCausalPairOutputs cpout{};
                cpout.ragged.cu_seqlens   = pcu_t;
                cpout.ragged.table_rows   = rin.batch.table_rows;
                cpout.ragged.positions    = ppos_t;
                cpout.ragged.num_seqs     = S;
                cpout.ragged.total_tokens = n_pairs;
                cpout.ragged.max_seqlen   = pair_max_seqlen;
                cpout.hidden              = phid_t;
                cpout.ids                 = pids_t;
                cpout.positions           = ppos_t;
                ops::prepare_causal_pairs(cpin, cpout, exec);

                auto mtp_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.mtp_kv_track_id,
                                                          arena_span(ctx.device_arena),
                                                          ctx.aux_pool, local_cp_rank,
                                                          local_cp_size);
                const std::int32_t mtp_slot =
                    use_adp ? adp_max_mtp_pairs : (si.coupled ? si.max_mtp_pairs : n_pairs);
                st.mtp_exec->forward_ragged_history(pids_t, phid_t, pen_t, ppos_t, cpout.ragged,
                                                 mtp_kv, ws, exec, mtp_slot, false);
            } else if ((use_adp && adp_max_mtp_pairs > 0) ||
                       (si.coupled && si.max_mtp_pairs > 0)) {
                const std::int32_t mtp_slot =
                    use_adp ? adp_max_mtp_pairs : si.max_mtp_pairs;
                ops::RaggedBatchView empty_rb{};
                ops::PagedKvTrackView empty_kv{};
                st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{},
                                                 empty_rb, empty_kv, ws, exec, mtp_slot, true);
            }
        }

        // DFlash1/DFlash2 ragged feature materialization!
        if (st.dflash_exec != nullptr && rin.dflash_captures.data != nullptr) {
            ops::PagedKvTrackView df_full{};
            const ops::PagedKvTrackView* df_full_ptr = nullptr;
            if (st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
                df_full = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                      arena_span(ctx.device_arena),
                                                      ctx.aux_pool, local_cp_rank,
                                                      local_cp_size);
                df_full_ptr = &df_full;
            }
            st.dflash_exec->materialize_ragged(rin.dflash_captures, rin.batch, state_view,
                                            df_full_ptr, ws, exec);
        }
    }

    if (!st.weights.owns_lm_head) {
        slot_had_output[cmd.flight_slot] = false;
        return false;
    }

    // Sample first token for rows finishing Prefill (w.sample == true)
    const std::size_t col_bytes = static_cast<std::size_t>(H) * 2U;
    if (use_adp) {
        const std::int32_t B_samp_glob = static_cast<std::int32_t>(global_samp_work_idx.size());
        slot_had_output[cmd.flight_slot] = (B_samp_glob > 0);
        if (B_samp_glob > 0 && adp_samp_slot > 0) {
            auto ssc = ws.scope();
            Tensor samp_loc = ws.alloc_tensor(DType::BF16, {H, adp_samp_slot});
            zero_device_bytes_kernel_async(samp_loc.memory_span(), exec);
            for (std::size_t bi = 0; bi < h_sample_cols.size(); ++bi) {
                copy_bytes_async(
                    samp_loc.memory_span().subspan(bi * col_bytes, col_bytes),
                    norm_h.const_memory_span().subspan(
                        static_cast<std::size_t>(h_sample_cols[bi]) * col_bytes, col_bytes),
                    exec);
            }
            Tensor samp_all = ws.alloc_tensor(
                DType::BF16, {H, adp_samp_slot * static_cast<std::int32_t>(rid.adp.size)});
            group_all_gather(st.comm_bindings.adp_group, samp_loc, samp_all, exec);

            Tensor samp_h = ws.alloc_tensor(DType::BF16, {H, B_samp_glob});
            std::vector<std::int32_t> g_rows(B_samp_glob, 0), g_pos(B_samp_glob, 0),
                g_live(B_samp_glob, 1);
            for (std::int32_t bi = 0; bi < B_samp_glob; ++bi) {
                const std::size_t src_col =
                    static_cast<std::size_t>(global_samp_owner[bi]) *
                        static_cast<std::size_t>(adp_samp_slot) +
                    static_cast<std::size_t>(global_samp_local_ord[bi]);
                copy_bytes_async(
                    samp_h.memory_span().subspan(static_cast<std::size_t>(bi) * col_bytes,
                                                 col_bytes),
                    samp_all.const_memory_span().subspan(src_col * col_bytes, col_bytes), exec);
                const auto& w = cmd.work[global_samp_work_idx[bi]];
                g_rows[bi]    = static_cast<std::int32_t>(w.table_row);
                g_pos[bi]     = static_cast<std::int32_t>(w.token_offset + w.input_tokens.size() - 1U);
            }
            Tensor srows_t = ws.alloc_tensor(DType::I32, {B_samp_glob});
            Tensor spos_t  = ws.alloc_tensor(DType::I32, {B_samp_glob});
            Tensor slive_t = ws.alloc_tensor(DType::I32, {B_samp_glob});
            Tensor sout_t  = ws.alloc_tensor(DType::I32, {B_samp_glob});
            copy_bytes(srows_t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(g_rows.data()),
                                       g_rows.size() * 4U, MemoryKind::Cpu),
                       exec);
            copy_bytes(spos_t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(g_pos.data()),
                                       g_pos.size() * 4U, MemoryKind::Cpu),
                       exec);
            copy_bytes(slive_t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(g_live.data()),
                                       g_live.size() * 4U, MemoryKind::Cpu),
                       exec);

            auto* pin = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
            auto* scfgs =
                reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
            auto* gmask = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);
            bool any_pen = false, any_ms = false, any_gm = false;
            for (std::int32_t bi = 0; bi < B_samp_glob; ++bi) {
                const auto& w = cmd.work[global_samp_work_idx[bi]];
                scfgs[bi]     = build_row_sampling(w, bi, 1, any_pen, any_ms, exec);
                if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                    any_gm = true;
                    const std::size_t rwo =
                        static_cast<std::size_t>(bi) * static_cast<std::size_t>(st.meta_layout.max_w) *
                        static_cast<std::size_t>(st.meta_layout.mask_words);
                    const std::size_t cp =
                        std::min<std::size_t>(w.grammar_mask.size(), st.meta_layout.mask_words);
                    std::memcpy(gmask + rwo, w.grammar_mask.data(), cp * sizeof(std::uint32_t));
                }
            }
            const std::size_t sc_bytes =
                static_cast<std::size_t>(B_samp_glob) * sizeof(ops::SamplingConfig);
            copy_bytes_async(st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                             st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                                 st.meta_layout.sampling_cfgs_off, sc_bytes),
                             exec);
            if (any_gm) {
                const std::size_t gm_bytes =
                    static_cast<std::size_t>(B_samp_glob) *
                    static_cast<std::size_t>(st.meta_layout.max_w) *
                    static_cast<std::size_t>(st.meta_layout.mask_words) * sizeof(std::uint32_t);
                copy_bytes_async(
                    st.fixed_meta_dev.span().subspan(st.meta_layout.grammar_masks_off, gm_bytes),
                    st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                        st.meta_layout.grammar_masks_off, gm_bytes),
                    exec);
            }
            const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
                static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
                st.meta_layout.sampling_cfgs_off);
            st.vocab_exec->sample_step(samp_h, st.weights.output_head.weight, any_ms ? sc_dev : nullptr,
                                   spos_t, slive_t, Tensor{}, Tensor{}, !any_ms,
                                   ops::kSamplePurposePrefill, sout_t, Tensor{}, ws, exec);
            Tensor tcnt_t = any_pen
                                ? Tensor(st.token_counts_dev.span(), DType::I32,
                                         {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                          max_active_seqs})
                                : Tensor{};
            Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
            ops::commit_row_tokens(sout_t, Tensor{}, srows_t, slive_t, ltok_t, tcnt_t, Tensor{},
                                   Tensor{}, exec);
            copy_bytes_async(ctx.output_staging.subspan(
                                 0, static_cast<std::size_t>(B_samp_glob) * sizeof(std::int32_t)),
                             sout_t.const_memory_span(), exec);
        }
        return false;
    }

    const std::int32_t B_samp = static_cast<std::int32_t>(h_sample_cols.size());
    const std::int32_t B_samp_eff =
        (si.coupled && vtp_replicas > 1U) ? std::max(B_samp, si.max_samp) : B_samp;
    slot_had_output[cmd.flight_slot] = (B_samp > 0);
    if (B_samp_eff > 0) {
        auto ssc       = ws.scope();
        Tensor samp_h  = ws.alloc_tensor(DType::BF16, {H, B_samp_eff});
        Tensor srows_t = ws.alloc_tensor(DType::I32, {B_samp_eff});
        Tensor spos_t  = ws.alloc_tensor(DType::I32, {B_samp_eff});
        Tensor slive_t = ws.alloc_tensor(DType::I32, {B_samp_eff});
        Tensor sout_t  = ws.alloc_tensor(DType::I32, {B_samp_eff});
        if (B_samp_eff > B_samp) {
            zero_device_bytes_kernel_async(samp_h.memory_span(), exec);
            h_sample_rows.resize(static_cast<std::size_t>(B_samp_eff), 0);
            h_sample_pos.resize(static_cast<std::size_t>(B_samp_eff), 0);
            h_sample_live.resize(static_cast<std::size_t>(B_samp_eff), 0);
        }
        copy_bytes(srows_t.memory_span(),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(h_sample_rows.data()),
                                   static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t),
                                   MemoryKind::Cpu),
                   exec);
        copy_bytes(spos_t.memory_span(),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(h_sample_pos.data()),
                                   static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t),
                                   MemoryKind::Cpu),
                   exec);
        copy_bytes(slive_t.memory_span(),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(h_sample_live.data()),
                                   static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t),
                                   MemoryKind::Cpu),
                   exec);
        for (std::int32_t bi = 0; bi < B_samp; ++bi) {
            copy_bytes_async(
                samp_h.memory_span().subspan(static_cast<std::size_t>(bi) * col_bytes, col_bytes),
                norm_h.const_memory_span().subspan(
                    static_cast<std::size_t>(h_sample_cols[static_cast<std::size_t>(bi)]) *
                        col_bytes,
                    col_bytes),
                exec);
        }

        auto* pin = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
        auto* scfgs = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
        auto* gmask = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);
        bool any_pen = false, any_ms = false, any_gm = false;
        for (std::int32_t bi = 0; bi < B_samp_eff; ++bi) {
            if (bi < B_samp) {
                const auto& w = cmd.work[h_sample_work_idx[static_cast<std::size_t>(bi)]];
                scfgs[bi]     = build_row_sampling(w, bi, 1, any_pen, any_ms, exec);
                if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                    any_gm = true;
                    const std::size_t row_word_off =
                        static_cast<std::size_t>(bi) *
                        static_cast<std::size_t>(st.meta_layout.max_w) *
                        static_cast<std::size_t>(st.meta_layout.mask_words);
                    const std::size_t cp =
                        std::min<std::size_t>(w.grammar_mask.size(), st.meta_layout.mask_words);
                    std::memcpy(gmask + row_word_off, w.grammar_mask.data(),
                                cp * sizeof(std::uint32_t));
                }
            } else {
                scfgs[bi] = ops::SamplingConfig{};
            }
        }
        if (si.coupled && si.domain_any_ms) { any_ms = true; }
        const std::size_t sc_bytes =
            static_cast<std::size_t>(B_samp_eff) * sizeof(ops::SamplingConfig);
        copy_bytes_async(st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                         st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                             st.meta_layout.sampling_cfgs_off, sc_bytes),
                         exec);
        if (any_gm) {
            const std::size_t gm_bytes =
                static_cast<std::size_t>(B_samp_eff) *
                static_cast<std::size_t>(st.meta_layout.max_w) *
                static_cast<std::size_t>(st.meta_layout.mask_words) * sizeof(std::uint32_t);
            copy_bytes_async(
                st.fixed_meta_dev.span().subspan(st.meta_layout.grammar_masks_off, gm_bytes),
                st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                    st.meta_layout.grammar_masks_off, gm_bytes),
                exec);
        }

        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
            st.meta_layout.sampling_cfgs_off);
        st.vocab_exec->sample_step(samp_h, st.weights.output_head.weight, any_ms ? sc_dev : nullptr,
                               spos_t, slive_t, Tensor{}, Tensor{}, !any_ms,
                               ops::kSamplePurposePrefill, sout_t, Tensor{}, ws, exec);
        if (B_samp > 0) {
            Tensor tcnt_t = any_pen
                                ? Tensor(st.token_counts_dev.span(), DType::I32,
                                         {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                          max_active_seqs})
                                : Tensor{};
            Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
            ops::commit_row_tokens(sout_t, Tensor{}, srows_t, slive_t, ltok_t, tcnt_t, Tensor{},
                                   Tensor{}, exec);
            copy_bytes_async(
                ctx.output_staging.subspan(0, static_cast<std::size_t>(B_samp) * sizeof(std::int32_t)),
                sout_t.const_memory_span().subspan(
                    0, static_cast<std::size_t>(B_samp) * sizeof(std::int32_t)),
                exec);
        }
    }
    return false;
}


} // namespace ninfer::models::qwen3_5
