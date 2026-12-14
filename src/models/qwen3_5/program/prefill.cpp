#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

StepSubmitStatus Qwen35StepExecutor::execute_ragged(const GpuStepContext& ctx,
                                                    const EnvelopeSyncInfo& si) {
    const auto& cmd          = ctx.command;
    const auto& exec         = ctx.compute_stream;
    auto& ws                 = ctx.workspace;
    const auto& rid          = st.topo.rank(st.config.rank);
    const std::int32_t H     = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t S_all = static_cast<std::int32_t>(cmd.work.size());
    if (S_all <= 0) { return StepSubmitStatus::Completed; }

    auto work_token_len = [](const model::SequenceStepWork& w) -> std::int32_t {
        if (w.kind == model::SequenceWorkKind::Prefill) {
            return static_cast<std::int32_t>(w.input_tokens.size());
        }
        return 1;
    };

    // P1-1: Reuse pre-allocated host scratch vectors (0 heap allocations per steady-state step).
    auto& rs                       = ragged_scratch;
    const bool use_adp             = (rid.adp.size > 1U && st.comm_bindings.adp_group != nullptr);
    auto& active_indices           = rs.active_indices;
    active_indices.clear();
    std::int32_t adp_n_slot        = 0;
    std::int32_t adp_samp_slot     = 0;
    std::int32_t adp_max_mtp_pairs = 0;
    auto& adp_per_lane_n           = rs.adp_per_lane_n;
    auto& global_samp_work_idx     = rs.global_samp_work_idx;
    auto& global_samp_owner        = rs.global_samp_owner;
    auto& global_samp_local_ord    = rs.global_samp_local_ord;
    global_samp_work_idx.clear();
    global_samp_owner.clear();
    global_samp_local_ord.clear();
    if (use_adp) {
        adp_per_lane_n.assign(rid.adp.size, 0);
        auto& per_lane_s   = rs.per_lane_s;
        auto& per_lane_mtp = rs.per_lane_mtp;
        per_lane_s.assign(rid.adp.size, 0);
        per_lane_mtp.assign(rid.adp.size, 0);
        for (std::size_t idx = 0; idx < cmd.work.size(); ++idx) {
            const auto& w          = cmd.work[idx];
            const std::uint32_t ow = static_cast<std::uint32_t>(w.seq_id % rid.adp.size);
            const std::int32_t n   = work_token_len(w);
            adp_per_lane_n[ow] += n;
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
            adp_n_slot        = std::max(adp_n_slot, adp_per_lane_n[r]);
            adp_samp_slot     = std::max(adp_samp_slot, per_lane_s[r]);
            adp_max_mtp_pairs = std::max(adp_max_mtp_pairs, per_lane_mtp[r]);
        }
    } else {
        active_indices.resize(cmd.work.size());
        for (std::size_t idx = 0; idx < cmd.work.size(); ++idx) { active_indices[idx] = idx; }
    }
    const std::int32_t S = static_cast<std::int32_t>(active_indices.size());

    auto& h_tokens          = rs.h_tokens;
    auto& h_pos_1d          = rs.h_pos_1d;
    auto& h_cu              = rs.h_cu;
    auto& h_rows            = rs.h_rows;
    auto& h_src_st          = rs.h_src_st;
    auto& h_dst_st          = rs.h_dst_st;
    auto& h_sample_cols     = rs.h_sample_cols;
    auto& h_sample_rows     = rs.h_sample_rows;
    auto& h_sample_pos      = rs.h_sample_pos;
    auto& h_sample_live     = rs.h_sample_live;
    auto& h_sample_work_idx = rs.h_sample_work_idx;
    h_tokens.clear();
    h_pos_1d.clear();
    h_cu.assign(static_cast<std::size_t>(S + 1), 0);
    h_rows.assign(static_cast<std::size_t>(S), 0);
    h_src_st.assign(static_cast<std::size_t>(S),
                    static_cast<std::int64_t>(context::kInvalidByteOffset));
    h_dst_st.assign(static_cast<std::size_t>(S),
                    static_cast<std::int64_t>(context::kInvalidByteOffset));
    h_sample_cols.clear();
    h_sample_rows.clear();
    h_sample_pos.clear();
    h_sample_live.clear();
    h_sample_work_idx.clear();

    const bool any_mrope = std::ranges::any_of(cmd.work, [](const auto& w) {
        return w.mrope.enabled || w.mrope.host_positions_handle || !w.multimodal_slices.empty();
    });
    prepare_penalty_rows(cmd.work, cmd.flight_slot, exec);
    for (std::int32_t s = 0; s < S; ++s) {
        const std::size_t widx = active_indices[static_cast<std::size_t>(s)];
        const auto& w          = cmd.work[widx];
        const std::int32_t n = work_token_len(w);
        h_cu[static_cast<std::size_t>(s + 1)] = h_cu[static_cast<std::size_t>(s)] + n;
        h_rows[static_cast<std::size_t>(s)]   = static_cast<std::int32_t>(w.table_row);
        h_src_st[static_cast<std::size_t>(s)] =
            w.zero_init_state ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                              : static_cast<std::int64_t>(w.src_state_offset);
        h_dst_st[static_cast<std::size_t>(s)] = static_cast<std::int64_t>(w.dst_state_offset);

        // Logical KV-cache slot index MUST always be monotonic w.token_offset + i
        // (never shifted by negative M-RoPE t_delta, which belongs strictly to h_pos_3d).
        for (std::int32_t i = 0; i < n; ++i) {
            const std::int32_t tok_i =
                (static_cast<std::size_t>(i) < w.input_tokens.size())
                    ? w.input_tokens[static_cast<std::size_t>(i)]
                    : 0;
            h_tokens.push_back(tok_i);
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
    const std::int32_t N      = static_cast<std::int32_t>(h_tokens.size());
    const bool adp_zero_local = (use_adp && N <= 0);
    if (N <= 0 && !adp_zero_local) { return StepSubmitStatus::Completed; }

    std::int32_t max_seqlen = 0;
    for (std::int32_t s = 0; s < S; ++s) {
        max_seqlen = std::max(max_seqlen, h_cu[static_cast<std::size_t>(s + 1)] -
                                              h_cu[static_cast<std::size_t>(s)]);
    }

    // 5-bucket RaggedBodyGraph ({64, 128, 256, 512, 1024}) eligibility check!
    const std::uint32_t rag_bucket =
        (!suppress_ragged_graph && st.config.enable_graph && st.max_ragged_graph_tokens > 0 &&
         !use_adp && !st.offload_moe && !si.coupled && !adp_zero_local &&
         S <= st.ragged_graph_layout.max_seqs && N > 0)
            ? common::select_ragged_token_bucket(
                  static_cast<std::uint32_t>(N),
                  static_cast<std::uint32_t>(st.max_ragged_graph_tokens))
            : 0U;
    const bool use_ragged_graph = (rag_bucket > 0U);
    const std::int32_t N_bucket = static_cast<std::int32_t>(rag_bucket);
    const std::int32_t S_graph  = st.ragged_graph_layout.max_seqs;

    const auto graph_vision_capacity = st.mtp_exec && any_mrope ? N_bucket : 0;
    std::optional<WorkspaceArena::Scope> vision_scope(ws.scope());
    auto vis_art       = prepare_vision_and_mrope(ctx, active_indices, h_cu, S, N, H, any_mrope,
                                                  adp_zero_local, use_adp, graph_vision_capacity);
    auto& h_pos_3d     = vis_art.h_pos_3d;
    Tensor vis_feats_t = vis_art.vis_feats_t;
    auto& h_vis_cols   = vis_art.h_vis_cols;

    // Precompute all host metadata arrays (MTP + sampling) so EVERYTHING uploads in ONE async H2D.
    auto& h_skip_first  = rs.h_skip_first;
    auto& h_prev_active = rs.h_prev_active;
    auto& h_pair_cu     = rs.h_pair_cu;
    h_skip_first.assign(static_cast<std::size_t>(S), 1);
    h_prev_active.assign(static_cast<std::size_t>(S), 0);
    h_pair_cu.assign(static_cast<std::size_t>(S + 1), 0);
    std::int32_t n_pairs         = 0;
    std::int32_t pair_max_seqlen = 0;
    const bool has_mtp_local =
        (!adp_zero_local && st.weights.owns_lm_head && st.mtp_exec != nullptr);
    const bool has_mtp_kv = (has_mtp_local && st.ctx_layout.mtp_kv_track_id != UINT32_MAX);
    if (has_mtp_local) {
        for (std::int32_t s = 0; s < S; ++s) {
            if (cmd.work[active_indices[static_cast<std::size_t>(s)]].token_offset > 0U) {
                h_skip_first[static_cast<std::size_t>(s)]  = 0;
                h_prev_active[static_cast<std::size_t>(s)] = 1;
            }
        }
        if (has_mtp_kv) {
            for (std::int32_t s = 0; s < S; ++s) {
                const std::int32_t len = h_cu[static_cast<std::size_t>(s + 1)] -
                                         h_cu[static_cast<std::size_t>(s)];
                const std::int32_t cnt =
                    std::max(0, len - h_skip_first[static_cast<std::size_t>(s)]);
                n_pairs += cnt;
                pair_max_seqlen                           = std::max(pair_max_seqlen, cnt);
                h_pair_cu[static_cast<std::size_t>(s + 1)] = n_pairs;
            }
        }
    }
    auto& h_mtp_ones = rs.h_mtp_ones;
    h_mtp_ones.clear();
    if (n_pairs > 0) { h_mtp_ones.assign(static_cast<std::size_t>(n_pairs), 1); }

    const std::int32_t B_samp_glob = static_cast<std::int32_t>(global_samp_work_idx.size());
    const std::int32_t B_samp      = static_cast<std::int32_t>(h_sample_cols.size());
    const std::int32_t B_samp_eff =
        (si.coupled && vtp_replicas > 1U) ? std::max(B_samp, si.max_samp) : B_samp;

    auto& g_rows              = rs.g_rows;
    auto& g_pos               = rs.g_pos;
    auto& g_live              = rs.g_live;
    auto& adp_gather_src_cols = rs.adp_gather_src_cols;
    g_rows.clear();
    g_pos.clear();
    g_live.clear();
    adp_gather_src_cols.clear();
    if (st.weights.owns_lm_head && use_adp && B_samp_glob > 0 && adp_samp_slot > 0) {
        g_rows.assign(static_cast<std::size_t>(B_samp_glob), 0);
        g_pos.assign(static_cast<std::size_t>(B_samp_glob), 0);
        g_live.assign(static_cast<std::size_t>(B_samp_glob), 1);
        adp_gather_src_cols.resize(static_cast<std::size_t>(B_samp_glob));
        for (std::int32_t bi = 0; bi < B_samp_glob; ++bi) {
            const auto& w = cmd.work[global_samp_work_idx[static_cast<std::size_t>(bi)]];
            const std::int32_t n = work_token_len(w);
            g_rows[static_cast<std::size_t>(bi)] = static_cast<std::int32_t>(w.table_row);
            g_pos[static_cast<std::size_t>(bi)] =
                static_cast<std::int32_t>(w.token_offset) + n - 1;
            adp_gather_src_cols[static_cast<std::size_t>(bi)] =
                global_samp_owner[static_cast<std::size_t>(bi)] * adp_samp_slot +
                global_samp_local_ord[static_cast<std::size_t>(bi)];
        }
        if (B_samp > 0 && B_samp < adp_samp_slot) {
            h_sample_cols.resize(static_cast<std::size_t>(adp_samp_slot), -1);
        }
    } else if (st.weights.owns_lm_head && !use_adp && B_samp_eff > B_samp) {
        h_sample_cols.resize(static_cast<std::size_t>(B_samp_eff), -1);
        h_sample_rows.resize(static_cast<std::size_t>(B_samp_eff), 0);
        h_sample_pos.resize(static_cast<std::size_t>(B_samp_eff), 0);
        h_sample_live.resize(static_cast<std::size_t>(B_samp_eff), 0);
    }

    // Pack fixed RaggedBodyGraph prefix (if active) + dynamic metadata into pinned slot -> single async H2D!
    auto* pbase     = static_cast<std::byte*>(st.slot_ragged_meta_pinned[cmd.flight_slot].data());
    std::size_t cur = use_ragged_graph ? st.ragged_graph_layout.total_bytes : 0U;
    auto pack       = [&](const void* src, std::size_t bytes) -> std::size_t {
        cur             = align_up(cur, 64U);
        std::size_t off = cur;
        if (off > st.ragged_meta_dev.size() || bytes > st.ragged_meta_dev.size() - off) {
            throw std::length_error("Qwen35: ragged step metadata exceeds planned capacity");
        }
        if (bytes > 0U) { std::memcpy(pbase + off, src, bytes); }
        cur += bytes;
        return off;
    };
    auto rdev = [&](std::size_t off, DType dt, std::initializer_list<std::int32_t> dims) {
        return Tensor(st.ragged_meta_dev.span().subspan(off, st.ragged_meta_dev.size() - off), dt,
                      dims);
    };

    if (use_ragged_graph) {
        const auto& rl = st.ragged_graph_layout;
        auto* gp1d     = reinterpret_cast<std::int32_t*>(pbase + rl.p1d_off);
        auto* gp3d     = reinterpret_cast<std::int32_t*>(pbase + rl.p3d_off);
        auto* gcu      = reinterpret_cast<std::int32_t*>(pbase + rl.cu_off);
        auto* grow     = reinterpret_cast<std::int32_t*>(pbase + rl.row_off);
        auto* gsst     = reinterpret_cast<std::int64_t*>(pbase + rl.sst_off);
        auto* gdst     = reinterpret_cast<std::int64_t*>(pbase + rl.dst_off);

        std::memcpy(gp1d, h_pos_1d.data(), static_cast<std::size_t>(N) * sizeof(std::int32_t));
        for (std::int32_t i = N; i < N_bucket; ++i) { gp1d[i] = -1; }
        if (any_mrope) {
            for (std::int32_t ax = 0; ax < 3; ++ax) {
                std::memcpy(gp3d + static_cast<std::size_t>(ax) * static_cast<std::size_t>(N_bucket),
                            h_pos_3d.data() + static_cast<std::size_t>(ax) * static_cast<std::size_t>(N),
                            static_cast<std::size_t>(N) * sizeof(std::int32_t));
                for (std::int32_t i = N; i < N_bucket; ++i) {
                    gp3d[static_cast<std::size_t>(ax) * static_cast<std::size_t>(N_bucket) +
                         static_cast<std::size_t>(i)] = -1;
                }
            }
        }
        std::memcpy(gcu, h_cu.data(), static_cast<std::size_t>(S + 1) * sizeof(std::int32_t));
        for (std::int32_t s = S + 1; s <= S_graph; ++s) { gcu[s] = N; }
        std::memcpy(grow, h_rows.data(), static_cast<std::size_t>(S) * sizeof(std::int32_t));
        for (std::int32_t s = S; s < S_graph; ++s) { grow[s] = h_rows[0]; }
        std::memcpy(gsst, h_src_st.data(), static_cast<std::size_t>(S) * sizeof(std::int64_t));
        std::memcpy(gdst, h_dst_st.data(), static_cast<std::size_t>(S) * sizeof(std::int64_t));
        for (std::int32_t s = S; s < S_graph; ++s) {
            gsst[s] = static_cast<std::int64_t>(context::kInvalidByteOffset);
            gdst[s] = static_cast<std::int64_t>(context::kInvalidByteOffset);
        }
    }

    std::size_t tok_off = 0U, p1d_off = 0U, p3d_off = 0U, cu_off = 0U, row_off = 0U;
    std::size_t sst_off = 0U, dst_off = 0U, vcol_off = 0U;
    std::size_t mtp_act_off = 0U, mtp_skip_off = 0U, mtp_pcu_off = 0U, mtp_ones_off = 0U;
    std::size_t srows_off = 0U, spos_off = 0U, slive_off = 0U, scols_off = 0U, sgcols_off = 0U;

    std::size_t all_pos_off = 0, previous_off = 0;
    if (any_mrope) {
        if (use_ragged_graph) {
            previous_off = pack(h_pos_3d.data() + 3U * N, 3U * S * sizeof(std::int32_t));
        } else {
            all_pos_off = pack(h_pos_3d.data(), h_pos_3d.size() * sizeof(std::int32_t));
            p3d_off     = all_pos_off;
            if (use_adp) {
                for (const auto& w : cmd.work) {
                    if (w.seq_id % rid.adp.size < rid.adp.rank) {
                        p3d_off += (work_token_len(w) + 1U) * 3U * sizeof(std::int32_t);
                    }
                }
            }
            previous_off = p3d_off + 3U * N * sizeof(std::int32_t);
        }
    }
    auto& mtp_vision = rs.mtp_vision;
    mtp_vision.clear();
    if (!adp_zero_local) {
        tok_off = pack(h_tokens.data(), h_tokens.size() * sizeof(std::int32_t));
        if (use_ragged_graph) {
            p1d_off = st.ragged_graph_layout.p1d_off;
            p3d_off = st.ragged_graph_layout.p3d_off;
            cu_off  = st.ragged_graph_layout.cu_off;
            row_off = st.ragged_graph_layout.row_off;
            sst_off = st.ragged_graph_layout.sst_off;
            dst_off = st.ragged_graph_layout.dst_off;
        } else {
            p1d_off = pack(h_pos_1d.data(), h_pos_1d.size() * sizeof(std::int32_t));
            cu_off  = pack(h_cu.data(), h_cu.size() * sizeof(std::int32_t));
            row_off = pack(h_rows.data(), h_rows.size() * sizeof(std::int32_t));
            sst_off = pack(h_src_st.data(), h_src_st.size() * sizeof(std::int64_t));
            dst_off = pack(h_dst_st.data(), h_dst_st.size() * sizeof(std::int64_t));
        }
        if (!h_vis_cols.empty()) {
            vcol_off = pack(h_vis_cols.data(), h_vis_cols.size() * sizeof(std::int32_t));
            if (n_pairs > 0) {
                // Split the encoder view only at unpaired fresh-row starts. Resumed
                // rows keep column zero and pair it with the prior conditioning state.
                std::size_t row  = 0;
                const auto count = static_cast<std::int32_t>(h_vis_cols.size());
                for (auto& col : h_vis_cols) {
                    while (col >= h_cu[row + 1]) ++row;
                    const auto local = col - h_cu[row] - h_skip_first[row];
                    col              = local < 0 ? -1 : h_pair_cu[row] + local;
                }
                const auto off = pack(h_vis_cols.data(), h_vis_cols.size() * sizeof(std::int32_t));
                std::int32_t begin = 0;
                const auto add_run = [&](std::int32_t end) {
                    if (end == begin) return;
                    mtp_vision.push_back(
                        {vis_feats_t.slice(1, begin, end - begin),
                         rdev(off + begin * sizeof(std::int32_t), DType::I32, {end - begin})});
                };
                for (std::int32_t i = 0; i < count; ++i) {
                    if (h_vis_cols[i] >= 0) continue;
                    add_run(i);
                    begin = i + 1;
                }
                add_run(count);
            }
        }
        if (has_mtp_local) {
            mtp_act_off = pack(h_prev_active.data(), h_prev_active.size() * sizeof(std::int32_t));
            if (n_pairs > 0) {
                mtp_skip_off = pack(h_skip_first.data(), h_skip_first.size() * sizeof(std::int32_t));
                mtp_pcu_off  = pack(h_pair_cu.data(), h_pair_cu.size() * sizeof(std::int32_t));
                mtp_ones_off = pack(h_mtp_ones.data(), h_mtp_ones.size() * sizeof(std::int32_t));
            }
        }
    }
    if (st.weights.owns_lm_head && use_adp && B_samp_glob > 0 && adp_samp_slot > 0) {
        srows_off  = pack(g_rows.data(), g_rows.size() * sizeof(std::int32_t));
        spos_off   = pack(g_pos.data(), g_pos.size() * sizeof(std::int32_t));
        slive_off  = pack(g_live.data(), g_live.size() * sizeof(std::int32_t));
        sgcols_off = pack(adp_gather_src_cols.data(),
                          adp_gather_src_cols.size() * sizeof(std::int32_t));
        if (B_samp > 0) {
            scols_off = pack(h_sample_cols.data(),
                             static_cast<std::size_t>(adp_samp_slot) * sizeof(std::int32_t));
        }
    } else if (st.weights.owns_lm_head && !use_adp && B_samp_eff > 0) {
        srows_off = pack(h_sample_rows.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
        spos_off  = pack(h_sample_pos.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
        slive_off = pack(h_sample_live.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
        scols_off = pack(h_sample_cols.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
    }
    if (cur > 0U) {
        copy_bytes_async(st.ragged_meta_dev.span().subspan(0U, cur),
                         st.slot_ragged_meta_pinned[cmd.flight_slot].span().subspan(0U, cur), exec);
    }

    // TP spans all ADP lanes. Do this before an empty lane enters its zero-source path.
    Tensor previous_rope{};
    if (any_mrope) {
        if (S > 0) { previous_rope = rdev(previous_off, DType::I32, {3, S}); }
        if (st.weights.owns_embedding) {
            auto broadcast = [&](Tensor t) {
                group_broadcast(st.comm_bindings.tp_group, t, 0U, exec);
                group_broadcast(st.comm_bindings.pcp_group, t, 0U, exec);
            };
            if (use_ragged_graph) {
                broadcast(rdev(p3d_off, DType::I32, {N_bucket, 3}));
                broadcast(previous_rope);
            } else {
                broadcast(rdev(all_pos_off, DType::I32, {static_cast<int>(h_pos_3d.size())}));
            }
        }
    }

    Tensor norm_h{};
    Tensor raw_h{};
    Tensor dflash_cap_act{};
    ops::StateImageBatchView state_view_act{};
    ops::RaggedBatchView batch_act{};

    // Unified communication slot widths: under coupled DP (cross-replica EP/VTP),
    // every replica and ADP lane uses the domain maximum so ZeroSource and active
    // ADP lanes submit identical collective counts.
    const std::int32_t text_slot =
        si.coupled ? std::max(use_adp ? adp_n_slot : N, si.max_tokens)
                   : (use_adp ? adp_n_slot : N);
    const std::int32_t mtp_slot =
        si.coupled ? std::max(use_adp ? adp_max_mtp_pairs : n_pairs, si.max_mtp_pairs)
                   : (use_adp ? adp_max_mtp_pairs : n_pairs);

    const auto moe_regime =
        si.coupled ? (si.domain_any_ragged ? comm::MoeRegime::Prefill : comm::MoeRegime::Decode)
                   : comm::MoeRegime::Prefill;

    if (adp_zero_local) {
        RaggedTextStepInput rin{};
        rin.slot_tokens   = text_slot;
        rin.moe_regime    = moe_regime;
        rin.zero_source   = true;
        rin.microbatch_id = cmd.microbatch_id;
        st.text_exec->forward_ragged(rin, norm_h, nullptr, ws, exec);
        if (st.weights.owns_lm_head && st.mtp_exec != nullptr &&
            st.ctx_layout.mtp_kv_track_id != UINT32_MAX && mtp_slot > 0) {
            ops::RaggedBatchView empty_rb{};
            ops::PagedKvTrackView empty_kv{};
            st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                                empty_kv, ws, exec, mtp_slot, true, moe_regime);
        }
    } else {
        state_view_act.arena_base  = arena_span(ctx.device_arena);
        state_view_act.src_offsets = rdev(sst_off, DType::I64, {S});
        state_view_act.dst_offsets = rdev(dst_off, DType::I64, {S});
        state_view_act.image_bytes = st.ctx_layout.compiled.device_state_bytes;
        state_view_act.num_seqs    = S;

        Tensor tok_act_t    = rdev(tok_off, DType::I32, {N});
        batch_act.cu_seqlens   = rdev(cu_off, DType::I32, {S + 1});
        batch_act.table_rows   = rdev(row_off, DType::I32, {S});
        batch_act.positions    = rdev(p1d_off, DType::I32, {N});
        batch_act.num_seqs     = S;
        batch_act.total_tokens = N;
        batch_act.max_seqlen   = max_seqlen;

        Tensor vis_cols_t{};
        if (!h_vis_cols.empty()) {
            vis_cols_t = rdev(vcol_off, DType::I32, {static_cast<std::int32_t>(h_vis_cols.size())});
        }

        // Capture previous chunk's continuation_hidden BEFORE forward_ragged overwrites it
        Tensor mtp_prev_h{};
        if (has_mtp_local) {
            mtp_prev_h   = Tensor(st.ragged_mtp_previous_hidden.span(), DType::BF16, {H, S});
            Tensor act_t = rdev(mtp_act_off, DType::I32, {S});
            ops::gather_state_field(state_view_act,
                                    st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                                    0, act_t, mtp_prev_h, exec);
        }

        auto main_kv = st.ctx_layout.bind_paged_track(
            st.ctx_layout.main_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
            local_cp_rank, local_cp_size);

        if (use_ragged_graph) {
            // 5-bucket RaggedBodyGraph ({64, 128, 256, 512, 1024}):
            // Pre-Graph: Embedding + Vision Scatter (variable vis_cols) + PP Recv
            // Graph:     64-layer Ragged trunk on fixed [H, N_bucket], S_graph, max_seqlen=0
            // Post-Graph: PP Send + MTP history + DFlash materialize + Sampling
            const bool has_pp = (rid.pp.size > 1U && st.stage_rt != nullptr);
            const ExecutionView& p_exec =
                st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

            Tensor pos_g = any_mrope ? rdev(p3d_off, DType::I32, {N_bucket, 3})
                                     : rdev(p1d_off, DType::I32, {N_bucket});
            Tensor emb_b{};
            Tensor pp_in_r  = has_pp ? Tensor(g_ragged_pp_in.memory_span(), DType::BF16, {H, N_bucket})
                                     : Tensor{};
            Tensor pp_out_r = has_pp ? Tensor(g_ragged_pp_out.memory_span(), DType::BF16, {H, N_bucket})
                                     : Tensor{};
            if (st.weights.owns_embedding) {
                emb_b = Tensor(g_ragged_embed.memory_span(), DType::BF16, {H, N_bucket});
                Tensor emb_act(g_ragged_embed.memory_span(), DType::BF16, {H, N});
                vtp_embed_tokens(tok_act_t, st.weights.token_embedding, st.weights.vocab_shard_begin,
                                 emb_act, rid.vocab_tp.size, (vtp_replicas > 1U),
                                 st.comm_bindings.vtp_group, ws, exec);
                if (vis_feats_t.data != nullptr && vis_cols_t.data != nullptr &&
                    vis_cols_t.ne[0] > 0) {
                    ops::scatter(vis_feats_t, vis_cols_t, emb_act, exec);
                }
                if (N < N_bucket) {
                    const std::size_t off_b = static_cast<std::size_t>(N) * static_cast<std::size_t>(H) * 2U;
                    const std::size_t pad_b =
                        static_cast<std::size_t>(N_bucket - N) * static_cast<std::size_t>(H) * 2U;
                    zero_device_bytes_kernel_async(emb_b.memory_span().subspan(off_b, pad_b), exec);
                }
            } else if (has_pp && !st.stage_rt->is_first_stage()) {
                if (any_mrope) {
                    const std::array<MemorySpan, 3> fields{
                        pp_in_r.memory_span(),
                        pos_g.memory_span(),
                        previous_rope.memory_span(),
                    };
                    st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
                } else {
                    st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_r, p_exec, exec);
                }
            }

            ops::StateImageBatchView state_view_g{};
            state_view_g.arena_base  = arena_span(ctx.device_arena);
            state_view_g.src_offsets = rdev(sst_off, DType::I64, {S_graph});
            state_view_g.dst_offsets = rdev(dst_off, DType::I64, {S_graph});
            state_view_g.image_bytes = st.ctx_layout.compiled.device_state_bytes;
            state_view_g.num_seqs    = S_graph;

            Tensor norm_g(g_ragged_norm.memory_span(), DType::BF16, {H, N_bucket});
            Tensor raw_g = (st.mtp_exec != nullptr && g_ragged_raw.data != nullptr)
                               ? Tensor(g_ragged_raw.memory_span(), DType::BF16, {H, N_bucket})
                               : Tensor{};
            Tensor dfc_g{};
            if (st.dflash_exec != nullptr && st.model_cfg.dflash.present &&
                g_ragged_dflash_cap.data != nullptr) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                dfc_g = Tensor(g_ragged_dflash_cap.memory_span(), DType::BF16, {nt * H, N_bucket});
            }

            RaggedTextStepInput rin{};
            rin.positions           = pos_g;
            rin.batch.cu_seqlens    = rdev(cu_off, DType::I32, {S_graph + 1});
            rin.batch.table_rows    = rdev(row_off, DType::I32, {S_graph});
            rin.batch.positions     = rdev(p1d_off, DType::I32, {N_bucket});
            rin.batch.num_seqs      = S_graph;
            rin.batch.total_tokens  = N_bucket;
            rin.batch.max_seqlen    = 0; // Graph mode: enables both short_segs & long_tiles!
            rin.main_kv             = main_kv;
            rin.state               = state_view_g;
            rin.external_embed_in   = emb_b;
            rin.external_hidden_in  = pp_in_r;
            rin.external_hidden_out = pp_out_r;
            rin.external_pp_io      = has_pp;
            rin.dflash_captures     = dfc_g;
            rin.microbatch_id       = cmd.microbatch_id;
            rin.slot_tokens         = N_bucket;
            rin.moe_regime          = moe_regime;
            rin.graph_capture_mode  = true;

            const common::DecodeGraphKey rag_key{
                rag_bucket,
                any_mrope ? 3U : 1U,
                common::SamplingPathKind::FastGreedy,
                common::GraphPhaseKind::RaggedBody,
                false,
                -1,
            };
            // MTP reads encoder features after the trunk. Its fixed bucket reservation
            // keeps the captured workspace addresses stable across different media counts.
            if (!graph_vision_capacity) vision_scope.reset();
            (void)st.graph_suite.run_phase(rag_key, exec, [&]() {
                st.text_exec->forward_ragged(rin, norm_g, raw_g.data != nullptr ? &raw_g : nullptr,
                                             ws, exec);
            });

            if (has_pp && !st.stage_rt->is_last_stage()) {
                if (any_mrope) {
                    const std::array<ConstMemorySpan, 3> fields{
                        pp_out_r.const_memory_span(),
                        pos_g.const_memory_span(),
                        previous_rope.const_memory_span(),
                    };
                    st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
                } else {
                    st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_r, exec, p_exec);
                }
            }

            // Contiguous prefix views [H, N] over the fixed [H, N_bucket] buffers (zero copy!)
            norm_h = Tensor(g_ragged_norm.memory_span(), DType::BF16, {H, N});
            if (raw_g.data != nullptr) {
                raw_h = Tensor(g_ragged_raw.memory_span(), DType::BF16, {H, N});
            }
            if (dfc_g.data != nullptr) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                dflash_cap_act = Tensor(g_ragged_dflash_cap.memory_span(), DType::BF16, {nt * H, N});
            }
        } else {
            Tensor pos_t =
                any_mrope ? rdev(p3d_off, DType::I32, {N, 3}) : rdev(p1d_off, DType::I32, {N});
            RaggedTextStepInput rin{};
            rin.token_ids       = tok_act_t;
            rin.positions       = pos_t;
            rin.previous_rope   = previous_rope;
            rin.batch           = batch_act;
            rin.main_kv         = main_kv;
            rin.state           = state_view_act;
            rin.vision_features = vis_feats_t;
            rin.vision_dst_cols = vis_cols_t;
            rin.microbatch_id   = cmd.microbatch_id;
            rin.slot_tokens     = text_slot;
            rin.moe_regime      = moe_regime;

            const auto outputs = PrefillOutputs::allocate(
                ws, H, N, st.weights.owns_lm_head && B_samp > 0, st.mtp_exec != nullptr,
                st.dflash_exec
                    ? static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size())
                    : 0);
            norm_h              = outputs.norm;
            raw_h               = outputs.raw;
            dflash_cap_act      = outputs.captures;
            rin.dflash_captures = dflash_cap_act;

            st.text_exec->forward_ragged(rin, norm_h, raw_h.data != nullptr ? &raw_h : nullptr, ws,
                                         exec);
        }

        if (!st.weights.owns_lm_head) {
            slot_had_output[cmd.flight_slot]    = false;
            slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
            return StepSubmitStatus::Completed;
        }

        // MTP ragged history population via Wave 1 prepare_causal_pairs!
        if (has_mtp_kv) {
            if (n_pairs > 0) {
                auto msc      = ws.scope();
                Tensor skip_t = rdev(mtp_skip_off, DType::I32, {S});
                Tensor pcu_t  = rdev(mtp_pcu_off, DType::I32, {S + 1});
                Tensor pen_t  = rdev(mtp_ones_off, DType::I32, {n_pairs});
                Tensor phid_t = ws.alloc_tensor(DType::BF16, {H, n_pairs});
                Tensor pids_t = ws.alloc_tensor(DType::I32, {n_pairs});
                Tensor ppos_t = ws.alloc_tensor(DType::I32, {n_pairs});

                ops::RaggedCausalPairInputs cpin{};
                cpin.ragged          = batch_act;
                cpin.hidden          = raw_h;
                cpin.previous_hidden = mtp_prev_h;
                cpin.ids             = tok_act_t;
                cpin.positions       = batch_act.positions;
                cpin.skip_first      = skip_t;
                if (any_mrope) {
                    const auto stride  = use_ragged_graph ? N_bucket : N;
                    cpin.rope          = rdev(p3d_off, DType::I32, {stride, 3}).slice(0, 0, N);
                    cpin.previous_rope = previous_rope;
                }

                ops::RaggedCausalPairOutputs cpout{};
                cpout.ragged.cu_seqlens   = pcu_t;
                cpout.ragged.table_rows   = batch_act.table_rows;
                cpout.ragged.positions    = ppos_t;
                cpout.ragged.num_seqs     = S;
                cpout.ragged.total_tokens = n_pairs;
                cpout.ragged.max_seqlen   = pair_max_seqlen;
                cpout.hidden              = phid_t;
                cpout.ids                 = pids_t;
                cpout.positions           = ppos_t;
                if (any_mrope) { cpout.rope = ws.alloc_tensor(DType::I32, {n_pairs, 3}); }
                ops::prepare_causal_pairs(cpin, cpout, exec);

                auto mtp_kv = st.ctx_layout.bind_paged_track(
                    st.ctx_layout.mtp_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
                    local_cp_rank, local_cp_size);
                st.mtp_exec->forward_ragged_history(pids_t, phid_t, pen_t, cpout.rope, cpout.ragged,
                                                    mtp_kv, ws, exec, mtp_slot, false, moe_regime,
                                                    mtp_vision);
            } else if (mtp_slot > 0 && (use_adp || si.coupled)) {
                ops::RaggedBatchView empty_rb{};
                ops::PagedKvTrackView empty_kv{};
                st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{},
                                                    empty_rb, empty_kv, ws, exec, mtp_slot, true,
                                                    moe_regime);
            }
        }

        // Non-ADP DFlash ragged feature materialization (ADP+DFlash handled uniformly below!)
        if (!use_adp && st.dflash_exec != nullptr && dflash_cap_act.data != nullptr) {
            ops::PagedKvTrackView df_full{};
            const ops::PagedKvTrackView* df_full_ptr = nullptr;
            if (st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
                df_full     = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                             arena_span(ctx.device_arena),
                                                             ctx.aux_pool, local_cp_rank,
                                                             local_cp_size);
                df_full_ptr = &df_full;
            }
            st.dflash_exec->materialize_ragged(dflash_cap_act, batch_act, state_view_act,
                                               df_full_ptr, ws, exec, h_cu);
        }
    }

    if (!st.weights.owns_lm_head) {
        slot_had_output[cmd.flight_slot]    = false;
        slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    // ADP + DFlash ragged materialization: AllGather target-layer captures across ADP lanes so
    // every TP-sharded DFlash rank populates KV rings for ALL global sequences!
    if (use_adp && st.dflash_exec != nullptr && st.model_cfg.dflash.present && adp_n_slot > 0) {
        auto dsc              = ws.scope();
        const std::int32_t nt = static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        const std::int32_t F  = nt * H;
        Tensor dfc_loc_pad    = ws.alloc_tensor(DType::BF16, {F, adp_n_slot});
        if (!adp_zero_local && dflash_cap_act.data != nullptr && N > 0) {
            const std::size_t valid_b = static_cast<std::size_t>(F) * static_cast<std::size_t>(N) * 2U;
            copy_bytes_async(dfc_loc_pad.memory_span().subspan(0, valid_b),
                             dflash_cap_act.const_memory_span().subspan(0, valid_b), exec);
            if (N < adp_n_slot) {
                zero_device_bytes_kernel_async(
                    dfc_loc_pad.memory_span().subspan(valid_b, dfc_loc_pad.bytes() - valid_b), exec);
            }
        } else {
            zero_device_bytes_kernel_async(dfc_loc_pad.memory_span(), exec);
        }
        Tensor dfc_all =
            ws.alloc_tensor(DType::BF16, {F, adp_n_slot * static_cast<std::int32_t>(rid.adp.size)});
        group_all_gather(st.comm_bindings.adp_group, dfc_loc_pad, dfc_all, exec);

        ops::PagedKvTrackView df_full{};
        const ops::PagedKvTrackView* df_full_ptr = nullptr;
        if (st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
            df_full     = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                         arena_span(ctx.device_arena), ctx.aux_pool,
                                                         local_cp_rank, local_cp_size);
            df_full_ptr = &df_full;
        }
        const std::size_t feat_col_bytes = static_cast<std::size_t>(F) * 2U;
        for (std::uint32_t r = 0; r < rid.adp.size; ++r) {
            const std::int32_t nr = adp_per_lane_n[r];
            if (nr <= 0) { continue; }
            auto lsc = ws.scope();
            auto& l_cu   = rs.l_cu;
            auto& l_rows = rs.l_rows;
            auto& l_pos  = rs.l_pos;
            auto& l_sst  = rs.l_sst;
            auto& l_dst  = rs.l_dst;
            l_cu.assign(1U, 0);
            l_rows.clear();
            l_pos.clear();
            l_sst.clear();
            l_dst.clear();
            std::int32_t l_max_len = 0;
            for (const auto& w : cmd.work) {
                if (static_cast<std::uint32_t>(w.seq_id % rid.adp.size) != r) { continue; }
                const std::int32_t n = work_token_len(w);
                l_cu.push_back(l_cu.back() + n);
                l_max_len = std::max(l_max_len, n);
                l_rows.push_back(static_cast<std::int32_t>(w.table_row));
                l_sst.push_back(w.zero_init_state
                                    ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                                    : static_cast<std::int64_t>(w.src_state_offset));
                l_dst.push_back(static_cast<std::int64_t>(w.dst_state_offset));
                for (std::int32_t i = 0; i < n; ++i) {
                    l_pos.push_back(static_cast<std::int32_t>(w.token_offset) + i);
                }
            }
            const std::int32_t sr = static_cast<std::int32_t>(l_rows.size());
            Tensor d_lcu          = ws.alloc_tensor(DType::I32, {sr + 1});
            Tensor d_lrow         = ws.alloc_tensor(DType::I32, {sr});
            Tensor d_lpos         = ws.alloc_tensor(DType::I32, {nr});
            Tensor d_lsst         = ws.alloc_tensor(DType::I64, {sr});
            Tensor d_ldst         = ws.alloc_tensor(DType::I64, {sr});
            copy_bytes(d_lcu.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_cu.data()),
                                       l_cu.size() * 4U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_lrow.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_rows.data()),
                                       l_rows.size() * 4U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_lpos.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_pos.data()),
                                       l_pos.size() * 4U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_lsst.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_sst.data()),
                                       l_sst.size() * 8U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_ldst.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_dst.data()),
                                       l_dst.size() * 8U, MemoryKind::Cpu, -1},
                       exec);

            ops::RaggedBatchView rb_r{};
            rb_r.cu_seqlens   = d_lcu;
            rb_r.table_rows   = d_lrow;
            rb_r.positions    = d_lpos;
            rb_r.num_seqs     = sr;
            rb_r.total_tokens = nr;
            rb_r.max_seqlen   = l_max_len;
            ops::StateImageBatchView st_r{};
            st_r.arena_base  = arena_span(ctx.device_arena);
            st_r.src_offsets = d_lsst;
            st_r.dst_offsets = d_ldst;
            st_r.image_bytes = st.ctx_layout.compiled.device_state_bytes;
            st_r.num_seqs    = sr;

            Tensor dfc_r(dfc_all.memory_span().subspan(
                             static_cast<std::size_t>(r) * static_cast<std::size_t>(adp_n_slot) *
                                 feat_col_bytes,
                             static_cast<std::size_t>(nr) * feat_col_bytes),
                         DType::BF16, {F, nr});
            st.dflash_exec->materialize_ragged(dfc_r, rb_r, st_r, df_full_ptr, ws, exec, l_cu);
        }
    }

    // Helper: shared compact grammar mask + sampling + logprobs + D2H for Prefill/MixedPacked!
    auto sample_and_stage = [&](const Tensor& samp_h, const Tensor& srows_t, const Tensor& spos_t,
                                const Tensor& slive_t, std::int32_t B_out, std::int32_t B_eff,
                                const std::vector<std::size_t>& samp_work_indices) {
        auto* pin   = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
        auto* scfgs = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
        auto* gmask = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);
        bool any_pen = false, any_ms = false, any_lp = false;
        std::int32_t max_top_lp_k = 0;
        std::size_t compact_words = 0;

        for (std::int32_t bi = 0; bi < B_eff; ++bi) {
            if (bi < B_out) {
                const auto& w = cmd.work[samp_work_indices[static_cast<std::size_t>(bi)]];
                scfgs[bi]     = build_row_sampling(w, any_pen, any_ms, any_lp, max_top_lp_k, exec);
                if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                    (void)pack_compact_grammar_mask_row(scfgs[bi], w.grammar_mask, 1, gmask,
                                                        compact_words, w.grammar_mask_word_begin);
                    any_ms = true;
                }
            } else {
                scfgs[bi] = ops::SamplingConfig{};
            }
        }
        if (si.coupled && si.domain_any_lp) { any_lp = true; }
        if (si.coupled && si.domain_any_ms) { any_ms = true; }

        // G-02: Upload ONLY active SamplingConfigs + compact shard grammar words!
        const std::size_t sc_bytes =
            static_cast<std::size_t>(B_eff) * sizeof(ops::SamplingConfig);
        copy_bytes_async(st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                         st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                             st.meta_layout.sampling_cfgs_off, sc_bytes),
                         exec);
        if (compact_words > 0U) {
            const std::size_t gm_bytes = compact_words * sizeof(std::uint32_t);
            copy_bytes_async(
                st.fixed_meta_dev.span().subspan(st.meta_layout.grammar_masks_off, gm_bytes),
                st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                    st.meta_layout.grammar_masks_off, gm_bytes),
                exec);
        }

        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
            st.meta_layout.sampling_cfgs_off);
        Tensor sout_t = ws.alloc_tensor(DType::I32, {B_eff});
        const std::int32_t eff_top_lp_k = any_lp ? max_top_lp_k : 0;
        const auto lp = make_batched_logprob_outputs(B_eff, 1, any_lp, eff_top_lp_k);
        st.vocab_exec->sample_step(samp_h, st.weights.output_head.weight,
                                   (any_ms || any_lp) ? sc_dev : nullptr, spos_t, slive_t,
                                   Tensor{}, Tensor{}, !(any_ms || any_lp),
                                   ops::kSamplePurposePrefill, sout_t, Tensor{}, ws, exec,
                                   lp.enabled() ? &lp : nullptr);
        if (B_out > 0) {
            Tensor tcnt_t = any_pen ? Tensor(st.token_counts_dev.span(), DType::I32,
                                             {static_cast<std::int32_t>(st.weights.token_domain()),
                                              max_active_seqs})
                                    : Tensor{};
            Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
            ops::commit_row_tokens(sout_t, Tensor{}, srows_t, slive_t, ltok_t, tcnt_t, Tensor{},
                                   Tensor{}, exec);

            const auto sl = OutputStagingLayout::compute(B_out, 1, false, any_lp, eff_top_lp_k);
            slot_output_layout[cmd.flight_slot] = sl;
            copy_bytes_async(ctx.output_staging.subspan(sl.tok_off, sl.tok_bytes),
                             sout_t.const_memory_span().subspan(0, sl.tok_bytes), exec);
            if (sl.has_logprobs) {
                copy_bytes_async(ctx.output_staging.subspan(sl.slp_off, sl.slp_bytes),
                                 g_sampled_logprobs.const_memory_span().subspan(0, sl.slp_bytes),
                                 exec);
                if (sl.tid_bytes > 0U) {
                    copy_bytes_async(ctx.output_staging.subspan(sl.tid_off, sl.tid_bytes),
                                     g_top_token_ids.const_memory_span().subspan(0, sl.tid_bytes),
                                     exec);
                    copy_bytes_async(ctx.output_staging.subspan(sl.tlp_off, sl.tlp_bytes),
                                     g_top_logprobs.const_memory_span().subspan(0, sl.tlp_bytes),
                                     exec);
                }
            }
        }
    };

    // Sample tokens for rows with w.sample == true (Prefill final chunks + MixedPacked Decode rows)
    // P1-2: Single batched GPU gather_batch_rows replaces O(B) host copy_bytes_async loops!
    if (use_adp) {
        slot_had_output[cmd.flight_slot] = (B_samp_glob > 0);
        if (B_samp_glob <= 0) { slot_output_layout[cmd.flight_slot] = OutputStagingLayout{}; }
        if (B_samp_glob > 0 && adp_samp_slot > 0) {
            auto ssc        = ws.scope();
            Tensor samp_loc = ws.alloc_tensor(DType::BF16, {H, adp_samp_slot});
            if (B_samp > 0 && !adp_zero_local) {
                Tensor norm_3d(norm_h.memory_span(), DType::BF16, {H, 1, N});
                Tensor sloc_3d(samp_loc.memory_span(), DType::BF16, {H, 1, adp_samp_slot});
                Tensor scols_t = rdev(scols_off, DType::I32, {adp_samp_slot});
                ops::gather_batch_rows(norm_3d, scols_t, sloc_3d, exec);
            } else {
                zero_device_bytes_kernel_async(samp_loc.memory_span(), exec);
            }
            const std::int32_t total_adp_slots =
                adp_samp_slot * static_cast<std::int32_t>(rid.adp.size);
            Tensor samp_all = ws.alloc_tensor(DType::BF16, {H, total_adp_slots});
            group_all_gather(st.comm_bindings.adp_group, samp_loc, samp_all, exec);

            Tensor samp_h   = ws.alloc_tensor(DType::BF16, {H, B_samp_glob});
            Tensor sall_3d(samp_all.memory_span(), DType::BF16, {H, 1, total_adp_slots});
            Tensor sh_3d(samp_h.memory_span(), DType::BF16, {H, 1, B_samp_glob});
            Tensor sgcols_t = rdev(sgcols_off, DType::I32, {B_samp_glob});
            ops::gather_batch_rows(sall_3d, sgcols_t, sh_3d, exec);

            Tensor srows_t = rdev(srows_off, DType::I32, {B_samp_glob});
            Tensor spos_t  = rdev(spos_off, DType::I32, {B_samp_glob});
            Tensor slive_t = rdev(slive_off, DType::I32, {B_samp_glob});
            sample_and_stage(samp_h, srows_t, spos_t, slive_t, B_samp_glob, B_samp_glob,
                             global_samp_work_idx);
        }
        return StepSubmitStatus::Completed;
    }

    slot_had_output[cmd.flight_slot] = (B_samp > 0);
    if (B_samp <= 0) { slot_output_layout[cmd.flight_slot] = OutputStagingLayout{}; }
    if (B_samp_eff > 0) {
        auto ssc       = ws.scope();
        Tensor samp_h  = ws.alloc_tensor(DType::BF16, {H, B_samp_eff});
        Tensor srows_t = rdev(srows_off, DType::I32, {B_samp_eff});
        Tensor spos_t  = rdev(spos_off, DType::I32, {B_samp_eff});
        Tensor slive_t = rdev(slive_off, DType::I32, {B_samp_eff});
        if (B_samp > 0) {
            Tensor norm_3d(norm_h.memory_span(), DType::BF16, {H, 1, N});
            Tensor sh_3d(samp_h.memory_span(), DType::BF16, {H, 1, B_samp_eff});
            Tensor scols_t = rdev(scols_off, DType::I32, {B_samp_eff});
            ops::gather_batch_rows(norm_3d, scols_t, sh_3d, exec);
        } else {
            zero_device_bytes_kernel_async(samp_h.memory_span(), exec);
        }
        sample_and_stage(samp_h, srows_t, spos_t, slive_t, B_samp, B_samp_eff, h_sample_work_idx);
    }
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::qwen3_5
