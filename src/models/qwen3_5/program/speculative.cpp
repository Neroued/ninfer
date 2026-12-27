#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace ninfer::models::qwen3_5 {

void Qwen35StepExecutor::run_spec_proposal_stage(const model::StepCommand& /*cmd*/,
                                                 const BatchedStepBinding& b, WorkspaceArena& ws,
                                                 const ExecutionView& exec) {
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t K = W - 1;

    // MTP offload uses host-synced LocalOffloadMoeBackend so its 1-layer proposal runs eager;
    // resident MTP and dense DFlash capture cleanly into SpecProposal Graph.
    const bool cap_prop =
        b.use_graph && !(st.offload_moe && st.config.speculative == model::SpeculativeKind::Mtp);

    const bool mtp_zero =
        st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr;
    const bool dflash_vtp =
        st.config.speculative == model::SpeculativeKind::DFlash && st.dflash_exec != nullptr &&
        vtp_replicas > 1U;
    if (b.is_zero_src && (!st.weights.owns_lm_head || K <= 0 || (!mtp_zero && !dflash_vtp))) {
        return;
    }

    const common::DecodeGraphKey prop_key{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecProposal,
        -1,
        b.is_zero_src,
    };

    auto prop_fn = [&]() {
        auto phase_scope = ws.scope();
        if (b.is_zero_src) {
            if (dflash_vtp) {
                st.dflash_exec->propose_zero_source(B, W, st.config.proposal_head, ws, exec);
                return;
            }
            Tensor z_norm{};
            Tensor z_out{};
            if (vtp_replicas > 1U) {
                z_norm = ws.alloc_tensor(DType::BF16, {H, B});
                z_out  = ws.alloc_tensor(DType::I32, {B});
                zero_device_bytes_kernel_async(z_norm.memory_span(), exec);
            }
            for (std::int32_t d = 0; d < K; ++d) {
                MtpStepInput min{};
                min.slot_tokens        = B;
                min.moe_regime         = b.moe_regime;
                min.graph_capture_mode = cap_prop;
                min.zero_source        = true;
                Tensor dn{};
                st.mtp_exec->forward_batched(min, dn, nullptr, ws, exec);
                if (vtp_replicas > 1U) {
                    st.mtp_exec->propose_top1(z_norm, (*st.vocab_exec), b.d_pos, b.d_live,
                                              st.config.proposal_head, z_out, ws, exec);
                }
            }
            return;
        }

        Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
        ops::resolve_prev_tokens(b.d_host_tok, b.ltok_t, b.d_rows, b.d_gpuprev, anc_b, exec);

        if (!st.weights.owns_lm_head) { return; }

        Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});

        if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr) {
            Tensor cond_a(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
            Tensor raw_a(g_mtp_raw_a.memory_span(), DType::BF16, {H, B});
            Tensor raw_b(g_mtp_raw_b.memory_span(), DType::BF16, {H, B});
            Tensor mnorm(g_mtp_norm.memory_span(), DType::BF16, {H, B});
            Tensor step_tok(g_draft_step.memory_span(), DType::I32, {B});
            Tensor pos_step(g_mtp_pos_cur.memory_span(), DType::I32, {B});
            Tensor rpos_step(g_mtp_rpos_cur.memory_span(), DType::I32, {B});

            ops::gather_state_field(
                b.state_view, st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0,
                b.d_live, cond_a, exec);

            for (std::int32_t d = 0; d < K; ++d) {
                MtpStepInput min{};
                min.token_ids         = (d == 0) ? anc_b.view({1, B}) : step_tok.view({1, B});
                min.conditioning      = (d == 0) ? cond_a : ((d % 2 == 1) ? raw_a : raw_b);
                min.embedding_enabled = b.d_emben;
                if (d == 0) {
                    min.positions      = b.d_ppos.view({1, B});
                    min.rope_positions = b.d_prpos.view({1, B});
                } else if (d == 1) {
                    min.positions      = b.d_pos.view({1, B});
                    min.rope_positions = b.d_rpos.view({1, B});
                } else {
                    min.positions      = pos_step.view({1, B});
                    min.rope_positions = rpos_step.view({1, B});
                }
                min.valid_columns = meta_tensor(
                    st.meta_layout.draft_valid_off + d * B * sizeof(std::int32_t), DType::I32, {B});
                min.table_rows         = b.d_rows;
                min.mtp_kv             = b.mtp_kv;
                min.moe_regime         = b.moe_regime;
                min.graph_capture_mode = cap_prop;
                min.zero_source        = false;

                Tensor& next_raw = (d % 2 == 0) ? raw_a : raw_b;
                st.mtp_exec->forward_batched(min, mnorm, &next_raw, ws, exec);
                st.mtp_exec->propose_top1(mnorm, (*st.vocab_exec), min.positions.view({B}),
                                          min.valid_columns, st.config.proposal_head, step_tok, ws,
                                          exec);

                copy_rows_async(
                    drafts_kb.memory_span().subspan(static_cast<std::size_t>(d) * 4U,
                                                    drafts_kb.bytes() -
                                                        static_cast<std::size_t>(d) * 4U),
                    static_cast<std::size_t>(K) * 4U, step_tok.const_memory_span(), 4U, 4U,
                    static_cast<std::size_t>(B), exec);
                if (d == 1 && K > 2) {
                    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
                    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                    Tensor v_rpos(g_verify_rpos.memory_span(), DType::I32, {W, B});
                    ops::prepare_verify_inputs(anc_b, drafts_kb, b.d_rpos, b.d_ext, v_ids, v_rpos,
                                               exec);
                    ops::prepare_verify_inputs(anc_b, drafts_kb, b.d_pos, b.d_ext, v_ids, v_pos,
                                               exec);
                    copy_rows_async(pos_step.memory_span(), 4U,
                                    v_pos.const_memory_span().subspan(4U, v_pos.bytes() - 4U),
                                    static_cast<std::size_t>(W) * 4U, 4U,
                                    static_cast<std::size_t>(B), exec);
                    copy_rows_async(rpos_step.memory_span(), 4U,
                                    v_rpos.const_memory_span().subspan(4U, v_rpos.bytes() - 4U),
                                    static_cast<std::size_t>(W) * 4U, 4U,
                                    static_cast<std::size_t>(B), exec);
                } else if (d >= 2 && d + 1 < K) {
                    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                    Tensor v_rpos(g_verify_rpos.memory_span(), DType::I32, {W, B});
                    const std::size_t col_off = static_cast<std::size_t>(d) * 4U;
                    copy_rows_async(
                        pos_step.memory_span(), 4U,
                        v_pos.const_memory_span().subspan(col_off, v_pos.bytes() - col_off),
                        static_cast<std::size_t>(W) * 4U, 4U, static_cast<std::size_t>(B), exec);
                    copy_rows_async(
                        rpos_step.memory_span(), 4U,
                        v_rpos.const_memory_span().subspan(col_off, v_rpos.bytes() - col_off),
                        static_cast<std::size_t>(W) * 4U, 4U, static_cast<std::size_t>(B), exec);
                }
            }
        } else if (st.config.speculative == model::SpeculativeKind::DFlash &&
                   st.dflash_exec != nullptr) {
            DFlashProposeInput din{};
            din.anchors       = anc_b;
            din.frontiers     = b.d_pos;
            din.valid_columns = b.d_vcol;
            din.table_rows    = b.d_rows;
            din.live_rows     = b.d_live;
            din.state         = b.state_view;
            if (b.df_full_kv) { din.full_kv = *b.df_full_kv; }
            din.block_width      = W;
            din.proposal_head    = st.config.proposal_head;
            din.sampling_configs = b.d_scfg;

            DFlashProposeOutputs dout{};
            dout.drafts = drafts_kb;
            if (st.model_cfg.dflash.is_v2) {
                const std::int32_t topk =
                    static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
                dout.candidate_ids = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, B});
                dout.proposal_q    = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, B});
                dout.confidence    = Tensor(g_df2_conf.memory_span(), DType::FP32, {K, B});
            }
            st.dflash_exec->propose_block(din, (*st.vocab_exec), dout, ws, exec);
        }
    };

    if (cap_prop) {
        (void)st.graph_suite.run_phase(prop_key, exec, prop_fn);
    } else {
        prop_fn();
    }
}

void Qwen35StepExecutor::run_spec_target_stage(const model::StepCommand& cmd,
                                               const BatchedStepBinding& b, WorkspaceArena& ws,
                                               const ExecutionView& exec) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t T = b.T;
    const std::int32_t K = W - 1;
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    Tensor pp_in_wb  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {H, T}) : Tensor{};
    Tensor pp_out_wb = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {H, T}) : Tensor{};
    Tensor relay_wb =
        (has_pp && st.dflash_relay.needs_relay_buffer() && g_dflash_relay.data != nullptr)
            ? Tensor(g_dflash_relay.memory_span(), DType::BF16,
                     {H, T, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)})
            : Tensor{};

    if (has_pp && !st.stage_rt->is_first_stage()) {
        if (st.dflash_relay.receives_from_prev()) {
            const std::array<MemorySpan, 2> fields{
                pp_in_wb.memory_span(),
                relay_wb.memory_span().subspan(
                    0U, st.dflash_relay.incoming_bytes(static_cast<std::size_t>(T))),
            };
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        } else {
            st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_wb, p_exec, exec);
        }
    }

    Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor v_rpos(g_verify_rpos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor raw_wb(g_raw_h.memory_span(), DType::BF16, {H, T});
    Tensor dfc_wb{};
    if (st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, T});
    }

    ops::LinearReplayRecordView replay_view{};
    const ops::LinearReplayRecordView* replay_ptr = nullptr;
    if (st.replay_layout.total_bytes > 0U &&
        st.replay_backing.size() >= st.replay_layout.total_bytes) {
        replay_view = ops::bind_linear_replay_records(st.replay_backing.span(),
                                                      st.replay_layout.with_width(W));
        replay_ptr  = &replay_view;
    }

    const common::DecodeGraphKey target_key{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy, // Shared across all sampling modes & grammar!
        common::GraphPhaseKind::SpecTarget,
        -1,
        b.is_zero_src,
    };

    if (b.is_zero_src) {
        const bool cap_z = b.use_graph && !st.offload_moe;
        auto z_target_fn = [&]() {
            auto phase_scope = ws.scope();
            BatchedTextStepInput bin{};
            bin.slot_tokens        = b.collective_slot_tokens > 0 ? b.collective_slot_tokens : T;
            bin.moe_regime         = b.moe_regime;
            bin.microbatch_id      = cmd.microbatch_id;
            bin.graph_capture_mode = cap_z;
            bin.zero_source        = true;
            Tensor dummy_n{};
            st.text_exec->forward_batched(bin, dummy_n, ws, exec);
        };
        if (cap_z) {
            (void)st.graph_suite.run_phase(target_key, exec, z_target_fn);
        } else {
            z_target_fn();
        }
        return;
    }

    auto make_bin = [&](bool cap_mode) {
        BatchedTextStepInput bin{};
        bin.token_ids           = v_ids;
        bin.positions           = v_pos;
        bin.rope_positions      = v_rpos;
        bin.valid_columns       = b.d_vcol;
        bin.table_rows          = b.d_rows;
        bin.main_kv             = b.main_kv;
        bin.state               = b.state_view;
        bin.replay_records      = replay_ptr;
        bin.dflash_captures     = dfc_wb;
        bin.dflash_relay_buf    = relay_wb;
        bin.external_hidden_in  = pp_in_wb;
        bin.external_hidden_out = pp_out_wb;
        bin.external_pp_io      = has_pp;
        bin.residual_out        = (st.mtp_exec != nullptr || st.offload_moe) ? raw_wb : Tensor{};
        bin.slot_tokens         = b.collective_slot_tokens > 0 ? b.collective_slot_tokens : T;
        bin.moe_regime          = b.moe_regime;
        bin.microbatch_id       = cmd.microbatch_id;
        bin.graph_capture_mode  = cap_mode;
        bin.zero_source         = false;
        return bin;
    };

    if (b.use_graph && st.offload_moe) {
        ops::prepare_verify_inputs(anc_b, drafts_kb, b.d_rpos, b.d_ext, v_ids, v_rpos, exec);
        ops::prepare_verify_inputs(anc_b, drafts_kb, b.d_pos, b.d_ext, v_ids, v_pos, exec);
        auto bin = make_bin(false);
        st.text_exec->forward_batched_offload_segmented(bin, norm_wb, st.graph_suite, target_key,
                                                        offload_stages, ws, exec);
    } else {
        auto target_fn = [&]() {
            auto phase_scope = ws.scope();
            ops::prepare_verify_inputs(anc_b, drafts_kb, b.d_rpos, b.d_ext, v_ids, v_rpos, exec);
            ops::prepare_verify_inputs(anc_b, drafts_kb, b.d_pos, b.d_ext, v_ids, v_pos, exec);
            auto bin = make_bin(b.use_graph);
            st.text_exec->forward_batched(bin, norm_wb, ws, exec);
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(target_key, exec, target_fn);
        } else {
            target_fn();
        }
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        if (st.dflash_relay.sends_to_next()) {
            const std::array<ConstMemorySpan, 2> fields{
                pp_out_wb.const_memory_span(),
                relay_wb.const_memory_span().subspan(
                    0U, st.dflash_relay.outgoing_bytes(static_cast<std::size_t>(T))),
            };
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        } else {
            st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_wb, exec, p_exec);
        }
    }
}

std::span<const model::SpecCaptureTarget>
Qwen35StepExecutor::bind_capture_targets(const model::StepCommand& cmd) {
    if (cmd.spec_capture_targets.empty()) { return {}; }
    if (cmd.spec_capture_targets.size() > st.config.max_batch_size) {
        throw std::invalid_argument("Qwen35: too many speculative checkpoints");
    }
    static_assert(std::is_trivially_copyable_v<model::SpecCaptureTarget>);
    const auto bytes = std::span(cmd.spec_capture_targets).size_bytes();
    auto pin =
        st.slot_meta_pinned[cmd.flight_slot].span().subspan(st.meta_layout.total_bytes, bytes);
    auto* rows = static_cast<model::SpecCaptureTarget*>(
        std::memcpy(pin.data, cmd.spec_capture_targets.data(), bytes));
    return {rows, cmd.spec_capture_targets.size()};
}

// Captures run outside the decision graph, before the live fold can overwrite its source.
// The engine publishes a slot only if the accepted prefix actually reaches that boundary.
void Qwen35StepExecutor::capture_speculative_checkpoints(const BatchedStepBinding& b,
                                                         const ops::LinearReplayRecordView* replay,
                                                         const Tensor& raw, const Tensor& features,
                                                         const Tensor& positions,
                                                         WorkspaceArena& ws,
                                                         const ExecutionView& exec) {
    using Target = model::SpecCaptureTarget;
    static_assert(std::is_standard_layout_v<Target>);
    const auto arena = b.state_view.arena_base;
    const bool swa   = st.weights.owns_lm_head && st.dflash_exec &&
                     st.ctx_layout.dflash_swa_k_field_idx != UINT32_MAX;
    auto scope = ws.scope();
    MemorySpan targets{};
    if (swa) {
        targets = ws.alloc_bytes(b.spec_capture_targets.size_bytes());
        copy_bytes_async(targets,
                         {reinterpret_cast<const std::byte*>(b.spec_capture_targets.data()),
                          targets.bytes, MemoryKind::HostPinned},
                         exec);
    }
    for (std::size_t i = 0; i < b.spec_capture_targets.size(); ++i) {
        const auto& sc = b.spec_capture_targets[i];
        if (sc.work_index >= static_cast<std::uint32_t>(b.B_act) || !sc.cap_cols ||
            sc.cap_cols >= static_cast<std::uint32_t>(b.W)) {
            throw std::invalid_argument("Qwen35: invalid speculative checkpoint");
        }
        const auto slot = static_cast<std::int32_t>(sc.work_index);
        if (swa) {
            const auto offset = i * sizeof(Target);
            const auto field  = [&](std::size_t member, DType type) {
                return Tensor(targets.subspan(offset + member, dtype_size(type)), type, {1});
            };
            auto one        = b.state_view;
            one.num_seqs    = 1;
            one.src_offsets = field(offsetof(Target, src_state_offset), DType::I64);
            one.dst_offsets = field(offsetof(Target, dst_state_offset), DType::I64);
            if (sc.src_state_offset == context::kInvalidByteOffset) {
                for (auto idx :
                     {st.ctx_layout.dflash_swa_k_field_idx, st.ctx_layout.dflash_swa_v_field_idx}) {
                    const auto f = st.ctx_layout.state_field(idx);
                    zero_device_bytes_kernel_async(
                        arena.subspan(sc.dst_state_offset + f.offset_bytes,
                                      f.layers * f.layer_stride_bytes),
                        exec);
                }
            }
            st.dflash_exec->materialize_prefix(
                features.slice(1, slot * b.W, b.W), positions.slice(1, slot, 1),
                field(offsetof(Target, cap_cols), DType::I32), b.d_rows.slice(0, slot, 1), 0,
                static_cast<std::uint32_t>(b.W), one, nullptr, ws, exec);
        }
        if (replay) {
            const ops::LinearReplayFoldRow fold{
                .source_offset      = static_cast<std::int64_t>(sc.src_state_offset),
                .destination_offset = static_cast<std::int64_t>(sc.dst_state_offset),
                .commit_columns     = static_cast<std::int32_t>(sc.cap_cols),
            };
            st.text_exec->fold_speculative_state_rows(*replay, arena, {&fold, 1}, exec, slot);
        }
        if (st.weights.owns_lm_head && st.mtp_exec) {
            const auto continuation =
                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx);
            const auto bytes = static_cast<std::size_t>(b.H) * sizeof(std::uint16_t);
            const auto col   = static_cast<std::size_t>(slot) * b.W + sc.cap_cols - 1U;
            copy_bytes_async(arena.subspan(sc.dst_state_offset + continuation.offset_bytes, bytes),
                             raw.const_memory_span().subspan(col * bytes, bytes), exec);
        }
    }
}

void Qwen35StepExecutor::run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                                 const ExecutionView& exec,
                                                 bool capture_verify_head_only) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t T = b.T;
    const std::int32_t K = W - 1;
    const bool fast_g    = (b.spath == common::SamplingPathKind::FastGreedy);

    const bool use_dec_graph =
        b.use_graph && b.config_scope == common::SamplingConfigScope::Portable;

    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor v_rpos(g_verify_rpos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor raw_wb(g_raw_h.memory_span(), DType::BF16, {H, T});
    Tensor lic_tok(g_licensed_tokens.memory_span(), DType::I32, {W, B});
    Tensor lic_cnt(g_licensed_counts.memory_span(), DType::I32, {B});

    if (b.is_zero_src) {
        const bool z_has_vtp = (st.weights.owns_lm_head && vtp_replicas > 1U);
        const bool z_has_mtp = (st.config.speculative == model::SpeculativeKind::Mtp &&
                                st.mtp_exec != nullptr && st.weights.owns_lm_head);
        if (!z_has_vtp && !z_has_mtp) { return; }
        const bool cap_z_dec = use_dec_graph && !(z_has_mtp && st.offload_moe);
        const common::DecodeGraphKey z_dec_key{
            static_cast<std::uint32_t>(B),
            static_cast<std::uint32_t>(W),
            z_has_vtp ? b.spath : common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SpecDecision,
            -1,
            true,
        };
        auto z_dec_fn = [&]() {
            auto phase_scope = ws.scope();
            if (z_has_vtp) {
                Tensor z_wb = ws.alloc_tensor(DType::BF16, {H, T});
                zero_device_bytes_kernel_async(z_wb.memory_span(), exec);
                const auto lp = make_batched_logprob_outputs(B, W, b.any_lp);
                st.vocab_exec->verify_and_accept(z_wb, st.weights.output_head.weight, b.d_scfg,
                                                 drafts_kb, b.d_ext, b.d_pos, b.d_vcol, b.d_live,
                                                 lic_tok, lic_cnt, ws, exec, nullptr, nullptr,
                                                 fast_g, lp.enabled() ? &lp : nullptr,
                                                 b.config_scope);
            }
            if (z_has_mtp) {
                MtpStepInput ain{};
                ain.slot_tokens        = K * B;
                ain.moe_regime         = b.moe_regime;
                ain.graph_capture_mode = cap_z_dec;
                ain.zero_source        = true;
                ain.kv_only            = true;
                Tensor dn{};
                st.mtp_exec->forward_batched(ain, dn, nullptr, ws, exec);
            }
        };
        if (cap_z_dec) {
            (void)st.graph_suite.run_phase(z_dec_key, exec, z_dec_fn);
        } else {
            z_dec_fn();
        }
        return;
    }

    Tensor dfc_wb{};
    if (st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, T});
    }
    Tensor df2_cids_v{};
    Tensor df2_pq_v{};
    if (st.config.speculative == model::SpeculativeKind::DFlash && st.dflash_exec != nullptr &&
        st.model_cfg.dflash.is_v2 && g_df2_cids.data != nullptr) {
        const std::int32_t topk = static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
        df2_cids_v              = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, B});
        df2_pq_v                = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, B});
    }

    ops::LinearReplayRecordView replay_view{};
    const ops::LinearReplayRecordView* replay_ptr = nullptr;
    if (st.replay_layout.total_bytes > 0U &&
        st.replay_backing.size() >= st.replay_layout.total_bytes) {
        replay_view = ops::bind_linear_replay_records(st.replay_backing.span(),
                                                      st.replay_layout.with_width(W));
        replay_ptr  = &replay_view;
    }

    auto run_verify_head = [&]() {
        if (!st.weights.owns_lm_head) { return; }
        const auto lp = make_batched_logprob_outputs(B, W, b.any_lp);
        st.vocab_exec->verify_and_accept(
            norm_wb, st.weights.output_head.weight, b.d_scfg, drafts_kb, b.d_ext, b.d_pos, b.d_vcol,
            b.d_live, lic_tok, lic_cnt, ws, exec,
            (df2_cids_v.data != nullptr) ? &df2_cids_v : nullptr,
            (df2_pq_v.data != nullptr) ? &df2_pq_v : nullptr, fast_g,
            lp.enabled() ? &lp : nullptr, b.config_scope);
    };

    auto run_fold_and_commit = [&]() {
        if (replay_ptr != nullptr) {
            st.text_exec->fold_speculative_state(*replay_ptr, b.state_view, lic_cnt, exec);
        }
        if (!st.weights.owns_lm_head) { return; }
        Tensor commit_col(g_commit_col.memory_span(), DType::I32, {B});
        Tensor accept_cnt(g_accept_cnt.memory_span(), DType::I32, {B});
        Tensor ltok_mut = b.ltok_t;
        const Tensor fold_counts =
            rid.pp.size > 1U
                ? Tensor(st.token_counts_dev.span(), DType::I32,
                         {static_cast<std::int32_t>(st.weights.token_domain()), max_active_seqs})
                : b.tcnt_t;
        ops::commit_row_tokens(lic_tok, lic_cnt, b.d_rows, b.d_live, ltok_mut, fold_counts,
                               commit_col, accept_cnt, exec, rid.pp.size > 1U ? b.d_scfg : nullptr);
        if (st.mtp_exec != nullptr) {
            ops::scatter_state_batch_columns(
                raw_wb.view({H, W, B}), commit_col, b.state_view,
                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, exec);
        }
        if (st.dflash_exec != nullptr && dfc_wb.data != nullptr) {
            st.dflash_exec->materialize_prefix(dfc_wb, v_pos, lic_cnt, b.d_rows, 0,
                                               static_cast<std::uint32_t>(W), b.state_view,
                                               b.df_full_kv ? &*b.df_full_kv : nullptr, ws, exec);
        }
    };

    auto run_mtp_align = [&](bool cap_mode) {
        if (!st.weights.owns_lm_head || st.mtp_exec == nullptr) { return; }
        auto align_scope = ws.scope();
        Tensor accept_cnt(g_accept_cnt.memory_span(), DType::I32, {B});
        Tensor align_cond             = ws.alloc_tensor(DType::BF16, {H, K * B});
        Tensor align_pos              = ws.alloc_tensor(DType::I32, {K, B});
        Tensor align_rpos             = ws.alloc_tensor(DType::I32, {K, B});
        const std::size_t k_col_bytes = static_cast<std::size_t>(K) * static_cast<std::size_t>(H) * 2U;
        const std::size_t w_col_bytes = static_cast<std::size_t>(W) * static_cast<std::size_t>(H) * 2U;
        copy_rows_async(align_cond.memory_span(), k_col_bytes, raw_wb.const_memory_span(),
                        w_col_bytes, k_col_bytes, static_cast<std::size_t>(B), exec);
        copy_rows_async(align_pos.memory_span(), static_cast<std::size_t>(K) * 4U,
                        v_pos.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                        static_cast<std::size_t>(K) * 4U, static_cast<std::size_t>(B), exec);
        copy_rows_async(align_rpos.memory_span(), static_cast<std::size_t>(K) * 4U,
                        v_rpos.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                        static_cast<std::size_t>(K) * 4U, static_cast<std::size_t>(B), exec);

        Tensor emb_en_kb = meta_tensor(st.meta_layout.emb_enabled_off, DType::I32, {K * B});
        MtpStepInput ain{};
        ain.token_ids          = drafts_kb;
        ain.conditioning       = align_cond;
        ain.embedding_enabled  = emb_en_kb;
        ain.positions          = align_pos;
        ain.rope_positions     = align_rpos;
        ain.valid_columns      = accept_cnt;
        ain.table_rows         = b.d_rows;
        ain.mtp_kv             = b.mtp_kv;
        ain.moe_regime         = b.moe_regime;
        ain.graph_capture_mode = cap_mode;
        ain.zero_source        = false;
        ain.kv_only            = true;
        Tensor dummy_norm{};
        st.mtp_exec->forward_batched(ain, dummy_norm, nullptr, ws, exec);
    };

    if (!capture_verify_head_only && !b.spec_capture_targets.empty()) {
        capture_speculative_checkpoints(b, replay_ptr, raw_wb, dfc_wb, v_pos, ws, exec);
    }

    const bool mtp_offload = (st.offload_moe && st.mtp_exec != nullptr);

    if (rid.pp.size == 1U) {
        if (use_dec_graph && !mtp_offload) {
            const common::DecodeGraphKey dec_key{
                static_cast<std::uint32_t>(B),
                static_cast<std::uint32_t>(W),
                b.spath,
                common::GraphPhaseKind::SpecDecision,
                -1,
            };
            (void)st.graph_suite.run_phase(dec_key, exec, [&]() {
                run_verify_head();
                run_fold_and_commit();
                run_mtp_align(true);
            });
        } else if (use_dec_graph && mtp_offload) {
            const common::DecodeGraphKey dec_key{
                static_cast<std::uint32_t>(B),
                static_cast<std::uint32_t>(W),
                b.spath,
                common::GraphPhaseKind::SpecDecision,
                0,
            };
            (void)st.graph_suite.run_phase(dec_key, exec, [&]() {
                run_verify_head();
                run_fold_and_commit();
            });
            run_mtp_align(false);
        } else {
            run_verify_head();
            run_fold_and_commit();
            run_mtp_align(false);
        }

        return;
    }

    // PP > 1: Split VerifyHead (Stage P-1) -> outside-Graph backward broadcast(lic_cnt) -> FoldCommit (All stages)!
    if (st.weights.owns_lm_head) {
        if (use_dec_graph) {
            const common::DecodeGraphKey vh_key{
                static_cast<std::uint32_t>(B),
                static_cast<std::uint32_t>(W),
                b.spath,
                common::GraphPhaseKind::SpecDecision,
                0,
            };
            (void)st.graph_suite.run_phase(vh_key, exec, run_verify_head);
        } else {
            run_verify_head();
        }
    }
    if (capture_verify_head_only) { return; }

    pp_ctrl_broadcast_backward(lic_cnt, exec);

    if (use_dec_graph && !mtp_offload) {
        const common::DecodeGraphKey fc_key{
            static_cast<std::uint32_t>(B),
            static_cast<std::uint32_t>(W),
            common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SpecDecision,
            1,
        };
        (void)st.graph_suite.run_phase(fc_key, exec, [&]() {
            run_fold_and_commit();
            run_mtp_align(true);
        });
    } else if (use_dec_graph && mtp_offload) {
        const common::DecodeGraphKey fc_key{
            static_cast<std::uint32_t>(B),
            static_cast<std::uint32_t>(W),
            common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SpecDecision,
            1,
        };
        (void)st.graph_suite.run_phase(fc_key, exec, run_fold_and_commit);
        run_mtp_align(false);
    } else {
        run_fold_and_commit();
        run_mtp_align(false);
    }
}

} // namespace ninfer::models::qwen3_5
