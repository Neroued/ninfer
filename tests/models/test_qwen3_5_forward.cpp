#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "models/common/coupled_vocab.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/context_schema.h"
#include "models/qwen3_5/execution/dflash.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <filesystem>
#include <cstdlib>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::models::qwen3_5;

void copy_h2d(const void* src, MemorySpan dst, std::size_t bytes, ExecutionView exec) {
    copy_bytes(dst.subspan(0, bytes),
               ConstMemorySpan(static_cast<const std::byte*>(src), bytes, MemoryKind::Cpu), exec);
}

void copy_d2h(ConstMemorySpan src, void* dst, std::size_t bytes, ExecutionView exec) {
    copy_bytes(MemorySpan(static_cast<std::byte*>(dst), bytes, MemoryKind::Cpu),
               src.subspan(0, bytes), exec);
}

struct ForwardCheckResult {
    std::vector<TokenId> generated;
    std::string text;
    std::int32_t mtp_top1_full = -1;
    std::int32_t mtp_top1_prop = -1;
    std::int32_t dflash_first  = -1;
    std::int32_t dflash_accept = 0;
};

ForwardCheckResult run_model_forward_check(const std::string& path, KvQuantMode kv_mode,
                                           bool test_mtp, bool test_dflash) {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    artifact::Reader reader(path);
    const auto cfg = parse_config(reader);
    const auto res = load_embedded_resources(reader);
    text::Tokenizer tok({res.tokenizer_json, res.tokenizer_config_json});

    model::ParallelConfig pcfg{};
    const auto topo = model::build_topology(pcfg);
    const auto rid  = topo.rank(0);

    auto weights = load_weights(reader, cfg, topo, 0, 0, exec);
    REQUIRE(weights.owns_embedding);
    REQUIRE(weights.owns_lm_head);

    ContextBuildOptions copts{};
    copts.kv_quant      = kv_mode;
    copts.block_tokens  = 64;
    copts.enable_mtp    = test_mtp && cfg.mtp.present;
    copts.enable_dflash = test_dflash && cfg.dflash.present;
    const auto ctx_layout = build_context_layout(cfg, topo, 0, copts);

    // Optional local_resident MoE backend
    ParallelCommBindings comm{};
    std::vector<std::unique_ptr<comm::MoeBackend>> moe_pool;
    auto make_moe_for = [&](const MoeFfnWeights& mw) -> comm::MoeBackend* {
        const auto mspec = make_qwen35_moe_topology_spec(cfg, mw, rid, comm, /*max_tokens=*/128);
        auto plugin      = comm::MoeBackendRegistry::instance().select(mspec);
        REQUIRE(plugin != nullptr);
        auto ptr = plugin->create(mspec);
        ptr->prepare(mspec);
        auto* raw = ptr.get();
        moe_pool.push_back(std::move(ptr));
        return raw;
    };
    if (cfg.text.is_moe) {
        comm.layer_moe_backends.resize(weights.layers.size(), nullptr);
        std::vector<std::pair<std::array<int, 6>, comm::MoeBackend*>> cache;
        auto get_or_make = [&](const MoeFfnWeights& mw) -> comm::MoeBackend* {
            const std::array<int, 6> key{
                static_cast<int>(mw.device_experts.gate_up.format),
                static_cast<int>(mw.device_experts.gate_up.layout),
                static_cast<int>(mw.device_experts.down.format),
                static_cast<int>(mw.device_experts.down.layout),
                static_cast<int>(mw.shared_gate_up.weight.qtype),
                static_cast<int>(mw.shared_down.weight.qtype),
            };
            for (const auto& kv : cache) {
                if (kv.first == key) { return kv.second; }
            }
            auto* b = make_moe_for(mw);
            cache.push_back({key, b});
            return b;
        };
        for (std::size_t li = 0; li < weights.layers.size(); ++li) {
            comm.layer_moe_backends[li] = get_or_make(weights.layers[li].moe);
        }
        comm.moe_backend = comm.layer_moe_backends[0];
        if (copts.enable_mtp && weights.mtp.loaded) {
            comm.mtp_moe_backend = get_or_make(weights.mtp.moe);
        }
    }

    const std::int32_t max_tokens = 128;
    const std::int32_t max_batch  = 2;
    const std::int32_t H          = static_cast<std::int32_t>(cfg.text.hidden_size);

    Qwen35TextExecutor text_exec(cfg, ctx_layout, weights, topo, 0, comm, max_tokens, max_batch);
    std::unique_ptr<Qwen35MtpExecutor> mtp_exec;
    if (copts.enable_mtp) {
        mtp_exec = std::make_unique<Qwen35MtpExecutor>(cfg, ctx_layout, weights, topo, 0, comm,
                                                       max_tokens, max_batch);
    }
    std::unique_ptr<Qwen35DFlashExecutor> dflash_exec;
    if (copts.enable_dflash) {
        dflash_exec = std::make_unique<Qwen35DFlashExecutor>(cfg, ctx_layout, weights, topo, 0,
                                                             comm, max_tokens, max_batch);
    }

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size     = static_cast<std::int32_t>(cfg.text.vocab_size);
    vcfg.shard_begin    = weights.vocab_shard_begin;
    vcfg.shard_rows     = weights.vocab_shard_rows;
    vcfg.vtp_rank       = 0;
    vcfg.vtp_size       = 1;
    vcfg.hidden_size    = H;
    vcfg.max_batch      = max_batch;
    vcfg.max_width      = 8;
    vcfg.lm_head_qtype  = weights.output_head.weight.qtype;
    vcfg.lm_head_layout = weights.output_head.weight.layout;
    vcfg.policy         = weights.output_head.policy;
    common::CoupledVocabExecutor vocab_exec(vcfg);

    // Build small Zone-2 FixedAuxPool + WorkspaceArena + Zone-3 KV/State arena
    FixedAuxPoolSpec aux_spec{};
    aux_spec.schema            = ctx_layout.compiled;
    aux_spec.max_active_seqs   = 2;
    aux_spec.max_logical_pages = 16;
    const auto aux_plan        = plan_fixed_aux_pool(aux_spec);
    DeviceBuffer aux_dev(0, aux_plan.device_bytes);
    FixedAuxPool aux_pool(aux_plan, aux_dev.span());
    initialize_fixed_aux_page_tables(aux_pool, exec);

    std::size_t ws_bytes = text_exec.workspace_bytes(max_tokens, max_batch);
    if (mtp_exec) {
        ws_bytes = std::max(ws_bytes, mtp_exec->workspace_bytes(max_tokens, max_batch));
    }
    if (dflash_exec) {
        ws_bytes = std::max(ws_bytes, dflash_exec->workspace_bytes(max_tokens, max_batch));
    }
    ws_bytes = std::max(ws_bytes, common::CoupledVocabExecutor::workspace_bytes(vcfg));
    ws_bytes += std::size_t{64} << 20;
    DeviceBuffer ws_dev(0, ws_bytes);
    WorkspaceArena ws(ws_dev.span());

    // Allocate compact Zone-3 arena: 4 pages per track + 2 state images
    const std::size_t state_bytes = ctx_layout.compiled.device_state_bytes;
    std::size_t arena_cursor      = 0;
    auto alloc_arena = [&](std::size_t sz) -> std::size_t {
        arena_cursor = (arena_cursor + 255U) & ~std::size_t{255};
        const std::size_t off = arena_cursor;
        arena_cursor += sz;
        return off;
    };
    const std::size_t main_page_bytes =
        ctx_layout.compiled.paged_tracks[ctx_layout.main_kv_track_id].record_bytes;
    std::array<std::size_t, 4> main_page_offs{};
    for (auto& o : main_page_offs) { o = alloc_arena(main_page_bytes); }

    std::array<std::size_t, 4> mtp_page_offs{};
    if (copts.enable_mtp && ctx_layout.mtp_kv_track_id != UINT32_MAX) {
        const std::size_t pb =
            ctx_layout.compiled.paged_tracks[ctx_layout.mtp_kv_track_id].record_bytes;
        for (auto& o : mtp_page_offs) { o = alloc_arena(pb); }
    }
    std::array<std::size_t, 4> df_page_offs{};
    if (copts.enable_dflash && ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
        const std::size_t pb =
            ctx_layout.compiled.paged_tracks[ctx_layout.dflash_full_kv_track_id].record_bytes;
        for (auto& o : df_page_offs) { o = alloc_arena(pb); }
    }
    const std::size_t state0_off = alloc_arena(state_bytes);
    const std::size_t state1_off = alloc_arena(state_bytes);
    DeviceBuffer arena_dev(0, arena_cursor + 4096U);
    zero_device_bytes_kernel_async(arena_dev.span(), exec);

    // Populate page tables for row 0 (4 logical pages)
    auto write_pages = [&](std::uint32_t track_id, const std::array<std::size_t, 4>& offs) {
        std::array<std::uint32_t, 4> raw{};
        for (std::size_t i = 0; i < 4; ++i) {
            raw[i] = static_cast<std::uint32_t>(offs[i] >> 8U);
        }
        auto row_span = aux_pool.device_page_table_row(track_id, 0);
        copy_h2d(raw.data(), row_span, sizeof(raw), exec);
    };
    write_pages(ctx_layout.main_kv_track_id, main_page_offs);
    if (copts.enable_mtp && ctx_layout.mtp_kv_track_id != UINT32_MAX) {
        write_pages(ctx_layout.mtp_kv_track_id, mtp_page_offs);
    }
    if (copts.enable_dflash && ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
        write_pages(ctx_layout.dflash_full_kv_track_id, df_page_offs);
    }

    auto main_kv = ctx_layout.bind_paged_track(ctx_layout.main_kv_track_id, arena_dev.span(),
                                               aux_pool);

    // StateImageBatchView for B=1 (in-place state0_off)
    DeviceBuffer state_src_dev(0, sizeof(std::int64_t) * 2);
    DeviceBuffer state_dst_dev(0, sizeof(std::int64_t) * 2);
    const std::int64_t s_off_arr[2] = {static_cast<std::int64_t>(state0_off),
                                       static_cast<std::int64_t>(state1_off)};
    copy_h2d(s_off_arr, state_src_dev.span(), sizeof(s_off_arr), exec);
    copy_h2d(s_off_arr, state_dst_dev.span(), sizeof(s_off_arr), exec);
    ops::StateImageBatchView state_view{};
    state_view.arena_base  = arena_dev.span();
    state_view.src_offsets = Tensor(state_src_dev.span(), DType::I64, {1});
    state_view.dst_offsets = Tensor(state_dst_dev.span(), DType::I64, {1});
    state_view.image_bytes = state_bytes;
    state_view.num_seqs    = 1;

    // Tokenize prompt
    const std::string prompt =
        "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n";
    const auto prompt_ids = tok.encode(prompt);
    REQUIRE(!prompt_ids.empty());
    const std::int32_t N = static_cast<std::int32_t>(prompt_ids.size());

    // Upload prompt buffers
    DeviceBuffer tok_dev(0, sizeof(std::int32_t) * static_cast<std::size_t>(max_tokens));
    DeviceBuffer pos_dev(0, sizeof(std::int32_t) * static_cast<std::size_t>(max_tokens));
    DeviceBuffer cu_dev(0, sizeof(std::int32_t) * 4);
    DeviceBuffer row_dev(0, sizeof(std::int32_t) * 4);
    DeviceBuffer live_dev(0, sizeof(std::int32_t) * 4);
    DeviceBuffer out_tok_dev(0, sizeof(std::int32_t) * 16);

    std::vector<std::int32_t> host_pos(static_cast<std::size_t>(N));
    std::iota(host_pos.begin(), host_pos.end(), 0);
    const std::int32_t cu_arr[2]   = {0, N};
    const std::int32_t row_arr[1]  = {0};
    const std::int32_t live_arr[1] = {1};

    copy_h2d(prompt_ids.data(), tok_dev.span(), sizeof(std::int32_t) * static_cast<std::size_t>(N),
             exec);
    copy_h2d(host_pos.data(), pos_dev.span(), sizeof(std::int32_t) * static_cast<std::size_t>(N),
             exec);
    copy_h2d(cu_arr, cu_dev.span(), sizeof(cu_arr), exec);
    copy_h2d(row_arr, row_dev.span(), sizeof(row_arr), exec);
    copy_h2d(live_arr, live_dev.span(), sizeof(live_arr), exec);

    // Output buffers
    DeviceBuffer norm_h_dev(0, sizeof(std::uint16_t) * static_cast<std::size_t>(H) *
                            static_cast<std::size_t>(max_tokens));
    DeviceBuffer raw_h_dev(0, sizeof(std::uint16_t) * static_cast<std::size_t>(H) *
                           static_cast<std::size_t>(max_tokens));
    DeviceBuffer dflash_cap_dev;
    Tensor dflash_cap_t{};
    if (copts.enable_dflash) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
        dflash_cap_dev = DeviceBuffer(0, sizeof(std::uint16_t) * static_cast<std::size_t>(nt) *
                                      static_cast<std::size_t>(H) *
                                      static_cast<std::size_t>(max_tokens));
        dflash_cap_t   = Tensor(dflash_cap_dev.span(), DType::BF16, {nt * H, N});
    }

    // 1. Prefill (forward_ragged)
    ws.reset();
    RaggedTextStepInput rin{};
    rin.token_ids         = Tensor(tok_dev.span(), DType::I32, {N});
    rin.positions         = Tensor(pos_dev.span(), DType::I32, {N});
    rin.batch.cu_seqlens  = Tensor(cu_dev.span(), DType::I32, {2});
    rin.batch.table_rows  = Tensor(row_dev.span(), DType::I32, {1});
    rin.batch.positions   = rin.positions;
    rin.batch.num_seqs    = 1;
    rin.batch.total_tokens = N;
    rin.batch.max_seqlen  = N;
    rin.main_kv           = main_kv;
    rin.state             = state_view;
    rin.dflash_captures   = dflash_cap_t;

    Tensor norm_prefill(norm_h_dev.span(), DType::BF16, {H, N});
    Tensor raw_prefill(raw_h_dev.span(), DType::BF16, {H, N});
    text_exec.forward_ragged(rin, norm_prefill, &raw_prefill, ws, exec);

    // Sample first generated token from last column N-1
    const std::size_t last_col_off =
        static_cast<std::size_t>(N - 1) * static_cast<std::size_t>(H) * 2U;
    Tensor last_norm(norm_h_dev.span().subspan(last_col_off, static_cast<std::size_t>(H) * 2U), DType::BF16, {H, 1});
    Tensor out_tok1(out_tok_dev.span(), DType::I32, {1});
    ws.reset();
    vocab_exec.sample_step(last_norm, weights.output_head.weight, nullptr, Tensor{},
                           Tensor(live_dev.span(), DType::I32, {1}), Tensor{}, Tensor{},
                           /*use_fast_greedy_path=*/true, ops::kSamplePurposeDecode, out_tok1,
                           Tensor{}, ws, exec);
    TokenId cur_tok = -1;
    copy_d2h(out_tok_dev.span(), &cur_tok, sizeof(cur_tok), exec);

    ForwardCheckResult res_out{};
    res_out.generated.push_back(cur_tok);

    // 2. Test MTP on prompt history + step 0 proposal!
    if (copts.enable_mtp && mtp_exec) {
        auto mtp_kv = ctx_layout.bind_paged_track(ctx_layout.mtp_kv_track_id, arena_dev.span(),
                                                  aux_pool);
        // Shifted tokens: prompt_ids[1..N-1], cur_tok
        std::vector<std::int32_t> mtp_toks(static_cast<std::size_t>(N));
        for (std::int32_t i = 0; i + 1 < N; ++i) {
            mtp_toks[static_cast<std::size_t>(i)] = prompt_ids[static_cast<std::size_t>(i + 1)];
        }
        mtp_toks[static_cast<std::size_t>(N - 1)] = cur_tok;
        std::vector<std::int32_t> emb_en(static_cast<std::size_t>(N), 1);

        DeviceBuffer mtp_tok_dev(0, sizeof(std::int32_t) * static_cast<std::size_t>(N));
        DeviceBuffer mtp_en_dev(0, sizeof(std::int32_t) * static_cast<std::size_t>(N));
        copy_h2d(mtp_toks.data(), mtp_tok_dev.span(),
                 sizeof(std::int32_t) * static_cast<std::size_t>(N), exec);
        copy_h2d(emb_en.data(), mtp_en_dev.span(),
                 sizeof(std::int32_t) * static_cast<std::size_t>(N), exec);

        // First N-1 tokens populate mtp_kv history; then run 1-step batched for position N-1
        if (N > 1) {
            const std::int32_t hist_cu[2] = {0, N - 1};
            DeviceBuffer hcu_dev(0, sizeof(hist_cu));
            copy_h2d(hist_cu, hcu_dev.span(), sizeof(hist_cu), exec);
            ops::RaggedBatchView hist_batch{};
            hist_batch.cu_seqlens   = Tensor(hcu_dev.span(), DType::I32, {2});
            hist_batch.table_rows   = Tensor(row_dev.span(), DType::I32, {1});
            hist_batch.positions    = Tensor(pos_dev.span(), DType::I32, {N - 1});
            hist_batch.num_seqs     = 1;
            hist_batch.total_tokens = N - 1;
            hist_batch.max_seqlen   = N - 1;
            ws.reset();
            mtp_exec->forward_ragged_history(
                Tensor(mtp_tok_dev.span(), DType::I32, {N - 1}),
                Tensor(raw_h_dev.span(), DType::BF16, {H, N - 1}),
                Tensor(mtp_en_dev.span(), DType::I32, {N - 1}), hist_batch.positions, hist_batch,
                mtp_kv, ws, exec);
        }

        // Batched step at pos = N - 1 using raw_prefill[:, N-1] + cur_tok
        MtpStepInput min{};
        min.token_ids         = Tensor(mtp_tok_dev.span().subspan(static_cast<std::size_t>(N - 1) * 4U, 4U),
                                       DType::I32, {1, 1});
        min.conditioning      = Tensor(raw_h_dev.span().subspan(last_col_off, static_cast<std::size_t>(H) * 2U), DType::BF16, {H, 1});
        min.embedding_enabled = Tensor(mtp_en_dev.span().subspan(static_cast<std::size_t>(N - 1) * 4U, 4U),
                                       DType::I32, {1});
        min.positions         = Tensor(pos_dev.span().subspan(static_cast<std::size_t>(N - 1) * 4U, 4U),
                                       DType::I32, {1, 1});
        min.table_rows        = Tensor(row_dev.span(), DType::I32, {1});
        min.mtp_kv            = mtp_kv;

        DeviceBuffer mtp_norm_dev(0, sizeof(std::uint16_t) * static_cast<std::size_t>(H));
        Tensor mtp_norm(mtp_norm_dev.span(), DType::BF16, {H, 1});
        ws.reset();
        mtp_exec->forward_batched(min, mtp_norm, nullptr, ws, exec);

        ws.reset();
        mtp_exec->propose_top1(mtp_norm, vocab_exec, Tensor{},
                               Tensor(live_dev.span(), DType::I32, {1}),
                               /*use_indexed_proposal=*/false, out_tok1, ws, exec);
        copy_d2h(out_tok_dev.span(), &res_out.mtp_top1_full, sizeof(std::int32_t), exec);

        ws.reset();
        mtp_exec->propose_top1(mtp_norm, vocab_exec, Tensor{},
                               Tensor(live_dev.span(), DType::I32, {1}),
                               /*use_indexed_proposal=*/true, out_tok1, ws, exec);
        copy_d2h(out_tok_dev.span(), &res_out.mtp_top1_prop, sizeof(std::int32_t), exec);
    }

    // 3. Test DFlash1 / DFlash2 materialize + propose_block + verify!
    if (copts.enable_dflash && dflash_exec) {
        ops::PagedKvTrackView df_full_kv{};
        const ops::PagedKvTrackView* df_full_ptr = nullptr;
        if (ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
            df_full_kv = ctx_layout.bind_paged_track(ctx_layout.dflash_full_kv_track_id,
                                                     arena_dev.span(), aux_pool);
            df_full_ptr = &df_full_kv;
        }
        ws.reset();
        dflash_exec->materialize_ragged(dflash_cap_t, rin.batch, state_view, df_full_ptr, ws, exec);

        const std::int32_t W = 8;
        const std::int32_t g = W - 1;
        DeviceBuffer anc_dev(0, sizeof(std::int32_t));
        DeviceBuffer fr_dev(0, sizeof(std::int32_t));
        DeviceBuffer vc_dev(0, sizeof(std::int32_t));
        DeviceBuffer dr_dev(0, sizeof(std::int32_t) * static_cast<std::size_t>(g));
        copy_h2d(&cur_tok, anc_dev.span(), sizeof(cur_tok), exec);
        copy_h2d(&N, fr_dev.span(), sizeof(N), exec);
        copy_h2d(&W, vc_dev.span(), sizeof(W), exec);

        DFlashProposeInput din{};
        din.anchors       = Tensor(anc_dev.span(), DType::I32, {1});
        din.frontiers     = Tensor(fr_dev.span(), DType::I32, {1});
        din.valid_columns = Tensor(vc_dev.span(), DType::I32, {1});
        din.table_rows    = Tensor(row_dev.span(), DType::I32, {1});
        din.live_rows     = Tensor(live_dev.span(), DType::I32, {1});
        din.state         = state_view;
        if (df_full_ptr != nullptr) { din.full_kv = df_full_kv; }
        din.block_width          = W;
        din.use_indexed_proposal = true;
        DeviceBuffer scfg_dev(0, sizeof(ops::SamplingConfig));
        ops::SamplingConfig scfg_host{};
        scfg_host.temperature = 0.0F;
        scfg_host.top_k       = 1;
        copy_h2d(&scfg_host, scfg_dev.span(), sizeof(scfg_host), exec);
        din.sampling_configs = reinterpret_cast<const ops::SamplingConfig*>(scfg_dev.data());

        DFlashProposeOutputs dout{};
        dout.drafts = Tensor(dr_dev.span(), DType::I32, {g, 1});
        DeviceBuffer cids_dev, pq_dev, conf_dev;
        if (cfg.dflash.is_v2) {
            const std::int32_t K = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
            cids_dev = DeviceBuffer(0, sizeof(std::int32_t) * static_cast<std::size_t>(K * g));
            pq_dev   = DeviceBuffer(0, sizeof(float) * static_cast<std::size_t>(K * g));
            conf_dev = DeviceBuffer(0, sizeof(float) * static_cast<std::size_t>(g));
            dout.candidate_ids = Tensor(cids_dev.span(), DType::I32, {K, g, 1});
            dout.proposal_q    = Tensor(pq_dev.span(), DType::FP32, {K, g, 1});
            dout.confidence    = Tensor(conf_dev.span(), DType::FP32, {g, 1});
        }
        ws.reset();
        dflash_exec->propose_block(din, vocab_exec, dout, ws, exec);
        std::array<std::int32_t, 7> drafts_host{};
        copy_d2h(dr_dev.span(), drafts_host.data(), sizeof(drafts_host), exec);
        res_out.dflash_first = drafts_host[0];
        std::cout << "  [dflash " << (cfg.dflash.is_v2 ? "v2" : "v1") << "] drafts=(";
        for (int i = 0; i < 7; ++i) {
            std::cout << drafts_host[static_cast<std::size_t>(i)] << (i + 1 < 7 ? "," : "");
        }
        std::cout << ") text=\"" << tok.decode(std::span<const TokenId>(drafts_host.data(), 7))
                  << "\"\n";
    }

    // 4. Greedy Decode 15 more steps (forward_batched W=1)
    DeviceBuffer dec_tok_dev(0, sizeof(std::int32_t));
    DeviceBuffer dec_pos_dev(0, sizeof(std::int32_t));
    DeviceBuffer dec_norm_dev(0, sizeof(std::uint16_t) * static_cast<std::size_t>(H));

    for (std::int32_t step = 0; step < 15; ++step) {
        const std::int32_t pos_val = N + step;
        copy_h2d(&cur_tok, dec_tok_dev.span(), sizeof(cur_tok), exec);
        copy_h2d(&pos_val, dec_pos_dev.span(), sizeof(pos_val), exec);

        BatchedTextStepInput bin{};
        bin.token_ids  = Tensor(dec_tok_dev.span(), DType::I32, {1, 1});
        bin.positions  = Tensor(dec_pos_dev.span(), DType::I32, {1, 1});
        bin.table_rows = Tensor(row_dev.span(), DType::I32, {1});
        bin.main_kv    = main_kv;
        bin.state      = state_view;

        Tensor dec_norm(dec_norm_dev.span(), DType::BF16, {H, 1});
        ws.reset();
        text_exec.forward_batched(bin, dec_norm, ws, exec);

        ws.reset();
        vocab_exec.sample_step(dec_norm, weights.output_head.weight, nullptr, Tensor{},
                               Tensor(live_dev.span(), DType::I32, {1}), Tensor{}, Tensor{},
                               /*use_fast_greedy_path=*/true, ops::kSamplePurposeDecode, out_tok1,
                               Tensor{}, ws, exec);
        copy_d2h(out_tok_dev.span(), &cur_tok, sizeof(cur_tok), exec);
        res_out.generated.push_back(cur_tok);
    }

    res_out.text = tok.decode(res_out.generated);
    std::cout << "[forward] " << path << "\n"
              << "  ids[0..7]=(" << res_out.generated[0] << "," << res_out.generated[1] << ","
              << res_out.generated[2] << "," << res_out.generated[3] << ","
              << res_out.generated[4] << "," << res_out.generated[5] << ","
              << res_out.generated[6] << "," << res_out.generated[7] << ")\n"
              << "  text=\"" << res_out.text << "\"\n"
              << "  mtp_full=" << res_out.mtp_top1_full << " mtp_prop=" << res_out.mtp_top1_prop
              << " target_tok1=" << res_out.generated[1] << "\n";
    return res_out;
}


std::filesystem::path resolve_artifact(std::string_view filename) {
    if (const char* env_dir = std::getenv("NINFER_ARTIFACT_DIR");
        env_dir != nullptr && *env_dir != '\0') {
        return std::filesystem::path(env_dir) / filename;
    }
    const std::filesystem::path primary = std::filesystem::path("/home/neroued/ninfer/out") / filename;
    if (std::filesystem::exists(primary)) {
        return primary;
    }
    return std::filesystem::path("/home/neroued/models/Qwen3.5-NInfer") / filename;
}

} // namespace

TEST_CASE("Qwen3.6-27B (2-parent Q4/Q5 + INT8 KV + MTP) real greedy forward") {
    const auto r = run_model_forward_check(resolve_artifact("qwen3_6_27b.ninfer").string(),
                                           KvQuantMode::Int8G64, /*test_mtp=*/true,
                                           /*test_dflash=*/false);
    CHECK(r.text.find("Paris") != std::string::npos);
    CHECK(r.mtp_top1_full >= 0);
    CHECK(r.mtp_top1_prop >= 0);
}

TEST_CASE("Qwen3.8-27B-NVFP4 (FP8_ROW + NVFP4 + FP8 KV + MTP + DFlash2) real greedy forward") {
    const auto r = run_model_forward_check(resolve_artifact("qwen3_8_27b_nvfp4.ninfer").string(),
                                           KvQuantMode::Fp8G128, /*test_mtp=*/true,
                                           /*test_dflash=*/true);
    CHECK(r.text.find("Paris") != std::string::npos);
    CHECK(r.mtp_top1_full >= 0);
    CHECK(r.dflash_first >= 0);
}

TEST_CASE("Qwen3.6-35B-A3B (MoE 256E + GDN + INT8 KV + MTP + DFlash1) real greedy forward") {
    const auto r = run_model_forward_check(resolve_artifact("qwen3_6_35b_a3b.ninfer").string(),
                                           KvQuantMode::Int8G64, /*test_mtp=*/true,
                                           /*test_dflash=*/true);
    CHECK(r.text.find("Paris") != std::string::npos);
    CHECK(r.mtp_top1_full >= 0);
    CHECK(r.dflash_first >= 0);
}

TEST_CASE("Qwen3.6-27B-NVFP4 (NVFP4 GDN/MLP + BF16 Attn + INT8 KV + MTP) real greedy forward") {
    const auto r = run_model_forward_check(resolve_artifact("qwen3_6_27b_nvfp4.ninfer").string(),
                                           KvQuantMode::Int8G64, /*test_mtp=*/true,
                                           /*test_dflash=*/false);
    CHECK(r.text.find("Paris") != std::string::npos);
    CHECK(r.mtp_top1_full >= 0);
}

TEST_CASE("Qwen3.8-27B (2-parent Q4/Q5 + FP8 KV + MTP + DFlash2) real greedy forward") {
    const auto r = run_model_forward_check(resolve_artifact("qwen3_8_27b.ninfer").string(),
                                           KvQuantMode::Fp8G128, /*test_mtp=*/true,
                                           /*test_dflash=*/true);
    CHECK(r.text.find("Paris") != std::string::npos);
    CHECK(r.mtp_top1_full >= 0);
    CHECK(r.dflash_first >= 0);
}
