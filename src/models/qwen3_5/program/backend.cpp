#include "models/qwen3_5/program/backend.h"

#include "models/common/coupled_vocab.h"
#include "models/common/decode_graph_suite.h"
#include "models/common/qwen/vision/encoder.h"
#include "models/common/qwen/vision/preprocessor.h"
#include "models/common/stage_program.h"
#include "models/qwen3_5/execution/dflash.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/text.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {

constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

constexpr std::uint32_t kMaxFlightSlots   = 4;
constexpr std::int32_t kMaxGraphWidth     = 8;

struct VisionEncodedCacheEntry {
    qwen::vision::PreparedVisionItem item;
    std::vector<std::int32_t> mrope_positions; // Axis-major [3, seq_len] (attached to first handle)
    std::uint32_t seq_len = 0;
    DeviceBuffer gpu_features;                 // Lazy encoded [H, feature_count] BF16
    bool encoded = false;
};

class VisionItemStore {
public:
    std::uint64_t insert(VisionEncodedCacheEntry entry) {
        std::lock_guard lk(mu_);
        const std::uint64_t h = next_handle_++;
        entries_.emplace(h, std::move(entry));
        return h;
    }

    VisionEncodedCacheEntry* find(std::uint64_t handle) {
        std::lock_guard lk(mu_);
        auto it = entries_.find(handle);
        return it == entries_.end() ? nullptr : &it->second;
    }

    void associate_sequence(context::SequenceId seq_id, std::uint64_t handle) {
        std::lock_guard lk(mu_);
        seq_handles_[seq_id].push_back(handle);
    }

    void release_sequence(context::SequenceId seq_id) {
        std::lock_guard lk(mu_);
        auto it = seq_handles_.find(seq_id);
        if (it == seq_handles_.end()) { return; }
        for (auto h : it->second) { entries_.erase(h); }
        seq_handles_.erase(it);
    }

private:
    std::mutex mu_;
    std::uint64_t next_handle_ = 1;
    std::unordered_map<std::uint64_t, VisionEncodedCacheEntry> entries_;
    std::unordered_map<context::SequenceId, std::vector<std::uint64_t>> seq_handles_;
};

// Fixed-size staging packet layout for Decode & SpecVerify steps (copied async H2D before Graph).
struct StepMetaLayout {
    std::size_t tokens_off          = 0; // I32 [max_batch] (host_tokens / anchors)
    std::size_t positions_off       = 0; // I32 [max_batch] (pos / frontiers)
    std::size_t prev_pos_off        = 0; // I32 [max_batch] (frontier - 1 for MTP)
    std::size_t table_rows_off      = 0; // I32 [max_batch]
    std::size_t live_rows_off       = 0; // I32 [max_batch]
    std::size_t use_gpu_prev_off    = 0; // I32 [max_batch]
    std::size_t extents_off         = 0; // I32 [max_batch] (draft_budget per row)
    std::size_t valid_cols_off      = 0; // I32 [max_batch] (1 + draft_budget per row)
    std::size_t state_src_off       = 0; // I64 [max_batch]
    std::size_t state_dst_off       = 0; // I64 [max_batch]
    std::size_t emb_enabled_off     = 0; // I32 [max_batch * max_w] (all 1s)
    std::size_t sampling_cfgs_off   = 0; // ops::SamplingConfig [max_batch]
    std::size_t grammar_masks_off   = 0; // U32 [max_batch * max_w * mask_words]
    std::size_t total_bytes         = 0;
    std::size_t header_bytes        = 0; // Up to grammar_masks_off (fast copy when no grammar!)
    std::int32_t max_batch          = 0;
    std::int32_t max_w              = 0;
    std::int32_t mask_words         = 0;

    static StepMetaLayout build(std::int32_t max_b, std::int32_t max_width,
                                std::int32_t vocab_size) {
        StepMetaLayout l{};
        l.max_batch  = max_b;
        l.max_w      = max_width;
        l.mask_words = (vocab_size + 31) / 32;
        std::size_t cur = 0;
        auto alloc      = [&](std::size_t bytes, std::size_t align = 64) {
            cur             = align_up(cur, align);
            std::size_t off = cur;
            cur += bytes;
            return off;
        };
        const auto b = static_cast<std::size_t>(max_b);
        const auto w = static_cast<std::size_t>(max_width);
        l.tokens_off        = alloc(b * sizeof(std::int32_t));
        l.positions_off     = alloc(b * sizeof(std::int32_t));
        l.prev_pos_off      = alloc(b * sizeof(std::int32_t));
        l.table_rows_off    = alloc(b * sizeof(std::int32_t));
        l.live_rows_off     = alloc(b * sizeof(std::int32_t));
        l.use_gpu_prev_off  = alloc(b * sizeof(std::int32_t));
        l.extents_off       = alloc(b * sizeof(std::int32_t));
        l.valid_cols_off    = alloc(b * sizeof(std::int32_t));
        l.state_src_off     = alloc(b * sizeof(std::int64_t));
        l.state_dst_off     = alloc(b * sizeof(std::int64_t));
        l.emb_enabled_off   = alloc(b * w * sizeof(std::int32_t));
        l.sampling_cfgs_off = alloc(b * sizeof(ops::SamplingConfig), alignof(ops::SamplingConfig));
        l.header_bytes      = align_up(cur, 64);
        l.grammar_masks_off = alloc(b * w * static_cast<std::size_t>(l.mask_words) *
                                    sizeof(std::uint32_t));
        l.total_bytes       = align_up(cur, 256);
        return l;
    }
};

// Fixed output staging layout written to ctx.output_staging (PinnedHostBuffer):
//   - Prefill / Decode: I32 [B_act] sampled tokens
//   - SpecVerify: I32 [W * B_act] licensed_tokens followed by I32 [B_act] licensed_counts
struct SpecOutputHeader {
    std::int32_t width     = 1;
    std::int32_t num_rows  = 0;
};

struct Qwen35StepExecutor final : public GpuStepExecutor {
    const Qwen35BackendConfig& bcfg;
    const Qwen35Config& cfg;
    const Qwen35ContextLayout& ctx_layout;
    const Qwen35Weights& weights;
    const model::ExecutionTopology& topo;
    model::RankId rank;
    const DeviceContext& dev_ctx;
    const ParallelCommBindings& comm_bindings;
    const Qwen35TextExecutor& text_exec;
    const Qwen35MtpExecutor* mtp_exec;
    const Qwen35DFlashExecutor* dflash_exec;
    const common::CoupledVocabExecutor& vocab_exec;
    const qwen::vision::QwenVisionEncoder* vision_encoder;
    VisionItemStore& vision_store;
    common::DecodeGraphSuite& graph_suite;
    const ops::LinearReplayRecordLayout& replay_layout;
    DeviceBuffer& replay_backing;
    DeviceBuffer& last_tokens_dev;
    DeviceBuffer& token_counts_dev;
    std::vector<bool>& row_penalties_zeroed;
    StepMetaLayout meta_layout;
    std::vector<PinnedHostBuffer>& slot_meta_pinned;
    DeviceBuffer& fixed_meta_dev;
    DeviceBuffer& graph_scratch_dev; // Persistent fixed device addresses for graph outputs/temps
    DeviceBuffer& ragged_meta_dev;
    std::vector<PinnedHostBuffer>& slot_ragged_meta_pinned;

    // Graph-stable device buffer slices inside graph_scratch_dev:
    Tensor g_resolved_tok;     // I32 [max_batch]
    Tensor g_norm_h;           // BF16 [H, max_w * max_batch]
    Tensor g_raw_h;            // BF16 [H, max_w * max_batch]
    Tensor g_dflash_cap;       // BF16 [NT * H, max_w * max_batch]
    Tensor g_out_tokens;       // I32 [max_batch]
    Tensor g_drafts;           // I32 [max_w - 1, max_batch]
    Tensor g_draft_step;       // I32 [max_batch]
    Tensor g_verify_ids;       // I32 [max_w, max_batch]
    Tensor g_verify_pos;       // I32 [max_w, max_batch]
    Tensor g_licensed_tokens;  // I32 [max_w, max_batch]
    Tensor g_licensed_counts;  // I32 [max_batch]
    Tensor g_commit_col;       // I32 [max_batch]
    Tensor g_accept_cnt;       // I32 [max_batch]
    Tensor g_mtp_prev_h;       // BF16 [H, max_batch]
    Tensor g_mtp_raw_a;        // BF16 [H, max_batch]
    Tensor g_mtp_raw_b;        // BF16 [H, max_batch]
    Tensor g_mtp_norm;         // BF16 [H, max_batch]
    Tensor g_mtp_pos_cur;      // I32 [max_batch]
    Tensor g_df2_cids;         // I32 [top_k, max_w - 1, max_batch]
    Tensor g_df2_pq;           // FP32 [top_k, max_w - 1, max_batch]
    Tensor g_df2_conf;         // FP32 [max_w - 1, max_batch]

    std::uint32_t local_cp_rank = 0;
    std::uint32_t local_cp_size = 1;
    std::uint32_t vtp_replicas  = 1;
    std::int32_t max_active_seqs = 0;
    CompletionEvent pp_ctrl_ev_a;
    CompletionEvent pp_ctrl_ev_b;

    // Per-flight-slot host record of whether last Decode/Verify step used fast greedy path
    std::array<bool, kMaxFlightSlots> slot_had_output{};

    struct EnvelopeSyncInfo {
        bool coupled               = false;
        bool domain_is_spec        = false;
        bool domain_any_ms         = false;
        std::int32_t max_tokens    = 0;
        std::int32_t max_batch     = 0;
        std::int32_t verify_w      = 1;
        std::int32_t max_samp      = 0;
        std::int32_t max_mtp_pairs = 0;
    };

    EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) const noexcept {
        EnvelopeSyncInfo si{};
        const auto& rid = topo.rank(rank);
        const bool is_coupled_dp =
            (ctx.envelope != nullptr && ctx.envelope->replica_commands.size() > 1U &&
             (vtp_replicas > 1U || rid.ep.size > 1U));
        if (!is_coupled_dp) { return si; }
        si.coupled = true;
        for (const auto& rc : ctx.envelope->replica_commands) {
            if (rc.mode == model::StepMode::ZeroSource || rc.mode == model::StepMode::Idle ||
                rc.work.empty()) {
                continue;
            }
            if (rc.mode == model::StepMode::SpeculativeVerify) {
                si.domain_is_spec = true;
                si.verify_w       = std::max(si.verify_w, static_cast<std::int32_t>(rc.verify_width));
            }
            std::int32_t rc_toks = 0, rc_samp = 0, rc_pairs = 0;
            const bool rc_prefill = (rc.mode == model::StepMode::Prefill);
            const std::int32_t rc_w =
                (rc.mode == model::StepMode::SpeculativeVerify)
                    ? static_cast<std::int32_t>(rc.verify_width)
                    : 1;
            const std::int32_t rc_b =
                (!rc_prefill && rc.use_graph && rc.graph_bucket_rows > 0U)
                    ? static_cast<std::int32_t>(rc.graph_bucket_rows)
                    : static_cast<std::int32_t>(rc.work.size());
            if (!rc_prefill) { si.max_batch = std::max(si.max_batch, rc_b); }
            for (const auto& w : rc.work) {
                if (w.sampling.temperature > 0.0F || w.sampling.presence_penalty != 0.0F ||
                    w.sampling.frequency_penalty != 0.0F ||
                    w.sampling.repetition_penalty != 1.0F ||
                    (w.has_grammar_mask && !w.grammar_mask.empty())) {
                    si.domain_any_ms = true;
                }
                if (rc_prefill) {
                    const std::int32_t n = static_cast<std::int32_t>(w.input_tokens.size());
                    rc_toks += n;
                    if (w.sample && n > 0) { ++rc_samp; }
                    rc_pairs += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
                }
            }
            if (!rc_prefill) {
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

    // Backward control broadcast from Stage pp-1 -> ... -> Stage 0 strictly ordered on Pipeline stream!
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec) {
        const auto& rid = topo.rank(rank);
        if (rid.pp.size <= 1U) { return; }
        const ExecutionView& p_exec =
            comm_bindings.pipeline_exec ? *comm_bindings.pipeline_exec : compute_exec;
        pp_ctrl_ev_a.record(compute_exec);
        pp_ctrl_ev_a.wait(p_exec);
        if (rid.pp.rank + 1U < rid.pp.size && comm_bindings.pp_next_group != nullptr) {
            group_broadcast(comm_bindings.pp_next_group, t, 1U, p_exec);
        }
        if (rid.pp.rank > 0U && comm_bindings.pp_prev_group != nullptr) {
            group_broadcast(comm_bindings.pp_prev_group, t, 1U, p_exec);
        }
        pp_ctrl_ev_b.record(p_exec);
        pp_ctrl_ev_b.wait(compute_exec);
    }

    // Forward control broadcast from Stage 0 -> ... -> Stage pp-1 on Pipeline stream (for M-RoPE under PP>1)
    void pp_ctrl_broadcast_forward(Tensor& t, const ExecutionView& compute_exec) {
        const auto& rid = topo.rank(rank);
        if (rid.pp.size <= 1U) { return; }
        const ExecutionView& p_exec =
            comm_bindings.pipeline_exec ? *comm_bindings.pipeline_exec : compute_exec;
        pp_ctrl_ev_a.record(compute_exec);
        pp_ctrl_ev_a.wait(p_exec);
        if (rid.pp.rank > 0U && comm_bindings.pp_prev_group != nullptr) {
            group_broadcast(comm_bindings.pp_prev_group, t, 0U, p_exec);
        }
        if (rid.pp.rank + 1U < rid.pp.size && comm_bindings.pp_next_group != nullptr) {
            group_broadcast(comm_bindings.pp_next_group, t, 0U, p_exec);
        }
        pp_ctrl_ev_b.record(p_exec);
        pp_ctrl_ev_b.wait(compute_exec);
    }

    Qwen35StepExecutor(const Qwen35BackendConfig& bc, const Qwen35Config& c,
                       const Qwen35ContextLayout& cl, const Qwen35Weights& w,
                       const model::ExecutionTopology& t, model::RankId r, const DeviceContext& dc,
                       const ParallelCommBindings& cb, const Qwen35TextExecutor& te,
                       const Qwen35MtpExecutor* me, const Qwen35DFlashExecutor* de,
                       const common::CoupledVocabExecutor& ve,
                       const qwen::vision::QwenVisionEncoder* vis, VisionItemStore& vs,
                       common::DecodeGraphSuite& gs, const ops::LinearReplayRecordLayout& rl,
                       DeviceBuffer& rb, DeviceBuffer& lt, DeviceBuffer& tc, std::vector<bool>& rpz,
                       StepMetaLayout ml, std::vector<PinnedHostBuffer>& smp, DeviceBuffer& fmd,
                       DeviceBuffer& gsd, DeviceBuffer& rmd, std::vector<PinnedHostBuffer>& srmp,
                       std::int32_t max_seqs)
        : bcfg(bc), cfg(c), ctx_layout(cl), weights(w), topo(t), rank(r), dev_ctx(dc),
          comm_bindings(cb), text_exec(te), mtp_exec(me), dflash_exec(de), vocab_exec(ve),
          vision_encoder(vis), vision_store(vs), graph_suite(gs), replay_layout(rl),
          replay_backing(rb), last_tokens_dev(lt), token_counts_dev(tc), row_penalties_zeroed(rpz),
          meta_layout(ml), slot_meta_pinned(smp), fixed_meta_dev(fmd), graph_scratch_dev(gsd),
          ragged_meta_dev(rmd), slot_ragged_meta_pinned(srmp), max_active_seqs(max_seqs),
          pp_ctrl_ev_a(dc), pp_ctrl_ev_b(dc) {
        const auto& rid               = topo.rank(rank);
        local_cp_rank                 = rid.kv_cp.rank;
        local_cp_size                 = rid.kv_cp.size;
        const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
        vtp_replicas                  = (rid.vocab_tp.size > rep_stage)
                                            ? (rid.vocab_tp.size / rep_stage)
                                            : 1U;
        bind_graph_scratch();
    }

    static std::size_t required_graph_scratch_bytes(const Qwen35Config& cfg, std::int32_t max_b,
                                                    std::int32_t max_w, bool enable_mtp,
                                                    bool enable_dflash) {
        const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
        const std::int32_t T = max_b * max_w;
        SizingArena s;
        (void)s.alloc_tensor(DType::I32, {max_b});             // resolved_tok
        (void)s.alloc_tensor(DType::BF16, {H, T});             // norm_h
        (void)s.alloc_tensor(DType::BF16, {H, T});             // raw_h
        (void)s.alloc_tensor(DType::I32, {max_b});             // out_tokens
        if (max_w > 1) {
            const std::int32_t K = max_w - 1;
            (void)s.alloc_tensor(DType::I32, {K, max_b});      // drafts
            (void)s.alloc_tensor(DType::I32, {max_b});         // draft_step
            (void)s.alloc_tensor(DType::I32, {max_w, max_b});  // verify_ids
            (void)s.alloc_tensor(DType::I32, {max_w, max_b});  // verify_pos
            (void)s.alloc_tensor(DType::I32, {max_w, max_b});  // licensed_tokens
            (void)s.alloc_tensor(DType::I32, {max_b});         // licensed_counts
            (void)s.alloc_tensor(DType::I32, {max_b});         // commit_col
            (void)s.alloc_tensor(DType::I32, {max_b});         // accept_cnt
        }
        if (enable_mtp) {
            (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_prev_h
            (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_raw_a
            (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_raw_b
            (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_norm
            (void)s.alloc_tensor(DType::I32, {max_b});         // mtp_pos_cur
        }
        if (enable_dflash && cfg.dflash.present) {
            const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
            (void)s.alloc_tensor(DType::BF16, {nt * H, T});    // dflash_cap
            if (cfg.dflash.is_v2 && max_w > 1) {
                const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
                const std::int32_t K    = max_w - 1;
                (void)s.alloc_tensor(DType::I32, {topk, K, max_b});
                (void)s.alloc_tensor(DType::FP32, {topk, K, max_b});
                (void)s.alloc_tensor(DType::FP32, {K, max_b});
            }
        }
        return s.peak_bytes(256) + 4096U;
    }

    void bind_graph_scratch() {
        const std::int32_t H     = static_cast<std::int32_t>(cfg.text.hidden_size);
        const std::int32_t max_b = meta_layout.max_batch;
        const std::int32_t max_w = meta_layout.max_w;
        const std::int32_t T     = max_b * max_w;
        WorkspaceArena a(graph_scratch_dev.span());
        g_resolved_tok = a.alloc_tensor(DType::I32, {max_b});
        g_norm_h       = a.alloc_tensor(DType::BF16, {H, T});
        g_raw_h        = a.alloc_tensor(DType::BF16, {H, T});
        g_out_tokens   = a.alloc_tensor(DType::I32, {max_b});
        if (max_w > 1) {
            const std::int32_t K = max_w - 1;
            g_drafts             = a.alloc_tensor(DType::I32, {K, max_b});
            g_draft_step         = a.alloc_tensor(DType::I32, {max_b});
            g_verify_ids         = a.alloc_tensor(DType::I32, {max_w, max_b});
            g_verify_pos         = a.alloc_tensor(DType::I32, {max_w, max_b});
            g_licensed_tokens    = a.alloc_tensor(DType::I32, {max_w, max_b});
            g_licensed_counts    = a.alloc_tensor(DType::I32, {max_b});
            g_commit_col         = a.alloc_tensor(DType::I32, {max_b});
            g_accept_cnt         = a.alloc_tensor(DType::I32, {max_b});
        }
        if (mtp_exec != nullptr) {
            g_mtp_prev_h  = a.alloc_tensor(DType::BF16, {H, max_b});
            g_mtp_raw_a   = a.alloc_tensor(DType::BF16, {H, max_b});
            g_mtp_raw_b   = a.alloc_tensor(DType::BF16, {H, max_b});
            g_mtp_norm    = a.alloc_tensor(DType::BF16, {H, max_b});
            g_mtp_pos_cur = a.alloc_tensor(DType::I32, {max_b});
        }
        if (dflash_exec != nullptr && cfg.dflash.present) {
            const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
            g_dflash_cap          = a.alloc_tensor(DType::BF16, {nt * H, T});
            if (cfg.dflash.is_v2 && max_w > 1) {
                const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
                const std::int32_t K    = max_w - 1;
                g_df2_cids = a.alloc_tensor(DType::I32, {topk, K, max_b});
                g_df2_pq   = a.alloc_tensor(DType::FP32, {topk, K, max_b});
                g_df2_conf = a.alloc_tensor(DType::FP32, {K, max_b});
            }
        }
    }

    MemorySpan arena_span(const ArenaBacking& a) const noexcept {
        return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(),
                          a.device_id()};
    }

    Tensor meta_tensor(std::size_t off, DType dt, std::initializer_list<std::int32_t> dims) const {
        return Tensor(fixed_meta_dev.span().subspan(off, fixed_meta_dev.size() - off), dt, dims);
    }

    ops::SamplingConfig build_row_sampling(const model::SequenceStepWork& w,
                                           std::int32_t batch_idx,
                                           std::int32_t width,
                                           bool& any_penalty,
                                           bool& any_mask_or_stoch,
                                           const ExecutionView& exec) {
        ops::SamplingConfig sc{};
        sc.temperature       = w.sampling.temperature;
        sc.top_k             = (w.sampling.top_k > 0)
                                   ? std::min(w.sampling.top_k, ops::kSamplerCandidateCap)
                                   : ops::kSamplerCandidateCap;
        sc.top_p             = w.sampling.top_p;
        sc.min_p             = w.sampling.min_p;
        sc.presence_penalty  = w.sampling.presence_penalty;
        sc.frequency_penalty = w.sampling.frequency_penalty;
        sc.seed              = w.sampling.seed;

        const bool has_pen = (sc.presence_penalty != 0.0F || sc.frequency_penalty != 0.0F);
        if (has_pen && token_counts_dev.size() > 0U && w.table_row < static_cast<std::uint32_t>(max_active_seqs)) {
            any_penalty = true;
            const std::size_t row_bytes =
                static_cast<std::size_t>(cfg.text.vocab_size) * sizeof(std::int32_t);
            const std::size_t row_off = static_cast<std::size_t>(w.table_row) * row_bytes;
            if (!row_penalties_zeroed[w.table_row]) {
                zero_device_bytes_kernel_async(token_counts_dev.span().subspan(row_off, row_bytes),
                                               exec);
                row_penalties_zeroed[w.table_row] = true;
            }
            sc.token_counts = reinterpret_cast<const std::int32_t*>(
                static_cast<const std::byte*>(token_counts_dev.data()) + row_off);
        }

        if (w.has_grammar_mask && !w.grammar_mask.empty()) {
            const std::size_t row_word_off =
                static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(meta_layout.max_w) *
                static_cast<std::size_t>(meta_layout.mask_words);
            const std::uint32_t* dev_base = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::byte*>(fixed_meta_dev.data()) +
                meta_layout.grammar_masks_off);
            const std::int32_t shard_word_off = weights.vocab_shard_begin / 32;
            sc.mask.words       = dev_base + row_word_off + shard_word_off;
            sc.mask.stride      = meta_layout.mask_words;
            sc.mask.vocab_begin = weights.vocab_shard_begin;
            (void)width;
        }
        if (sc.temperature > 0.0F || has_pen || sc.mask.words != nullptr) {
            any_mask_or_stoch = true;
        }
        return sc;
    }

    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si) {
        const auto& exec     = ctx.compute_stream;
        auto& ws             = ctx.workspace;
        const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
        slot_had_output[ctx.command.flight_slot] = false;
        if (si.max_tokens <= 0) { return; }

        RaggedTextStepInput rin{};
        rin.slot_tokens   = si.max_tokens;
        rin.zero_source   = true;
        rin.microbatch_id = ctx.command.microbatch_id;
        Tensor dummy_norm{};
        text_exec.forward_ragged(rin, dummy_norm, nullptr, ws, exec);

        if (weights.owns_lm_head && mtp_exec != nullptr && si.max_mtp_pairs > 0) {
            ops::RaggedBatchView empty_rb{};
            ops::PagedKvTrackView empty_kv{};
            mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                             empty_kv, ws, exec, si.max_mtp_pairs, true);
        }
        if (weights.owns_lm_head && vtp_replicas > 1U && si.max_samp > 0) {
            auto ssc     = ws.scope();
            Tensor zh    = ws.alloc_tensor(DType::BF16, {H, si.max_samp});
            Tensor zpos  = ws.alloc_tensor(DType::I32, {si.max_samp});
            Tensor zlive = ws.alloc_tensor(DType::I32, {si.max_samp});
            Tensor zout  = ws.alloc_tensor(DType::I32, {si.max_samp});
            zero_device_bytes_kernel_async(zh.memory_span(), exec);
            zero_device_bytes_kernel_async(zpos.memory_span(), exec);
            zero_device_bytes_kernel_async(zlive.memory_span(), exec);
            const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
                static_cast<const std::byte*>(fixed_meta_dev.data()) +
                meta_layout.sampling_cfgs_off);
            if (si.domain_any_ms) {
                auto* pin = static_cast<std::byte*>(slot_meta_pinned[ctx.command.flight_slot].data());
                auto* scfgs =
                    reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
                for (std::int32_t bi = 0; bi < si.max_samp; ++bi) {
                    scfgs[bi] = ops::SamplingConfig{};
                }
                const std::size_t sc_bytes =
                    static_cast<std::size_t>(si.max_samp) * sizeof(ops::SamplingConfig);
                copy_bytes_async(fixed_meta_dev.span().subspan(meta_layout.sampling_cfgs_off, sc_bytes),
                                 slot_meta_pinned[ctx.command.flight_slot].span().subspan(
                                     meta_layout.sampling_cfgs_off, sc_bytes),
                                 exec);
            }
            vocab_exec.sample_step(zh, weights.output_head.weight, si.domain_any_ms ? sc_dev : nullptr,
                                   zpos, zlive, Tensor{}, Tensor{}, !si.domain_any_ms,
                                   ops::kSamplePurposePrefill, zout, Tensor{}, ws, exec);
        }
    }

    bool execute_prefill(const GpuStepContext& ctx, const EnvelopeSyncInfo& si) {
        const auto& cmd      = ctx.command;
        const auto& exec     = ctx.compute_stream;
        auto& ws             = ctx.workspace;
        const auto& rid      = topo.rank(rank);
        const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
        const std::int32_t S_all = static_cast<std::int32_t>(cmd.work.size());
        if (S_all <= 0) { return false; }

        // ADP2 sequence-owner partitioning: each ADP lane executes attention/GDN ONLY on owned seq_ids!
        const bool use_adp = (rid.adp.size > 1U && comm_bindings.adp_group != nullptr);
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
                row_penalties_zeroed[w.table_row] = false;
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

        // Optional 3D M-RoPE [N, 3] positions + GPU Vision encoding / scatter
        std::vector<std::int32_t> h_pos_3d;
        if (any_mrope && N > 0) {
            h_pos_3d.resize(static_cast<std::size_t>(N) * 3U, 0);
            for (std::int32_t s = 0; s < S; ++s) {
                const auto& w       = cmd.work[active_indices[static_cast<std::size_t>(s)]];
                const std::int32_t b0 = h_cu[static_cast<std::size_t>(s)];
                const std::int32_t n  = h_cu[static_cast<std::size_t>(s + 1)] - b0;
                const VisionEncodedCacheEntry* mrope_src = nullptr;
                if (!w.multimodal_slices.empty()) {
                    for (const auto& sl : w.multimodal_slices) {
                        if (auto* ent = vision_store.find(sl.media_handle);
                            ent != nullptr && !ent->mrope_positions.empty()) {
                            mrope_src = ent;
                            break;
                        }
                    }
                }
                for (std::int32_t i = 0; i < n; ++i) {
                    const std::uint32_t lp = w.token_offset + static_cast<std::uint32_t>(i);
                    const std::size_t col  = static_cast<std::size_t>(b0 + i);
                    if (mrope_src != nullptr && lp < mrope_src->seq_len) {
                        const std::size_t slen = mrope_src->seq_len;
                        h_pos_3d[0 * N + col]  = mrope_src->mrope_positions[0 * slen + lp];
                        h_pos_3d[1 * N + col]  = mrope_src->mrope_positions[1 * slen + lp];
                        h_pos_3d[2 * N + col]  = mrope_src->mrope_positions[2 * slen + lp];
                    } else {
                        const std::int32_t p = static_cast<std::int32_t>(lp) +
                                               (w.mrope.enabled ? w.mrope.t_delta : 0);
                        h_pos_3d[0 * N + col] = p;
                        h_pos_3d[1 * N + col] = p;
                        h_pos_3d[2 * N + col] = p;
                    }
                }
            }
        }

        // Encode any Vision slices intersecting this Prefill chunk (Stage 0 only).
        // Under TP/PCP > 1, rank 0 encodes and broadcasts vis_feats_t to peer Stage-0 ranks!
        Tensor vis_feats_t{};
        Tensor vis_cols_t{};
        std::vector<std::int32_t> h_vis_cols;
        if (!adp_zero_local && weights.owns_embedding && cfg.vision.has_value()) {
            const bool is_vis_producer = (rid.tp.rank == 0U && rid.pcp.rank == 0U);
            struct VisCopy {
                const DeviceBuffer* src = nullptr;
                std::uint32_t src_col   = 0;
                std::uint32_t count     = 0;
            };
            std::vector<VisCopy> vcopies;
            for (std::int32_t s = 0; s < S; ++s) {
                const auto& w             = cmd.work[active_indices[static_cast<std::size_t>(s)]];
                const std::int32_t b0     = h_cu[static_cast<std::size_t>(s)];
                const std::uint32_t c_beg = w.token_offset;
                const std::uint32_t c_end =
                    w.token_offset + static_cast<std::uint32_t>(w.input_tokens.size());
                for (const auto& sl : w.multimodal_slices) {
                    const std::uint32_t ov_beg = std::max(c_beg, sl.token_position);
                    const std::uint32_t ov_end =
                        std::min(c_end, sl.token_position + sl.token_count);
                    if (ov_end <= ov_beg) { continue; }
                    const std::uint32_t cnt = ov_end - ov_beg;
                    for (std::uint32_t k = 0; k < cnt; ++k) {
                        h_vis_cols.push_back(b0 + static_cast<std::int32_t>((ov_beg - c_beg) + k));
                    }
                    if (is_vis_producer && vision_encoder != nullptr) {
                        auto* ent = vision_store.find(sl.media_handle);
                        if (ent == nullptr) { continue; }
                        vision_store.associate_sequence(w.seq_id, sl.media_handle);
                        if (!ent->encoded) {
                            auto batches = qwen::vision::build_encoder_batches(
                                std::span<const qwen::vision::PreparedVisionItem>(&ent->item, 1),
                                *cfg.vision);
                            ent->gpu_features = DeviceBuffer(
                                bcfg.device_id,
                                static_cast<std::size_t>(H) * ent->item.feature_count * 2U);
                            std::size_t feat_off = 0;
                            for (const auto& vb : batches) {
                                auto vsc = ws.scope();
                                Tensor dst_t(
                                    ent->gpu_features.span().subspan(
                                        feat_off * static_cast<std::size_t>(H) * 2U,
                                        static_cast<std::size_t>(vb.features) * H * 2U),
                                    DType::BF16, {H, static_cast<std::int32_t>(vb.features)});
                                vision_encoder->encode(vb, dst_t, ws, exec);
                                feat_off += vb.features;
                            }
                            ent->encoded = true;
                        }
                        vcopies.push_back({&ent->gpu_features, ov_beg - sl.token_position, cnt});
                    }
                }
            }
            if (!h_vis_cols.empty()) {
                const std::int32_t vf_n = static_cast<std::int32_t>(h_vis_cols.size());
                vis_feats_t = ws.alloc_tensor(DType::BF16, {H, vf_n});
                vis_cols_t  = ws.alloc_tensor(DType::I32, {vf_n});
                if (is_vis_producer) {
                    std::size_t dst_col = 0;
                    for (const auto& vc : vcopies) {
                        const std::size_t bytes =
                            static_cast<std::size_t>(vc.count) * static_cast<std::size_t>(H) * 2U;
                        copy_bytes_async(
                            vis_feats_t.memory_span().subspan(
                                dst_col * static_cast<std::size_t>(H) * 2U, bytes),
                            vc.src->span().subspan(
                                static_cast<std::size_t>(vc.src_col) * static_cast<std::size_t>(H) *
                                    2U,
                                bytes),
                            exec);
                        dst_col += vc.count;
                    }
                }
                if (comm_bindings.tp_group != nullptr && !use_adp) {
                    group_broadcast(comm_bindings.tp_group, vis_feats_t, 0U, exec);
                }
                if (comm_bindings.pcp_group != nullptr) {
                    group_broadcast(comm_bindings.pcp_group, vis_feats_t, 0U, exec);
                }
                copy_bytes(vis_cols_t.memory_span(),
                           ConstMemorySpan(reinterpret_cast<const std::byte*>(h_vis_cols.data()),
                                           h_vis_cols.size() * sizeof(std::int32_t),
                                           MemoryKind::Cpu),
                           exec);
            }
        }

        Tensor norm_h{};
        Tensor raw_h{};
        ops::StateImageBatchView state_view{};
        RaggedTextStepInput rin{};
        std::vector<std::int32_t> h_skip_first(static_cast<std::size_t>(S), 1);

        if (adp_zero_local) {
            rin.slot_tokens   = adp_n_slot;
            rin.zero_source   = true;
            rin.microbatch_id = cmd.microbatch_id;
            text_exec.forward_ragged(rin, norm_h, nullptr, ws, exec);
            if (weights.owns_lm_head && mtp_exec != nullptr &&
                ctx_layout.mtp_kv_track_id != UINT32_MAX && adp_max_mtp_pairs > 0) {
                ops::RaggedBatchView empty_rb{};
                ops::PagedKvTrackView empty_kv{};
                mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                                 empty_kv, ws, exec, adp_max_mtp_pairs, true);
            }
        } else {
            // Pack ragged host metadata into pinned buffer -> 1 async H2D copy
            auto* pbase     = static_cast<std::byte*>(slot_ragged_meta_pinned[cmd.flight_slot].data());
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
            copy_bytes_async(ragged_meta_dev.span().subspan(0, cur),
                             slot_ragged_meta_pinned[cmd.flight_slot].span().subspan(0, cur), exec);

            auto rdev = [&](std::size_t off, DType dt, std::initializer_list<std::int32_t> dims) {
                return Tensor(ragged_meta_dev.span().subspan(off, ragged_meta_dev.size() - off), dt,
                              dims);
            };

            state_view.arena_base  = arena_span(ctx.device_arena);
            state_view.src_offsets = rdev(sst_off, DType::I64, {S});
            state_view.dst_offsets = rdev(dst_off, DType::I64, {S});
            state_view.image_bytes = ctx_layout.compiled.device_state_bytes;
            state_view.num_seqs    = S;

            Tensor pos_t =
                any_mrope ? rdev(p3d_off, DType::I32, {N, 3}) : rdev(p1d_off, DType::I32, {N});
            if (any_mrope) {
                if (comm_bindings.tp_group != nullptr && !use_adp) {
                    group_broadcast(comm_bindings.tp_group, pos_t, 0U, exec);
                }
                if (comm_bindings.pcp_group != nullptr) {
                    group_broadcast(comm_bindings.pcp_group, pos_t, 0U, exec);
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
            rin.main_kv            = ctx_layout.bind_paged_track(
                ctx_layout.main_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
                local_cp_rank, local_cp_size);
            rin.state           = state_view;
            rin.vision_features = vis_feats_t;
            rin.vision_dst_cols = vis_cols_t;
            rin.microbatch_id   = cmd.microbatch_id;
            rin.slot_tokens     = use_adp ? adp_n_slot : (si.coupled ? si.max_tokens : N);

            norm_h = ws.alloc_tensor(DType::BF16, {H, N});
            raw_h  = (mtp_exec != nullptr) ? ws.alloc_tensor(DType::BF16, {H, N}) : Tensor{};
            if (dflash_exec != nullptr && cfg.dflash.present) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
                rin.dflash_captures = ws.alloc_tensor(DType::BF16, {nt * H, N});
            }

            // Capture previous chunk's continuation_hidden BEFORE forward_ragged overwrites it
            Tensor mtp_prev_h{};
            std::vector<std::int32_t> h_prev_active(static_cast<std::size_t>(S), 0);
            if (weights.owns_lm_head && mtp_exec != nullptr) {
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
                                        ctx_layout.state_field(ctx_layout.continuation_field_idx),
                                        0, act_t, mtp_prev_h, exec);
            }

            text_exec.forward_ragged(rin, norm_h, raw_h.data != nullptr ? &raw_h : nullptr, ws, exec);

            if (!weights.owns_lm_head) {
                slot_had_output[cmd.flight_slot] = false;
                return false;
            }

            // MTP ragged history population via Wave 1 prepare_causal_pairs!
            if (mtp_exec != nullptr && ctx_layout.mtp_kv_track_id != UINT32_MAX) {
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

                    auto mtp_kv = ctx_layout.bind_paged_track(ctx_layout.mtp_kv_track_id,
                                                              arena_span(ctx.device_arena),
                                                              ctx.aux_pool, local_cp_rank,
                                                              local_cp_size);
                    const std::int32_t mtp_slot =
                        use_adp ? adp_max_mtp_pairs : (si.coupled ? si.max_mtp_pairs : n_pairs);
                    mtp_exec->forward_ragged_history(pids_t, phid_t, pen_t, ppos_t, cpout.ragged,
                                                     mtp_kv, ws, exec, mtp_slot, false);
                } else if ((use_adp && adp_max_mtp_pairs > 0) ||
                           (si.coupled && si.max_mtp_pairs > 0)) {
                    const std::int32_t mtp_slot =
                        use_adp ? adp_max_mtp_pairs : si.max_mtp_pairs;
                    ops::RaggedBatchView empty_rb{};
                    ops::PagedKvTrackView empty_kv{};
                    mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{},
                                                     empty_rb, empty_kv, ws, exec, mtp_slot, true);
                }
            }

            // DFlash1/DFlash2 ragged feature materialization!
            if (dflash_exec != nullptr && rin.dflash_captures.data != nullptr) {
                ops::PagedKvTrackView df_full{};
                const ops::PagedKvTrackView* df_full_ptr = nullptr;
                if (ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
                    df_full = ctx_layout.bind_paged_track(ctx_layout.dflash_full_kv_track_id,
                                                          arena_span(ctx.device_arena),
                                                          ctx.aux_pool, local_cp_rank,
                                                          local_cp_size);
                    df_full_ptr = &df_full;
                }
                dflash_exec->materialize_ragged(rin.dflash_captures, rin.batch, state_view,
                                                df_full_ptr, ws, exec);
            }
        }

        if (!weights.owns_lm_head) {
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
                group_all_gather(comm_bindings.adp_group, samp_loc, samp_all, exec);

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

                auto* pin = static_cast<std::byte*>(slot_meta_pinned[cmd.flight_slot].data());
                auto* scfgs =
                    reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
                auto* gmask = reinterpret_cast<std::uint32_t*>(pin + meta_layout.grammar_masks_off);
                bool any_pen = false, any_ms = false, any_gm = false;
                for (std::int32_t bi = 0; bi < B_samp_glob; ++bi) {
                    const auto& w = cmd.work[global_samp_work_idx[bi]];
                    scfgs[bi]     = build_row_sampling(w, bi, 1, any_pen, any_ms, exec);
                    if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                        any_gm = true;
                        const std::size_t rwo =
                            static_cast<std::size_t>(bi) * static_cast<std::size_t>(meta_layout.max_w) *
                            static_cast<std::size_t>(meta_layout.mask_words);
                        const std::size_t cp =
                            std::min<std::size_t>(w.grammar_mask.size(), meta_layout.mask_words);
                        std::memcpy(gmask + rwo, w.grammar_mask.data(), cp * sizeof(std::uint32_t));
                    }
                }
                const std::size_t sc_bytes =
                    static_cast<std::size_t>(B_samp_glob) * sizeof(ops::SamplingConfig);
                copy_bytes_async(fixed_meta_dev.span().subspan(meta_layout.sampling_cfgs_off, sc_bytes),
                                 slot_meta_pinned[cmd.flight_slot].span().subspan(
                                     meta_layout.sampling_cfgs_off, sc_bytes),
                                 exec);
                if (any_gm) {
                    const std::size_t gm_bytes =
                        static_cast<std::size_t>(B_samp_glob) *
                        static_cast<std::size_t>(meta_layout.max_w) *
                        static_cast<std::size_t>(meta_layout.mask_words) * sizeof(std::uint32_t);
                    copy_bytes_async(
                        fixed_meta_dev.span().subspan(meta_layout.grammar_masks_off, gm_bytes),
                        slot_meta_pinned[cmd.flight_slot].span().subspan(
                            meta_layout.grammar_masks_off, gm_bytes),
                        exec);
                }
                const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
                    static_cast<const std::byte*>(fixed_meta_dev.data()) +
                    meta_layout.sampling_cfgs_off);
                vocab_exec.sample_step(samp_h, weights.output_head.weight, any_ms ? sc_dev : nullptr,
                                       spos_t, slive_t, Tensor{}, Tensor{}, !any_ms,
                                       ops::kSamplePurposePrefill, sout_t, Tensor{}, ws, exec);
                Tensor tcnt_t = any_pen
                                    ? Tensor(token_counts_dev.span(), DType::I32,
                                             {static_cast<std::int32_t>(cfg.text.vocab_size),
                                              max_active_seqs})
                                    : Tensor{};
                Tensor ltok_t(last_tokens_dev.span(), DType::I32, {max_active_seqs});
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

            auto* pin = static_cast<std::byte*>(slot_meta_pinned[cmd.flight_slot].data());
            auto* scfgs = reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
            auto* gmask = reinterpret_cast<std::uint32_t*>(pin + meta_layout.grammar_masks_off);
            bool any_pen = false, any_ms = false, any_gm = false;
            for (std::int32_t bi = 0; bi < B_samp_eff; ++bi) {
                if (bi < B_samp) {
                    const auto& w = cmd.work[h_sample_work_idx[static_cast<std::size_t>(bi)]];
                    scfgs[bi]     = build_row_sampling(w, bi, 1, any_pen, any_ms, exec);
                    if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                        any_gm = true;
                        const std::size_t row_word_off =
                            static_cast<std::size_t>(bi) *
                            static_cast<std::size_t>(meta_layout.max_w) *
                            static_cast<std::size_t>(meta_layout.mask_words);
                        const std::size_t cp =
                            std::min<std::size_t>(w.grammar_mask.size(), meta_layout.mask_words);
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
            copy_bytes_async(fixed_meta_dev.span().subspan(meta_layout.sampling_cfgs_off, sc_bytes),
                             slot_meta_pinned[cmd.flight_slot].span().subspan(
                                 meta_layout.sampling_cfgs_off, sc_bytes),
                             exec);
            if (any_gm) {
                const std::size_t gm_bytes =
                    static_cast<std::size_t>(B_samp_eff) *
                    static_cast<std::size_t>(meta_layout.max_w) *
                    static_cast<std::size_t>(meta_layout.mask_words) * sizeof(std::uint32_t);
                copy_bytes_async(
                    fixed_meta_dev.span().subspan(meta_layout.grammar_masks_off, gm_bytes),
                    slot_meta_pinned[cmd.flight_slot].span().subspan(
                        meta_layout.grammar_masks_off, gm_bytes),
                    exec);
            }

            const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
                static_cast<const std::byte*>(fixed_meta_dev.data()) +
                meta_layout.sampling_cfgs_off);
            vocab_exec.sample_step(samp_h, weights.output_head.weight, any_ms ? sc_dev : nullptr,
                                   spos_t, slive_t, Tensor{}, Tensor{}, !any_ms,
                                   ops::kSamplePurposePrefill, sout_t, Tensor{}, ws, exec);
            if (B_samp > 0) {
                Tensor tcnt_t = any_pen
                                    ? Tensor(token_counts_dev.span(), DType::I32,
                                             {static_cast<std::int32_t>(cfg.text.vocab_size),
                                              max_active_seqs})
                                    : Tensor{};
                Tensor ltok_t(last_tokens_dev.span(), DType::I32, {max_active_seqs});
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

    bool execute_adp_decode(const GpuStepContext& ctx) {
        const auto& cmd      = ctx.command;
        const auto& exec     = ctx.compute_stream;
        auto& ws             = ctx.workspace;
        const auto& rid      = topo.rank(rank);
        const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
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
            text_exec.forward_batched(bin, norm_loc, ws, exec);
        } else {
            auto* pin    = static_cast<std::byte*>(slot_meta_pinned[cmd.flight_slot].data());
            auto* h_tok  = reinterpret_cast<std::int32_t*>(pin + meta_layout.tokens_off);
            auto* h_pos  = reinterpret_cast<std::int32_t*>(pin + meta_layout.positions_off);
            auto* h_rows = reinterpret_cast<std::int32_t*>(pin + meta_layout.table_rows_off);
            auto* h_live = reinterpret_cast<std::int32_t*>(pin + meta_layout.live_rows_off);
            auto* h_gpup = reinterpret_cast<std::int32_t*>(pin + meta_layout.use_gpu_prev_off);
            auto* h_sst  = reinterpret_cast<std::int64_t*>(pin + meta_layout.state_src_off);
            auto* h_dst  = reinterpret_cast<std::int64_t*>(pin + meta_layout.state_dst_off);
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
            copy_bytes_async(fixed_meta_dev.span().subspan(0, meta_layout.header_bytes),
                             slot_meta_pinned[cmd.flight_slot].span().subspan(0, meta_layout.header_bytes),
                             exec);
            Tensor d_tok  = meta_tensor(meta_layout.tokens_off, DType::I32, {B_slot});
            Tensor d_pos  = meta_tensor(meta_layout.positions_off, DType::I32, {B_slot});
            Tensor d_rows = meta_tensor(meta_layout.table_rows_off, DType::I32, {B_slot});
            Tensor d_live = meta_tensor(meta_layout.live_rows_off, DType::I32, {B_slot});
            Tensor d_gpup = meta_tensor(meta_layout.use_gpu_prev_off, DType::I32, {B_slot});
            Tensor d_sst  = meta_tensor(meta_layout.state_src_off, DType::I64, {B_slot});
            Tensor d_dst  = meta_tensor(meta_layout.state_dst_off, DType::I64, {B_slot});

            Tensor ltok_t(last_tokens_dev.span(), DType::I32, {max_active_seqs});
            Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B_slot});
            ops::resolve_prev_tokens(d_tok, ltok_t, d_rows, d_gpup, tok_b, exec);

            ops::StateImageBatchView sv{};
            sv.arena_base  = arena_span(ctx.device_arena);
            sv.src_offsets = d_sst;
            sv.dst_offsets = d_dst;
            sv.image_bytes = ctx_layout.compiled.device_state_bytes;
            sv.num_seqs    = B_slot;
            auto main_kv   = ctx_layout.bind_paged_track(ctx_layout.main_kv_track_id,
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
            text_exec.forward_batched(bin, norm_loc, ws, exec);
        }

        if (weights.owns_lm_head) {
            Tensor norm_all = ws.alloc_tensor(
                DType::BF16, {H, B_slot * static_cast<std::int32_t>(rid.adp.size)});
            group_all_gather(comm_bindings.adp_group, norm_loc, norm_all, exec);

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

            auto* pin   = static_cast<std::byte*>(slot_meta_pinned[cmd.flight_slot].data());
            auto* scfgs = reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
            auto* gmask = reinterpret_cast<std::uint32_t*>(pin + meta_layout.grammar_masks_off);
            bool any_pen = false, any_ms = false, any_gm = false;
            for (std::int32_t i = 0; i < B_all; ++i) {
                const auto& w = cmd.work[i];
                scfgs[i]      = build_row_sampling(w, i, 1, any_pen, any_ms, exec);
                if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                    any_gm = true;
                    const std::size_t rwo =
                        static_cast<std::size_t>(i) * static_cast<std::size_t>(meta_layout.max_w) *
                        static_cast<std::size_t>(meta_layout.mask_words);
                    const std::size_t cp =
                        std::min<std::size_t>(w.grammar_mask.size(), meta_layout.mask_words);
                    std::memcpy(gmask + rwo, w.grammar_mask.data(), cp * sizeof(std::uint32_t));
                }
            }
            const std::size_t sc_bytes = static_cast<std::size_t>(B_all) * sizeof(ops::SamplingConfig);
            copy_bytes_async(fixed_meta_dev.span().subspan(meta_layout.sampling_cfgs_off, sc_bytes),
                             slot_meta_pinned[cmd.flight_slot].span().subspan(
                                 meta_layout.sampling_cfgs_off, sc_bytes),
                             exec);
            if (any_gm) {
                const std::size_t gm_bytes =
                    static_cast<std::size_t>(B_all) * static_cast<std::size_t>(meta_layout.max_w) *
                    static_cast<std::size_t>(meta_layout.mask_words) * sizeof(std::uint32_t);
                copy_bytes_async(
                    fixed_meta_dev.span().subspan(meta_layout.grammar_masks_off, gm_bytes),
                    slot_meta_pinned[cmd.flight_slot].span().subspan(
                        meta_layout.grammar_masks_off, gm_bytes),
                    exec);
            }
            const auto* d_scfg = reinterpret_cast<const ops::SamplingConfig*>(
                static_cast<const std::byte*>(fixed_meta_dev.data()) +
                meta_layout.sampling_cfgs_off);
            vocab_exec.sample_step(norm_glob, weights.output_head.weight, any_ms ? d_scfg : nullptr,
                                   d_gpos, d_glive, Tensor{}, Tensor{}, !any_ms,
                                   ops::kSamplePurposeDecode, d_gout, Tensor{}, ws, exec);
            Tensor ltok_t(last_tokens_dev.span(), DType::I32, {max_active_seqs});
            Tensor tcnt_t = any_pen
                                ? Tensor(token_counts_dev.span(), DType::I32,
                                         {static_cast<std::int32_t>(cfg.text.vocab_size),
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


    bool execute_adp_spec_decode(const GpuStepContext& ctx) {
        const auto& cmd          = ctx.command;
        const auto& exec         = ctx.compute_stream;
        auto& ws                 = ctx.workspace;
        const auto& rid          = topo.rank(rank);
        const std::int32_t H     = static_cast<std::int32_t>(cfg.text.hidden_size);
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

        Tensor ltok_t(last_tokens_dev.span(), DType::I32, {max_active_seqs});
        Tensor anc_loc = ws.alloc_tensor(DType::I32, {B_slot});
        if (B_loc > 0) {
            ops::resolve_prev_tokens(d_ltok, ltok_t, d_lrows, d_lgpup, anc_loc, exec);
        }

        ops::StateImageBatchView state_view_loc{};
        state_view_loc.arena_base  = arena_span(ctx.device_arena);
        state_view_loc.src_offsets = d_lsst;
        state_view_loc.dst_offsets = d_ldst;
        state_view_loc.image_bytes = ctx_layout.compiled.device_state_bytes;
        state_view_loc.num_seqs    = B_slot;

        const auto main_kv = ctx_layout.bind_paged_track(
            ctx_layout.main_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
            local_cp_rank, local_cp_size);
        const auto mtp_kv = ctx_layout.bind_paged_track(
            ctx_layout.mtp_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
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
                                    ctx_layout.state_field(ctx_layout.continuation_field_idx), 0,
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
            mtp_exec->forward_batched(min, mnorm_loc, &next_raw, ws, exec);

            group_all_gather(comm_bindings.adp_group, mnorm_loc, mnorm_all, exec);
            for (std::int32_t i = 0; i < B_all; ++i) {
                const std::size_t src_col =
                    static_cast<std::size_t>(global_owner[static_cast<std::size_t>(i)]) *
                        static_cast<std::size_t>(B_slot) +
                    static_cast<std::size_t>(global_ord[static_cast<std::size_t>(i)]);
                copy_bytes_async(
                    mnorm_glob.memory_span().subspan(static_cast<std::size_t>(i) * col_bytes, col_bytes),
                    mnorm_all.const_memory_span().subspan(src_col * col_bytes, col_bytes), exec);
            }
            mtp_exec->propose_top1(mnorm_glob, vocab_exec, d_gpos_d, d_glive,
                                   bcfg.use_indexed_proposal, step_tok_glob, ws, exec);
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
        if (B_loc > 0 && replay_layout.total_bytes > 0U &&
            replay_backing.size() >= replay_layout.total_bytes) {
            replay_view = ops::bind_linear_replay_records(replay_backing.span(),
                                                          replay_layout.with_width(W));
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
        text_exec.forward_batched(bin, norm_loc, ws, exec);

        // Gather verified target hidden states across ADP group -> global verify_and_accept!
        Tensor norm_all = ws.alloc_tensor(
            DType::BF16, {H, T_slot * static_cast<std::int32_t>(rid.adp.size)});
        group_all_gather(comm_bindings.adp_group, norm_loc, norm_all, exec);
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

        auto* pin    = static_cast<std::byte*>(slot_meta_pinned[cmd.flight_slot].data());
        auto* scfgs  = reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
        bool any_pen = false, any_ms = false;
        for (std::int32_t i = 0; i < B_all; ++i) {
            scfgs[i] = build_row_sampling(cmd.work[i], i, W, any_pen, any_ms, exec);
        }
        const std::size_t sc_bytes = static_cast<std::size_t>(B_all) * sizeof(ops::SamplingConfig);
        copy_bytes_async(fixed_meta_dev.span().subspan(meta_layout.sampling_cfgs_off, sc_bytes),
                         slot_meta_pinned[cmd.flight_slot].span().subspan(
                             meta_layout.sampling_cfgs_off, sc_bytes),
                         exec);
        const auto* d_scfg = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(fixed_meta_dev.data()) + meta_layout.sampling_cfgs_off);

        Tensor lic_tok_glob = ws.alloc_tensor(DType::I32, {W, B_all});
        Tensor lic_cnt_glob = ws.alloc_tensor(DType::I32, {B_all});
        vocab_exec.verify_and_accept(norm_glob, weights.output_head.weight, d_scfg, drafts_glob,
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
            text_exec.fold_speculative_state(*replay_ptr, state_view_loc, lic_cnt_loc, exec);
        }

        Tensor tcnt_t = any_pen
                            ? Tensor(token_counts_dev.span(), DType::I32,
                                     {static_cast<std::int32_t>(cfg.text.vocab_size), max_active_seqs})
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
                ctx_layout.state_field(ctx_layout.continuation_field_idx), 0, exec);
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
        mtp_exec->forward_batched(ain, dummy_norm, nullptr, ws, exec);

        slot_had_output[cmd.flight_slot] = (weights.owns_lm_head && B_all > 0);
        if (weights.owns_lm_head && B_all > 0) {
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

    bool execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si) {
        const auto& cmd        = ctx.command;
        const auto& exec       = ctx.compute_stream;
        auto& ws               = ctx.workspace;
        const auto& rid        = topo.rank(rank);
        const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);
        if (is_zero_src && si.coupled && !si.domain_is_spec) {
            execute_zero_source_non_spec(ctx, si);
            return false;
        }
        const bool is_spec =
            (cmd.mode == model::StepMode::SpeculativeVerify) || (is_zero_src && si.domain_is_spec);
        if (!is_zero_src && rid.adp.size > 1U && comm_bindings.adp_group != nullptr) {
            if (!is_spec) { return execute_adp_decode(ctx); }
            if (bcfg.speculative == SpeculativeMode::Mtp && mtp_exec != nullptr) {
                return execute_adp_spec_decode(ctx);
            }
        }

        const std::int32_t W = is_spec
                                   ? std::max(static_cast<std::int32_t>(cmd.verify_width), si.verify_w)
                                   : 1;
        const std::int32_t B_act = is_zero_src ? 0 : static_cast<std::int32_t>(cmd.work.size());
        std::int32_t B           = B_act;
        if (cmd.use_graph && bcfg.enable_graph && cmd.graph_bucket_rows > 0U && !is_zero_src) {
            B = std::max(B, static_cast<std::int32_t>(cmd.graph_bucket_rows));
        }
        if (si.coupled && si.max_batch > 0) { B = std::max(B, si.max_batch); }
        if (B <= 0) { B = 1; }
        const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
        const std::int32_t T = W * B;

        // Pack fixed step metadata into slot's pinned buffer
        auto* pin          = static_cast<std::byte*>(slot_meta_pinned[cmd.flight_slot].data());
        auto* h_tok        = reinterpret_cast<std::int32_t*>(pin + meta_layout.tokens_off);
        auto* h_pos        = reinterpret_cast<std::int32_t*>(pin + meta_layout.positions_off);
        auto* h_ppos       = reinterpret_cast<std::int32_t*>(pin + meta_layout.prev_pos_off);
        auto* h_rows       = reinterpret_cast<std::int32_t*>(pin + meta_layout.table_rows_off);
        auto* h_live       = reinterpret_cast<std::int32_t*>(pin + meta_layout.live_rows_off);
        auto* h_gpuprev    = reinterpret_cast<std::int32_t*>(pin + meta_layout.use_gpu_prev_off);
        auto* h_ext        = reinterpret_cast<std::int32_t*>(pin + meta_layout.extents_off);
        auto* h_vcol       = reinterpret_cast<std::int32_t*>(pin + meta_layout.valid_cols_off);
        auto* h_sst        = reinterpret_cast<std::int64_t*>(pin + meta_layout.state_src_off);
        auto* h_dst        = reinterpret_cast<std::int64_t*>(pin + meta_layout.state_dst_off);
        auto* h_emben      = reinterpret_cast<std::int32_t*>(pin + meta_layout.emb_enabled_off);
        auto* h_scfg       = reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
        auto* h_gmask      = reinterpret_cast<std::uint32_t*>(pin + meta_layout.grammar_masks_off);

        bool any_pen = false, any_ms = false, any_gm = false;
        const std::int32_t fallback_row =
            (B_act > 0) ? static_cast<std::int32_t>(cmd.work[0].table_row) : 0;
        const std::int64_t fallback_dst =
            (B_act > 0) ? static_cast<std::int64_t>(cmd.work[0].dst_state_offset)
                        : static_cast<std::int64_t>(context::kInvalidByteOffset);

        for (std::int32_t b = 0; b < B; ++b) {
            if (b < B_act) {
                const auto& w = cmd.work[static_cast<std::size_t>(b)];
                const std::int32_t pos_eff =
                    static_cast<std::int32_t>(w.token_offset) +
                    (w.mrope.enabled ? w.mrope.t_delta : 0);
                h_tok[b]     = w.input_tokens.empty() ? 0 : w.input_tokens[0];
                h_pos[b]     = pos_eff;
                h_ppos[b]    = std::max(0, pos_eff - 1);
                h_rows[b]    = static_cast<std::int32_t>(w.table_row);
                h_live[b]    = 1;
                h_gpuprev[b] = w.use_gpu_prev_token ? 1 : 0;
                const std::int32_t k_bud =
                    is_spec ? std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), W - 1)
                            : 0;
                h_ext[b]  = k_bud;
                h_vcol[b] = 1 + k_bud;
                h_sst[b]  = w.zero_init_state
                                ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                                : static_cast<std::int64_t>(w.src_state_offset);
                h_dst[b]  = static_cast<std::int64_t>(w.dst_state_offset);
                h_scfg[b] = build_row_sampling(w, b, W, any_pen, any_ms, exec);
                if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                    any_gm = true;
                    const std::size_t row_word_off =
                        static_cast<std::size_t>(b) * static_cast<std::size_t>(meta_layout.max_w) *
                        static_cast<std::size_t>(meta_layout.mask_words);
                    const std::size_t cp =
                        std::min<std::size_t>(w.grammar_mask.size(),
                                              static_cast<std::size_t>(meta_layout.mask_words) *
                                                  static_cast<std::size_t>(W));
                    std::memcpy(h_gmask + row_word_off, w.grammar_mask.data(),
                                cp * sizeof(std::uint32_t));
                }
            } else {
                h_tok[b]     = 0;
                h_pos[b]     = 0;
                h_ppos[b]    = 0;
                h_rows[b]    = fallback_row;
                h_live[b]    = 0;
                h_gpuprev[b] = 0;
                h_ext[b]     = 0;
                h_vcol[b]    = 0;
                h_sst[b]     = static_cast<std::int64_t>(context::kInvalidByteOffset);
                h_dst[b]     = fallback_dst;
                h_scfg[b]    = ops::SamplingConfig{};
            }
            for (std::int32_t j = 0; j < W; ++j) {
                h_emben[b * W + j] = (b < B_act) ? 1 : 0;
            }
        }

        const std::size_t copy_sz = any_gm ? meta_layout.total_bytes : meta_layout.header_bytes;
        copy_bytes_async(fixed_meta_dev.span().subspan(0, copy_sz),
                         slot_meta_pinned[cmd.flight_slot].span().subspan(0, copy_sz), exec);

        // Bind graph-stable Device tensors
        Tensor d_host_tok = meta_tensor(meta_layout.tokens_off, DType::I32, {B});
        Tensor d_pos      = meta_tensor(meta_layout.positions_off, DType::I32, {B});
        Tensor d_ppos     = meta_tensor(meta_layout.prev_pos_off, DType::I32, {B});
        Tensor d_rows     = meta_tensor(meta_layout.table_rows_off, DType::I32, {B});
        Tensor d_live     = meta_tensor(meta_layout.live_rows_off, DType::I32, {B});
        Tensor d_gpuprev  = meta_tensor(meta_layout.use_gpu_prev_off, DType::I32, {B});
        Tensor d_ext      = meta_tensor(meta_layout.extents_off, DType::I32, {B});
        Tensor d_vcol     = meta_tensor(meta_layout.valid_cols_off, DType::I32, {B});
        Tensor d_sst      = meta_tensor(meta_layout.state_src_off, DType::I64, {B});
        Tensor d_dst      = meta_tensor(meta_layout.state_dst_off, DType::I64, {B});
        Tensor d_emben    = meta_tensor(meta_layout.emb_enabled_off, DType::I32, {B});
        const auto* d_scfg = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(fixed_meta_dev.data()) + meta_layout.sampling_cfgs_off);

        ops::StateImageBatchView state_view{};
        state_view.arena_base  = arena_span(ctx.device_arena);
        state_view.src_offsets = d_sst;
        state_view.dst_offsets = d_dst;
        state_view.image_bytes = ctx_layout.compiled.device_state_bytes;
        state_view.num_seqs    = B;

        auto main_kv = ctx_layout.bind_paged_track(ctx_layout.main_kv_track_id,
                                                   arena_span(ctx.device_arena), ctx.aux_pool,
                                                   local_cp_rank, local_cp_size);
        ops::PagedKvTrackView mtp_kv{};
        if (mtp_exec != nullptr && ctx_layout.mtp_kv_track_id != UINT32_MAX) {
            mtp_kv = ctx_layout.bind_paged_track(ctx_layout.mtp_kv_track_id,
                                                 arena_span(ctx.device_arena), ctx.aux_pool,
                                                 local_cp_rank, local_cp_size);
        }
        ops::PagedKvTrackView df_full_kv{};
        const ops::PagedKvTrackView* df_full_ptr = nullptr;
        if (dflash_exec != nullptr && ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
            df_full_kv = ctx_layout.bind_paged_track(ctx_layout.dflash_full_kv_track_id,
                                                     arena_span(ctx.device_arena), ctx.aux_pool,
                                                     local_cp_rank, local_cp_size);
            df_full_ptr = &df_full_kv;
        }

        Tensor ltok_t(last_tokens_dev.span(), DType::I32, {max_active_seqs});
        // Bind token_counts_dev on the candidate-first (any_ms) graph so XGrammar + penalties
        // stay 100% inside Candidate-First CUDA Graph with ZERO Eager fallback (U8)!
        Tensor tcnt_t = any_ms
                            ? Tensor(token_counts_dev.span(), DType::I32,
                                     {static_cast<std::int32_t>(cfg.text.vocab_size),
                                      max_active_seqs})
                            : Tensor{};

        if (si.coupled && si.domain_any_ms) { any_ms = true; }
        const bool use_graph = cmd.use_graph && bcfg.enable_graph && !is_zero_src &&
                               !(si.coupled && (si.max_tokens > T || si.max_samp > B));
        // Distinct graph key encodes fast-greedy vs stochastic/masked so both can stay cached!
        const common::DecodeGraphKey gkey{
            static_cast<std::uint32_t>(B),
            static_cast<std::uint32_t>(W),
            any_ms, // reuse bool slot to separate fast-greedy vs full-vocab candidate graph!
        };

        auto run_body = [&]() {
            if (!is_spec) {
                Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
                ops::resolve_prev_tokens(d_host_tok, ltok_t, d_rows, d_gpuprev, tok_b, exec);

                Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
                Tensor raw_b(g_raw_h.memory_span(), DType::BF16, {H, B});
                Tensor dfc_b{};
                if (dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
                    const std::int32_t nt =
                        static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
                    dfc_b = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, B});
                }

                // Capture prev continuation_hidden BEFORE main forward overwrites it
                Tensor prev_h{};
                if (weights.owns_lm_head && mtp_exec != nullptr) {
                    prev_h = Tensor(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
                    ops::gather_state_field(state_view,
                                            ctx_layout.state_field(ctx_layout.continuation_field_idx),
                                            0, d_live, prev_h, exec);
                }

                BatchedTextStepInput bin{};
                bin.token_ids          = tok_b.view({1, B});
                bin.positions          = d_pos.view({1, B});
                bin.valid_columns      = d_live;
                bin.table_rows         = d_rows;
                bin.main_kv            = main_kv;
                bin.state              = state_view;
                bin.dflash_captures    = dfc_b;
                bin.residual_out       = (mtp_exec != nullptr) ? raw_b : Tensor{};
                bin.microbatch_id      = cmd.microbatch_id;
                bin.slot_tokens        = si.coupled ? std::max(B, si.max_tokens) : B;
                bin.graph_capture_mode = use_graph;
                bin.zero_source        = is_zero_src;
                text_exec.forward_batched(bin, norm_b, ws, exec);

                if (weights.owns_lm_head) {
                    if (mtp_exec != nullptr) {
                        ops::scatter_state_field(
                            raw_b, state_view,
                            ctx_layout.state_field(ctx_layout.continuation_field_idx), 0, d_live,
                            exec);
                        MtpStepInput min{};
                        min.token_ids          = tok_b.view({1, B});
                        min.conditioning       = prev_h;
                        min.embedding_enabled  = d_emben;
                        min.positions          = d_ppos.view({1, B});
                        min.valid_columns      = d_live;
                        min.table_rows         = d_rows;
                        min.mtp_kv             = mtp_kv;
                        min.slot_tokens        = si.coupled ? std::max(B, si.max_mtp_pairs) : B;
                        min.graph_capture_mode = use_graph;
                        min.zero_source        = is_zero_src;
                        Tensor dummy_norm{};
                        mtp_exec->forward_batched(min, dummy_norm, nullptr, ws, exec);
                    }
                    if (dflash_exec != nullptr && dfc_b.data != nullptr) {
                        dflash_exec->materialize_prefix(dfc_b, d_pos.view({1, B}), d_live, d_rows,
                                                        0, 1, state_view, df_full_ptr, ws, exec);
                    }
                    Tensor out_b(g_out_tokens.memory_span(), DType::I32, {B});
                    if (si.coupled && vtp_replicas > 1U && si.max_samp > B) {
                        auto psc       = ws.scope();
                        const std::int32_t Bs = si.max_samp;
                        Tensor nh_pad  = ws.alloc_tensor(DType::BF16, {H, Bs});
                        Tensor pos_pad = ws.alloc_tensor(DType::I32, {Bs});
                        Tensor liv_pad = ws.alloc_tensor(DType::I32, {Bs});
                        Tensor out_pad = ws.alloc_tensor(DType::I32, {Bs});
                        zero_device_bytes_kernel_async(nh_pad.memory_span(), exec);
                        zero_device_bytes_kernel_async(pos_pad.memory_span(), exec);
                        zero_device_bytes_kernel_async(liv_pad.memory_span(), exec);
                        copy_bytes_async(nh_pad.memory_span().subspan(0, norm_b.bytes()),
                                         norm_b.const_memory_span(), exec);
                        copy_bytes_async(pos_pad.memory_span().subspan(0, d_pos.bytes()),
                                         d_pos.const_memory_span(), exec);
                        copy_bytes_async(liv_pad.memory_span().subspan(0, d_live.bytes()),
                                         d_live.const_memory_span(), exec);
                        vocab_exec.sample_step(nh_pad, weights.output_head.weight,
                                               any_ms ? d_scfg : nullptr, pos_pad, liv_pad, Tensor{},
                                               Tensor{}, !any_ms, ops::kSamplePurposeDecode, out_pad,
                                               Tensor{}, ws, exec);
                        copy_bytes_async(out_b.memory_span(),
                                         out_pad.const_memory_span().subspan(0, out_b.bytes()), exec);
                    } else {
                        vocab_exec.sample_step(norm_b, weights.output_head.weight,
                                               any_ms ? d_scfg : nullptr, d_pos, d_live, Tensor{},
                                               Tensor{}, !any_ms, ops::kSamplePurposeDecode, out_b,
                                               Tensor{}, ws, exec);
                    }
                    ops::commit_row_tokens(out_b, Tensor{}, d_rows, d_live, ltok_t, tcnt_t,
                                           Tensor{}, Tensor{}, exec);
                }
            } else {
                // SpeculativeVerify (W = K + 1): Propose -> Verify(ReplaySSM) -> Accept -> Fold -> Commit
                const std::int32_t K = W - 1;
                Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
                ops::resolve_prev_tokens(d_host_tok, ltok_t, d_rows, d_gpuprev, anc_b, exec);

                Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
                Tensor df2_cids_v{};
                Tensor df2_pq_v{};

                if (is_zero_src) {
                    // Coupled DP2 ZeroSource SpecVerify mirror: exact same collectives, 0 active tokens!
                    if (bcfg.speculative == SpeculativeMode::Mtp && mtp_exec != nullptr &&
                        weights.owns_lm_head) {
                        Tensor z_norm = ws.alloc_tensor(DType::BF16, {H, B});
                        Tensor z_out  = ws.alloc_tensor(DType::I32, {B});
                        zero_device_bytes_kernel_async(z_norm.memory_span(), exec);
                        for (std::int32_t d = 0; d < K; ++d) {
                            MtpStepInput min{};
                            min.slot_tokens        = B;
                            min.graph_capture_mode = use_graph;
                            min.zero_source        = true;
                            Tensor dn{};
                            mtp_exec->forward_batched(min, dn, nullptr, ws, exec);
                            if (vtp_replicas > 1U) {
                                mtp_exec->propose_top1(z_norm, vocab_exec, d_pos, d_live,
                                                       bcfg.use_indexed_proposal, z_out, ws, exec);
                            }
                        }
                    }
                    BatchedTextStepInput bin{};
                    bin.slot_tokens        = T;
                    bin.microbatch_id      = cmd.microbatch_id;
                    bin.graph_capture_mode = use_graph;
                    bin.zero_source        = true;
                    Tensor dummy_n{};
                    text_exec.forward_batched(bin, dummy_n, ws, exec);
                    if (weights.owns_lm_head && vtp_replicas > 1U) {
                        Tensor z_wb = ws.alloc_tensor(DType::BF16, {H, T});
                        zero_device_bytes_kernel_async(z_wb.memory_span(), exec);
                        Tensor z_lt(g_licensed_tokens.memory_span(), DType::I32, {W, B});
                        Tensor z_lc(g_licensed_counts.memory_span(), DType::I32, {B});
                        vocab_exec.verify_and_accept(z_wb, weights.output_head.weight, d_scfg,
                                                     drafts_kb, d_ext, d_pos, d_vcol, d_live, z_lt,
                                                     z_lc, ws, exec, nullptr, nullptr, !any_ms);
                    }
                    if (bcfg.speculative == SpeculativeMode::Mtp && mtp_exec != nullptr &&
                        weights.owns_lm_head) {
                        MtpStepInput ain{};
                        ain.slot_tokens        = K * B;
                        ain.graph_capture_mode = use_graph;
                        ain.zero_source        = true;
                        Tensor dn{};
                        mtp_exec->forward_batched(ain, dn, nullptr, ws, exec);
                    }
                } else {
                if (bcfg.speculative == SpeculativeMode::Mtp && mtp_exec != nullptr &&
                    weights.owns_lm_head) {
                    Tensor cond_a(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
                    Tensor raw_a(g_mtp_raw_a.memory_span(), DType::BF16, {H, B});
                    Tensor raw_b(g_mtp_raw_b.memory_span(), DType::BF16, {H, B});
                    Tensor mnorm(g_mtp_norm.memory_span(), DType::BF16, {H, B});
                    Tensor step_tok(g_draft_step.memory_span(), DType::I32, {B});
                    Tensor pos_step(g_mtp_pos_cur.memory_span(), DType::I32, {B});

                    ops::gather_state_field(
                        state_view, ctx_layout.state_field(ctx_layout.continuation_field_idx), 0,
                        d_live, cond_a, exec);

                    // Copy prev_pos into mutable pos_step; we also prepare all W verify positions after
                    for (std::int32_t d = 0; d < K; ++d) {
                        // Compute position for MTP round d: frontier - 1 + d
                        // Use prepare_verify_inputs with dummy? Even simpler: store offset positions!
                        // Wait: for d == 0 use d_ppos (frontier - 1); for d >= 1 use d_pos + (d - 1)!
                        MtpStepInput min{};
                        min.token_ids    = (d == 0) ? anc_b.view({1, B}) : step_tok.view({1, B});
                        min.conditioning = (d == 0) ? cond_a : ((d % 2 == 1) ? raw_a : raw_b);
                        min.embedding_enabled = d_emben;
                        if (d == 0) {
                            min.positions = d_ppos.view({1, B});
                        } else if (d == 1) {
                            min.positions = d_pos.view({1, B});
                        } else {
                            // Build [W, B] positions via prepare_verify_inputs on round 1?
                            // Use verify_pos row (d - 1) after precomputing verify_pos!
                            min.positions = pos_step.view({1, B});
                        }
                        min.valid_columns      = d_live;
                        min.table_rows         = d_rows;
                        min.mtp_kv             = mtp_kv;
                        min.graph_capture_mode = use_graph;
                        min.zero_source        = is_zero_src;

                        Tensor& next_raw = (d % 2 == 0) ? raw_a : raw_b;
                        mtp_exec->forward_batched(min, mnorm, &next_raw, ws, exec);
                        mtp_exec->propose_top1(mnorm, vocab_exec, min.positions.view({B}), d_live,
                                               bcfg.use_indexed_proposal, step_tok, ws, exec);

                        // Scatter step_tok[b] into drafts_kb[d, b] (pitch = K * 4 bytes)
                        copy_rows_async(
                            drafts_kb.memory_span().subspan(static_cast<std::size_t>(d) * 4U,
                                                            drafts_kb.bytes() -
                                                                static_cast<std::size_t>(d) * 4U),
                            static_cast<std::size_t>(K) * 4U, step_tok.const_memory_span(), 4U, 4U,
                            static_cast<std::size_t>(B), exec);
                        if (d == 1 && K > 2) {
                            // Prepare verify_pos early so round d >= 2 can extract frontier + (d - 1)
                            Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
                            Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                            ops::prepare_verify_inputs(anc_b, drafts_kb, d_pos, d_ext, v_ids, v_pos,
                                                       exec);
                            copy_rows_async(pos_step.memory_span(), 4U,
                                            v_pos.const_memory_span().subspan(4U, v_pos.bytes() - 4U),
                                            static_cast<std::size_t>(W) * 4U, 4U,
                                            static_cast<std::size_t>(B), exec);
                        } else if (d >= 2 && d + 1 < K) {
                            Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                            const std::size_t col_off = static_cast<std::size_t>(d) * 4U;
                            copy_rows_async(
                                pos_step.memory_span(), 4U,
                                v_pos.const_memory_span().subspan(col_off, v_pos.bytes() - col_off),
                                static_cast<std::size_t>(W) * 4U, 4U, static_cast<std::size_t>(B),
                                exec);
                        }
                    }
                } else if (bcfg.speculative == SpeculativeMode::DFlash && dflash_exec != nullptr &&
                           weights.owns_lm_head) {
                    DFlashProposeInput din{};
                    din.anchors              = anc_b;
                    din.frontiers            = d_pos;
                    din.valid_columns        = d_vcol;
                    din.table_rows           = d_rows;
                    din.live_rows            = d_live;
                    din.state                = state_view;
                    if (df_full_ptr != nullptr) { din.full_kv = df_full_kv; }
                    din.block_width          = W;
                    din.use_indexed_proposal = bcfg.use_indexed_proposal;
                    din.sampling_configs     = d_scfg;

                    DFlashProposeOutputs dout{};
                    dout.drafts = drafts_kb;
                    if (cfg.dflash.is_v2) {
                        const std::int32_t topk =
                            static_cast<std::int32_t>(cfg.dflash.selector_top_k);
                        df2_cids_v         = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, B});
                        df2_pq_v           = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, B});
                        dout.candidate_ids = df2_cids_v;
                        dout.proposal_q    = df2_pq_v;
                        dout.confidence    = Tensor(g_df2_conf.memory_span(), DType::FP32, {K, B});
                    }
                    dflash_exec->propose_block(din, vocab_exec, dout, ws, exec);
                }

                // Under PP > 1, broadcast proposed drafts_kb backward from Stage pp-1 to Stage 0!
                if (rid.pp.size > 1U) { pp_ctrl_broadcast_backward(drafts_kb, exec); }

                // Assemble [W, B] verify_ids & verify_pos
                Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
                Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                ops::prepare_verify_inputs(anc_b, drafts_kb, d_pos, d_ext, v_ids, v_pos, exec);

                // Target forward with ReplaySSM recording!
                Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
                Tensor raw_wb(g_raw_h.memory_span(), DType::BF16, {H, T});
                Tensor dfc_wb{};
                if (dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
                    const std::int32_t nt =
                        static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
                    dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, T});
                }

                ops::LinearReplayRecordView replay_view{};
                const ops::LinearReplayRecordView* replay_ptr = nullptr;
                if (replay_layout.total_bytes > 0U && replay_backing.size() >= replay_layout.total_bytes) {
                    replay_view = ops::bind_linear_replay_records(replay_backing.span(),
                                                                  replay_layout.with_width(W));
                    replay_ptr  = &replay_view;
                }

                BatchedTextStepInput bin{};
                bin.token_ids          = v_ids;
                bin.positions          = v_pos;
                bin.valid_columns      = d_vcol;
                bin.table_rows         = d_rows;
                bin.main_kv            = main_kv;
                bin.state              = state_view;
                bin.replay_records     = replay_ptr;
                bin.dflash_captures    = dfc_wb;
                bin.residual_out       = (mtp_exec != nullptr) ? raw_wb : Tensor{};
                bin.microbatch_id      = cmd.microbatch_id;
                bin.graph_capture_mode = use_graph;
                bin.zero_source        = is_zero_src;
                text_exec.forward_batched(bin, norm_wb, ws, exec);

                Tensor lic_tok(g_licensed_tokens.memory_span(), DType::I32, {W, B});
                Tensor lic_cnt(g_licensed_counts.memory_span(), DType::I32, {B});
                if (weights.owns_lm_head) {
                    vocab_exec.verify_and_accept(
                        norm_wb, weights.output_head.weight, d_scfg, drafts_kb, d_ext, d_pos,
                        d_vcol, d_live, lic_tok, lic_cnt, ws, exec,
                        (df2_cids_v.data != nullptr) ? &df2_cids_v : nullptr,
                        (df2_pq_v.data != nullptr) ? &df2_pq_v : nullptr, !any_ms);
                }

                // Under PP > 1, broadcast accepted lic_cnt backward so Stage 0 folds its GDN state!
                if (rid.pp.size > 1U) { pp_ctrl_broadcast_backward(lic_cnt, exec); }

                // Single-launch ReplaySSM fold for all local GDN layers on EVERY stage!
                if (replay_ptr != nullptr) {
                    text_exec.fold_speculative_state(*replay_ptr, state_view, lic_cnt, exec);
                }

                if (weights.owns_lm_head) {
                    Tensor commit_col(g_commit_col.memory_span(), DType::I32, {B});
                    Tensor accept_cnt(g_accept_cnt.memory_span(), DType::I32, {B});
                    ops::commit_row_tokens(lic_tok, lic_cnt, d_rows, d_live, ltok_t, tcnt_t,
                                           commit_col, accept_cnt, exec);

                    if (mtp_exec != nullptr) {
                        // Save continuation_hidden at column (licensed_count - 1)
                        ops::scatter_state_batch_columns(
                            raw_wb.view({H, W, B}), commit_col, state_view,
                            ctx_layout.state_field(ctx_layout.continuation_field_idx), 0, exec);
                        // Exact 1-layer target-conditioned MTP KV alignment for accepted columns 0..a-1!
                        // Note: raw_wb[:, 0..K-1, b] is target hidden for positions frontier..frontier+K-1
                        // paired with drafts_kb[0..K-1, b] -> only columns < accept_cnt[b] write mtp_kv!
                        Tensor align_cond = ws.alloc_tensor(DType::BF16, {H, K * B});
                        Tensor align_pos  = ws.alloc_tensor(DType::I32, {K, B});
                        const std::size_t k_col_bytes =
                            static_cast<std::size_t>(K) * static_cast<std::size_t>(H) * 2U;
                        const std::size_t w_col_bytes =
                            static_cast<std::size_t>(W) * static_cast<std::size_t>(H) * 2U;
                        copy_rows_async(align_cond.memory_span(), k_col_bytes,
                                        raw_wb.const_memory_span(), w_col_bytes, k_col_bytes,
                                        static_cast<std::size_t>(B), exec);
                        copy_rows_async(align_pos.memory_span(), static_cast<std::size_t>(K) * 4U,
                                        v_pos.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                                        static_cast<std::size_t>(K) * 4U,
                                        static_cast<std::size_t>(B), exec);

                        Tensor emb_en_kb = meta_tensor(meta_layout.emb_enabled_off, DType::I32,
                                                       {K * B});
                        MtpStepInput ain{};
                        ain.token_ids          = drafts_kb;
                        ain.conditioning       = align_cond;
                        ain.embedding_enabled  = emb_en_kb;
                        ain.positions          = align_pos;
                        ain.valid_columns      = accept_cnt;
                        ain.table_rows         = d_rows;
                        ain.mtp_kv             = mtp_kv;
                        ain.graph_capture_mode = use_graph;
                        ain.zero_source        = is_zero_src;
                        Tensor dummy_norm{};
                        mtp_exec->forward_batched(ain, dummy_norm, nullptr, ws, exec);
                    }

                    if (dflash_exec != nullptr && dfc_wb.data != nullptr) {
                        dflash_exec->materialize_prefix(dfc_wb, v_pos, lic_cnt, d_rows, 0,
                                                        static_cast<std::uint32_t>(W), state_view,
                                                        df_full_ptr, ws, exec);
                    }
                }
                } // end !is_zero_src
            }
        };

        if (use_graph) {
            graph_suite.run_or_capture(gkey, exec, run_body);
        } else {
            run_body();
        }

        // Copy outputs async D2H to ctx.output_staging
        slot_had_output[cmd.flight_slot] = (weights.owns_lm_head && B_act > 0);
        if (weights.owns_lm_head && B_act > 0) {
            if (!is_spec) {
                copy_bytes_async(
                    ctx.output_staging.subspan(0, static_cast<std::size_t>(B_act) * sizeof(std::int32_t)),
                    g_out_tokens.const_memory_span().subspan(
                        0, static_cast<std::size_t>(B_act) * sizeof(std::int32_t)),
                    exec);
            } else {
                const std::size_t tok_bytes =
                    static_cast<std::size_t>(W) * static_cast<std::size_t>(B_act) * sizeof(std::int32_t);
                const std::size_t cnt_bytes =
                    static_cast<std::size_t>(B_act) * sizeof(std::int32_t);
                copy_bytes_async(ctx.output_staging.subspan(0, tok_bytes),
                                 g_licensed_tokens.const_memory_span().subspan(0, tok_bytes), exec);
                copy_bytes_async(ctx.output_staging.subspan(tok_bytes, cnt_bytes),
                                 g_licensed_counts.const_memory_span().subspan(0, cnt_bytes), exec);
            }
        }
        return false;
    }

    bool execute_step(const GpuStepContext& ctx) override {
        const auto si = analyze_envelope(ctx);
        if (ctx.command.mode == model::StepMode::Prefill) { return execute_prefill(ctx, si); }
        return execute_batched_step(ctx, si);
    }

    std::vector<model::SequenceStepOutput>
    decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) override {
        std::vector<model::SequenceStepOutput> out;
        if (!weights.owns_lm_head || cmd.mode == model::StepMode::ZeroSource ||
            cmd.mode == model::StepMode::Idle || cmd.work.empty()) {
            return out;
        }
        if (cmd.mode == model::StepMode::Prefill) {
            const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data);
            std::size_t idx  = 0;
            for (const auto& w : cmd.work) {
                if (!w.sample || w.input_tokens.empty()) { continue; }
                model::SequenceStepOutput o{};
                o.request_id = w.request_id;
                o.seq_id     = w.seq_id;
                o.generated_tokens.push_back(toks[idx++]);
                out.push_back(std::move(o));
            }
            return out;
        }
        if (cmd.mode == model::StepMode::Decode) {
            const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data);
            out.reserve(cmd.work.size());
            for (std::size_t b = 0; b < cmd.work.size(); ++b) {
                model::SequenceStepOutput o{};
                o.request_id = cmd.work[b].request_id;
                o.seq_id     = cmd.work[b].seq_id;
                o.generated_tokens.push_back(toks[b]);
                out.push_back(std::move(o));
            }
            return out;
        }
        if (cmd.mode == model::StepMode::SpeculativeVerify) {
            const std::int32_t W = static_cast<std::int32_t>(cmd.verify_width);
            const std::size_t B  = cmd.work.size();
            const auto* ltoks    = reinterpret_cast<const std::int32_t*>(staging.data);
            const auto* lcnts =
                reinterpret_cast<const std::int32_t*>(staging.data + W * B * sizeof(std::int32_t));
            out.reserve(B);
            for (std::size_t b = 0; b < B; ++b) {
                const auto& w          = cmd.work[b];
                const std::int32_t cnt = std::clamp(lcnts[b], 1, W);
                const std::uint32_t k_prop =
                    std::min<std::uint32_t>(w.draft_budget, static_cast<std::uint32_t>(W - 1));
                model::SequenceStepOutput o{};
                o.request_id      = w.request_id;
                o.seq_id          = w.seq_id;
                o.proposed_drafts = k_prop;
                o.accepted_drafts = static_cast<std::uint32_t>(std::max(0, cnt - 1));
                for (std::int32_t j = 0; j < cnt; ++j) {
                    o.generated_tokens.push_back(ltoks[b * static_cast<std::size_t>(W) + j]);
                }
                out.push_back(std::move(o));
            }
            return out;
        }
        return out;
    }

    void on_release_sequence(std::uint32_t /*replica_id*/, context::SequenceId seq_id) override {
        vision_store.release_sequence(seq_id);
    }
};

} // namespace

struct Qwen35Backend::Impl {
    Qwen35BackendConfig config;
    Qwen35Config model_cfg;
    model::ExecutionTopology topo;
    DeviceContext dev_ctx;
    Qwen35ContextLayout ctx_layout;
    Qwen35Weights weights;
    std::shared_ptr<const text::Tokenizer> tok;

    // Multi-rank collective groups & PP links
    std::shared_ptr<std::atomic<bool>> comm_stop = std::make_shared<std::atomic<bool>>(false);
    std::vector<std::unique_ptr<comm::CollectiveGroup>> comm_groups;
    std::unique_ptr<comm::PpStageLink> pp_prev_link;
    std::unique_ptr<comm::PpStageLink> pp_next_link;
    std::unique_ptr<common::StageProgramRuntime> stage_rt;
    std::optional<ExecutionView> pipeline_exec_storage;

    // Optional host-offload ExpertCache + deduplicated MoE backend pool
    std::vector<ExpertBankSource> offload_sources;
    std::unique_ptr<ExpertCache> expert_cache;
    std::vector<std::unique_ptr<comm::MoeBackend>> moe_pool;
    ParallelCommBindings comm_bindings{};

    // Executors
    std::unique_ptr<Qwen35TextExecutor> text_exec;
    std::unique_ptr<Qwen35MtpExecutor> mtp_exec;
    std::unique_ptr<Qwen35DFlashExecutor> dflash_exec;
    std::unique_ptr<common::CoupledVocabExecutor> vocab_exec;
    std::unique_ptr<qwen::vision::QwenVisionEncoder> vision_encoder;
    VisionItemStore vision_store;
    common::DecodeGraphSuite graph_suite;

    // Zone 2 & Zone 3 GPU backing buffers
    DeviceBuffer aux_dev;
    FixedAuxPool aux_pool;
    DeviceBuffer ws_dev;
    WorkspaceArena ws_arena;
    ops::LinearReplayRecordLayout replay_layout{};
    DeviceBuffer replay_backing;
    DeviceBuffer last_tokens_dev;
    DeviceBuffer token_counts_dev;
    std::vector<bool> row_penalties_zeroed;
    StepMetaLayout meta_layout{};
    std::vector<PinnedHostBuffer> slot_meta_pinned;
    DeviceBuffer fixed_meta_dev;
    DeviceBuffer graph_scratch_dev;
    DeviceBuffer ragged_meta_dev;
    std::vector<PinnedHostBuffer> slot_ragged_meta_pinned;
    ArenaBacking zone3_device_arena;
    ThreeZoneMemoryBudget mem_budget{};

    std::unique_ptr<Qwen35StepExecutor> step_executor;
    std::unique_ptr<GpuExecutionBackend> gpu_backend;
    engine::EngineConfig eng_cfg{};
    std::uint32_t actual_kv_capacity_tokens = 0;

    explicit Impl(const Qwen35BackendConfig& cfg_in)
        : config(cfg_in),
          topo(model::build_topology(cfg_in.parallel)),
          dev_ctx(cfg_in.device_id) {
        if (config.artifact_path.empty()) {
            throw std::invalid_argument("Qwen35Backend: artifact_path is empty");
        }
        artifact::Reader reader(config.artifact_path);
        if (!is_qwen3_5_artifact(reader)) {
            throw std::invalid_argument("Qwen35Backend: artifact is not Qwen3.5");
        }
        model_cfg = parse_config(reader);

        // Normalize speculative config against artifact capabilities
        if (config.speculative == SpeculativeMode::Mtp && !model_cfg.mtp.present) {
            log::warn("qwen3_5", "MTP requested but absent in artifact; falling back to None");
            config.speculative  = SpeculativeMode::None;
            config.draft_tokens = 0;
        }
        if (config.speculative == SpeculativeMode::DFlash && !model_cfg.dflash.present) {
            log::warn("qwen3_5", "DFlash requested but absent in artifact; falling back to None");
            config.speculative  = SpeculativeMode::None;
            config.draft_tokens = 0;
        }
        if (config.speculative == SpeculativeMode::Mtp && config.draft_tokens == 0U) {
            config.draft_tokens = 3U;
        }
        if (config.speculative == SpeculativeMode::DFlash && config.draft_tokens == 0U) {
            config.draft_tokens = 7U;
        }
        if (config.speculative == SpeculativeMode::None) { config.draft_tokens = 0U; }

        const auto& rid          = topo.rank(config.rank);
        const bool enable_mtp    = (config.speculative == SpeculativeMode::Mtp);
        const bool enable_dflash = (config.speculative == SpeculativeMode::DFlash);
        const bool offload_moe   = (model_cfg.text.is_moe && config.expert_cache_bytes > 0U &&
                                    rid.ep.size == 1U);

        // 1. Initialize multi-rank collectives (if world_size > 1)
        init_comm_groups();

        // 2. Load weights via ParallelWeightLoader
        Qwen35LoadOptions lopts{};
        lopts.load_vision         = config.enable_vision && model_cfg.vision.has_value();
        lopts.load_mtp            = enable_mtp;
        lopts.load_dflash         = enable_dflash;
        lopts.load_proposal       = (enable_mtp || enable_dflash) && config.use_indexed_proposal &&
                                    model_cfg.text.has_indexed_proposal;
        lopts.offload_moe_experts = offload_moe;

        auto upload_exec = dev_ctx.compute_view();
        weights = load_weights(reader, model_cfg, topo, config.rank, config.device_id, upload_exec,
                               lopts);
        dev_ctx.synchronize(StreamDomain::Compute);

        tok = std::make_shared<text::Tokenizer>(
            text::TokenizerResources{weights.resources.tokenizer_json,
                                     weights.resources.tokenizer_config_json});

        // 3. Build L3 ContextSchema
        ContextBuildOptions copts{};
        copts.model_id        = config.model_id;
        copts.kv_quant        = config.kv_quant;
        copts.block_tokens    = 64U;
        copts.gdn_state_dtype = config.gdn_state_dtype;
        copts.enable_mtp      = enable_mtp;
        copts.enable_dflash   = enable_dflash;
        ctx_layout            = build_context_layout(model_cfg, topo, config.rank, copts);

        // 4. Optional ExpertCache + deduplicated MoE backends
        const std::int32_t max_w =
            std::max<std::int32_t>(1, static_cast<std::int32_t>(config.draft_tokens + 1U));
        const std::int32_t max_b =
            std::max<std::int32_t>(1, static_cast<std::int32_t>(config.max_batch_size));
        const std::int32_t max_tok =
            std::max<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens),
                                   max_b * max_w);

        if (model_cfg.text.is_moe) {
            if (offload_moe) { init_expert_cache(); }
            init_moe_backends(max_tok, offload_moe);
        }

        // 5. Build executors
        text_exec = std::make_unique<Qwen35TextExecutor>(model_cfg, ctx_layout, weights, topo,
                                                         config.rank, comm_bindings, max_tok, max_b);
        if (enable_mtp && weights.mtp.loaded) {
            mtp_exec = std::make_unique<Qwen35MtpExecutor>(
                model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings, max_tok, max_b);
        }
        if (enable_dflash && weights.dflash.loaded) {
            dflash_exec = std::make_unique<Qwen35DFlashExecutor>(
                model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings, max_tok, max_b);
        }
        if (weights.vision.has_value() && model_cfg.vision.has_value()) {
            vision_encoder = std::make_unique<qwen::vision::QwenVisionEncoder>(
                *model_cfg.vision, std::move(*weights.vision));
        }

        common::CoupledVocabConfig vcfg{};
        vcfg.vocab_size  = static_cast<std::int32_t>(model_cfg.text.vocab_size);
        vcfg.shard_begin = weights.vocab_shard_begin;
        vcfg.shard_rows  = weights.owns_lm_head ? weights.vocab_shard_rows
                                                : static_cast<std::int32_t>(model_cfg.text.vocab_size);
        const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
        vcfg.vtp_rank                 = rid.vocab_tp.rank;
        vcfg.vtp_size                 = rid.vocab_tp.size;
        vcfg.vtp_replicas =
            (rid.vocab_tp.size > rep_stage) ? (rid.vocab_tp.size / rep_stage) : 1U;
        vcfg.hidden_size = static_cast<std::int32_t>(model_cfg.text.hidden_size);
        vcfg.max_batch   = max_b;
        vcfg.max_width   = max_w;
        vcfg.lm_head_qtype =
            weights.owns_lm_head ? weights.output_head.weight.qtype : QType::BF16;
        vcfg.lm_head_layout =
            weights.owns_lm_head ? weights.output_head.weight.layout : QuantLayout::Contiguous;
        vcfg.policy    = weights.owns_lm_head ? weights.output_head.policy
                                              : ops::ActivationPolicy::A16Only;
        vcfg.vtp_group = comm_bindings.vtp_group;
        vocab_exec     = std::make_unique<common::CoupledVocabExecutor>(vcfg);

        // 6. Allocate Zone 2 (FixedAuxPool + WorkspaceArena + Graph I/O + ReplaySSM)
        const std::uint32_t max_seqs =
            std::max<std::uint32_t>(config.max_batch_size * 2U, 16U);
        const std::uint32_t max_pages =
            (config.max_context_tokens + ctx_layout.compiled.block_tokens - 1U) /
                ctx_layout.compiled.block_tokens +
            2U;

        FixedAuxPoolSpec aux_spec{};
        aux_spec.schema            = ctx_layout.compiled;
        aux_spec.max_active_seqs   = max_seqs;
        aux_spec.max_logical_pages = max_pages;
        aux_spec.cp_size           = topo.rank(config.rank).kv_cp.size;
        const auto aux_plan        = plan_fixed_aux_pool(aux_spec);
        aux_dev                    = DeviceBuffer(config.device_id, std::max<std::size_t>(256, aux_plan.device_bytes));
        aux_pool                   = FixedAuxPool(aux_plan, aux_dev.span());
        initialize_fixed_aux_page_tables(aux_pool, upload_exec);

        std::size_t ws_bytes = text_exec->workspace_bytes(max_tok, max_b);
        if (mtp_exec) { ws_bytes = std::max(ws_bytes, mtp_exec->workspace_bytes(max_tok, max_b)); }
        if (dflash_exec) {
            ws_bytes = std::max(ws_bytes, dflash_exec->workspace_bytes(max_tok, max_b));
        }
        if (vision_encoder) { ws_bytes = std::max(ws_bytes, vision_encoder->workspace_bytes(4096)); }
        ws_bytes = std::max(ws_bytes, common::CoupledVocabExecutor::workspace_bytes(vcfg));
        ws_bytes = align_up(ws_bytes + (std::size_t{16} << 20), 256U);
        ws_dev   = DeviceBuffer(config.device_id, ws_bytes);
        ws_arena = WorkspaceArena(ws_dev.span());

        if (max_w > 1 && ctx_layout.local_gdn_layers > 0U) {
            ops::LinearReplayRecordSpec rspec{};
            rspec.kind            = ops::LinearReplayKind::Gdn;
            rspec.layers          = static_cast<std::int32_t>(ctx_layout.local_gdn_layers);
            rspec.record_capacity = max_b;
            rspec.width           = max_w;
            rspec.conv_channels   = static_cast<std::int32_t>(ctx_layout.local_gdn_conv_ch);
            rspec.geometry        = ops::LinearAttentionGeometry{
                static_cast<std::int32_t>(model_cfg.text.linear_key_head_dim),
                static_cast<std::int32_t>(model_cfg.text.linear_value_head_dim),
                static_cast<std::int32_t>(ctx_layout.local_gdn_key_heads),
                static_cast<std::int32_t>(ctx_layout.local_gdn_value_heads),
            };
            rspec.normalize_qk = true;
            replay_layout      = ops::plan_linear_replay_records(rspec);
            replay_backing     = DeviceBuffer(config.device_id, replay_layout.total_bytes);
        }

        last_tokens_dev = DeviceBuffer(config.device_id, max_seqs * sizeof(std::int32_t));
        zero_device_bytes_kernel_async(last_tokens_dev.span(), upload_exec);

        const std::size_t tc_bytes =
            static_cast<std::size_t>(model_cfg.text.vocab_size) * max_seqs * sizeof(std::int32_t);
        token_counts_dev = DeviceBuffer(config.device_id, tc_bytes);
        zero_device_bytes_kernel_async(token_counts_dev.span(), upload_exec);
        row_penalties_zeroed.assign(max_seqs, true);

        meta_layout = StepMetaLayout::build(max_b, max_w,
                                            static_cast<std::int32_t>(model_cfg.text.vocab_size));
        fixed_meta_dev = DeviceBuffer(config.device_id, meta_layout.total_bytes);
        slot_meta_pinned.reserve(kMaxFlightSlots);
        for (std::uint32_t i = 0; i < kMaxFlightSlots; ++i) {
            slot_meta_pinned.emplace_back(meta_layout.total_bytes);
        }

        const std::size_t gscratch_bytes = Qwen35StepExecutor::required_graph_scratch_bytes(
            model_cfg, max_b, max_w, mtp_exec != nullptr, dflash_exec != nullptr);
        graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);

        const std::size_t rmeta_bytes =
            align_up(static_cast<std::size_t>(max_tok) * 6U * sizeof(std::int32_t) +
                         static_cast<std::size_t>(max_seqs) * 32U + 4096U,
                     256U);
        ragged_meta_dev    = DeviceBuffer(config.device_id, rmeta_bytes);
        slot_ragged_meta_pinned.reserve(kMaxFlightSlots);
        for (std::uint32_t i = 0; i < kMaxFlightSlots; ++i) {
            slot_ragged_meta_pinned.emplace_back(rmeta_bytes);
        }

        dev_ctx.synchronize(StreamDomain::Compute);

        // 7. Zone 3 deterministic memory budget (honors DGX Spark shared_physical_memory!)
        const auto mem_snap = device_memory_snapshot(config.device_id);
        const auto& props   = dev_ctx.properties();
        MemoryBudgetInputs mbi{};
        // Since Zone 1 + Zone 2 are already resident, free_bytes is exact remaining VRAM!
        mbi.total_usable_bytes     = mem_snap.available_bytes();
        mbi.zone1_weight_bytes     = 0;
        mbi.zone2_workspace_bytes  = 0;
        mbi.zone2_fixed_aux_bytes  = 0;
        // Keep generous WDDM/CUDA-graph headroom on discrete GPUs (>=20 GiB -> 1.5 GiB reserve)
        // so resident weights never silently spill over PCIe into shared system RAM.
        const std::size_t discrete_safety =
            (props.total_global_mem >= (std::size_t{20} << 30)) ? (std::size_t{1536} << 20)
                                                                : (std::size_t{512} << 20);
        mbi.safety_margin_bytes    = props.shared_physical_memory ? (std::size_t{2} << 30)
                                                                  : discrete_safety;
        mbi.shared_physical_memory = props.shared_physical_memory;
        mbi.shared_os_cpu_reserve  = std::size_t{10} << 30; // Keep 10 GiB headroom on Spark!

        // Compute optional explicit cap from kv_capacity_tokens
        const std::size_t main_page_bytes =
            ctx_layout.compiled.paged_tracks[ctx_layout.main_kv_track_id].record_bytes;
        const std::size_t est_states = std::min<std::size_t>(static_cast<std::size_t>(max_b), 8U) + 2U;
        const std::size_t state_slab_bytes =
            align_up(ctx_layout.compiled.device_state_bytes * est_states, context::kChunkBytes);
        if (config.kv_capacity_tokens > 0U) {
            const std::size_t req_blocks =
                (config.kv_capacity_tokens + ctx_layout.compiled.block_tokens - 1U) /
                ctx_layout.compiled.block_tokens;
            const std::size_t per_blk_total =
                main_page_bytes +
                (ctx_layout.mtp_kv_track_id != UINT32_MAX
                     ? ctx_layout.compiled.paged_tracks[ctx_layout.mtp_kv_track_id].record_bytes
                     : 0U) +
                (ctx_layout.dflash_full_kv_track_id != UINT32_MAX
                     ? ctx_layout.compiled.paged_tracks[ctx_layout.dflash_full_kv_track_id]
                           .record_bytes
                     : 0U);
            const std::size_t needed =
                align_up(req_blocks * per_blk_total + state_slab_bytes + (std::size_t{16} << 20),
                         context::kChunkBytes);
            mbi.max_zone3_device_bytes = needed;
        } else if (config.max_zone3_device_bytes > 0U) {
            mbi.max_zone3_device_bytes = config.max_zone3_device_bytes;
        }
        mem_budget = plan_three_zone_memory(mbi);
        // Under multi-rank execution, agree on min(zone3_device_bytes) across all ranks so
        // EngineCore (on Rank 0) never allocates offsets past a peer rank's arena!
        if (topo.world_size() > 1U && config.bootstrap != nullptr) {
            std::vector<std::byte> my_b(sizeof(std::uint64_t));
            const std::uint64_t z3_u64 = static_cast<std::uint64_t>(mem_budget.zone3_device_bytes);
            std::memcpy(my_b.data(), &z3_u64, sizeof(z3_u64));
            constexpr model::GroupId kZone3SyncGroupId = 0xFFFFFFFEU;
            auto all_b = config.bootstrap->exchange_group_endpoints(
                kZone3SyncGroupId, topo.world_size(), config.rank, my_b, 30000);
            std::uint64_t min_z3 = z3_u64;
            for (const auto& b : all_b) {
                if (b.size() >= sizeof(std::uint64_t)) {
                    std::uint64_t v = 0;
                    std::memcpy(&v, b.data(), sizeof(v));
                    min_z3 = std::min(min_z3, v);
                }
            }
            mem_budget.zone3_device_bytes = static_cast<std::size_t>(min_z3);
        }
        if (mem_budget.zone3_device_bytes < context::kChunkBytes * 4U) {
            throw std::runtime_error("Qwen35Backend: insufficient GPU memory for Zone 3 KV arena");
        }
        zone3_device_arena = ArenaBacking(MemoryKind::Device, config.device_id,
                                          mem_budget.zone3_device_bytes,
                                          ArenaBackingKind::DirectMalloc);
        zero_device_bytes_kernel_async(zone3_device_arena.span(), upload_exec);
        dev_ctx.synchronize(StreamDomain::Compute);

        // Compute effective KV capacity tokens for logging
        const std::size_t per_blk_all =
            main_page_bytes +
            (ctx_layout.mtp_kv_track_id != UINT32_MAX
                 ? ctx_layout.compiled.paged_tracks[ctx_layout.mtp_kv_track_id].record_bytes
                 : 0U) +
            (ctx_layout.dflash_full_kv_track_id != UINT32_MAX
                 ? ctx_layout.compiled.paged_tracks[ctx_layout.dflash_full_kv_track_id].record_bytes
                 : 0U);
        const std::size_t usable_kv_bytes =
            mem_budget.zone3_device_bytes > state_slab_bytes
                ? (mem_budget.zone3_device_bytes - state_slab_bytes)
                : 0U;
        const std::size_t approx_blocks =
            per_blk_all > 0U ? (usable_kv_bytes / per_blk_all) : 0U;
        actual_kv_capacity_tokens =
            static_cast<std::uint32_t>(approx_blocks * ctx_layout.compiled.block_tokens);

        // 8. Wire Qwen35StepExecutor + GpuExecutionBackend
        step_executor = std::make_unique<Qwen35StepExecutor>(
            config, model_cfg, ctx_layout, weights, topo, config.rank, dev_ctx, comm_bindings,
            *text_exec, mtp_exec.get(),
            dflash_exec.get(), *vocab_exec, vision_encoder.get(), vision_store, graph_suite,
            replay_layout, replay_backing, last_tokens_dev, token_counts_dev, row_penalties_zeroed,
            meta_layout, slot_meta_pinned, fixed_meta_dev, graph_scratch_dev, ragged_meta_dev,
            slot_ragged_meta_pinned, static_cast<std::int32_t>(max_seqs));

        GpuExecutionBackendConfig gcfg{};
        gcfg.max_flight_slots        = kMaxFlightSlots;
        gcfg.output_staging_bytes    = align_up(static_cast<std::size_t>(max_b) *
                                                    static_cast<std::size_t>(max_w + 1) *
                                                    sizeof(std::int32_t) +
                                                    4096U,
                                                256U);
        gcfg.scatter_capacity_per_slot = std::max<std::size_t>(8192U, max_pages * 4U);
        gcfg.state_image_bytes       = ctx_layout.compiled.device_state_bytes;
        gcfg.local_replica_id        = rid.dp.rank;
        gcfg.local_cp_rank           = rid.kv_cp.rank;
        gcfg.execute_zero_source     = (topo.world_size() > 1U);

        gpu_backend = std::make_unique<GpuExecutionBackend>(
            dev_ctx, zone3_device_arena, nullptr, aux_pool, ws_arena, *step_executor, gcfg);

        // 9. Populate EngineConfig for L4 EngineCore / ServingRuntime
        build_engine_config(max_seqs, max_pages);

        log::info("qwen3_5",
                  "loaded " + config.artifact_path + " (rank=" + std::to_string(config.rank) + "/" +
                      std::to_string(topo.world_size()) + ", weights=" +
                      std::to_string(weights.device_weight_bytes() >> 20) + " MiB, ws=" +
                      std::to_string(ws_bytes >> 20) + " MiB, zone3=" +
                      std::to_string(mem_budget.zone3_device_bytes >> 20) + " MiB, kv_cap~=" +
                      std::to_string(actual_kv_capacity_tokens) + " tok, spec=" +
                      std::to_string(static_cast<int>(config.speculative)) + " K=" +
                      std::to_string(config.draft_tokens) + ", graph=" +
                      (config.enable_graph ? "on" : "off") + ")");
    }

    ~Impl() {
        comm_stop->store(true, std::memory_order_release);
        gpu_backend.reset();
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (auto& g : comm_groups) {
            if (g) { g->close(dl); }
        }
    }

    void init_comm_groups() {
        const auto& rid = topo.rank(config.rank);
        if (topo.world_size() <= 1U) { return; }
        if (config.bootstrap == nullptr) {
            throw std::invalid_argument("Qwen35Backend: world_size > 1 requires BootstrapClient");
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        std::unordered_map<model::GroupId, comm::CollectiveGroup*> by_id;

        auto get_role_group = [&](std::string_view role) -> comm::CollectiveGroup* {
            const auto gid_opt = topo.role_group(role, config.rank);
            if (!gid_opt.has_value()) { return nullptr; }
            const model::GroupId gid = *gid_opt;
            if (auto it = by_id.find(gid); it != by_id.end()) { return it->second; }
            const auto& desc = topo.group(gid);
            if (desc.members.size() <= 1U) { return nullptr; }
            const std::uint32_t lrank = desc.index(config.rank);

            comm::CommGroupCreateParams params{};
            params.description      = desc;
            params.local_group_rank = lrank;
            params.device_id        = config.device_id;
            params.locality         = rid.locality;
            params.policy           = config.comm_policy;
            params.stop             = comm_stop;

            auto plugin = comm::CommBackendRegistry::instance().select(params);
            if (!plugin) {
                throw std::runtime_error("Qwen35Backend: no comm plugin for role " +
                                         std::string(role));
            }
            auto grp   = plugin->create_group(params);
            auto ep    = grp->local_endpoint();
            auto peers = config.bootstrap->exchange_group_endpoints(
                desc.id, static_cast<std::uint32_t>(desc.members.size()), lrank, ep, 30000);
            grp->connect(peers, deadline);
            const auto view = dev_ctx.view(desc.stream_domain);
            grp->warmup(&view);
            auto* raw = grp.get();
            comm_groups.push_back(std::move(grp));
            by_id.emplace(gid, raw);
            return raw;
        };

        comm_bindings.tp_group      = get_role_group("tp");
        comm_bindings.attn_tp_group = get_role_group("attn_tp");
        comm_bindings.adp_group     = get_role_group("adp");
        comm_bindings.pcp_group     = get_role_group("pcp");
        comm_bindings.dcp_group     = get_role_group("dcp");
        comm_bindings.kv_cp_group   = get_role_group("kv_cp");
        comm_bindings.sp_group      = get_role_group("sp");
        comm_bindings.ep_group      = get_role_group("ep");
        comm_bindings.etp_group     = get_role_group("etp");
        comm_bindings.vtp_group     = get_role_group("vocab_tp");

        comm::CollectiveGroup* pp_prev_grp = nullptr;
        comm::CollectiveGroup* pp_next_grp = nullptr;
        if (rid.pp.rank > 0U) {
            const std::string r = "pp_stage_" + std::to_string(rid.pp.rank - 1U) + "_to_" +
                                  std::to_string(rid.pp.rank);
            pp_prev_grp = get_role_group(r);
        }
        if (rid.pp.rank + 1U < rid.pp.size) {
            const std::string r = "pp_stage_" + std::to_string(rid.pp.rank) + "_to_" +
                                  std::to_string(rid.pp.rank + 1U);
            pp_next_grp = get_role_group(r);
        }
        comm_bindings.pp_prev_group = pp_prev_grp;
        comm_bindings.pp_next_group = pp_next_grp;

        if (rid.pp.size > 1U) {
            pipeline_exec_storage.emplace(dev_ctx.view(StreamDomain::Pipeline));
            comm_bindings.pipeline_exec = &*pipeline_exec_storage;
            const std::size_t slot_bytes =
                align_up(static_cast<std::size_t>(model_cfg.text.hidden_size) *
                             static_cast<std::size_t>(std::max(config.max_prefill_tokens,
                                                               config.max_batch_size * 8U)) *
                             2U,
                         4096U);
            if (pp_prev_grp != nullptr) {
                pp_prev_link = std::make_unique<comm::PpStageLink>(
                    *pp_prev_grp, 0U, slot_bytes, comm::PpStageLink::kDefaultSlots, &dev_ctx);
            }
            if (pp_next_grp != nullptr) {
                pp_next_link = std::make_unique<comm::PpStageLink>(
                    *pp_next_grp, 1U, slot_bytes, comm::PpStageLink::kDefaultSlots, &dev_ctx);
            }
            common::PipelineStageBindings pb{};
            pb.pp_rank   = rid.pp.rank;
            pb.pp_size   = rid.pp.size;
            pb.prev_link = pp_prev_link.get();
            pb.next_link = pp_next_link.get();
            stage_rt     = std::make_unique<common::StageProgramRuntime>(
                common::StageScheduleKind::PipelineDualFrontier, pb);
            comm_bindings.stage_rt = stage_rt.get();
        }
    }

    void init_expert_cache() {
        offload_sources.clear();
        auto add_bank = [&](const std::string& prefix, const MoeFfnWeights& mw) {
            if (!mw.host_experts.has_value()) { return; }
            ExpertBankSource src{};
            src.gate_up        = mw.host_experts->gate_up;
            src.down           = mw.host_experts->down;
            src.gate_up_upload =
                weights.host_expert_loader.host_transfer_view(prefix + "moe/experts/gate_up");
            src.down_upload =
                weights.host_expert_loader.host_transfer_view(prefix + "moe/experts/down");
            offload_sources.push_back(src);
        };
        for (const auto& lw : weights.layers) {
            add_bank("text/layers/" + std::to_string(lw.global_layer_idx) + "/", lw.moe);
        }
        if (weights.mtp.loaded) { add_bank("mtp/layers/0/", weights.mtp.moe); }
        ExpertCacheConfig ecfg{};
        ecfg.capacity_bytes = config.expert_cache_bytes;
        const auto reqs     = describe_expert_cache(offload_sources, ecfg);
        expert_cache        = std::make_unique<ExpertCache>(offload_sources, reqs, dev_ctx,
                                                            dev_ctx.transfer_view());
    }

    void init_moe_backends(std::int32_t max_tok, bool offload_moe) {
        const auto& rid = topo.rank(config.rank);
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
            const auto mspec = make_qwen35_moe_topology_spec(
                model_cfg, mw, rid, comm_bindings, max_tok, offload_moe, &dev_ctx,
                expert_cache.get(), config.ep_wire_format);
            std::shared_ptr<comm::MoeBackendPlugin> plugin;
            if (!config.moe_backend_name.empty() && config.moe_backend_name != "auto") {
                plugin = comm::MoeBackendRegistry::instance().find(config.moe_backend_name);
            } else {
                plugin = comm::MoeBackendRegistry::instance().select(mspec);
            }
            if (!plugin) {
                throw std::runtime_error("Qwen35Backend: no matching MoeBackend plugin");
            }
            auto ptr = plugin->create(mspec);
            ptr->prepare(mspec);
            auto* raw = ptr.get();
            moe_pool.push_back(std::move(ptr));
            cache.push_back({key, raw});
            return raw;
        };

        comm_bindings.layer_moe_backends.resize(weights.layers.size(), nullptr);
        for (std::size_t i = 0; i < weights.layers.size(); ++i) {
            comm_bindings.layer_moe_backends[i] = get_or_make(weights.layers[i].moe);
        }
        if (!comm_bindings.layer_moe_backends.empty()) {
            comm_bindings.moe_backend = comm_bindings.layer_moe_backends[0];
        }
        if (weights.mtp.loaded) {
            comm_bindings.mtp_moe_backend = get_or_make(weights.mtp.moe);
        }
    }

    void build_engine_config(std::uint32_t max_seqs, std::uint32_t /*max_pages*/) {
        eng_cfg.topology              = topo;
        eng_cfg.domain_id             = 0;
        eng_cfg.enable_prefix_cache   = config.enable_prefix_cache;
        const auto& rid_eng = topo.rank(config.rank);
        if (rid_eng.pp.size > 1U || rid_eng.adp.size > 1U) { config.enable_graph = false; }
        eng_cfg.enable_decode_overlap = config.enable_decode_overlap &&
                                        (config.speculative == SpeculativeMode::None) &&
                                        (topo.world_size() == 1U);

        eng_cfg.model_spec.context_schema     = ctx_layout.compiled;
        eng_cfg.model_spec.vocab_size         = model_cfg.text.vocab_size;
        eng_cfg.model_spec.eos_token_ids      = model_cfg.eos_token_ids;
        eng_cfg.model_spec.max_context_tokens = config.max_context_tokens;
        eng_cfg.model_spec.max_batch_size     = config.max_batch_size;
        eng_cfg.model_spec.speculative_grammar_decisions = false;
        eng_cfg.model_spec.max_draft_tokens   = config.draft_tokens;
        if (config.enable_graph) {
            const std::array<std::uint32_t, 7> base_buckets{1, 2, 4, 8, 16, 32, 64};
            for (auto b : base_buckets) {
                if (b <= config.max_batch_size) { eng_cfg.model_spec.graph_buckets.push_back(b); }
            }
            if (eng_cfg.model_spec.graph_buckets.empty()) {
                eng_cfg.model_spec.graph_buckets.push_back(config.max_batch_size);
            }
        }

        const auto& rid = topo.rank(config.rank);
        eng_cfg.context_config.device_arena_bytes     = mem_budget.zone3_device_bytes;
        eng_cfg.context_config.host_arena_bytes       = 0;
        eng_cfg.context_config.shared_physical_memory = dev_ctx.properties().shared_physical_memory;
        eng_cfg.context_config.max_active_seqs        = max_seqs;
        eng_cfg.context_config.cp_rank                = rid.kv_cp.rank;
        eng_cfg.context_config.cp_size                = rid.kv_cp.size;

        eng_cfg.scheduler.max_prefill_tokens_per_step = config.max_prefill_tokens;
        eng_cfg.scheduler.max_batch_size              = config.max_batch_size;
        eng_cfg.scheduler.speculative.enabled         = (config.speculative != SpeculativeMode::None &&
                                                         config.draft_tokens > 0U);
        eng_cfg.scheduler.speculative.max_draft_tokens = config.draft_tokens;
        // Keep draft window fixed at configured K (matching published MTP3 / DFlash K=7 campaigns)
        eng_cfg.scheduler.speculative.min_accept_to_expand = 0.0;
        eng_cfg.scheduler.speculative.max_accept_to_shrink = -1.0;
    }
};


void normalize_qwen35_parallel_config(const std::string& artifact_path,
                                      model::ParallelConfig& parallel) {
    if (parallel.pp_size <= 1U || !parallel.stage_layers.empty() || artifact_path.empty()) {
        return;
    }
    artifact::Reader reader(artifact_path);
    const auto cfg     = parse_config(reader);
    const std::uint32_t L = cfg.text.num_hidden_layers;
    const std::uint32_t P = parallel.pp_size;
    parallel.stage_layers.clear();
    parallel.stage_layers.reserve(P);
    std::uint32_t cur = 0;
    for (std::uint32_t st = 0; st < P; ++st) {
        const std::uint32_t cnt = (L / P) + (st < (L % P) ? 1U : 0U);
        parallel.stage_layers.push_back(model::StageLayerRange{cur, cur + cnt});
        cur += cnt;
    }
}

namespace {
Qwen35BackendConfig normalized_cfg(Qwen35BackendConfig c) {
    normalize_qwen35_parallel_config(c.artifact_path, c.parallel);
    return c;
}
} // namespace

Qwen35Backend::Qwen35Backend(const Qwen35BackendConfig& config)
    : impl_(std::make_unique<Impl>(normalized_cfg(config))) {}

Qwen35Backend::~Qwen35Backend() = default;

void Qwen35Backend::submit_envelope(const model::CollectiveEnvelope& envelope) {
    impl_->gpu_backend->submit_envelope(envelope);
}

std::vector<model::DecisionNeeded> Qwen35Backend::poll_decisions(std::uint64_t now_ns) {
    return impl_->gpu_backend->poll_decisions(now_ns);
}

void Qwen35Backend::submit_decisions(const model::DecisionBatch& batch) {
    impl_->gpu_backend->submit_decisions(batch);
}

std::vector<model::StepOutcome> Qwen35Backend::poll_outcomes(std::uint64_t now_ns) {
    return impl_->gpu_backend->poll_outcomes(now_ns);
}

void Qwen35Backend::on_refit_weights(std::uint64_t new_weight_epoch) {
    impl_->gpu_backend->on_refit_weights(new_weight_epoch);
}

void Qwen35Backend::on_eplb_update(std::uint64_t new_eplb_epoch,
                                   std::span<const std::vector<std::uint32_t>> expert_to_ranks) {
    impl_->gpu_backend->on_eplb_update(new_eplb_epoch, expert_to_ranks);
}

void Qwen35Backend::on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) {
    impl_->gpu_backend->on_release_sequence(replica_id, seq_id);
}

const Qwen35Config& Qwen35Backend::model_config() const noexcept { return impl_->model_cfg; }
const model::ExecutionTopology& Qwen35Backend::topology() const noexcept { return impl_->topo; }
const engine::EngineConfig& Qwen35Backend::engine_config() const noexcept { return impl_->eng_cfg; }
std::shared_ptr<const text::Tokenizer> Qwen35Backend::tokenizer() const noexcept {
    return impl_->tok;
}

Qwen35Backend::FrontendBootstrapData Qwen35Backend::frontend_bootstrap_data() const {
    FrontendBootstrapData out{};
    out.tokenizer_json        = impl_->weights.resources.tokenizer_json;
    out.tokenizer_config_json = impl_->weights.resources.tokenizer_config_json;
    out.chat_template_jinja   = impl_->weights.resources.chat_template_jinja;
    out.eos_token_ids         = impl_->model_cfg.eos_token_ids;
    return out;
}

std::unique_ptr<frontend::TextFrontend> Qwen35Backend::make_text_frontend() const {
    frontend::TextFrontendConfig fcfg{};
    fcfg.model_id             = impl_->config.model_id;
    fcfg.tokenizer            = impl_->tok;
    fcfg.chat_template_source = impl_->weights.resources.chat_template_jinja;
    fcfg.block_tokens         = impl_->ctx_layout.compiled.block_tokens;
    fcfg.eos_token_ids        = impl_->model_cfg.eos_token_ids;
    return frontend::make_qwen_text_frontend(std::move(fcfg));
}

std::unique_ptr<text::GrammarCompiler> Qwen35Backend::make_grammar_compiler() const {
    const std::size_t V = impl_->tok->vocab_size();
    std::vector<std::string> vocab;
    vocab.reserve(V);
    for (std::size_t i = 0; i < V; ++i) {
        const auto tv = impl_->tok->decoded_token(static_cast<TokenId>(i));
        if (tv.special) { vocab.emplace_back(); }
        else { vocab.emplace_back(tv.bytes); }
    }
    return std::make_unique<text::GrammarCompiler>(std::move(vocab), impl_->model_cfg.eos_token_ids,
                                                   std::size_t{64} << 20, 2U);
}

std::function<void(const protocol::CanonicalRequest&, frontend::PreparedPrompt&,
                   engine::RequestSpec&)>
Qwen35Backend::make_multimodal_hook() {
    auto* self = impl_.get();
    // Resolve Qwen3.5 special vision token IDs once from embedded tokenizer
    auto resolve_tok = [&](std::string_view s, TokenId fallback) -> TokenId {
        const auto ids = self->tok->encode(s);
        return ids.size() == 1U ? ids[0] : fallback;
    };
    const TokenId vis_start_id = resolve_tok("<|vision_start|>", 248053);
    const TokenId vis_end_id   = resolve_tok("<|vision_end|>", 248054);
    const TokenId img_pad_id   = resolve_tok("<|image_pad|>", 248056);
    const TokenId vid_pad_id   = resolve_tok("<|video_pad|>", 248057);

    return [self, vis_start_id, vis_end_id, img_pad_id, vid_pad_id](
               const protocol::CanonicalRequest&, frontend::PreparedPrompt& prepared,
               engine::RequestSpec& rspec) {
        if (!self->model_cfg.vision.has_value() || prepared.media_refs.empty()) { return; }
        const auto& vcfg  = *self->model_cfg.vision;
        const auto& vopts = self->model_cfg.vision_preprocessor;

        std::vector<qwen::vision::PreparedVisionItem> items;
        items.reserve(prepared.media_refs.size());
        for (const auto& ref : prepared.media_refs) {
            const auto raw_bytes = qwen::vision::decode_media_uri(ref.uri);
            if (ref.kind == "video") {
                items.push_back(qwen::vision::preprocess_video_bytes(raw_bytes, vcfg, vopts));
            } else {
                items.push_back(qwen::vision::preprocess_image_bytes(raw_bytes, vcfg, vopts));
            }
        }

        // Rebuild token_ids expanding each `<|vision_i|>` marker into [vision_start, pad*F, vision_end]
        const std::string& rendered = prepared.rendered_prompt;
        std::vector<TokenId> expanded;
        std::vector<qwen::vision::MediaTokenRun> runs;
        std::vector<model::MultimodalSliceRef> slices;
        std::vector<context::MultimodalTag> tags;
        const std::uint32_t bt = self->ctx_layout.compiled.block_tokens;

        std::size_t cursor = 0;
        for (std::size_t i = 0; i < items.size(); ++i) {
            const std::string marker = "<|vision_" + std::to_string(i) + "|>";
            const std::size_t pos    = rendered.find(marker, cursor);
            if (pos == std::string::npos) { break; }
            if (pos > cursor) {
                const auto seg =
                    self->tok->encode(std::string_view(rendered.data() + cursor, pos - cursor));
                expanded.insert(expanded.end(), seg.begin(), seg.end());
            }
            expanded.push_back(vis_start_id);
            const std::uint32_t pad_begin = static_cast<std::uint32_t>(expanded.size());
            const TokenId pad_tok =
                (items[i].modality == qwen::vision::MediaModality::Video) ? vid_pad_id : img_pad_id;
            expanded.insert(expanded.end(), items[i].feature_count, pad_tok);
            expanded.push_back(vis_end_id);

            runs.push_back({pad_begin, items[i].feature_count, static_cast<std::uint32_t>(i), 0U});
            slices.push_back(model::MultimodalSliceRef{
                .media_handle   = 0, // Filled after inserting into VisionItemStore
                .token_position = pad_begin,
                .token_count    = items[i].feature_count,
                .grid_t         = static_cast<std::uint32_t>(items[i].grid.temporal),
                .grid_h         = static_cast<std::uint32_t>(items[i].grid.height),
                .grid_w         = static_cast<std::uint32_t>(items[i].grid.width),
            });
            tags.push_back(context::MultimodalTag{
                pad_begin / bt, frontend::hash_media_ref(prepared.media_refs[i])});
            cursor = pos + marker.size();
        }
        if (cursor < rendered.size()) {
            const auto seg = self->tok->encode(
                std::string_view(rendered.data() + cursor, rendered.size() - cursor));
            expanded.insert(expanded.end(), seg.begin(), seg.end());
        }

        const auto mrope = qwen::vision::compute_mrope_positions(
            static_cast<std::uint32_t>(expanded.size()), items, runs, vcfg);
        for (std::size_t i = 0; i < slices.size(); ++i) {
            VisionEncodedCacheEntry ent{};
            ent.item = std::move(items[i]);
            if (i == 0U) {
                ent.mrope_positions = mrope.positions;
                ent.seq_len         = static_cast<std::uint32_t>(expanded.size());
            }
            slices[i].media_handle = self->vision_store.insert(std::move(ent));
        }

        prepared.token_ids      = std::move(expanded);
        prepared.mm_tags        = std::move(tags);
        rspec.multimodal_slices = std::move(slices);
        rspec.mrope = model::MRopeDelta{mrope.rope_delta, mrope.rope_delta, mrope.rope_delta, true};
    };
}

std::size_t Qwen35Backend::weight_arena_bytes() const noexcept {
    return impl_->weights.device_weight_bytes();
}
std::size_t Qwen35Backend::workspace_arena_bytes() const noexcept {
    return impl_->ws_dev.size();
}
std::size_t Qwen35Backend::zone3_device_bytes() const noexcept {
    return impl_->mem_budget.zone3_device_bytes;
}
std::uint32_t Qwen35Backend::kv_capacity_tokens() const noexcept {
    return impl_->actual_kv_capacity_tokens;
}
bool Qwen35Backend::owns_lm_head() const noexcept { return impl_->weights.owns_lm_head; }
bool Qwen35Backend::graph_enabled() const noexcept { return impl_->config.enable_graph; }
std::uint64_t Qwen35Backend::graph_body_hits() const noexcept {
    return impl_->graph_suite.body_hits();
}
std::uint64_t Qwen35Backend::graph_body_misses() const noexcept {
    return impl_->graph_suite.body_misses();
}

} // namespace ninfer::models::qwen3_5
