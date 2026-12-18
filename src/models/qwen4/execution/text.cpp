#include "qwen4/execution/text.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "qwen4/execution/ffn.h"
#include "qwen4/execution/gdn.h"
#include "qwen4/execution/ple.h"
#include "qwen4/execution/qsa.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::qwen4 {
namespace {

template <class Arena>
ResidualContinuation allocate_frame(Arena& a, int h, int m) {
    constexpr int s = ops::kHcStreams;
    return {a.alloc_tensor(DType::BF16, {h, s, m}), a.alloc_tensor(DType::BF16, {h, m}),
            a.alloc_tensor(DType::FP32, {s, m}), a.alloc_tensor(DType::BF16, {h, s, m})};
}

ops::QsaTailStateView qsa_tail(const Qwen4ContextLayout& ctx, const ops::StateImageBatchView& state,
                               std::uint32_t layer) {
    return {state, ctx.state_field(ctx.main_qsa_raw_keys_field_idx),
            ctx.state_field(ctx.main_qsa_first_rope_field_idx), layer};
}

bool distinct_vocab(const model::RankIdentity& r) {
    return r.vocab_tp.size > 1 && r.vocab_tp.size > r.tp.size * r.pcp.size;
}

void embed(const Qwen4Weights& w, const model::RankIdentity& r, const ParallelCommBindings& comm,
           Tensor ids, int slot, Tensor x, WorkspaceArena& ws, const ExecutionView& exec) {
    auto scope          = ws.scope();
    const bool distinct = distinct_vocab(r);
    if (!ids.data && !distinct) return;
    const int m = x.ne[1];
    Tensor out  = x;
    if (!ids.data || (distinct && slot > m)) {
        auto padded = ws.alloc_tensor(DType::I32, {slot});
        zero_device_bytes_kernel_async(padded.memory_span(), exec);
        if (ids.data)
            copy_bytes_async(padded.memory_span().subspan(0, ids.bytes()), ids.const_memory_span(),
                             exec);
        ids = padded;
        out = ws.alloc_tensor(DType::BF16, {x.ne[0], slot});
    }
    vtp_embed_tokens(ids.view({out.ne[1]}), w.token_embedding, w.vocab_shard_begin, out,
                     r.vocab_tp.size, distinct, comm.vtp_group, ws, exec);
    if (out.data != x.data)
        copy_bytes_async(x.memory_span(), out.const_memory_span().subspan(0, x.bytes()), exec);
}

void capture(Tensor features, std::uint32_t slot, const Tensor& x, const ExecutionView& exec) {
    if (!features.data || slot == UINT32_MAX) return;
    const std::size_t width = std::size_t(x.ne[0]) * sizeof(std::uint16_t);
    const auto offset       = slot * width;
    if (features.dtype != DType::BF16 || std::size_t(features.ne[0]) * 2 < offset + width)
        throw std::invalid_argument("Qwen4 invalid DFlash feature slot");
    copy_rows_async(features.memory_span().subspan(offset, features.bytes() - offset),
                    std::size_t(features.nb[1]), x.const_memory_span(), width, width,
                    std::size_t(x.ne[1]), exec);
}

TextBatch batch_metadata(const BatchedTextStepInput& in, WorkspaceArena& ws,
                         const ExecutionView& exec) {
    const int t = in.token_ids.ne[0], b = in.token_ids.ne[1];
    const auto* records = in.replay_records;
    if (t < 1 || b < 1 || t > INT_MAX / b || in.state.num_seqs != b ||
        (records && (records->token_ids.ne[0] != t || records->token_ids.ne[1] != b)))
        throw std::invalid_argument("Qwen4 batch/record extents mismatch");
    TextBatch step{};
    step.width          = t;
    step.batch          = b;
    step.table_rows     = in.table_rows;
    step.positions      = in.positions.view({t, b});
    step.rope_positions = in.rope_positions.data ? in.rope_positions : in.positions;
    if (step.rope_positions.numel() == t * b)
        step.rope_positions = step.rope_positions.view({t, 1, b});
    step.offsets = records ? records->offsets : ws.alloc_tensor(DType::I32, {b});
    zero_device_bytes_kernel_async(step.offsets.memory_span(), exec);
    step.valid_columns = records ? records->valid_columns : in.valid_columns;
    if (!in.valid_columns.data) {
        if (!records) step.valid_columns = ws.alloc_tensor(DType::I32, {b});
        auto scalar = ws.alloc_tensor(DType::I32, {1});
        ops::set_i32_scalar(scalar, t, exec);
        ops::offset_i32_positions(step.offsets, scalar, step.valid_columns, exec);
    } else if (records && in.valid_columns.data != step.valid_columns.data) {
        copy_bytes_async(step.valid_columns.memory_span(), in.valid_columns.const_memory_span(),
                         exec);
    }
    step.base_positions = records ? records->base_positions : ws.alloc_tensor(DType::I32, {b});
    if (!records && t == 1)
        step.base_positions = in.positions.view({b});
    else
        copy_rows_async(step.base_positions.memory_span(), sizeof(int),
                        in.positions.const_memory_span(), sizeof(int) * t, sizeof(int), b, exec);
    if (records && in.token_ids.data != records->token_ids.data)
        copy_bytes_async(records->token_ids.memory_span(), in.token_ids.const_memory_span(), exec);
    return step;
}

// HC and its injections stay local between mixes. Exchange only the H-wide
// input to each sub-block. PLE needs all rows, so partitioning begins after it.
struct HcPartition {
    comm::CollectiveGroup* group = nullptr;
    int begin = 0, count = 0, segment = 0, padded = 0;

    HcPartition(int m, comm::CollectiveGroup* g) : group(g) {
        const int n = g ? int(g->size()) : 1;
        segment     = 1 + (m - 1) / n;
        begin       = g ? int(g->rank()) * segment : 0;
        count       = std::clamp(m - begin, 0, segment);
        padded      = segment * n;
    }

    Tensor local(Tensor x, int axis = 1) const { return group ? x.slice(axis, begin, count) : x; }

    template <class Fn>
    void gather(Tensor dst, WorkspaceArena& ws, const ExecutionView& exec, Fn compute) const {
        auto scope = ws.scope();
        if (!group) {
            compute(dst);
            return;
        }
        auto part = ws.alloc_tensor(DType::BF16, {dst.ne[0], segment});
        // Padding follows the last live column and is cropped after the gather.
        if (count) {
            auto tmp = ws.scope();
            compute(part.slice(1, 0, count));
        }
        auto all = padded == dst.ne[1] ? dst : ws.alloc_tensor(DType::BF16, {dst.ne[0], padded});
        common::TokenPartition::all_gather_uniform(part, all, *group, exec);
        if (all.data != dst.data)
            copy_bytes_async(dst.memory_span(), all.const_memory_span().subspan(0, dst.bytes()),
                             exec);
    }

    void publish_residual(Tensor residual, Tensor dst, WorkspaceArena& ws,
                          const ExecutionView& exec) const {
        if (!group) {
            if (residual.data != dst.data)
                copy_bytes_async(dst.memory_span(), residual.const_memory_span(), exec);
            return;
        }
        gather(dst, ws, exec, [&](Tensor part) {
            copy_bytes_async(part.memory_span(), local(residual, 2).const_memory_span(), exec);
        });
    }
};

} // namespace

std::size_t ResidualContinuation::bytes(int hidden, int tokens) {
    SizingArena a;
    (void)allocate_frame(a, hidden, tokens);
    return a.peak_bytes();
}

ResidualContinuation ResidualContinuation::allocate(WorkspaceArena& a, int hidden, int tokens) {
    return allocate_frame(a, hidden, tokens);
}

Qwen4ReplayLayout plan_qwen4_replay_records(const TextConfig& c, const Qwen4ContextLayout& ctx,
                                            int width, int batch) {
    Qwen4ReplayLayout p{};
    LayoutBuilder a;
    if (ctx.local_gdn_layers) {
        p.gdn         = ops::plan_linear_replay_records({ops::LinearReplayKind::Gdn,
                                                         int(ctx.local_gdn_layers), batch, width,
                                                         int(ctx.local_gdn_conv_ch), gdn_geometry(c, ctx)});
        p.gdn_storage = a.add(p.gdn.total_bytes, 256, "GDN transitions");
    }
    const int n = int(ctx.local_qsa_layers);
    if (n) {
        p.raw_keys =
            a.add_tensor(DType::BF16, {int(c.qsa.index_dim), width, batch, n}, 256, "QSA keys");
        p.rope_positions = a.add_tensor(DType::I32, {3, width, batch, n}, 256, "QSA positions");
    }
    if (ctx.local_owns_ple_layer) {
        p.ple_values =
            a.add_tensor(DType::BF16, {int(c.residual_width()), width, batch}, 256, "PLE history");
    }
    p.base_positions = a.add_tensor(DType::I32, {batch}, 256, "row positions");
    p.valid_columns  = a.add_tensor(DType::I32, {batch}, 256, "row lengths");
    p.token_ids      = a.add_tensor(DType::I32, {width, batch}, 256, "verify IDs");
    p.offsets        = a.add_tensor(DType::I32, {batch}, 256, "record offsets");
    p.total_bytes    = a.finish(256);
    return p;
}

Qwen4ReplayRecords Qwen4ReplayLayout::bind(MemorySpan storage, int width, int batch) const {
    if (width < 1 || batch < 1 || width > token_ids.shape[0] || batch > token_ids.shape[1])
        throw std::invalid_argument("Qwen4 replay dimensions exceed slot");
    Qwen4ReplayRecords r{};
    if (gdn.total_bytes) {
        r.gdn = ops::bind_linear_replay_records(gdn_storage.bind(storage), gdn.with_width(width));
    }
    auto plane = [&](const TensorRegion& t) {
        return Tensor(t.region.bind(storage), t.dtype, {t.shape[0], width, batch, t.shape[3]});
    };
    if (raw_keys.region.bytes) {
        r.raw_keys       = plane(raw_keys);
        r.rope_positions = plane(rope_positions);
    }
    r.offsets        = offsets.bind(storage).slice(0, 0, batch);
    r.base_positions = base_positions.bind(storage).slice(0, 0, batch);
    r.valid_columns  = valid_columns.bind(storage).slice(0, 0, batch);
    r.token_ids      = Tensor(token_ids.region.bind(storage), DType::I32, {width, batch});
    if (ple_values.region.bytes) r.ple = {plane(ple_values), r.offsets};
    return r;
}

ops::QsaRawRecordWriteView Qwen4ReplayRecords::qsa_layer(std::uint32_t layer) const {
    return {raw_keys.slice(3, int(layer), 1), rope_positions.slice(3, int(layer), 1), offsets};
}

void group_all_reduce_sum(comm::CollectiveGroup* group, Tensor& tensor, const ExecutionView& exec) {
    if (!group || group->size() == 1) return;
    group->enqueue({comm::Collective::AllReduce, tensor.dtype, std::size_t(tensor.numel()),
                    comm::Reduction::Sum, 0},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

void vtp_embed_tokens(const Tensor& ids, const Weight& w, int vocab_begin, Tensor& out,
                      std::uint32_t size, bool distinct, comm::CollectiveGroup* group,
                      WorkspaceArena& ws, const ExecutionView& exec) {
    if (size > 1 && !group) throw std::invalid_argument("Qwen4 requires VocabTP group");
    if (size == 1 || !distinct) {
        ops::embedding(ids, w, out, exec, {.vocab_begin = vocab_begin});
        group_all_reduce_sum(group, out, exec);
        return;
    }
    auto scope   = ws.scope();
    const int m  = ids.ne[0] * int(size);
    auto all_ids = ws.alloc_tensor(DType::I32, {m});
    group->enqueue(
        {comm::Collective::AllGather, DType::I32, std::size_t(ids.ne[0]), comm::Reduction::Sum, 0},
        ids.const_memory_span(), all_ids.memory_span(), &exec);
    auto all = ws.alloc_tensor(DType::BF16, {out.ne[0], m});
    ops::embedding(all_ids, w, all, exec, {.vocab_begin = vocab_begin});
    common::TokenPartition::reduce_scatter_uniform(all, out, *group, exec);
}

Qwen4TextExecutor::Qwen4TextExecutor(const Qwen4Config& cfg, const Qwen4ContextLayout& ctx,
                                     const Qwen4Weights& w, const model::ExecutionTopology& topo,
                                     model::RankId rank, ParallelCommBindings comm, int max_tokens,
                                     int max_batch,
                                     common::dflash::DFlashPpRelayPlan dflash_relay)
    : cfg_(cfg), ctx_(ctx), w_(w), rank_(topo.rank(rank)),
      sharing_(model::compute_ep_input_sharing(topo, rank)), comm_(std::move(comm)),
      feature_slot_for_layer_(cfg.text.num_hidden_layers, UINT32_MAX),
      dflash_relay_(std::move(dflash_relay)),
      moe_workspace_(w.layers.size()) {
    if (max_tokens < 1 || max_batch < 1 || w.layers.empty() ||
        w.owns_ple_layer != ctx.local_owns_ple_layer || w.owns_ple_layer != w.ple.loaded)
        throw std::invalid_argument("Qwen4 invalid stage or capacity");
    auto require_group = [](model::ParallelCoordinate axis, comm::CollectiveGroup* group,
                            const char* name) {
        if (axis.size > 1 && (!group || group->size() != axis.size || group->rank() != axis.rank))
            throw std::invalid_argument(std::string("Qwen4 missing or mismatched group ") + name);
    };
    require_group(rank_.tp, comm_.tp_group, "TP");
    require_group(rank_.pcp, comm_.pcp_group, "PCP");
    require_group(rank_.sp, comm_.sp_group, "SP");
    if (w.owns_ple_layer && comm_.ple_hash) {
        const auto assignment =
            ple::compute_device_shard_assignment(cfg.text, topo, rank, cfg.text.ple->shards);
        require_group({assignment.group_rank, assignment.group_size}, comm_.ple_group, "PLE");
        if (w.ple.device_shards.size() != assignment.local_shard_count())
            throw std::invalid_argument("Qwen4 device PLE shard count does not match assignment");
    }
    if (w.owns_embedding) require_group(rank_.vocab_tp, comm_.vtp_group, "VocabTP");
    if (!cfg.text.is_moe) require_group(rank_.tp, comm_.tp_group, "TP");
    for (std::size_t i = 0; i < cfg.dflash.target_layer_ids.size(); ++i) {
        const auto layer = cfg.dflash.target_layer_ids[i] + 1;
        if (layer >= feature_slot_for_layer_.size())
            throw std::invalid_argument("Qwen4 DFlash target requires a following attention HC");
        feature_slot_for_layer_[layer] = std::uint32_t(i);
    }
    if (cfg.text.is_moe) {
        require_group(rank_.etp, comm_.etp_group, "ETP");
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            for (auto regime : {comm::MoeRegime::Decode, comm::MoeRegime::Prefill}) {
                auto* backend     = comm_.moe_backend_for_layer(i, regime);
                moe_workspace_[i] = std::max(
                    moe_workspace_[i],
                    moe_backend_workspace_bytes(cfg, w.layers[i].moe, rank_, comm_, backend,
                                                max_tokens, sharing_.fully_replicated, regime));
            }
        }
    }
}

std::size_t Qwen4TextExecutor::workspace_bytes(int m, int batch) const {
    const auto& c = cfg_.text;
    const int h   = int(c.hidden_size);
    SizingArena a;
    // Batched offsets, default row lengths, length scalar and first logical positions.
    (void)a.alloc_tensor(DType::I32, {batch});
    (void)a.alloc_tensor(DType::I32, {batch});
    (void)a.alloc_tensor(DType::I32, {1});
    (void)a.alloc_tensor(DType::I32, {batch});
    (void)allocate_frame(a, h, m);
    (void)a.alloc_tensor(DType::BF16, {h, m});
    (void)a.alloc_tensor(DType::FP32, {ops::kHcStreams, m});
    if (w_.owns_embedding && distinct_vocab(rank_)) {
        auto scope = a.scope();
        (void)a.alloc_tensor(DType::I32, {m});
        (void)a.alloc_tensor(DType::BF16, {h, m});
        (void)a.alloc_tensor(DType::I32, {m * int(rank_.vocab_tp.size)});
        (void)a.alloc_tensor(DType::BF16, {h, m * int(rank_.vocab_tp.size)});
    }
    std::size_t peak = 0, hc = 0;
    if (w_.owns_ple_layer) peak = ple_workspace_bytes(c, w_.ple, m, batch);
    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        const auto& l    = w_.layers[i];
        const auto& att  = l.attention_hc;
        const auto& ff   = l.ffn_hc;
        const bool fresh = i == 0 || (w_.owns_ple_layer && l.global_layer_idx == c.ple->layer);
        hc               = std::max(
            {hc,
             fresh ? ops::hc_mix_workspace_capacity_bytes(att.mix, h, 1, m, {att.policy})
                                 : ops::hc_combine_mix_workspace_capacity_bytes(att.mix, h, 1, m, {att.policy}),
                           ops::hc_combine_mix_workspace_capacity_bytes(ff.mix, h, 1, m, {ff.policy})});
        peak = std::max({peak,
                         l.kind == MixerKind::Gdn
                             ? gdn_workspace_bytes(c, ctx_, l.gdn, m, batch)
                             : qsa_workspace_bytes(c, l.qsa, ctx_.main_kv_format, m, batch),
                         ffn_workspace_bytes(c, l.dense, l.moe, rank_, m, moe_workspace_[i])});
    }
    if (w_.owns_lm_head) {
        hc = std::max(hc, ops::hc_combine_mix_workspace_capacity_bytes(w_.final_hc.mix, h, 1, m,
                                                                       {w_.final_hc.policy}));
    }
    {
        auto scope = a.scope();
        (void)a.alloc_bytes(peak);
    }
    const int n = int(std::max(rank_.sp.size, rank_.pcp.size));
    if (n > 1) {
        // At most one partial segment per rank. The widest gather is the PP or MTP residual.
        auto scope = a.scope();
        (void)a.alloc_tensor(DType::BF16, {int(c.residual_width()), m});
        (void)a.alloc_tensor(DType::BF16, {int(c.residual_width()), m + n - 1});
    }
    if (n > 1) (void)a.alloc_tensor(DType::BF16, {h, m});
    (void)a.alloc_bytes(hc);
    return a.peak_bytes();
}

template <class Step>
void Qwen4TextExecutor::run(const Step& in, Range range, ResidualContinuation* saved,
                            const Tensor& embedding, Tensor hidden, WorkspaceArena& ws,
                            const ExecutionView& exec) const {
    constexpr bool ragged = std::is_same_v<Step, RaggedTextStepInput>;
    const auto regime     = in.moe_regime;
    auto outer            = ws.scope();
    const auto& c         = cfg_.text;
    const int h = int(c.hidden_size), s = int(c.hc.streams);
    if (range != Range::Full && !w_.owns_ple_layer)
        throw std::invalid_argument("Qwen4 split requires a local PLE layer");
    if (range == Range::Suffix && !embedding.data && !in.zero_source)
        throw std::invalid_argument("Qwen4 suffix requires the completed PLE embedding");
    const std::size_t split =
        w_.owns_ple_layer ? c.ple->layer - w_.stage_layer_begin : w_.layers.size();
    const std::size_t first = range == Range::Suffix ? split : 0;
    const std::size_t end   = range == Range::Prefix ? split : w_.layers.size();
    auto ffn = [&](std::size_t i, Tensor x, Tensor out, ops::TokenValidity valid) {
        const auto& l = w_.layers[i];
        const FfnDispatch d{rank_,
                            comm_,
                            comm_.moe_backend_for_layer(i, regime),
                            ExpertBankId{std::uint32_t(i)},
                            moe_workspace_[i],
                            in.slot_tokens,
                            sharing_.fully_replicated,
                            in.graph_capture_mode,
                            in.zero_source};
        run_ffn(c, l.dense, l.moe, d, x, valid, out, ws, exec);
    };
    if (in.zero_source) {
        const int slot = std::max(1, in.slot_tokens);
        auto zero      = ws.alloc_tensor(DType::BF16, {h, slot});
        auto out       = ws.alloc_tensor(DType::BF16, {h, slot});
        zero_device_bytes_kernel_async(zero.memory_span(), exec);
        if (range != Range::Suffix && w_.owns_embedding)
            embed(w_, rank_, comm_, {}, slot, zero, ws, exec);
        for (auto i = first; i < end; ++i) ffn(i, zero, out, {});
        return;
    }
    Tensor previous_rope;
    TextBatch step{};
    const Qwen4ReplayRecords* replay = nullptr;
    if constexpr (ragged) {
        step.width          = in.batch.total_tokens;
        step.batch          = 1;
        step.ragged         = &in.batch;
        previous_rope       = in.previous_rope;
        step.positions      = in.batch.positions;
        step.rope_positions = in.positions.data ? in.positions : in.batch.positions;
        step.table_rows     = in.batch.table_rows;
    } else {
        step   = batch_metadata(in, ws, exec);
        replay = in.replay_records;
    }
    const int m = step.tokens();
    if (m <= 0 || (in.slot_tokens && in.slot_tokens < m))
        throw std::invalid_argument("Qwen4 invalid token count or collective slot");
    auto frame       = saved ? *saved : ResidualContinuation::allocate(ws, h, m);
    auto x           = ws.alloc_tensor(DType::BF16, {h, m});
    auto att_inj     = ws.alloc_tensor(DType::FP32, {s, m});
    const auto& pipe = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
    if (range != Range::Suffix) {
        const auto norm = w_.layers.front().attention_hc.norm.view({h, s});
        if (w_.owns_embedding) {
            if constexpr (ragged) {
                if (in.external_embed_in.data) {
                    copy_bytes_async(x.memory_span(), in.external_embed_in.const_memory_span(),
                                     exec);
                } else {
                    embed(w_, rank_, comm_, in.token_ids, std::max(in.slot_tokens, m), x, ws, exec);
                    if (in.vision_features.data)
                        ops::scatter(in.vision_features, in.vision_dst_cols, x, exec);
                }
            } else {
                embed(w_, rank_, comm_, in.token_ids, std::max(in.slot_tokens, m), x, ws, exec);
            }
            ops::hc_expand_norm(x, norm, c.rms_norm_eps, frame.residual, frame.next_norm_in, exec);
        } else {
            if (in.external_hidden_in.data) {
                copy_bytes_async(frame.residual.memory_span(),
                                 in.external_hidden_in.const_memory_span(), exec);
            } else if (comm_.stage_rt) {
                std::array<MemorySpan, 4> fields{};
                std::size_t n_fields = 0U;
                fields[n_fields++]   = frame.residual.memory_span();
                if (step.rope_positions.numel() == 3LL * m) {
                    fields[n_fields++] = step.rope_positions.memory_span();
                    if (previous_rope.data) { fields[n_fields++] = previous_rope.memory_span(); }
                }
                if (dflash_relay_.receives_from_prev()) {
                    if (!in.dflash_relay_buf.data) {
                        throw std::invalid_argument("Qwen4 missing DFlash relay buffer");
                    }
                    const std::size_t in_bytes = dflash_relay_.incoming_bytes(
                        static_cast<std::size_t>(in.dflash_relay_buf.ne[1]));
                    fields[n_fields++] = in.dflash_relay_buf.memory_span().subspan(0U, in_bytes);
                }
                if (n_fields == 1U) {
                    comm_.stage_rt->recv_from_prev_stage(in.microbatch_id, frame.residual, pipe,
                                                         exec);
                } else {
                    comm_.stage_rt->recv_from_prev_stage_multi(
                        in.microbatch_id, std::span<const MemorySpan>(fields.data(), n_fields),
                        pipe, exec);
                }
            } else
                throw std::invalid_argument("Qwen4 missing pipeline input");
            if (split != 0)
                ops::hc_grouped_rmsnorm(frame.residual, norm, c.rms_norm_eps, frame.next_norm_in,
                                        exec);
        }
    }
    auto* group = rank_.sp.size > 1
                      ? comm_.sp_group
                      : (rank_.pcp.size > 1 ? comm_.pcp_group : nullptr);
    HcPartition part(m, nullptr);
    Tensor relay_buf  = in.dflash_relay_buf;
    std::uint32_t gdn = 0, qsa = 0;
    for (std::size_t i = 0; i < end; ++i) {
        const auto& l  = w_.layers[i];
        const auto ord = l.kind == MixerKind::Gdn ? gdn++ : qsa++;
        if (i < first) continue;
        if (i == split) {
            run_ple(c, ctx_, w_.ple, l.attention_hc, step, in.state, in.token_ids, embedding, comm_,
                    replay ? &replay->ple : nullptr, frame, ws, exec);
        }
        if (l.global_layer_idx >= c.sp_start_layer()) part = HcPartition(m, group);
        auto mix = [&](const HcWeights& hc, bool fresh, Tensor prev, Tensor next) {
            part.gather(x, ws, exec, [&](Tensor local) {
                auto inj = part.local(next);
                if (fresh) {
                    ops::hc_mix(part.local(frame.next_norm_in, 2), hc.mix, ws, local, inj, exec,
                                {hc.policy});
                } else {
                    auto residual = part.local(frame.residual, 2);
                    ops::hc_combine_mix(residual, part.local(frame.prev_out), part.local(prev),
                                        hc.norm.view({h, s}), c.rms_norm_eps, hc.mix, ws, residual,
                                        local, inj, exec, {hc.policy});
                }
            });
        };
        mix(l.attention_hc, i == 0 || i == split, frame.prev_inj, att_inj);
        if (dflash_relay_.active) {
            if (relay_buf.data && l.global_layer_idx < dflash_relay_.layer_to_relay_slot.size()) {
                const auto plane = dflash_relay_.layer_to_relay_slot[l.global_layer_idx];
                if (plane >= 0) {
                    const common::dflash::DFlashRaggedRelayDeviceWindow* rwin = nullptr;
                    if constexpr (ragged) { rwin = in.dflash_relay_window; }
                    common::dflash::capture_dflash_relay_plane(x, relay_buf, plane, rwin, exec);
                }
            }
        } else {
            capture(in.dflash_features_out, feature_slot_for_layer_[l.global_layer_idx], x, exec);
        }
        if (l.kind == MixerKind::Gdn) {
            run_gdn(c, ctx_, l.gdn, x, step, in.state, ord, replay ? &replay->gdn : nullptr,
                    rank_.tp.size > 1 ? comm_.tp_group : comm_.pcp_group, frame.prev_out, ws, exec);
        } else {
            const QsaCache cache{in.main_kv, in.main_qsa_index, qsa_tail(ctx_, in.state, ord), ord};
            run_qsa(c, l.qsa, x, step, cache,
                    replay ? replay->qsa_layer(ord) : ops::QsaRawRecordWriteView{},
                    comm_.tp_group, frame.prev_out, ws, exec);
        }
        mix(l.ffn_hc, false, att_inj, frame.prev_inj);
        ffn(i, x, frame.prev_out, {step.valid_columns, step.width});
        // A PLE consumes the unnormalized combined residual, before attention_hc.
        if (w_.owns_ple_layer && i + 1 == split)
            ops::hc_combine(frame.residual, frame.prev_out, frame.prev_inj, frame.residual, exec);
    }
    if (range == Range::Prefix) return;
    if (!w_.owns_lm_head) {
        if (part.count) {
            auto residual = part.local(frame.residual, 2);
            ops::hc_combine(residual, part.local(frame.prev_out), part.local(frame.prev_inj),
                            residual, exec);
        }
        auto dst = in.external_hidden_out.data ? in.external_hidden_out : frame.residual;
        part.publish_residual(frame.residual, dst.view({h * s, m}), ws, exec);
        if (!in.external_hidden_out.data) {
            if (!comm_.stage_rt) throw std::invalid_argument("Qwen4 missing pipeline output");
            std::array<ConstMemorySpan, 4> fields{};
            std::size_t n_fields = 0U;
            fields[n_fields++]   = dst.const_memory_span();
            if (step.rope_positions.numel() == 3LL * m) {
                fields[n_fields++] = step.rope_positions.const_memory_span();
                if (previous_rope.data) { fields[n_fields++] = previous_rope.const_memory_span(); }
            }
            if (dflash_relay_.sends_to_next()) {
                if (!relay_buf.data) {
                    throw std::invalid_argument("Qwen4 missing DFlash relay buffer");
                }
                const std::size_t out_bytes =
                    dflash_relay_.outgoing_bytes(static_cast<std::size_t>(relay_buf.ne[1]));
                fields[n_fields++] = relay_buf.const_memory_span().subspan(0U, out_bytes);
            }
            if (n_fields == 1U) {
                comm_.stage_rt->send_to_next_stage(in.microbatch_id, dst, exec, pipe);
            } else {
                comm_.stage_rt->send_to_next_stage_multi(
                    in.microbatch_id, std::span<const ConstMemorySpan>(fields.data(), n_fields),
                    exec, pipe);
            }
        }
        return;
    }
    if (dflash_relay_.active && relay_buf.data && in.dflash_features_out.data) {
        Tensor dst_df = in.dflash_features_out;
        common::dflash::materialize_dflash_relay_features(dflash_relay_, relay_buf, dst_df, exec);
    }
    const auto& hc = w_.final_hc;
    auto final     = hidden.view({h, m});
    part.gather(final, ws, exec, [&](Tensor local) {
        auto residual = part.local(frame.residual, 2);
        ops::hc_combine_mix(residual, part.local(frame.prev_out), part.local(frame.prev_inj),
                            hc.norm.view({h, s}), c.rms_norm_eps, hc.mix, ws, residual, local, exec,
                            {hc.policy});
    });
    auto conditioning = in.mtp_conditioning_out.data ? in.mtp_conditioning_out.view({h * s, m})
                                                     : frame.residual.view({h * s, m});
    if (in.mtp_conditioning_out.data || (ragged && ctx_.mtp_conditioning_field_idx != UINT32_MAX))
        part.publish_residual(frame.residual, conditioning, ws, exec);
    if constexpr (ragged) {
        ops::scatter_ragged_last_columns(final, in.batch, in.state,
                                         ctx_.state_field(ctx_.sample_hidden_field_idx), 0, exec);
        // When MTP history runs after forward_ragged (mtp_conditioning_out != nullptr), MTP owns
        // updating mtp_conditioning AFTER reading the previous chunk's vector (avoiding in-place clobber).
        if (!in.mtp_conditioning_out.data && ctx_.mtp_conditioning_field_idx != UINT32_MAX)
            ops::scatter_ragged_last_columns(conditioning, in.batch, in.state,
                                             ctx_.state_field(ctx_.mtp_conditioning_field_idx), 0,
                                             exec);
    }
}

void Qwen4TextExecutor::forward_ragged(const RaggedTextStepInput& in, Tensor& out,
                                       WorkspaceArena& ws, const ExecutionView& exec) const {
    run(in, Range::Full, nullptr, in.ple_embedding, out, ws, exec);
}

void Qwen4TextExecutor::forward_batched(const BatchedTextStepInput& in, Tensor& out,
                                        WorkspaceArena& ws, const ExecutionView& exec) const {
    run(in, Range::Full, nullptr, in.ple_embedding, out, ws, exec);
}

void Qwen4TextExecutor::forward_ragged_prefix(const RaggedTextStepInput& in,
                                              ResidualContinuation& saved, WorkspaceArena& ws,
                                              const ExecutionView& exec) const {
    run(in, Range::Prefix, &saved, {}, {}, ws, exec);
}

void Qwen4TextExecutor::forward_batched_prefix(const BatchedTextStepInput& in,
                                               ResidualContinuation& saved, WorkspaceArena& ws,
                                               const ExecutionView& exec) const {
    run(in, Range::Prefix, &saved, {}, {}, ws, exec);
}

void Qwen4TextExecutor::forward_ragged_suffix(const RaggedTextStepInput& in,
                                              ResidualContinuation& saved, const Tensor& embedding,
                                              Tensor& out, WorkspaceArena& ws,
                                              const ExecutionView& exec) const {
    run(in, Range::Suffix, &saved, embedding, out, ws, exec);
}

void Qwen4TextExecutor::forward_batched_suffix(const BatchedTextStepInput& in,
                                               ResidualContinuation& saved, const Tensor& embedding,
                                               Tensor& out, WorkspaceArena& ws,
                                               const ExecutionView& exec) const {
    run(in, Range::Suffix, &saved, embedding, out, ws, exec);
}

void Qwen4TextExecutor::fold_speculative_state(const Qwen4ReplayRecords& records,
                                               const ops::StateImageBatchView& state,
                                               const Tensor& commit,
                                               const ExecutionView& exec) const {
    if (records.valid_columns.ne[0] != state.num_seqs)
        throw std::invalid_argument("Qwen4 replay rows must match state rows");
    if (ctx_.local_gdn_layers) fold_gdn(ctx_, records.gdn, state, commit, exec);
    for (std::uint32_t i = 0; i < ctx_.local_qsa_layers; ++i)
        fold_qsa(qsa_tail(ctx_, state, i), records.qsa_layer(i), records.base_positions,
                 records.valid_columns, commit, exec);
    if (ctx_.local_owns_ple_layer) fold_ple(cfg_.text, ctx_, state, records, commit, exec);
}

void Qwen4TextExecutor::fold_speculative_checkpoint_row(
    const Qwen4ReplayRecords& records, MemorySpan arena_base, std::size_t state_image_bytes,
    std::int32_t row, std::int64_t src_state_offset, std::int64_t dst_state_offset,
    std::int32_t cap_cols, const Tensor& single_src_off, const Tensor& single_dst_off,
    const Tensor& single_cap_cols, const ExecutionView& exec) const {
    if (row < 0 || row >= records.valid_columns.ne[0] || cap_cols <= 0) { return; }
    if (ctx_.local_gdn_layers) {
        const ops::LinearReplayFoldRow frow{
            .source_offset      = src_state_offset,
            .destination_offset = dst_state_offset,
            .commit_columns     = cap_cols,
        };
        ops::gated_delta_net_replay_fold(
            records.gdn,
            ops::LinearStateAllLayersView{
                ops::StateImageBatchView{arena_base, {}, {}, state_image_bytes, 0},
                ctx_.state_field(ctx_.gdn_conv_field_idx),
                ctx_.state_field(ctx_.gdn_recurrent_field_idx)},
            std::span<const ops::LinearReplayFoldRow>(&frow, 1), exec, row);
    }
    const ops::StateImageBatchView one_state{arena_base, single_src_off, single_dst_off,
                                             state_image_bytes, 1};
    const Tensor valid_row = records.valid_columns.slice(0, row, 1);
    const Tensor base_row  = records.base_positions.slice(0, row, 1);
    for (std::uint32_t i = 0; i < ctx_.local_qsa_layers; ++i) {
        const auto layer_rec = records.qsa_layer(i);
        const ops::QsaRawRecordReadView read_row{
            layer_rec.raw_keys.slice(2, row, 1),
            layer_rec.rope_positions.slice(2, row, 1),
            base_row,
            valid_row,
        };
        const auto tail = qsa_tail(ctx_, one_state, i);
        ops::qsa_tail_extract(tail, read_row, single_cap_cols, tail, single_cap_cols, exec);
    }
    if (ctx_.local_owns_ple_layer) {
        const ops::PleConvStateView conv_one{one_state,
                                             ctx_.state_field(ctx_.ple_conv_history_field_idx)};
        const ops::PleTokenTailView tail_one{one_state,
                                             ctx_.state_field(ctx_.ple_raw_tail_field_idx)};
        const Tensor ple_row = records.ple.values.slice(2, row, 1);
        const Tensor tok_row = records.token_ids.slice(1, row, 1);
        ops::ple_state_extract(conv_one, {ple_row, valid_row}, single_cap_cols, conv_one,
                               single_cap_cols, exec);
        ops::ple_token_tail_extract(tok_row, single_cap_cols, tail_one, cfg_.text.ple->eos_token_id,
                                    tail_one, &single_cap_cols, exec);
    }
}

} // namespace ninfer::models::qwen4
