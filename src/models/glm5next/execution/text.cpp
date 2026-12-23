#include "glm5next/execution/text.h"

#include "glm5next/execution/ffn.h"
#include "glm5next/execution/kda.h"
#include "glm5next/execution/mla.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/attention/kpool_mla.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "ninfer/ops/residual/mhc.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <climits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::models::glm5next {
namespace {

inline constexpr std::int32_t kMhcSpMinTokens = 256;

constexpr std::int32_t align_up_i32(std::int32_t n, std::uint32_t a) noexcept {
    const auto m = static_cast<std::int32_t>(a);
    return (m <= 1) ? n : (((n + m - 1) / m) * m);
}

bool full_sp(const model::RankIdentity& r) noexcept {
    return r.sp.size > 1U && r.sp.size == r.tp.size;
}

model::EpInputSharing compute_ep_input_sharing_no_sp(const model::ExecutionTopology& topo,
                                                     model::RankId rank) {
    model::EpInputSharing out{};
    const auto& self = topo.rank(rank);
    if (self.ep.size <= 1U) { return out; }
    const auto ep_gid = topo.role_group("ep", rank);
    if (!ep_gid.has_value()) { return out; }
    const auto& members = topo.group(*ep_gid).members;
    std::uint32_t count = 0U;
    std::uint32_t my_ix = 0U;
    for (const model::RankId m : members) {
        const auto& mr = topo.rank(m);
        if (mr.dp.rank == self.dp.rank && mr.pcp.rank == self.pcp.rank) {
            if (m == rank) { my_ix = count; }
            ++count;
        }
    }
    out.shared_lanes         = (count > 1U) ? count : 1U;
    out.my_shared_lane       = my_ix;
    out.fully_replicated     = (out.shared_lanes == self.ep.size);
    out.partially_replicated = (out.shared_lanes > 1U && out.shared_lanes < self.ep.size);
    return out;
}

ops::MhcGeometry make_mhc_geometry(const TextConfig& tc) noexcept {
    return ops::MhcGeometry{
        .hidden  = static_cast<std::int32_t>(tc.hidden_size),
        .streams = static_cast<std::int32_t>(tc.mhc.streams),
    };
}

ops::MhcParams make_mhc_params(const TextConfig& tc) noexcept {
    return ops::MhcParams{
        .coeff_epsilon    = tc.norm_epsilon,
        .branch_epsilon   = tc.norm_epsilon,
        .pre_epsilon      = tc.mhc.epsilon,
        .sinkhorn_epsilon = tc.mhc.epsilon,
        .post_multiplier  = 2.0F,
        .sinkhorn_iters   = static_cast<std::int32_t>(tc.mhc.sinkhorn_iterations),
    };
}

ops::ActivationConsumerDesc consumer(const ProjWeight& proj) {
    const auto& w = proj.weight;
    return {w.qtype, w.layout, proj.policy, w.k, w.input_scale, w.n};
}

ops::ActivationPacketPlan attention_plan(const TextLayerWeights& layer, std::int32_t lo,
                                         std::int32_t hi) {
    if (layer.mixer_kind == MixerKind::Kda) {
        // The control projections also read the normalized BF16 columns.
        const std::array consumers{consumer(layer.kda.qkv)};
        return ops::plan_activation_packet(consumers, lo, hi, {.require_bf16 = true});
    }
    const auto& full = layer.mla.prepare[static_cast<std::size_t>(MlaPrepareMode::Full)];
    std::array<ops::ActivationConsumerDesc, kMlaPrepareSlotCount> consumers;
    std::size_t count = 0;
    for (const auto& sub : full.projs) { consumers[count++] = consumer(sub.proj); }
    return ops::plan_activation_packet({consumers.data(), count}, lo, hi);
}

ops::ActivationPacketPlan ffn_plan(const TextLayerWeights& layer, std::int32_t lo,
                                   std::int32_t hi) {
    const bool moe = layer.ffn_kind == FfnKind::Moe;
    const auto& gu = moe ? layer.moe.shared.gate_up : layer.dense.gate_up;
    if (!gu.weight.qdata) { return {}; }
    const std::array consumers{consumer(gu)};
    return ops::plan_activation_packet(consumers, lo, hi, {.require_bf16 = moe});
}

// One packet is live from a pre operation through its matching sub-block. Bind at
// the persistent frame boundary, outside any stem, tap or sub-block scratch scope.
struct BlockActivation {
    std::optional<WorkspaceArena::Scope> storage;
    ops::ActivationPacketPlan plan{};
    ops::ActivationPacket packet{};

    ops::MhcPreOutputs bind(WorkspaceArena& ws, const Tensor& bf16,
                            const ops::MhcCoefficients& coeffs, ops::ActivationPacketPlan next) {
        storage.reset();
        plan = next;
        if (!plan.packet_bytes) { return {bf16, coeffs}; }
        storage.emplace(ws.scope());
        packet.opaque_storage = ws.alloc_bytes(plan.packet_bytes, 256U);
        return {plan.requires_bf16 ? bf16 : Tensor{}, coeffs, &packet, &plan};
    }

    const ops::ActivationPacket* get() const { return storage ? &packet : nullptr; }
};

void zero_tail_cols(Tensor& mat, std::int32_t valid_cols, std::int32_t total_cols,
                    const ExecutionView& exec) {
    if (valid_cols >= total_cols) { return; }
    const std::size_t col_bytes = static_cast<std::size_t>(mat.ne[0]) * dtype_size(mat.dtype);
    const std::size_t off       = static_cast<std::size_t>(valid_cols) * col_bytes;
    const std::size_t len       = static_cast<std::size_t>(total_cols - valid_cols) * col_bytes;
    zero_device_bytes_kernel_async(mat.memory_span().subspan(off, len), exec);
}

Tensor prefix_cols_2d(Tensor& mat, std::int32_t rows, std::int32_t valid_cols) {
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(valid_cols) *
        dtype_size(mat.dtype);
    return Tensor(mat.memory_span().subspan(0, bytes), mat.dtype, {rows, valid_cols});
}

void copy_local_slice_2d(const Tensor& full_2d, std::int32_t begin, std::int32_t count,
                         std::int32_t segment, Tensor& loc_2d, const ExecutionView& exec) {
    const std::size_t col_bytes = static_cast<std::size_t>(loc_2d.ne[0]) * dtype_size(loc_2d.dtype);
    if (count > 0) {
        copy_bytes_async(
            loc_2d.memory_span().subspan(0, static_cast<std::size_t>(count) * col_bytes),
            full_2d.const_memory_span().subspan(static_cast<std::size_t>(begin) * col_bytes,
                                                static_cast<std::size_t>(count) * col_bytes),
            exec);
    }
    zero_tail_cols(loc_2d, count, segment, exec);
}

void capture_dflash_slot(Tensor features, std::uint32_t slot, const Tensor& x,
                         const ExecutionView& exec) {
    if (!features.data || slot == UINT32_MAX) { return; }
    const std::size_t width = static_cast<std::size_t>(x.ne[0]) * sizeof(std::uint16_t);
    const std::size_t off   = static_cast<std::size_t>(slot) * width;
    if (features.dtype != DType::BF16 ||
        static_cast<std::size_t>(features.ne[0]) * sizeof(std::uint16_t) < off + width) {
        throw std::invalid_argument("glm5next: invalid DFlash feature slot");
    }
    copy_rows_async(features.memory_span().subspan(off, features.bytes() - off),
                    static_cast<std::size_t>(features.nb[1]), x.const_memory_span(), width, width,
                    static_cast<std::size_t>(x.ne[1]), exec);
}

// Bit-exact BF16 stream mean fallback for the rare case where a PP stage ends right on a DFlash2
// target layer (where mhc_post runs without a subsequent mhc_post_pre).
void compute_stream_mean_bf16(const Tensor& residual_h_s_m, std::int32_t h, std::int32_t streams,
                              std::int32_t cols, Tensor& mean_out, WorkspaceArena& ws,
                              const ExecutionView& exec) {
    auto sc = ws.scope();
    if (streams <= 0 || streams > 4) {
        throw std::invalid_argument("glm5next: unsupported mHC stream count for boundary tap");
    }
    std::array<Tensor, 4> split_streams{};
    std::array<Tensor, 4> scaled_bf16{};
    std::array<Tensor, 4> scaled_fp32{};
    for (std::int32_t s = 0; s < streams; ++s) {
        split_streams[static_cast<std::size_t>(s)] = ws.alloc_tensor(DType::BF16, {h, cols});
        scaled_bf16[static_cast<std::size_t>(s)]   = ws.alloc_tensor(DType::BF16, {h, cols});
        scaled_fp32[static_cast<std::size_t>(s)]   = ws.alloc_tensor(DType::FP32, {h, cols});
    }
    ops::split_features(residual_h_s_m.view({h * streams, cols}),
                        std::span<const Tensor>(split_streams.data(),
                                                static_cast<std::size_t>(streams)),
                        exec);
    const float inv_s = 1.0F / static_cast<float>(streams);
    for (std::int32_t s = 0; s < streams; ++s) {
        auto idx = static_cast<std::size_t>(s);
        zero_device_bytes_kernel_async(scaled_bf16[idx].memory_span(), exec);
        ops::residual_add(split_streams[idx], scaled_bf16[idx], exec, inv_s);
        ops::cast(scaled_bf16[idx], scaled_fp32[idx], exec);
    }
    ops::sum_contributions(
        std::span<const Tensor>(scaled_fp32.data(), static_cast<std::size_t>(streams)), nullptr,
        mean_out, {}, 1, exec);
}

TextBatch batch_metadata(const BatchedTextStepInput& in, WorkspaceArena& ws,
                         const ExecutionView& exec) {
    const std::int32_t t = in.token_ids.ne[0];
    const std::int32_t b = in.token_ids.ne[1];
    const auto* records  = in.replay_records;
    if (t < 1 || b < 1 || t > INT_MAX / b || in.state.num_seqs != b ||
        (records != nullptr &&
         (records->token_ids.ne[0] != t || records->token_ids.ne[1] != b))) {
        throw std::invalid_argument("glm5next: batched step/replay record dimensions mismatch");
    }
    TextBatch step{};
    step.width      = t;
    step.batch      = b;
    step.table_rows = in.table_rows;
    step.positions  = in.positions.view({t, b});
    step.offsets    = (records != nullptr) ? records->offsets : ws.alloc_tensor(DType::I32, {b});
    zero_device_bytes_kernel_async(step.offsets.memory_span(), exec);
    step.valid_columns = (records != nullptr) ? records->valid_columns : in.valid_columns;
    if (!in.valid_columns.data) {
        if (records == nullptr) { step.valid_columns = ws.alloc_tensor(DType::I32, {b}); }
        auto scalar = ws.alloc_tensor(DType::I32, {1});
        ops::set_i32_scalar(scalar, t, exec);
        ops::offset_i32_positions(step.offsets, scalar, step.valid_columns, exec);
    } else if (records != nullptr && in.valid_columns.data != step.valid_columns.data) {
        copy_bytes_async(step.valid_columns.memory_span(), in.valid_columns.const_memory_span(),
                         exec);
    }
    step.base_positions =
        (records != nullptr) ? records->base_positions : ws.alloc_tensor(DType::I32, {b});
    if (records == nullptr && t == 1) {
        step.base_positions = in.positions.view({b});
    } else {
        copy_rows_async(step.base_positions.memory_span(), sizeof(std::int32_t),
                        in.positions.const_memory_span(),
                        sizeof(std::int32_t) * static_cast<std::size_t>(t), sizeof(std::int32_t),
                        static_cast<std::size_t>(b), exec);
    }
    if (records != nullptr && in.token_ids.data != records->token_ids.data) {
        copy_bytes_async(records->token_ids.memory_span(), in.token_ids.const_memory_span(), exec);
    }
    return step;
}

struct MhcPartition {
    comm::CollectiveGroup* group = nullptr;
    std::int32_t peers           = 1;
    std::int32_t rank            = 0;
    std::int32_t begin           = 0;
    std::int32_t count           = 0;
    std::int32_t segment         = 0;
    std::int32_t padded          = 0;

    MhcPartition(std::int32_t m, comm::CollectiveGroup* g) : group(g) {
        peers   = (g != nullptr) ? static_cast<std::int32_t>(g->size()) : 1;
        rank    = (g != nullptr) ? static_cast<std::int32_t>(g->rank()) : 0;
        padded  = align_up_i32(m, static_cast<std::uint32_t>(peers));
        segment = padded / peers;
        begin   = rank * segment;
        count   = std::clamp(m - begin, 0, segment);
    }

    [[nodiscard]] bool active() const noexcept { return group != nullptr; }

    void all_gather_to_full(const Tensor& loc_2d, Tensor& full_2d, WorkspaceArena& ws,
                            const ExecutionView& exec) const {
        if (!active()) {
            if (loc_2d.data != full_2d.data) {
                copy_bytes_async(full_2d.memory_span(), loc_2d.const_memory_span(), exec);
            }
            return;
        }
        auto sc        = ws.scope();
        const auto rows = full_2d.ne[0];
        const auto m    = full_2d.ne[1];
        Tensor pad      = (padded == m) ? full_2d : ws.alloc_tensor(DType::BF16, {rows, padded});
        common::TokenPartition::all_gather_uniform(loc_2d, pad, *group, exec);
        if (pad.data != full_2d.data) {
            copy_bytes_async(full_2d.memory_span(),
                             prefix_cols_2d(pad, rows, m).const_memory_span(), exec);
        }
    }
};

} // namespace

Glm5NextTextExecutor::Glm5NextTextExecutor(const Glm5NextConfig& cfg,
                                           const Glm5NextContextLayout& ctx,
                                           const Glm5NextWeights& weights,
                                           const model::ExecutionTopology& topo, model::RankId rank,
                                           ParallelCommBindings comm, std::int32_t max_tokens,
                                           std::int32_t max_batch,
                                           common::dflash::DFlashPpRelayPlan dflash_relay)
    : cfg_(cfg), ctx_(ctx), w_(weights), rank_(topo.rank(rank)),
      sharing_(model::compute_ep_input_sharing(topo, rank)),
      no_sp_sharing_(compute_ep_input_sharing_no_sp(topo, rank)), comm_(std::move(comm)),
      feature_slot_for_layer_(cfg.text.num_hidden_layers(), UINT32_MAX),
      dflash_relay_(std::move(dflash_relay)), moe_workspace_(w_.layers.size(), 0U),
      moe_outputs_(w_.layers.size()) {
    if (max_tokens < 1 || max_batch < 1 || w_.layers.empty()) {
        throw std::invalid_argument("glm5next: invalid stage or capacity in Glm5NextTextExecutor");
    }
    auto require_group = [](model::ParallelCoordinate axis, comm::CollectiveGroup* group,
                            const char* name) {
        if (axis.size > 1U &&
            (group == nullptr || group->size() != axis.size || group->rank() != axis.rank)) {
            throw std::invalid_argument(std::string("glm5next: missing or mismatched group ") +
                                        name);
        }
    };
    require_group(rank_.tp, comm_.tp_group, "TP");
    require_group(rank_.pcp, comm_.pcp_group, "PCP");
    require_group(rank_.dcp, comm_.dcp_group, "DCP");
    require_group(rank_.kv_cp, comm_.kv_cp_group, "KV_CP");
    require_group(rank_.sp, comm_.sp_group, "SP");

    for (std::size_t i = 0; i < cfg_.dflash.target_layer_ids.size(); ++i) {
        const std::uint32_t lid = cfg_.dflash.target_layer_ids[i];
        if (lid >= feature_slot_for_layer_.size()) {
            throw std::invalid_argument("glm5next: DFlash2 target layer index out of range");
        }
        feature_slot_for_layer_[lid] = static_cast<std::uint32_t>(i);
    }

    const bool gather_sp =
        full_sp(rank_) && rank_.etp.size > 1U && comm_.sp_group != nullptr;
    const std::int32_t moe_cap =
        (gather_sp && rank_.ep.size > 1U) ? align_up_i32(max_tokens, rank_.sp.size) : max_tokens;

    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        if (w_.layers[i].ffn_kind == FfnKind::Moe) { has_local_moe_ = true; }
    }
    if (has_local_moe_) {
        require_group(rank_.ep, comm_.ep_group, "EP");
        require_group(rank_.etp, comm_.etp_group, "ETP");
        if (sharing_.partially_replicated &&
            (rank_.etp.size > 1U || comm_.tp_group == nullptr ||
             sharing_.shared_lanes != rank_.tp.size)) {
            throw std::invalid_argument(
                "glm5next: partially replicated EP input requires ETP=1 and TP=shared_lanes");
        }
        for (std::size_t i = 0; i < w_.layers.size(); ++i) {
            if (w_.layers[i].ffn_kind != FfnKind::Moe) { continue; }
            for (auto regime : {comm::MoeRegime::Decode, comm::MoeRegime::Prefill}) {
                auto* backend = comm_.moe_backend_for_layer(i, regime);
                if (backend) {
                    auto& plan = regime == comm::MoeRegime::Decode ? moe_outputs_[i].decode
                                                                   : moe_outputs_[i].prefill;
                    plan = backend->plan_additive_output();
                    shared_width_ = std::max(shared_width_, static_cast<int>(plan.shared_width));
                }
                moe_workspace_[i] = std::max(
                    moe_workspace_[i],
                    moe_backend_workspace_bytes(cfg_, w_.layers[i].moe, rank_, comm_, backend,
                                                moe_cap, sharing_.fully_replicated, regime));
                if (no_sp_sharing_.fully_replicated && !sharing_.fully_replicated) {
                    moe_workspace_[i] = std::max(
                        moe_workspace_[i],
                        moe_backend_workspace_bytes(cfg_, w_.layers[i].moe, rank_, comm_, backend,
                                                    moe_cap, true, regime));
                }
                if ((sharing_.fully_replicated || no_sp_sharing_.fully_replicated) &&
                    (full_sp(rank_) || rank_.pcp.size > 1U)) {
                    moe_workspace_[i] = std::max(
                        moe_workspace_[i],
                        moe_backend_workspace_bytes(cfg_, w_.layers[i].moe, rank_, comm_, backend,
                                                    moe_cap, false, regime));
                }
            }
        }
    }
}

std::size_t Glm5NextTextExecutor::workspace_bytes(std::int32_t max_tokens,
                                                  std::int32_t max_batch) const {
    const std::int32_t m   = std::max(1, max_tokens);
    const std::int32_t bat = std::max(1, max_batch);
    const auto& tc         = cfg_.text;
    const auto h           = static_cast<std::int32_t>(tc.hidden_size);
    const auto s           = static_cast<std::int32_t>(tc.mhc.streams);
    const auto mhc_geom    = make_mhc_geometry(tc);
    const std::uint32_t part_max =
        std::max<std::uint32_t>(full_sp(rank_) ? rank_.sp.size : 1U, rank_.pcp.size);
    const std::int32_t m_pad = align_up_i32(m, part_max);

    SizingArena a;
    // Batched step metadata scratch (offsets, valid_columns, scalar, base_positions).
    (void)a.alloc_tensor(DType::I32, {bat});
    (void)a.alloc_tensor(DType::I32, {bat});
    (void)a.alloc_tensor(DType::I32, {1});
    (void)a.alloc_tensor(DType::I32, {bat});

    // Persistent per-step mHC state (residual + ping-pong coeffs + block_in/out).
    (void)a.alloc_tensor(DType::BF16, {h, s, m});
    (void)a.alloc_tensor(DType::BF16, {h, m});
    (void)a.alloc_tensor(DType::BF16, {h, m});
    for (int k = 0; k < 2; ++k) {
        (void)a.alloc_tensor(DType::FP32, {s, m});
        (void)a.alloc_tensor(DType::FP32, {s, s, m});
    }

    if (shared_width_) { (void)a.alloc_tensor(DType::BF16, {shared_width_, m}); }
    std::size_t packet_bytes = 0;
    for (const auto& layer : w_.layers) {
        packet_bytes = std::max({packet_bytes, attention_plan(layer, 1, m).packet_bytes,
                                 ffn_plan(layer, 1, m).packet_bytes});
    }
    if (packet_bytes) { (void)a.alloc_bytes(packet_bytes, 256U); }

    // Stem embedding and local SP/PCP slice.
    if (w_.owns_embedding) {
        auto esc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {h, m});
        if (part_max > 1U) { (void)a.alloc_tensor(DType::BF16, {h, m}); }
    } else if (part_max > 1U) {
        auto rsc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {h * s, m});
    }

    // mHC op scratch peak.
    const std::size_t mhc_peak = std::max({
        ops::mhc_expand_pre_workspace_capacity_bytes(mhc_geom, 1, m),
        ops::mhc_pre_workspace_capacity_bytes(mhc_geom, 1, m),
        ops::mhc_post_pre_workspace_capacity_bytes(mhc_geom, 1, m),
        ops::mhc_post_mean_norm_workspace_capacity_bytes(mhc_geom, 1, m),
    });

    // Layer mixer / FFN peak (including SP/PCP gather/reduce buffers + partially_replicated).
    std::size_t layer_peak = mhc_peak;
    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        const auto& l = w_.layers[i];
        {
            auto msc = a.scope();
            if (part_max > 1U) {
                (void)a.alloc_tensor(DType::BF16, {h, m_pad});
                (void)a.alloc_tensor(DType::BF16, {h, m_pad});
            }
            const std::size_t mix_bytes =
                (l.mixer_kind == MixerKind::Kda)
                    ? kda_workspace_bytes(tc, ctx_, l.kda, m, bat)
                    : mla_workspace_bytes(tc, l.mla, ctx_.kv_format, rank_, m, bat);
            (void)a.alloc_bytes(mix_bytes);
            layer_peak = std::max(layer_peak, a.peak_bytes());
        }
        {
            auto fsc = a.scope();
            if (l.ffn_kind == FfnKind::Dense) {
                if (part_max > 1U) {
                    (void)a.alloc_tensor(DType::BF16, {h, m_pad});
                    (void)a.alloc_tensor(DType::BF16, {h, m_pad});
                }
                (void)a.alloc_bytes(dense_ffn_workspace_bytes(tc, l.dense, m));
            } else {
                const bool gather_sp =
                    full_sp(rank_) && rank_.etp.size > 1U && comm_.sp_group != nullptr;
                if (full_sp(rank_) || sharing_.partially_replicated) {
                    (void)a.alloc_tensor(DType::I32, {m}); // sliced TokenValidity
                }
                if (gather_sp) {
                    const std::int32_t sp_pad = align_up_i32(m, rank_.sp.size);
                    (void)a.alloc_tensor(DType::BF16, {h, sp_pad});
                    (void)a.alloc_tensor(DType::BF16, {h, sp_pad});
                } else if (sharing_.partially_replicated) {
                    const auto lanes = static_cast<std::int32_t>(sharing_.shared_lanes);
                    const auto slice_slot = std::max(1, (m + lanes - 1) / lanes);
                    (void)a.alloc_tensor(DType::BF16, {h, slice_slot});
                    (void)a.alloc_tensor(DType::BF16, {h, slice_slot});
                    (void)a.alloc_tensor(DType::BF16, {h, slice_slot * lanes});
                }
                (void)a.alloc_bytes(moe_ffn_workspace_bytes(moe_workspace_[i]));
            }
            layer_peak = std::max(layer_peak, a.peak_bytes());
        }
    }

    // DFlash tap / PP-boundary stream mean / terminal gather scratch.
    {
        auto tsc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {h, m});
        (void)a.alloc_tensor(DType::BF16, {h, m_pad});
        (void)a.alloc_bytes(mhc_peak);
    }
    if (!w_.owns_lm_head) {
        auto psc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {h, m});
        for (std::int32_t k = 0; k < s; ++k) {
            (void)a.alloc_tensor(DType::BF16, {h, m});
            (void)a.alloc_tensor(DType::BF16, {h, m});
            (void)a.alloc_tensor(DType::FP32, {h, m});
        }
        if (part_max > 1U) { (void)a.alloc_tensor(DType::BF16, {h * s, m_pad}); }
    }
    if (part_max > 1U) {
        auto gsc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {h, m});
        (void)a.alloc_tensor(DType::BF16, {h, m_pad});
        (void)a.alloc_bytes(mhc_peak);
    }
    // ZeroSource scratch.
    if (has_local_moe_) {
        auto zsc                  = a.scope();
        const bool gather_sp      = full_sp(rank_) && rank_.etp.size > 1U;
        const std::int32_t z_cols = gather_sp ? align_up_i32(m, rank_.sp.size) : m;
        (void)a.alloc_tensor(DType::BF16, {h, z_cols});
        (void)a.alloc_tensor(DType::BF16, {h, z_cols});
        std::size_t max_moe = 0;
        for (auto b : moe_workspace_) { max_moe = std::max(max_moe, b); }
        (void)a.alloc_bytes(moe_ffn_workspace_bytes(max_moe));
    }

    return std::max(a.peak_bytes(), layer_peak);
}

template <class Step>
void Glm5NextTextExecutor::run(const Step& in, Tensor& hidden_out, WorkspaceArena& ws,
                               const ExecutionView& exec) const {
    constexpr bool ragged = std::is_same_v<Step, RaggedTextStepInput>;
    const auto& tc        = cfg_.text;
    const auto h          = static_cast<std::int32_t>(tc.hidden_size);
    const auto s          = static_cast<std::int32_t>(tc.mhc.streams);
    const auto mhc_params = make_mhc_params(tc);
    const auto regime     = in.moe_regime;
    const bool gather_sp  = full_sp(rank_) && rank_.etp.size > 1U && comm_.sp_group != nullptr;

    auto outer = ws.scope();

    // -------------------------------------------------------------------------
    // 1. Zero-source participation (coupled DP x EP / VTP empty replica)
    // -------------------------------------------------------------------------
    if (in.zero_source) {
        const std::int32_t raw_slot = std::max<std::int32_t>(1, in.slot_tokens);
        if (has_local_moe_ && rank_.ep.size > 1U) {
            std::int32_t z_slot = raw_slot;
            if (sharing_.partially_replicated && !full_sp(rank_)) {
                const auto lanes = static_cast<std::int32_t>(sharing_.shared_lanes);
                z_slot           = std::max(1, (raw_slot + lanes - 1) / lanes);
            } else if (gather_sp) {
                z_slot = align_up_i32(raw_slot, rank_.sp.size);
            }
            Tensor z_in  = ws.alloc_tensor(DType::BF16, {h, z_slot});
            Tensor z_out = ws.alloc_tensor(DType::BF16, {h, z_slot});
            zero_device_bytes_kernel_async(z_in.memory_span(), exec);
            for (std::size_t i = 0; i < w_.layers.size(); ++i) {
                if (w_.layers[i].ffn_kind != FfnKind::Moe) { continue; }
                const MoeDispatchParams dp{
                    .rank                = rank_,
                    .comm                = comm_,
                    .backend             = comm_.moe_backend_for_layer(i, regime),
                    .backend_bytes       = moe_workspace_[i],
                    .slot_tokens         = z_slot,
                    .owned_begin         = 0U,
                    .owned_count         = 0U,
                    .ep_input_replicated = sharing_.fully_replicated,
                    .graph_capture_mode  = in.graph_capture_mode,
                    .zero_source         = true,
                };
                run_moe_ffn(tc, w_.layers[i].moe, dp, z_in, ops::TokenValidity{}, z_out, ws, exec);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 2. Build TextBatch & determine token partition (PCP split vs SP vs None)
    // -------------------------------------------------------------------------
    TextBatch step{};
    const Glm5NextReplayRecords* replay = nullptr;
    if constexpr (ragged) {
        step.width      = in.batch.total_tokens;
        step.batch      = 1;
        step.ragged     = &in.batch;
        step.positions  = in.batch.positions;
        step.table_rows = in.batch.table_rows;
    } else {
        step   = batch_metadata(in, ws, exec);
        replay = in.replay_records;
    }
    const std::int32_t m = step.tokens();
    if (m <= 0 || (in.slot_tokens > 0 && in.slot_tokens < m)) {
        throw std::invalid_argument("glm5next: invalid token count or collective slot");
    }

    const bool pcp_split_active =
        ragged && rank_.pcp.size > 1U && rank_.tp.size == 1U && comm_.pcp_group != nullptr &&
        m >= static_cast<std::int32_t>(rank_.pcp.size);
    const bool sp_active =
        !pcp_split_active && full_sp(rank_) && comm_.sp_group != nullptr &&
        (ragged ? (m >= static_cast<std::int32_t>(rank_.sp.size)) : (m >= kMhcSpMinTokens));
    comm::CollectiveGroup* part_group =
        pcp_split_active ? comm_.pcp_group : (sp_active ? comm_.sp_group : nullptr);
    const MhcPartition part(m, part_group);
    const std::int32_t n_loc = part.segment;

    // -------------------------------------------------------------------------
    // 3. Allocate mHC persistent frame on local columns [n_loc]
    // -------------------------------------------------------------------------
    Tensor residual  = ws.alloc_tensor(DType::BF16, {h, s, n_loc});
    Tensor block_in  = ws.alloc_tensor(DType::BF16, {h, n_loc});
    Tensor block_out = ws.alloc_tensor(DType::BF16, {h, n_loc});
    std::array<ops::MhcCoefficients, 2> coeffs{};
    for (int k = 0; k < 2; ++k) {
        coeffs[static_cast<std::size_t>(k)] = ops::MhcCoefficients{
            .post = ws.alloc_tensor(DType::FP32, {s, n_loc}),
            .mix  = ws.alloc_tensor(DType::FP32, {s, s, n_loc}),
        };
    }
    int cur_c = 0;
    const bool distributed_moe = comm_.ep_group && comm_.ep_group->size() > 1U;
    Tensor shared_out = shared_width_ ? ws.alloc_tensor(DType::BF16, {shared_width_, n_loc}) : Tensor{};
    Tensor* aux       = nullptr;
    BlockActivation activation;
    // Opaque packets describe whole columns. A BF16 all-gather changes the
    // projection input, whereas PCP MLA prepares directly on local columns.
    auto bind_attention = [&](const TextLayerWeights& layer, int c) {
        const bool gather = sp_active || (pcp_split_active && layer.mixer_kind == MixerKind::Kda);
        return activation.bind(ws, block_in, coeffs[static_cast<std::size_t>(c)],
                               gather ? ops::ActivationPacketPlan{}
                                      : attention_plan(layer, n_loc, n_loc));
    };

    const auto& pipe = (comm_.pipeline_exec != nullptr) ? *comm_.pipeline_exec : exec;
    Tensor relay_buf = in.dflash_relay_buf;

    // -------------------------------------------------------------------------
    // 4. Stem: Embedding (+ optional vision scatter) -> mhc_expand_pre, OR PP recv -> mhc_pre
    // -------------------------------------------------------------------------
    auto pre_out = bind_attention(w_.layers.front(), cur_c);
    if (w_.owns_embedding) {
        auto esc        = ws.scope();
        Tensor emb_full = ws.alloc_tensor(DType::BF16, {h, m});
        if constexpr (ragged) {
            if (in.external_embed_in.data != nullptr) {
                copy_bytes_async(emb_full.memory_span(), in.external_embed_in.const_memory_span(),
                                 exec);
            } else {
                ops::embedding(in.token_ids.view({m}), w_.token_embedding, emb_full, exec);
                if (in.vision_features.data != nullptr) {
                    ops::scatter(in.vision_features, in.vision_dst_cols, emb_full, exec);
                }
            }
        } else {
            ops::embedding(in.token_ids.view({m}), w_.token_embedding, emb_full, exec);
        }
        Tensor emb_loc = emb_full;
        if (part.active()) {
            emb_loc = ws.alloc_tensor(DType::BF16, {h, n_loc});
            copy_local_slice_2d(emb_full, part.begin, part.count, n_loc, emb_loc, exec);
        }
        ops::mhc_expand_pre(emb_loc, w_.layers[0].attention_hc.pre, mhc_params, residual, pre_out,
                            ws, exec);
    } else {
        auto rsc        = ws.scope();
        Tensor recv_res = part.active() ? ws.alloc_tensor(DType::BF16, {h * s, m})
                                        : residual.view({h * s, m});
        if (in.external_hidden_in.data != nullptr) {
            copy_bytes_async(recv_res.memory_span(), in.external_hidden_in.const_memory_span(),
                             exec);
        } else if (comm_.stage_rt != nullptr) {
            if (dflash_relay_.receives_from_prev()) {
                if (!relay_buf.data) {
                    throw std::invalid_argument("glm5next: missing DFlash relay buffer on PP recv");
                }
                const std::size_t in_bytes =
                    dflash_relay_.incoming_bytes(static_cast<std::size_t>(relay_buf.ne[1]));
                const std::array<MemorySpan, 2> fields{
                    recv_res.memory_span(),
                    relay_buf.memory_span().subspan(0U, in_bytes),
                };
                comm_.stage_rt->recv_from_prev_stage_multi(in.microbatch_id, fields, pipe, exec);
            } else {
                comm_.stage_rt->recv_from_prev_stage(in.microbatch_id, recv_res, pipe, exec);
            }
        } else {
            throw std::invalid_argument("glm5next: missing pipeline stage input");
        }
        if (part.active()) {
            Tensor res_flat = residual.view({h * s, n_loc});
            copy_local_slice_2d(recv_res, part.begin, part.count, n_loc, res_flat, exec);
        }
        ops::mhc_pre(residual, w_.layers[0].attention_hc.pre, mhc_params, pre_out, ws, exec);
    }

    // Helper to dispatch MoE FFN across all EP / ETP / SP / PCP / partially_replicated regimes.
    const bool slice_moe  = sharing_.partially_replicated && !part.active();
    const bool gather_moe = sp_active && gather_sp;
    auto run_layer_moe = [&](std::size_t local_idx, comm::MoeBackend* backend, Tensor& ffn_in_loc,
                             Tensor& ffn_out_loc) {
        auto fsc = ws.scope();
        const auto& mw = w_.layers[local_idx].moe;
        const ops::TokenValidity full_validity{step.valid_columns, step.width};
        const std::int32_t domain_slot = std::max(1, in.slot_tokens > 0 ? in.slot_tokens : m);

        if (slice_moe) {
            const auto lanes = static_cast<std::int32_t>(sharing_.shared_lanes);
            const auto lane  = static_cast<std::int32_t>(sharing_.my_shared_lane);
            const std::int32_t slice_slot = std::max(1, (domain_slot + lanes - 1) / lanes);
            const std::int32_t slice_begin = lane * slice_slot;
            const std::int32_t slice_len =
                (m > slice_begin) ? std::min(slice_slot, m - slice_begin) : 0;
            const std::size_t col_b = static_cast<std::size_t>(h) * sizeof(std::uint16_t);
            Tensor slice_out        = ws.alloc_tensor(DType::BF16, {h, slice_slot});
            Tensor slice_aux = aux ? ws.alloc_tensor(DType::BF16, {h, slice_slot}) : Tensor{};
            if (slice_len > 0) {
                Tensor in_slice(
                    ffn_in_loc.memory_span().subspan(static_cast<std::size_t>(slice_begin) * col_b,
                                                     static_cast<std::size_t>(slice_len) * col_b),
                    DType::BF16, {h, slice_len});
                Tensor out_live(
                    slice_out.memory_span().subspan(0U, static_cast<std::size_t>(slice_len) * col_b),
                    DType::BF16, {h, slice_len});
                Tensor aux_live = aux ? prefix_cols_2d(slice_aux, h, slice_len) : Tensor{};
                ops::TokenValidity slice_val{};
                if (!full_validity.empty()) {
                    slice_val = ops::slice_token_validity(
                        full_validity, static_cast<std::uint32_t>(slice_begin),
                        static_cast<std::uint32_t>(slice_len), ws, exec);
                }
                const MoeDispatchParams dp{
                    .rank                = rank_,
                    .comm                = comm_,
                    .backend             = backend,
                    .backend_bytes       = moe_workspace_[local_idx],
                    .slot_tokens         = slice_slot,
                    .owned_begin         = 0U,
                    .owned_count         = static_cast<std::uint32_t>(slice_len),
                    .ep_input_replicated = false,
                    .graph_capture_mode  = in.graph_capture_mode,
                    .zero_source         = false,
                    .split_shared_output = aux ? &aux_live : nullptr,
                };
                run_moe_ffn(tc, mw, dp, in_slice, slice_val, out_live, ws, exec);
            } else {
                Tensor dummy_in = ws.alloc_tensor(DType::BF16, {h, slice_slot});
                const MoeDispatchParams dp{
                    .rank                = rank_,
                    .comm                = comm_,
                    .backend             = backend,
                    .backend_bytes       = moe_workspace_[local_idx],
                    .slot_tokens         = slice_slot,
                    .owned_begin         = 0U,
                    .owned_count         = 0U,
                    .ep_input_replicated = false,
                    .graph_capture_mode  = in.graph_capture_mode,
                    .zero_source         = true,
                };
                run_moe_ffn(tc, mw, dp, dummy_in, ops::TokenValidity{}, slice_out, ws, exec);
            }
            Tensor full_out = ws.alloc_tensor(DType::BF16, {h, slice_slot * lanes});
            auto gather     = [&](Tensor& slice, Tensor& dest) {
                group_all_gather(comm_.tp_group, slice, full_out, exec);
                copy_bytes_async(dest.memory_span(),
                                 prefix_cols_2d(full_out, h, m).const_memory_span(), exec);
            };
            gather(slice_out, ffn_out_loc);
            if (aux) { gather(slice_aux, *aux); }
            return;
        }

        if (gather_moe) {
            Tensor x_all = ws.alloc_tensor(DType::BF16, {h, part.padded});
            common::TokenPartition::all_gather_uniform(ffn_in_loc, x_all, *comm_.sp_group, exec);
            Tensor out_all     = ws.alloc_tensor(DType::BF16, {h, part.padded});
            Tensor x_live      = prefix_cols_2d(x_all, h, m);
            Tensor out_live    = prefix_cols_2d(out_all, h, m);
            std::int32_t slots = std::max(m, domain_slot);
            if (rank_.ep.size > 1U) { slots = align_up_i32(slots, rank_.sp.size); }
            const bool use_sp_rs =
                (rank_.ep.size == 1U && rank_.etp.size == rank_.sp.size &&
                 comm_.etp_group == comm_.sp_group);
            const MoeDispatchParams dp{
                .rank                = rank_,
                .comm                = comm_,
                .backend             = backend,
                .backend_bytes       = moe_workspace_[local_idx],
                .slot_tokens         = slots,
                .owned_begin         = 0U,
                .owned_count         = UINT32_MAX,
                .ep_input_replicated = sharing_.fully_replicated,
                .graph_capture_mode  = in.graph_capture_mode,
                .zero_source         = false,
                .skip_etp_all_reduce = use_sp_rs,
            };
            run_moe_ffn(tc, mw, dp, x_live, full_validity, out_live, ws, exec);
            zero_tail_cols(out_all, m, part.padded, exec);
            if (use_sp_rs) {
                common::TokenPartition::reduce_scatter_uniform(out_all, ffn_out_loc,
                                                               *comm_.sp_group, exec);
            } else {
                copy_bytes_async(ffn_out_loc.memory_span(),
                                 out_all.slice(1, part.begin, n_loc).const_memory_span(), exec);
            }
            return;
        }

        if (sp_active || pcp_split_active) {
            const std::int32_t slots =
                (rank_.dp.size > 1U && in.slot_tokens > 0) ? std::max(n_loc, domain_slot) : n_loc;
            if (part.count > 0) {
                ops::TokenValidity local_val{};
                if (!full_validity.empty()) {
                    local_val = ops::slice_token_validity(
                        full_validity, static_cast<std::uint32_t>(part.begin),
                        static_cast<std::uint32_t>(part.count), ws, exec);
                }
                Tensor in_live  = prefix_cols_2d(ffn_in_loc, h, part.count);
                Tensor out_live = prefix_cols_2d(ffn_out_loc, h, part.count);
                Tensor aux_live = aux ? prefix_cols_2d(*aux, h, part.count) : Tensor{};
                const MoeDispatchParams dp{
                    .rank                = rank_,
                    .comm                = comm_,
                    .backend             = backend,
                    .backend_bytes       = moe_workspace_[local_idx],
                    .slot_tokens         = slots,
                    .owned_begin         = 0U,
                    .owned_count         = UINT32_MAX,
                    .ep_input_replicated = false,
                    .graph_capture_mode  = in.graph_capture_mode,
                    .zero_source         = false,
                    .hidden_packet       = activation.get(),
                    .split_shared_output = aux ? &aux_live : nullptr,
                };
                run_moe_ffn(tc, mw, dp, in_live, local_val, out_live, ws, exec);
                zero_tail_cols(ffn_out_loc, part.count, n_loc, exec);
                if (aux) { zero_tail_cols(*aux, part.count, n_loc, exec); }
            } else {
                zero_device_bytes_kernel_async(ffn_out_loc.memory_span(), exec);
                if (rank_.ep.size > 1U) {
                    const MoeDispatchParams dp{
                        .rank                = rank_,
                        .comm                = comm_,
                        .backend             = backend,
                        .backend_bytes       = moe_workspace_[local_idx],
                        .slot_tokens         = slots,
                        .owned_begin         = 0U,
                        .owned_count         = 0U,
                        .ep_input_replicated = false,
                        .graph_capture_mode  = in.graph_capture_mode,
                        .zero_source         = true,
                    };
                    run_moe_ffn(tc, mw, dp, ffn_in_loc, ops::TokenValidity{}, ffn_out_loc, ws,
                                exec);
                }
            }
            return;
        }

        std::int32_t slots = domain_slot;
        if (gather_sp && rank_.ep.size > 1U) { slots = align_up_i32(slots, rank_.sp.size); }
        const MoeDispatchParams dp{
            .rank                = rank_,
            .comm                = comm_,
            .backend             = backend,
            .backend_bytes       = moe_workspace_[local_idx],
            .slot_tokens         = slots,
            .owned_begin         = 0U,
            .owned_count         = UINT32_MAX,
            .ep_input_replicated = sharing_.fully_replicated || (!sp_active && !pcp_split_active &&
                                                                 no_sp_sharing_.fully_replicated),
            .graph_capture_mode  = in.graph_capture_mode,
            .zero_source         = false,
            .hidden_packet       = activation.get(),
            .split_shared_output = aux,
        };
        run_moe_ffn(tc, mw, dp, ffn_in_loc, full_validity, ffn_out_loc, ws, exec);
    };

    // -------------------------------------------------------------------------
    // 5. Layer loop (0 .. local_layers - 1)
    // -------------------------------------------------------------------------
    std::uint32_t kda_ord = 0;
    std::uint32_t mla_ord = 0;
    const std::size_t n_layers = w_.layers.size();

    for (std::size_t i = 0; i < n_layers; ++i) {
        const auto& lw = w_.layers[i];

        // 5a. Mixer (KDA or KPool MLA)
        if (lw.mixer_kind == MixerKind::Kda) {
            const std::uint32_t ord = kda_ord++;
            auto msc                = ws.scope();
            if (sp_active) {
                Tensor x_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                common::TokenPartition::all_gather_uniform(block_in, x_pad, *comm_.sp_group, exec);
                Tensor x_full  = prefix_cols_2d(x_pad, h, m);
                Tensor out_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                Tensor out_n   = prefix_cols_2d(out_pad, h, m);
                run_kda(tc, ctx_, lw.kda, x_full, step, in.state, ord,
                        (replay != nullptr) ? &replay->kda : nullptr, out_n, ws, exec);
                zero_tail_cols(out_pad, m, part.padded, exec);
                common::TokenPartition::reduce_scatter_uniform(out_pad, block_out, *comm_.sp_group,
                                                               exec);
            } else if (pcp_split_active) {
                Tensor x_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                common::TokenPartition::all_gather_uniform(block_in, x_pad, *comm_.pcp_group, exec);
                Tensor x_full   = prefix_cols_2d(x_pad, h, m);
                Tensor out_full = ws.alloc_tensor(DType::BF16, {h, m});
                run_kda(tc, ctx_, lw.kda, x_full, step, in.state, ord,
                        (replay != nullptr) ? &replay->kda : nullptr, out_full, ws, exec);
                copy_local_slice_2d(out_full, part.begin, part.count, n_loc, block_out, exec);
            } else {
                run_kda(tc, ctx_, lw.kda, block_in, step, in.state, ord,
                        (replay != nullptr) ? &replay->kda : nullptr, block_out, ws, exec,
                        activation.get());
                group_all_reduce_sum(comm_.tp_group, block_out, exec);
            }
        } else {
            const std::uint32_t ord = mla_ord++;
            auto msc                = ws.scope();
            const ops::KpoolTailStateView tail{
                in.state,
                ctx_.state_field(ctx_.main_kpool_raw_keys_field_idx),
                ctx_.state_field(ctx_.main_kpool_raw_gates_field_idx),
                ord,
            };
            const MlaCache cache{in.main_latent, in.main_index, tail, tail, ord};
            const ops::KpoolRawRecordWriteView rec =
                (replay != nullptr) ? replay->kpool_layer(ord) : ops::KpoolRawRecordWriteView{};
            if (pcp_split_active) {
                run_mla(tc, lw.mla, ctx_.kv_format, rank_, comm_, block_in, step, cache, rec, true,
                        MlaSelectionReuse{}, block_out, ws, exec, activation.get());
            } else if (sp_active) {
                Tensor x_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                common::TokenPartition::all_gather_uniform(block_in, x_pad, *comm_.sp_group, exec);
                Tensor x_full  = prefix_cols_2d(x_pad, h, m);
                Tensor out_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                Tensor out_n   = prefix_cols_2d(out_pad, h, m);
                run_mla(tc, lw.mla, ctx_.kv_format, rank_, comm_, x_full, step, cache, rec, false,
                        MlaSelectionReuse{}, out_n, ws, exec);
                zero_tail_cols(out_pad, m, part.padded, exec);
                common::TokenPartition::reduce_scatter_uniform(out_pad, block_out, *comm_.sp_group,
                                                               exec);
            } else {
                run_mla(tc, lw.mla, ctx_.kv_format, rank_, comm_, block_in, step, cache, rec, false,
                        MlaSelectionReuse{}, block_out, ws, exec, activation.get());
                group_all_reduce_sum(comm_.tp_group, block_out, exec);
            }
        }

        // 5b. Mixer mHC post + FFN mHC pre
        const bool moe = lw.ffn_kind == FfnKind::Moe;
        auto* backend  = moe ? comm_.moe_backend_for_layer(i, regime) : nullptr;
        const auto& output_plan = regime == comm::MoeRegime::Decode ? moe_outputs_[i].decode
                                                                    : moe_outputs_[i].prefill;
        aux = output_plan.shared_width && !gather_moe && part.count
                  ? &shared_out
                  : nullptr;
        {
            const int next_c = cur_c ^ 1;
            // An opaque packet cannot be sliced to remove padding or change token ownership.
            // Distributed shared experts quantize on their own stream, overlapping the
            // routed all-gather. Keep the packet off the critical path even for full shards.
            const bool local = moe ? !distributed_moe && backend && !slice_moe && !gather_moe &&
                                         part.count == n_loc
                                   : !sp_active;
            auto next_out =
                activation.bind(ws, block_in, coeffs[static_cast<std::size_t>(next_c)],
                                local ? ffn_plan(lw, n_loc, n_loc) : ops::ActivationPacketPlan{});
            ops::mhc_post_pre(residual, block_out, coeffs[static_cast<std::size_t>(cur_c)],
                              lw.mlp_hc.pre, mhc_params, residual, next_out, ws, exec);
            cur_c = next_c;
        }

        // 5c. Dense or MoE FFN
        if (lw.ffn_kind == FfnKind::Dense) {
            auto fsc = ws.scope();
            if (sp_active) {
                Tensor x_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                common::TokenPartition::all_gather_uniform(block_in, x_pad, *comm_.sp_group, exec);
                Tensor x_full  = prefix_cols_2d(x_pad, h, m);
                Tensor out_pad = ws.alloc_tensor(DType::BF16, {h, part.padded});
                Tensor out_n   = prefix_cols_2d(out_pad, h, m);
                run_dense_ffn(tc, lw.dense, x_full, out_n, ws, exec);
                zero_tail_cols(out_pad, m, part.padded, exec);
                common::TokenPartition::reduce_scatter_uniform(out_pad, block_out, *comm_.sp_group,
                                                               exec);
            } else {
                run_dense_ffn(tc, lw.dense, block_in, block_out, ws, exec, activation.get());
                if (!pcp_split_active) { group_all_reduce_sum(comm_.tp_group, block_out, exec); }
            }
        } else {
            run_layer_moe(i, backend, block_in, block_out);
        }

        // 5d. Post-FFN transition + DFlash2 target layer mean_tap (offset 0 = layer glid directly!)
        const std::uint32_t glid = lw.global_layer_idx;
        const std::int32_t relay_plane =
            (dflash_relay_.active && relay_buf.data != nullptr &&
             glid < dflash_relay_.layer_to_relay_slot.size())
                ? dflash_relay_.layer_to_relay_slot[glid]
                : -1;
        const std::uint32_t direct_slot =
            (!dflash_relay_.active && in.dflash_features_out.data != nullptr &&
             glid < feature_slot_for_layer_.size())
                ? feature_slot_for_layer_[glid]
                : UINT32_MAX;
        const bool want_tap = (relay_plane >= 0) || (direct_slot != UINT32_MAX);
        const common::dflash::DFlashRaggedRelayDeviceWindow* rwin = nullptr;
        if constexpr (ragged) { rwin = in.dflash_relay_window; }

        if (i + 1U < n_layers) {
            const int next_c = cur_c ^ 1;
            auto next_out    = bind_attention(w_.layers[i + 1U], next_c);
            auto post_pre    = [&](const Tensor* mean_tap) {
                ops::mhc_post_pre(residual, block_out, coeffs[static_cast<std::size_t>(cur_c)],
                                  w_.layers[i + 1U].attention_hc.pre, mhc_params, residual,
                                  next_out, ws, exec, {.mean_tap = mean_tap, .aux_block_output = aux});
            };
            if (!want_tap) {
                post_pre(nullptr);
            } else if (!part.active() && !dflash_relay_.active &&
                       in.dflash_features_out.ne[1] * in.dflash_features_out.ne[2] == m &&
                       in.dflash_features_out.ne[3] == 1) {
                Tensor direct_tap =
                    in.dflash_features_out.slice(0, static_cast<std::int32_t>(direct_slot) * h, h);
                post_pre(&direct_tap);
            } else if (!part.active() && dflash_relay_.active && relay_buf.ne[1] == m &&
                       (rwin == nullptr || !rwin->clipped)) {
                Tensor direct_tap = relay_buf.slice(2, relay_plane, 1).view({h, m});
                post_pre(&direct_tap);
            } else {
                auto tsc       = ws.scope();
                Tensor tap_loc = ws.alloc_tensor(DType::BF16, {h, n_loc});
                post_pre(&tap_loc);
                Tensor tap_full = tap_loc;
                if (part.active()) {
                    tap_full = ws.alloc_tensor(DType::BF16, {h, m});
                    part.all_gather_to_full(tap_loc, tap_full, ws, exec);
                }
                if (relay_plane >= 0) {
                    common::dflash::capture_dflash_relay_plane(tap_full, relay_buf, relay_plane,
                                                               rwin, exec);
                } else {
                    capture_dflash_slot(in.dflash_features_out, direct_slot, tap_full, exec);
                }
            }
            cur_c = next_c;
        } else if (!w_.owns_lm_head) {
            // Non-last PP stage: finalize mHC residual and hand off to next stage.
            ops::mhc_post(residual, block_out, coeffs[static_cast<std::size_t>(cur_c)], residual,
                          exec, aux);
            if (want_tap) {
                auto tsc       = ws.scope();
                Tensor tap_loc = ws.alloc_tensor(DType::BF16, {h, n_loc});
                compute_stream_mean_bf16(residual, h, s, n_loc, tap_loc, ws, exec);
                Tensor tap_full = tap_loc;
                if (part.active()) {
                    tap_full = ws.alloc_tensor(DType::BF16, {h, m});
                    part.all_gather_to_full(tap_loc, tap_full, ws, exec);
                }
                if (relay_plane >= 0) {
                    common::dflash::capture_dflash_relay_plane(tap_full, relay_buf, relay_plane,
                                                               rwin, exec);
                } else {
                    capture_dflash_slot(in.dflash_features_out, direct_slot, tap_full, exec);
                }
            }
            auto psc = ws.scope();
            Tensor send_res{};
            if (in.external_hidden_out.data != nullptr) {
                send_res = in.external_hidden_out.view({h * s, m});
                part.all_gather_to_full(residual.view({h * s, n_loc}), send_res, ws, exec);
            } else if (part.active()) {
                send_res = ws.alloc_tensor(DType::BF16, {h * s, m});
                part.all_gather_to_full(residual.view({h * s, n_loc}), send_res, ws, exec);
            } else {
                send_res = residual.view({h * s, m});
            }
            if (!in.external_hidden_out.data) {
                if (comm_.stage_rt == nullptr) {
                    throw std::invalid_argument("glm5next: missing pipeline stage output");
                }
                if (dflash_relay_.sends_to_next()) {
                    if (!relay_buf.data) {
                        throw std::invalid_argument(
                            "glm5next: missing DFlash relay buffer on PP send");
                    }
                    const std::size_t out_bytes =
                        dflash_relay_.outgoing_bytes(static_cast<std::size_t>(relay_buf.ne[1]));
                    const std::array<ConstMemorySpan, 2> fields{
                        send_res.const_memory_span(),
                        relay_buf.const_memory_span().subspan(0U, out_bytes),
                    };
                    comm_.stage_rt->send_to_next_stage_multi(in.microbatch_id, fields, exec, pipe);
                } else {
                    comm_.stage_rt->send_to_next_stage(in.microbatch_id, send_res, exec, pipe);
                }
            }
            return;
        }
    }

    // -------------------------------------------------------------------------
    // 6. Last Stage Terminal: DFlash materialize + mhc_post_mean_norm + conditioning + scatter
    // -------------------------------------------------------------------------
    if (dflash_relay_.active && relay_buf.data != nullptr &&
        in.dflash_features_out.data != nullptr) {
        Tensor dst_df = in.dflash_features_out;
        common::dflash::materialize_dflash_relay_features(dflash_relay_, relay_buf, dst_df, exec);
    }

    Tensor final_hidden = hidden_out.view({h, m});
    if (part.active()) {
        auto gsc          = ws.scope();
        Tensor hidden_loc = ws.alloc_tensor(DType::BF16, {h, n_loc});
        ops::mhc_post_mean_norm(residual, block_out, coeffs[static_cast<std::size_t>(cur_c)],
                                w_.final_norm, tc.norm_epsilon, hidden_loc, ws, exec, {.aux_block_output = aux});
        part.all_gather_to_full(hidden_loc, final_hidden, ws, exec);
    } else {
        ops::mhc_post_mean_norm(residual, block_out, coeffs[static_cast<std::size_t>(cur_c)],
                                w_.final_norm, tc.norm_epsilon, final_hidden, ws, exec, {.aux_block_output = aux});
    }

    if (in.mtp_conditioning_out.data != nullptr &&
        in.mtp_conditioning_out.data != final_hidden.data) {
        copy_bytes_async(in.mtp_conditioning_out.memory_span(), final_hidden.const_memory_span(),
                         exec);
    }

    if constexpr (ragged) {
        ops::scatter_ragged_last_columns(final_hidden, in.batch, in.state,
                                         ctx_.state_field(ctx_.sample_hidden_field_idx), 0U, exec);
        // When mtp_conditioning_out is bound, MTP history owns updating StateImage::mtp_conditioning
        // after reading the previous chunk's conditioning vector.
        if (!in.mtp_conditioning_out.data && ctx_.mtp_conditioning_field_idx != UINT32_MAX) {
            ops::scatter_ragged_last_columns(final_hidden, in.batch, in.state,
                                             ctx_.state_field(ctx_.mtp_conditioning_field_idx), 0U,
                                             exec);
        }
    }
}

void Glm5NextTextExecutor::forward_ragged(const RaggedTextStepInput& in, Tensor& hidden_out,
                                          WorkspaceArena& ws, const ExecutionView& exec) const {
    run(in, hidden_out, ws, exec);
}

void Glm5NextTextExecutor::forward_batched(const BatchedTextStepInput& in, Tensor& hidden_out,
                                           WorkspaceArena& ws, const ExecutionView& exec) const {
    run(in, hidden_out, ws, exec);
}

void Glm5NextTextExecutor::fold_speculative_state(const Glm5NextReplayRecords& records,
                                                  const ops::StateImageBatchView& state,
                                                  const Tensor& commit_columns,
                                                  const ExecutionView& exec) const {
    if (records.valid_columns.ne[0] != state.num_seqs) {
        throw std::invalid_argument("glm5next: replay rows must match state rows");
    }
    if (ctx_.local_kda_layers > 0U) { fold_kda(ctx_, records.kda, state, commit_columns, exec); }
    if (ctx_.local_mla_layers > 0U) {
        auto rk_field   = ctx_.state_field(ctx_.main_kpool_raw_keys_field_idx);
        auto rg_field   = ctx_.state_field(ctx_.main_kpool_raw_gates_field_idx);
        rk_field.layers = ctx_.local_mla_layers;
        rg_field.layers = ctx_.local_mla_layers;
        const ops::KpoolTailStateView tail{state, rk_field, rg_field, 0U};
        ops::kpool_tail_extract(tail, records.kpool_read_view(), commit_columns, tail, Tensor{},
                                exec);
    }
}

void Glm5NextTextExecutor::fold_speculative_checkpoint_row(
    const Glm5NextReplayRecords& records, MemorySpan arena_base, std::size_t state_image_bytes,
    std::int32_t row, std::int64_t src_state_offset, std::int64_t dst_state_offset,
    std::int32_t cap_cols, const Tensor& single_src_off, const Tensor& single_dst_off,
    const Tensor& single_cap_cols, const ExecutionView& exec) const {
    if (row < 0 || row >= records.valid_columns.ne[0] || cap_cols <= 0) { return; }
    if (ctx_.local_kda_layers > 0U) {
        const ops::LinearReplayFoldRow frow{
            .source_offset      = src_state_offset,
            .destination_offset = dst_state_offset,
            .commit_columns     = cap_cols,
        };
        ops::kimi_delta_attention_replay_fold(
            records.kda,
            ops::LinearStateAllLayersView{
                ops::StateImageBatchView{arena_base, {}, {}, state_image_bytes, 0},
                ctx_.state_field(ctx_.kda_conv_field_idx),
                ctx_.state_field(ctx_.kda_recurrent_field_idx),
            },
            std::span<const ops::LinearReplayFoldRow>(&frow, 1), exec, row);
    }
    if (ctx_.local_mla_layers > 0U) {
        const ops::StateImageBatchView one_state{arena_base, single_src_off, single_dst_off,
                                                 state_image_bytes, 1};
        auto rk_field   = ctx_.state_field(ctx_.main_kpool_raw_keys_field_idx);
        auto rg_field   = ctx_.state_field(ctx_.main_kpool_raw_gates_field_idx);
        rk_field.layers = ctx_.local_mla_layers;
        rg_field.layers = ctx_.local_mla_layers;
        const ops::KpoolTailStateView tail{one_state, rk_field, rg_field, 0U};
        const ops::KpoolRawRecordReadView read_row{
            records.kpool_raw_keys.slice(2, row, 1),
            records.kpool_raw_gates.slice(2, row, 1),
            records.base_positions.slice(0, row, 1),
            records.valid_columns.slice(0, row, 1),
        };
        ops::kpool_tail_extract(tail, read_row, single_cap_cols, tail, Tensor{}, exec);
    }
}

} // namespace ninfer::models::glm5next
