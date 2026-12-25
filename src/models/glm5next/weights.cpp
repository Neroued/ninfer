#include "glm5next/weights.h"

#include "ninfer/artifact/binder.h"
#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::glm5next {
namespace {

inline model::StageLayerRange resolve_stage_range(const model::ExecutionTopology& topo,
                                                  std::uint32_t pp_rank,
                                                  std::uint32_t num_layers) {
    if (pp_rank < topo.config.stage_layers.size()) { return topo.config.stage_layers[pp_rank]; }
    const std::uint32_t pp  = std::max<std::uint32_t>(1U, topo.config.pp_size);
    const std::uint32_t q   = num_layers / pp;
    const std::uint32_t rem = num_layers % pp;
    const std::uint32_t beg = pp_rank * q + std::min(pp_rank, rem);
    const std::uint32_t cnt = q + (pp_rank < rem ? 1U : 0U);
    return model::StageLayerRange{beg, beg + cnt};
}

enum class ScaleOp : std::uint8_t { None, Divide, Multiply };

struct UseMeta {
    ops::ActivationPolicy policy = ops::ActivationPolicy::A16Only;
    ScaleOp op                   = ScaleOp::None;
    std::vector<float> scales;

    [[nodiscard]] float scalar() const noexcept { return scales.size() == 1U ? scales.front() : 0.0F; }
};

UseMeta resolve_use(artifact::Binder& binder, const std::string& parameter,
                    const std::string& input, std::uint32_t matrices = 1U) {
    const auto& use  = binder.use(parameter, input);
    const auto label = parameter + "@" + input;
    if (!use.activation_policy) {
        throw std::invalid_argument(label + ": missing activation policy");
    }

    UseMeta meta{};
    switch (*use.activation_policy) {
    case artifact::ActivationPolicy::A16Only:
        meta.policy = ops::ActivationPolicy::A16Only;
        break;
    case artifact::ActivationPolicy::AllowA8:
        meta.policy = ops::ActivationPolicy::AllowA8;
        break;
    case artifact::ActivationPolicy::AllowA4:
        meta.policy = ops::ActivationPolicy::AllowA4;
        break;
    }

    for (const auto& [role, binding] : use.auxiliaries) {
        if (meta.op != ScaleOp::None) {
            throw std::invalid_argument(label + ": duplicate calibration");
        }
        if (role == "activation_input_multiplier") {
            meta.op = ScaleOp::Multiply;
        } else if (role == "activation_input_divisor") {
            meta.op = ScaleOp::Divide;
        } else {
            throw std::invalid_argument(label + ": unknown auxiliary " + role);
        }
        if (binding.elements != 1U && binding.elements != matrices) {
            throw std::invalid_argument(label +
                                        ": expected a scalar or one scale per logical matrix");
        }
        const auto words = binder.values(binding, QType::FP32);
        meta.scales.reserve(words.elements);
        for (std::size_t i = 0; i < words.elements; ++i) {
            const float raw =
                std::bit_cast<float>(artifact::read_u32_le(words.data.data() + 4U * i));
            if (!std::isfinite(raw) || raw <= 0.0F) {
                throw std::invalid_argument(label +
                                            ": activation scale must be finite and positive");
            }
            // L1 NVFP4/NVFP4_MUL kernels consume activation quantization divisors uniformly.
            const float value = (meta.op == ScaleOp::Multiply) ? (1.0F / raw) : raw;
            if (!std::isfinite(value) || value <= 0.0F) {
                throw std::invalid_argument(
                    label + ": inverted activation scale must be finite and positive");
            }
            meta.scales.push_back(value);
        }
    }

    const auto& reader = binder.reader();
    const auto format =
        reader.geometry(reader.directory().bindings.at(parameter).parts.front().object).format;
    if (meta.op == ScaleOp::None && meta.policy == ops::ActivationPolicy::AllowA4) {
        throw std::invalid_argument(label + ": missing A4 calibration");
    }
    if ((format == QType::NVFP4 && meta.op == ScaleOp::Multiply) ||
        (format == QType::NVFP4_MUL && meta.op == ScaleOp::Divide)) {
        throw std::invalid_argument(label + ": calibration operation differs from weight format");
    }
    return meta;
}

UseMeta fused_use_vec(artifact::Binder& binder, const std::vector<std::string>& parameters,
                      const std::string& input, std::uint32_t matrices = 1U) {
    if (parameters.empty()) {
        throw std::invalid_argument("glm5next: fused_use requires at least one parameter");
    }
    auto result = resolve_use(binder, parameters[0], input, matrices);
    for (std::size_t idx = 1U; idx < parameters.size(); ++idx) {
        auto next     = resolve_use(binder, parameters[idx], input, matrices);
        result.policy = std::min(result.policy, next.policy);
        if (result.op != next.op) {
            throw std::invalid_argument(parameters[idx] + "@" + input +
                                        ": incompatible fused calibration");
        }
        if (next.scales.size() > result.scales.size()) { result.scales.swap(next.scales); }
        for (std::size_t i = 0; i < result.scales.size(); ++i) {
            if (result.scales[i] != next.scales[next.scales.size() == 1U ? 0U : i]) {
                throw std::invalid_argument(parameters[idx] + "@" + input +
                                            ": unequal fused activation scales");
            }
        }
    }
    return result;
}

UseMeta fused_use(artifact::Binder& binder, std::initializer_list<std::string> parameters,
                  const std::string& input, std::uint32_t matrices = 1U) {
    return fused_use_vec(binder, std::vector<std::string>(parameters), input, matrices);
}

ProjWeight projection(const common::ParallelWeightLoader& loader, const std::string& name,
                      const UseMeta& meta) {
    return {loader.bind_weight(name, meta.scalar()), meta.policy};
}

ProjWeight bind_proj(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                     const std::string& parameter, const std::string& input) {
    return projection(loader, parameter, resolve_use(binder, parameter, input));
}

void require_shared(const artifact::Reader& reader, const std::string& alias,
                    const std::string& source) {
    const auto& bindings = reader.directory().bindings;
    const auto it        = bindings.find(alias);
    const auto sit       = bindings.find(source);
    if (it == bindings.end() || sit == bindings.end() ||
        !std::ranges::equal(it->second.parts, sit->second.parts, [](const auto& a, const auto& b) {
            return a.object == b.object && a.begin == b.begin && a.end == b.end;
        })) {
        throw std::invalid_argument(alias + " must share storage with " + source);
    }
}

ProjWeight bind_draft_head(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                           const std::string& component, bool dedicated) {
    const auto alias = component + "/output_head";
    const auto input = component + "/final_hidden";
    require_shared(binder.reader(), alias, "text/output_head");
    if (dedicated) { return bind_proj(binder, loader, "proposal/head", input); }
    return projection(loader, "text/output_head", resolve_use(binder, alias, input));
}

bool can_slice_rows(const WeightParent& parent, std::uint64_t row_begin,
                    std::uint64_t row_count) noexcept {
    const auto& g = parent.geometry;
    if (g.shape.empty() || row_count == 0U) { return false; }
    const std::uint64_t cols       = g.shape.size() >= 2U ? g.shape.back() : 1U;
    const std::uint64_t total_rows = g.elements / cols;
    if (row_begin + row_count > total_rows) { return false; }
    if (row_begin == 0U && row_count == total_rows) { return true; }
    if (parent.prepared.storage_tag != 0U) {
        const auto& pm = parent.prepared;
        if (pm.slice_kind == PreparedSliceKind::WholeMatrixOnly || pm.slice_rows == 0U) {
            return false;
        }
        const std::uint64_t s = pm.slice_rows;
        return (row_begin % s == 0U) &&
               ((row_count % s == 0U) || (row_begin + row_count == total_rows));
    }
    if (g.layout == QuantLayout::Contiguous) { return true; }
    if (g.layout == QuantLayout::Csf32) {
        return (row_begin % 32U == 0U) && (row_count % 32U == 0U);
    }
    if (g.matrix_scale_count > 1U && g.shape.size() >= 2U) {
        const std::uint64_t rows_per_matrix = g.shape[g.shape.size() - 2U];
        if (row_begin / rows_per_matrix != (row_begin + row_count - 1U) / rows_per_matrix) {
            return false;
        }
    }
    const bool swizzled = (g.layout == QuantLayout::BlockScaleK16M128x4 ||
                           g.layout == QuantLayout::BatchedBlockScaleK16M128x4);
    const std::uint64_t row_alignment = swizzled ? 128U : std::max<std::uint64_t>(1U, g.scale_block_rows);
    if (g.format == QType::FP8_E4M3FN_BLOCK128X128_FP32 && g.shape.size() >= 2U) {
        const std::uint64_t matrix_rows = g.shape[g.shape.size() - 2U];
        const std::uint64_t start       = row_begin % matrix_rows;
        const bool aligned_count        = (row_count % row_alignment == 0U);
        const bool valid_count =
            (row_count <= matrix_rows - start) || ((matrix_rows % row_alignment == 0U) && aligned_count);
        return (start % row_alignment == 0U) && valid_count;
    }
    return (row_begin % row_alignment == 0U) && (row_count % row_alignment == 0U);
}

// Flattens 3D [local_Hq, Dq/Dv, Dc] (or 2D [local_Hq*Dq/Dv, Dc]) factor storage to native 2D Weight.
Weight bind_factor(const common::ParallelWeightLoader& loader, std::string_view name) {
    const auto& p        = loader.parent(name);
    const std::uint64_t k = p.geometry.shape.back();
    WeightView view{};
    view.shape = {p.geometry.elements / k, k};
    view.parts.push_back(WeightRegion{&p, 0U, p.geometry.elements});
    return native_weight(view);
}

MhcLayerWeights bind_mhc(const common::ParallelWeightLoader& loader, const std::string& p,
                         const std::string& gamma_name) {
    MhcLayerWeights out{};
    out.pre.projection = loader.bind_weight(p + "projection");
    out.pre.base       = loader.bind_tensor(p + "base");
    out.pre.scale      = loader.bind_tensor(p + "scale");
    out.pre.gamma      = loader.bind_tensor(gamma_name);
    return out;
}

KdaLayerWeights bind_kda(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                         const TextConfig& tc, const model::ExecutionTopology& topo,
                         const std::string& prefix, const LayerProjectionLayout& lay) {
    KdaLayerWeights out{};
    out.control_fused = lay.kda_control_fused;
    out.control_order = lay.kda_control_order;

    const std::string k       = prefix + "kda/";
    const std::string attn_in = prefix + "attention_input";

    out.qkv = projection(loader, k + "qkv",
                         fused_use(binder, {k + "query", k + "key", k + "value"}, attn_in));

    if (lay.kda_control_fused) {
        out.control = projection(
            loader, k + "control",
            fused_use(binder, {k + "beta", k + "forget_a", k + "gate_a"}, attn_in));
    } else {
        out.beta     = bind_proj(binder, loader, k + "beta", attn_in);
        out.forget_a = bind_proj(binder, loader, k + "forget_a", attn_in);
        out.gate_a   = bind_proj(binder, loader, k + "gate_a", attn_in);
    }

    out.forget_b    = bind_proj(binder, loader, k + "forget_b", k + "forget_lowrank");
    out.gate_b      = bind_proj(binder, loader, k + "gate_b", k + "gate_lowrank");
    out.convolution = loader.bind_tensor(k + "convolution");
    out.a_log       = loader.bind_tensor(k + "a_log");

    const auto local_heads = static_cast<std::int32_t>(tc.kda.heads / topo.config.tp_size);
    out.dt_bias = loader.bind_tensor(k + "dt_bias")
                      .view({static_cast<std::int32_t>(tc.kda.head_dim), local_heads});
    out.norm   = loader.bind_tensor(k + "norm");
    out.output = bind_proj(binder, loader, k + "output", k + "gated_output");
    return out;
}

bool mla_slot_needed(MlaPrepareMode mode, MlaPrepareSlot slot) noexcept {
    switch (mode) {
    case MlaPrepareMode::Full: return true;
    case MlaPrepareMode::QueryAndHistory: return slot != MlaPrepareSlot::IndexWeight;
    case MlaPrepareMode::History:
        return slot != MlaPrepareSlot::QueryA && slot != MlaPrepareSlot::IndexWeight;
    }
    return true;
}

MlaPrepareWeights bind_mla_prepare_mode(artifact::Binder& binder,
                                        const common::ParallelWeightLoader& loader,
                                        const std::string& prefix, const MlaLayerPacking& packing,
                                        MlaPrepareMode mode) {
    const std::string a       = prefix + "attention/";
    const std::string attn_in = prefix + "attention_input";
    MlaPrepareWeights out{};

    for (const auto& grp : packing.prepare_groups) {
        std::vector<std::size_t> needed_indices;
        for (std::size_t i = 0; i < grp.members.size(); ++i) {
            if (mla_slot_needed(mode, grp.members[i].slot)) { needed_indices.push_back(i); }
        }
        if (needed_indices.empty()) { continue; }

        const auto& parent = loader.parent(grp.param_name);

        // Partition needed members into maximal contiguous runs inside this group.
        struct Run {
            std::size_t idx_begin;
            std::size_t idx_end;
            std::uint64_t row_begin;
            std::uint64_t rows;
        };
        std::vector<Run> runs;
        std::size_t pos = 0;
        while (pos < needed_indices.size()) {
            const std::size_t b = needed_indices[pos];
            std::size_t e       = b + 1U;
            ++pos;
            while (pos < needed_indices.size() && needed_indices[pos] == e) {
                ++e;
                ++pos;
            }
            const std::uint64_t rb = grp.members[b].row_begin;
            const std::uint64_t re = grp.members[e - 1U].row_begin + grp.members[e - 1U].rows;
            runs.push_back(Run{b, e, rb, re - rb});
        }

        const bool all_runs_sliceable =
            std::ranges::all_of(runs, [&](const Run& r) {
                return can_slice_rows(parent, r.row_begin, r.rows);
            });

        if (all_runs_sliceable) {
            for (const auto& r : runs) {
                std::vector<std::string> orig_names;
                orig_names.reserve(r.idx_end - r.idx_begin);
                MlaPrepareSubProj sub{};
                std::uint64_t rel_off = 0U;
                for (std::size_t i = r.idx_begin; i < r.idx_end; ++i) {
                    const auto& mem = grp.members[i];
                    orig_names.push_back(a + std::string(mla_prepare_slot_suffix(mem.slot)));
                    sub.slices.push_back(MlaPrepareOutputSlice{mem.slot, rel_off, mem.rows, true});
                    rel_off += mem.rows;
                }
                const auto meta = fused_use_vec(binder, orig_names, attn_in);
                if (r.row_begin == 0U && r.rows == grp.total_rows) {
                    sub.proj = projection(loader, grp.param_name, meta);
                } else {
                    sub.proj = {loader.bind_weight_row_slice(grp.param_name, r.row_begin, r.rows,
                                                             meta.scalar()),
                                meta.policy};
                }
                out.projs.push_back(std::move(sub));
            }
        } else {
            // Fall back to whole group projection (marking unneeded slots as unused).
            std::vector<std::string> orig_names;
            orig_names.reserve(grp.members.size());
            MlaPrepareSubProj sub{};
            for (const auto& mem : grp.members) {
                orig_names.push_back(a + std::string(mla_prepare_slot_suffix(mem.slot)));
                sub.slices.push_back(MlaPrepareOutputSlice{mem.slot, mem.row_begin, mem.rows,
                                                           mla_slot_needed(mode, mem.slot)});
            }
            const auto meta = fused_use_vec(binder, orig_names, attn_in);
            sub.proj        = projection(loader, grp.param_name, meta);
            out.projs.push_back(std::move(sub));
        }
    }
    return out;
}

MlaLayerWeights bind_mla(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                         const TextConfig& tc, const model::ExecutionTopology& topo,
                         const std::string& prefix, const MlaLayerPacking& packing) {
    MlaLayerWeights out{};
    const std::string a = prefix + "attention/";

    out.prepare[static_cast<std::size_t>(MlaPrepareMode::Full)] =
        bind_mla_prepare_mode(binder, loader, prefix, packing, MlaPrepareMode::Full);
    out.prepare[static_cast<std::size_t>(MlaPrepareMode::QueryAndHistory)] =
        bind_mla_prepare_mode(binder, loader, prefix, packing, MlaPrepareMode::QueryAndHistory);
    out.prepare[static_cast<std::size_t>(MlaPrepareMode::History)] =
        bind_mla_prepare_mode(binder, loader, prefix, packing, MlaPrepareMode::History);

    const std::string qb_s  = a + "query_b";
    const std::string iq_s  = a + "index_query";
    const std::string ql_in = a + "query_lowrank";
    out.query_index_fused   = packing.query_index_fused;
    out.query_before_index  = packing.query_before_index;

    if (packing.query_index_fused) {
        const std::string qi_s       = a + "query_index";
        const auto fused_meta        = fused_use(binder, {qb_s, iq_s}, ql_in);
        const auto qb_meta           = resolve_use(binder, qb_s, ql_in);
        const auto iq_meta           = resolve_use(binder, iq_s, ql_in);
        const std::uint64_t l_qb     = tc.mla.query_width() / topo.config.tp_size;
        const std::uint64_t l_iq     = tc.mla.index_query_width();
        const std::uint64_t qb_off   = packing.query_before_index ? 0U : l_iq;
        const std::uint64_t iq_off   = packing.query_before_index ? l_qb : 0U;
        out.query_index              = projection(loader, qi_s, fused_meta);
        out.query_b                  = {
            loader.bind_weight_row_slice(qi_s, qb_off, l_qb, qb_meta.scalar()), qb_meta.policy};
        out.index_query = {loader.bind_weight_row_slice(qi_s, iq_off, l_iq, iq_meta.scalar()),
                           iq_meta.policy};
    } else {
        out.query_b     = bind_proj(binder, loader, qb_s, ql_in);
        out.index_query = bind_proj(binder, loader, iq_s, ql_in);
    }

    out.factors.key_up   = bind_factor(loader, a + "key_up");
    out.factors.value_up = bind_factor(loader, a + "value_up");
    out.query_norm       = loader.bind_tensor(a + "query_norm");
    out.latent_norm      = loader.bind_tensor(a + "latent_norm");
    out.index_norm       = loader.bind_tensor(a + "index_norm");
    out.index_bias       = loader.bind_tensor(a + "index_bias");
    out.pool_ape         = loader.bind_tensor(a + "pool_ape");
    out.output           = bind_proj(binder, loader, a + "output", a + "output_heads");
    return out;
}

DenseMlpWeights bind_dense_mlp(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                               const std::string& p) {
    DenseMlpWeights m{};
    m.gate_up = projection(loader, p + "mlp/gate_up",
                           fused_use(binder, {p + "mlp/gate", p + "mlp/up"}, p + "mlp_input"));
    m.down    = bind_proj(binder, loader, p + "mlp/down", p + "mlp/product");
    return m;
}

MoeFfnWeights bind_moe_ffn(artifact::Binder& binder, Glm5NextWeights& weights, const std::string& p,
                           std::uint32_t experts, const ExecutionView& exec,
                           common::EplbLoadPlan* eplb) {
    auto& dev_loader  = weights.device_loader;
    const auto input  = p + "moe_input";
    const auto shared = p + "moe/shared/";
    const auto bank   = p + "moe/experts/";

    MoeFfnWeights m{};
    const auto router_meta = resolve_use(binder, p + "moe/router", input);
    m.router               = dev_loader.bind_weight(p + "moe/router", router_meta.scalar());
    m.correction_bias      = dev_loader.bind_tensor(p + "moe/correction_bias");

    m.shared.gate_up = projection(dev_loader, shared + "gate_up",
                                  fused_use(binder, {shared + "gate", shared + "up"}, input));
    m.shared.down    = bind_proj(binder, dev_loader, shared + "down", shared + "product");

    const auto gu    = fused_use(binder, {bank + "gate", bank + "up"}, input, experts);
    const auto dn    = resolve_use(binder, bank + "down", bank + "product", experts);
    m.gate_up_policy = gu.policy;
    m.down_policy    = dn.policy;

    const auto bind_scales = [&](const UseMeta& meta, float& scalar, const float*& values,
                                 std::uint32_t& count) {
        scalar = meta.scalar();
        values = nullptr;
        count  = 0U;
        if (meta.scales.size() <= 1U) { return; }
        if (std::ranges::all_of(meta.scales,
                                [&](float value) { return value == meta.scales.front(); })) {
            scalar = meta.scales.front();
            return;
        }
        auto& storage = weights.expert_scales.emplace_back(exec.device_id(),
                                                           meta.scales.size() * sizeof(float));
        copy_bytes(storage.span(),
                   {reinterpret_cast<const std::byte*>(meta.scales.data()), storage.size(),
                    MemoryKind::Cpu},
                   exec);
        values = reinterpret_cast<const float*>(storage.data());
        count  = experts;
    };

    auto& cal = m.calibration;
    bind_scales(gu, cal.gate_up_scalar, cal.gate_up_scales, cal.gate_up_count);
    bind_scales(dn, cal.down_scalar, cal.down_scales, cal.down_count);
    m.has_calibrated_gate_up =
        (cal.gate_up_scales != nullptr) ||
        (cal.gate_up_scalar != 0.0F && cal.gate_up_scalar != 1.0F);

    m.device_experts = m.eplb.bind(eplb, dev_loader, bank + "gate_up", bank + "down",
                                   m.gate_up_policy, m.down_policy, m.calibration);
    return m;
}

Glm5NextVisionWeights bind_vision(artifact::Binder& binder,
                                  const common::ParallelWeightLoader& loader,
                                  const VisionConfig& vc) {
    Glm5NextVisionWeights v{};
    v.patch_embedding      = bind_proj(binder, loader, "vision/patch_embedding", "vision/patch_input");
    v.patch_embedding_bias = loader.bind_tensor("vision/patch_embedding_bias");
    v.post_norm            = loader.bind_tensor("vision/post_norm");

    v.layers.resize(vc.depth);
    for (std::uint32_t l = 0; l < vc.depth; ++l) {
        const std::string p = "vision/layers/" + std::to_string(l) + "/";
        auto& blk           = v.layers[l];
        blk.input_norm      = loader.bind_tensor(p + "input_norm");
        blk.post_attention_norm = loader.bind_tensor(p + "post_attention_norm");
        blk.qkv = projection(
            loader, p + "attention/qkv",
            fused_use(binder, {p + "attention/query", p + "attention/key", p + "attention/value"},
                      p + "attention_input"));
        blk.qkv_bias =
            loader.bind_tensor(p + "attention/qkv_bias")
                .reshape({static_cast<std::int32_t>(3U * vc.hidden)});
        blk.query_norm  = loader.bind_tensor(p + "attention/query_norm");
        blk.key_norm    = loader.bind_tensor(p + "attention/key_norm");
        blk.output      = bind_proj(binder, loader, p + "attention/output", p + "attention_output");
        blk.output_bias = loader.bind_tensor(p + "attention/output_bias");
        blk.mlp.gate_up = projection(
            loader, p + "mlp/gate_up",
            fused_use(binder, {p + "mlp/gate", p + "mlp/up"}, p + "mlp_input"));
        blk.gate_up_bias =
            loader.bind_tensor(p + "mlp/gate_up_bias")
                .reshape({static_cast<std::int32_t>(2U * vc.intermediate)});
        blk.mlp.down     = bind_proj(binder, loader, p + "mlp/down", p + "mlp/product");
        blk.down_bias    = loader.bind_tensor(p + "mlp/down_bias");
    }

    v.downsample         = bind_proj(binder, loader, "vision/downsample", "vision/downsample_input");
    v.downsample_bias    = loader.bind_tensor("vision/downsample_bias");
    v.merger_projection  = bind_proj(binder, loader, "vision/merger/projection", "vision/merger/input");
    v.merger_norm_weight = loader.bind_tensor("vision/merger/norm_weight");
    v.merger_norm_bias   = loader.bind_tensor("vision/merger/norm_bias");
    v.merger.gate_up     = projection(
        loader, "vision/merger/gate_up",
        fused_use(binder, {"vision/merger/gate", "vision/merger/up"}, "vision/merger/activation"));
    v.merger.down = bind_proj(binder, loader, "vision/merger/down", "vision/merger/product");
    return v;
}

std::string read_resource_string(const artifact::Reader& reader, std::string_view comp,
                                 std::string_view role) {
    const auto& dir = reader.directory();
    const auto cit  = dir.components.find(comp);
    if (cit == dir.components.end()) { return {}; }
    const auto rit = cit->second.resources.find(role);
    if (rit == cit->second.resources.end()) { return {}; }
    const auto bytes = reader.read_object(rit->second);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

} // namespace

EmbeddedResources load_embedded_resources(const artifact::Reader& reader) {
    EmbeddedResources r{};
    r.tokenizer_json           = read_resource_string(reader, "text", "tokenizer.json");
    r.tokenizer_config_json    = read_resource_string(reader, "text", "tokenizer_config.json");
    r.chat_template_jinja      = read_resource_string(reader, "text", "chat_template.jinja");
    r.generation_config_json   = read_resource_string(reader, "text", "generation_config.json");
    r.preprocessor_config_json = read_resource_string(reader, "vision", "processor_config.json");
    return r;
}

std::shared_ptr<const text::Tokenizer> make_glm5next_tokenizer(const EmbeddedResources& resources) {
    text::TokenizerResources input{resources.tokenizer_json, resources.tokenizer_config_json};
    return std::make_shared<const text::Tokenizer>(input);
}

Glm5NextWeights load_weights(const artifact::Reader& reader, const Glm5NextConfig& cfg,
                             const model::ExecutionTopology& topo, model::RankId rank,
                             std::int32_t device_id, const ExecutionView& upload_exec,
                             const Glm5NextLoadOptions& opts,
                             const artifact::MaterializeOptions& mat_opts) {
    const auto& tc   = cfg.text;
    const auto& c    = topo.rank(rank);
    const auto range = resolve_stage_range(topo, c.pp.rank, tc.num_hidden_layers());

    Glm5NextShardingPlan plan = build_sharding_plan(reader, cfg, topo, opts);

    Glm5NextWeights out{};
    out.stage_layer_begin = range.begin;
    out.stage_layer_end   = range.end;
    out.resources         = load_embedded_resources(reader);

    out.device_loader.load(reader, topo, rank, plan.device_specs, MemoryKind::Device, device_id,
                           &upload_exec, artifact::HostAccess::CpuOnly, mat_opts,
                           &plan.device_composites, opts.eplb ? opts.eplb->extra_slots : 0U);

    artifact::Binder binder(reader);

    // 1. Embeddings, Final Norm, Output Head
    if (out.device_loader.owns("text/token_embedding")) {
        out.owns_embedding        = true;
        out.token_embedding       = out.device_loader.bind_weight("text/token_embedding");
        out.draft_token_embedding = out.token_embedding;
    }

    if (out.device_loader.owns("text/final_norm")) {
        out.owns_lm_head = true;
        out.final_norm   = out.device_loader.bind_tensor("text/final_norm");
        out.output_head =
            bind_proj(binder, out.device_loader, "text/output_head", "text/final_hidden");
        const auto& a = out.device_loader.assignment("text/output_head");
        if (!a.axis_slices.empty()) {
            out.vocab_shard_begin = static_cast<std::int32_t>(a.axis_slices[0].begin);
            out.vocab_shard_rows  = static_cast<std::int32_t>(a.axis_slices[0].size());
        } else {
            out.vocab_shard_begin = 0;
            out.vocab_shard_rows  = static_cast<std::int32_t>(tc.vocab_size);
        }
    }

    if (!out.owns_embedding && out.device_loader.owns("draft/token_embedding")) {
        out.draft_token_embedding = out.device_loader.bind_weight("draft/token_embedding");
    }

    // 2. Local Stage Backbone Layers
    out.layers.resize(range.end - range.begin);
    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        auto& lw            = out.layers[l - range.begin];
        const auto& lay     = plan.text_layer_layouts[l];
        lw.global_layer_idx = l;
        lw.mixer_kind       = tc.layers[l].mixer;
        lw.ffn_kind         = tc.layers[l].ffn;

        lw.attention_hc = bind_mhc(out.device_loader, p + "attention_hc/", p + "input_norm");
        lw.mlp_hc       = bind_mhc(out.device_loader, p + "mlp_hc/", p + "post_attention_norm");

        if (lw.mixer_kind == MixerKind::Kda) {
            lw.kda = bind_kda(binder, out.device_loader, tc, topo, p, lay);
        } else {
            lw.mla = bind_mla(binder, out.device_loader, tc, topo, p, lay.mla);
        }

        if (lw.ffn_kind == FfnKind::Dense) {
            lw.dense = bind_dense_mlp(binder, out.device_loader, p);
        } else {
            lw.moe = bind_moe_ffn(binder, out, p, tc.moe.experts, upload_exec, opts.eplb);
        }
    }

    // 3. Optional Vision (Producer-only rank)
    if (opts.load_vision && cfg.vision.has_value() &&
        out.device_loader.owns("vision/patch_embedding")) {
        out.vision = bind_vision(binder, out.device_loader, *cfg.vision);
    }

    const bool dedicated = opts.load_proposal && tc.has_proposal_head;
    if (dedicated && out.owns_lm_head && !out.device_loader.owns("proposal/head")) {
        throw std::invalid_argument("glm5next: missing dedicated proposal/head");
    }

    // 4. Optional MTP
    if (opts.load_mtp && cfg.mtp.present && out.device_loader.owns("mtp/pre_fc_embedding_norm")) {
        if (reader.directory().bindings.contains("mtp/token_embedding")) {
            require_shared(reader, "mtp/token_embedding", "text/token_embedding");
        }
        auto& m        = out.mtp;
        m.loaded       = true;
        m.output_head  = bind_draft_head(binder, out.device_loader, "mtp", false);
        if (dedicated) {
            m.proposal.head    = bind_draft_head(binder, out.device_loader, "mtp", true);
            m.proposal.loaded  = true;
            m.proposal.indexed = false;
        }
        m.pre_fc_embedding_norm = out.device_loader.bind_tensor("mtp/pre_fc_embedding_norm");
        m.pre_fc_hidden_norm    = out.device_loader.bind_tensor("mtp/pre_fc_hidden_norm");
        m.fc = bind_proj(binder, out.device_loader, "mtp/fc", "mtp/normalized_input");
        m.final_norm = out.device_loader.bind_tensor("mtp/final_norm");

        const std::string mp  = "mtp/layers/0/";
        m.input_norm          = out.device_loader.bind_tensor(mp + "input_norm");
        m.post_attention_norm = out.device_loader.bind_tensor(mp + "post_attention_norm");
        m.mla = bind_mla(binder, out.device_loader, tc, topo, mp, plan.mtp_mla_layout);
        m.moe = bind_moe_ffn(binder, out, mp, tc.moe.experts, upload_exec, opts.eplb);
    }

    // 5. Optional DFlash2
    if (opts.load_dflash && cfg.dflash.present &&
        out.device_loader.owns(cfg.dflash.binding_prefix + "/feature_projection")) {
        const auto& df          = cfg.dflash;
        const std::string& pref = df.binding_prefix;
        if (reader.directory().bindings.contains(pref + "/token_embedding")) {
            require_shared(reader, pref + "/token_embedding", "text/token_embedding");
        }
        auto& dw  = out.dflash;
        dw.loaded = true;
        dw.is_v2  = df.is_v2;
        if (dedicated) {
            out.dflash_proposal.head    = bind_draft_head(binder, out.device_loader, pref, true);
            out.dflash_proposal.loaded  = true;
            out.dflash_proposal.indexed = false;
        } else {
            out.dflash_output_head = bind_draft_head(binder, out.device_loader, pref, false);
        }
        dw.feature_projection = bind_proj(binder, out.device_loader, pref + "/feature_projection",
                                          pref + "/target_features");
        dw.context_norm       = out.device_loader.bind_tensor(pref + "/context_norm");
        dw.final_norm         = out.device_loader.bind_tensor(pref + "/final_norm");

        const std::uint64_t l_hq = (df.num_attention_heads / topo.config.tp_size) * df.head_dim;
        const std::uint64_t l_hk = (df.num_key_value_heads / topo.config.tp_size) * df.head_dim;

        dw.layers.resize(df.num_hidden_layers);
        out.dflash_context_policies.reserve(df.num_hidden_layers);
        for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
            const std::string lp   = pref + "/layers/" + std::to_string(l) + "/";
            auto& dl               = dw.layers[l];
            dl.kind                = df.layer_types[l];
            dl.input_norm          = out.device_loader.bind_tensor(lp + "input_norm");
            dl.post_attention_norm = out.device_loader.bind_tensor(lp + "post_attention_norm");

            const std::string dq = lp + "attention/query";
            const std::string dk = lp + "attention/key";
            const std::string dv = lp + "attention/value";
            dl.qkv               = projection(out.device_loader, lp + "attention/qkv",
                                              fused_use(binder, {dq, dk, dv},
                                                        lp + "query_projection_input"));

            const std::string ck = lp + "attention/context_key";
            const std::string cv = lp + "attention/context_value";
            require_shared(reader, ck, dk);
            require_shared(reader, cv, dv);
            const auto key   = resolve_use(binder, ck, pref + "/context_input");
            const auto value = resolve_use(binder, cv, pref + "/context_input");
            dl.context_k     = out.device_loader.bind_weight_row_slice(lp + "attention/qkv", l_hq,
                                                                       l_hk, key.scalar());
            dl.context_v     = out.device_loader.bind_weight_row_slice(lp + "attention/qkv",
                                                                       l_hq + l_hk, l_hk,
                                                                       value.scalar());
            out.dflash_context_policies.push_back({key.policy, value.policy});

            dl.query_norm = out.device_loader.bind_tensor(lp + "attention/query_norm");
            dl.key_norm   = out.device_loader.bind_tensor(lp + "attention/key_norm");
            dl.output     = bind_proj(binder, out.device_loader, lp + "attention/output",
                                      lp + "attention_output");
            dl.mlp.gate_up =
                projection(out.device_loader, lp + "mlp/gate_up",
                           fused_use(binder, {lp + "mlp/gate", lp + "mlp/up"}, lp + "mlp_input"));
            dl.mlp.down = bind_proj(binder, out.device_loader, lp + "mlp/down", lp + "mlp_product");

            dl.attn_conv_base = out.device_loader.bind_tensor(lp + "attention_conv/base_kernel");
            dl.attn_conv_proj =
                bind_proj(binder, out.device_loader, lp + "attention_conv/kernel_projection",
                          lp + "attention_conv_input");
            dl.mlp_conv_base = out.device_loader.bind_tensor(lp + "mlp_conv/base_kernel");
            dl.mlp_conv_proj =
                bind_proj(binder, out.device_loader, lp + "mlp_conv/kernel_projection",
                          lp + "mlp_conv_input");
        }

        dw.selector_hidden_proj =
            bind_proj(binder, out.device_loader, pref + "/candidate_selector/hidden_projection",
                      pref + "/final_hidden");
        dw.selector_pred_codebook =
            out.device_loader.bind_weight(pref + "/candidate_selector/predecessor_codebook");
        dw.selector_succ_codebook =
            out.device_loader.bind_weight(pref + "/candidate_selector/successor_codebook");
    }

    return out;
}

} // namespace ninfer::models::glm5next
