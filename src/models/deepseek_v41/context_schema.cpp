#include "deepseek_v41/context_schema.h"

#include "ninfer/hash.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr std::size_t align_up_sz(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1U) & ~(a - 1U);
}

DType code_dtype_for_quant(context::KvQuantFormat q) {
    switch (q) {
    case context::KvQuantFormat::None:
        return DType::BF16;
    case context::KvQuantFormat::Fp8Group128Ue8m0:
    case context::KvQuantFormat::Fp8Group32Ue8m0:
    case context::KvQuantFormat::Fp8PerTokenFp32:
    case context::KvQuantFormat::Fp8Static:
        return DType::FP8_E4M3FN;
    case context::KvQuantFormat::Nvfp4Group16Ue4m3:
    case context::KvQuantFormat::Mxfp4Group32Ue8m0:
        return DType::FP4_E2M1;
    default:
        throw std::invalid_argument("deepseek_v41: unsupported CSA2 KvQuantFormat");
    }
}

void make_scale_plane(context::PlaneDesc& dst, std::string name, context::KvQuantFormat q,
                      std::uint32_t dim, std::uint32_t tokens_per_row, std::uint32_t layers) {
    dst.name           = std::move(name);
    dst.head_extent    = 1U;
    dst.tokens_per_row = tokens_per_row;
    dst.layers         = layers;
    dst.alignment      = 256U;
    dst.quant          = q;
    switch (q) {
    case context::KvQuantFormat::None:
        // Unused diagnostic scale plane (kept so BF16 diagnostic track keeps 4 planes/group).
        dst.dtype          = DType::U8;
        dst.leading_extent = 1U;
        break;
    case context::KvQuantFormat::Fp8PerTokenFp32:
        dst.dtype          = DType::FP32;
        dst.leading_extent = 1U;
        break;
    case context::KvQuantFormat::Fp8Group128Ue8m0:
        dst.dtype          = DType::UE8M0;
        dst.leading_extent = dim / 128U;
        break;
    case context::KvQuantFormat::Nvfp4Group16Ue4m3:
        dst.dtype          = DType::FP8_E4M3FN;
        dst.leading_extent = dim / 16U;
        break;
    case context::KvQuantFormat::Mxfp4Group32Ue8m0:
        dst.dtype          = DType::UE8M0;
        dst.leading_extent = dim / 32U;
        break;
    default:
        throw std::invalid_argument("deepseek_v41: unsupported CSA2 scale quant format");
    }
}

// Parallelism-, DSpark-, and PD-role-independent logical ABI hash so prefix keys match across
// Form I, Form II, Unified, Decode, PP/TP/DP/CP pools.
Hash128 compute_logical_abi_hash(const DeepSeekV41Config& cfg, const ops::Csa2KvFormat& fmt,
                                 std::uint32_t block_tokens, std::uint32_t swa_ring_slots) noexcept {
    Hasher128 h;
    h.update("deepseek_v41.logical_abi.v1");
    h.update_value(cfg.text.hidden_size);
    h.update_value(cfg.text.vocab_size);
    h.update_value(cfg.text.num_hidden_layers);
    h.update_value(cfg.text.csa2.num_attention_heads);
    h.update_value(cfg.text.csa2.head_dim);
    h.update_value(cfg.text.csa2.rope_head_dim);
    h.update_value(cfg.text.csa2.index_n_heads);
    h.update_value(cfg.text.csa2.index_head_dim);
    h.update_value(cfg.text.csa2.window_size);
    h.update_value(cfg.text.csa2.decoder_start_layer);
    h.update_value(block_tokens);
    h.update_value(swa_ring_slots);
    h.update_value(static_cast<std::uint32_t>(fmt.compressed_kv_quant));
    h.update_value(static_cast<std::uint32_t>(fmt.index_k_quant));
    h.update_value(static_cast<std::uint32_t>(fmt.swa_kv_quant));
    for (const std::uint32_t lid : cfg.text.csa2.kv_source_layer_ids) {
        h.update_value(lid);
        h.update_value(cfg.text.csa2.ratio_for(lid));
    }
    return h.finish();
}

Hash128 compute_draft_abi_hash(const DeepSeekV41Config& cfg, const ops::Csa2KvFormat& fmt,
                               std::uint32_t swa_ring_slots) noexcept {
    if (!cfg.dspark.present || cfg.dspark.num_layers == 0U) { return {}; }
    Hasher128 h;
    h.update("deepseek_v41.dspark_abi.v1");
    h.update_value(cfg.dspark.num_layers);
    h.update_value(cfg.dspark.block_size);
    h.update_value(cfg.dspark.markov_rank);
    h.update_value(cfg.text.csa2.head_dim);
    h.update_value(cfg.text.csa2.window_size);
    h.update_value(swa_ring_slots);
    h.update_value(static_cast<std::uint32_t>(fmt.swa_kv_quant));
    for (const std::uint32_t lid : cfg.dspark.target_layer_ids) { h.update_value(lid); }
    return h.finish();
}

model::StageLayerRange stage_range_for(const DeepSeekV41Config& cfg,
                                       const model::ExecutionTopology& topo,
                                       std::uint32_t pp_rank) {
    const auto& stages = topo.replicas.empty() ? topo.config.stage_layers
                                               : topo.replicas.front().stage_layers;
    if (!stages.empty()) {
        return stages.at(pp_rank);
    }
    const auto planned = plan_deepseek_v41_stage_layers(cfg, topo.config.pp_size);
    return planned.at(pp_rank);
}

std::size_t estimate_stage_state_bytes(const DeepSeekV41Config& cfg,
                                       const model::ExecutionTopology& topo,
                                       std::uint32_t pp_rank, const ops::Csa2KvFormat& fmt,
                                       std::uint32_t local_swa_slots, bool encoder_only_prefill,
                                       bool include_dspark_swa) {
    const auto range            = stage_range_for(cfg, topo, pp_rank);
    const std::uint32_t dec0    = cfg.text.csa2.decoder_start_layer;
    const std::uint32_t enc_end = std::min(range.end, dec0);
    const std::uint32_t enc_n   = enc_end > range.begin ? enc_end - range.begin : 0U;
    const std::uint32_t dec_beg = std::max(range.begin, dec0);
    const std::uint32_t dec_n   = (!encoder_only_prefill && range.end > dec_beg)
                                      ? range.end - dec_beg
                                      : 0U;
    std::uint32_t c2_n = 0U;
    for (const std::uint32_t lid : cfg.text.csa2.c2_kv_source_layers) {
        if (lid >= range.begin && lid < range.end) { ++c2_n; }
    }
    const bool owns_dspark = !encoder_only_prefill && include_dspark_swa && cfg.dspark.present &&
                             cfg.dspark.num_layers > 0U &&
                             (pp_rank + 1U == topo.config.pp_size);

    const std::size_t swa_layer_stride =
        align_up_sz(fmt.swa_layer_bytes(static_cast<std::int32_t>(cfg.text.csa2.head_dim),
                                        static_cast<std::int32_t>(local_swa_slots)),
                    256U);
    const std::size_t ca_layer_stride = align_up_sz(
        static_cast<std::size_t>(cfg.text.csa2.head_dim) *
            static_cast<std::size_t>(kDefaultCaRingSlots) * sizeof(float),
        256U);

    std::size_t total = 0U;
    if (enc_n > 0U) { total = align_up_sz(total, 256U) + enc_n * swa_layer_stride; }
    if (c2_n > 0U) {
        total = align_up_sz(total, 256U) + c2_n * ca_layer_stride;
        total = align_up_sz(total, 256U) + c2_n * ca_layer_stride;
    }
    if (dec_n > 0U) { total = align_up_sz(total, 256U) + dec_n * swa_layer_stride; }
    if (owns_dspark) {
        total = align_up_sz(total, 256U) + cfg.dspark.num_layers * swa_layer_stride;
    }
    return align_up_sz(total, 256U);
}

} // namespace

ops::Csa2KvFormat resolve_csa2_kv_format(model::KvQuantKind kv_quant,
                                         std::optional<model::KvQuantKind> index_cache_quant,
                                         std::uint32_t block_tokens) {
    if (block_tokens == 0U || (block_tokens % 2U) != 0U) {
        throw std::invalid_argument("deepseek_v41: block_tokens must be a positive even integer");
    }
    if (index_cache_quant.has_value() && *index_cache_quant != kv_quant) {
        throw std::invalid_argument(
            "deepseek_v41: index_cache_quant must match kv_quant (got " +
            std::string(model::kv_quant_kind_name(*index_cache_quant)) + " vs " +
            std::string(model::kv_quant_kind_name(kv_quant)) + ")");
    }
    switch (kv_quant) {
    case model::KvQuantKind::Fp8G128:
        return ops::Csa2KvFormat::fp8_pertoken_static_idx(block_tokens);
    case model::KvQuantKind::Nvfp4G16:
        return ops::Csa2KvFormat::native_fp4_fp8(block_tokens);
    case model::KvQuantKind::Bf16:
        return ops::Csa2KvFormat::unquantized_bf16(block_tokens);
    case model::KvQuantKind::Int8G64:
    case model::KvQuantKind::K8V4:
        throw std::invalid_argument("deepseek_v41: unsupported CSA2 kv_quant '" +
                                    std::string(model::kv_quant_kind_name(kv_quant)) +
                                    "' (expected fp8, nvfp4, or bf16)");
    }
    throw std::invalid_argument("deepseek_v41: unknown KvQuantKind");
}

std::size_t compute_bridge_row_bytes(const TextConfig& text) noexcept {
    const std::size_t x19_bytes =
        static_cast<std::size_t>(text.mhc.streams) * static_cast<std::size_t>(text.hidden_size) * 2U;
    const std::size_t pre19_bytes = static_cast<std::size_t>(text.mhc.streams) * sizeof(float);
    return align_up_sz(x19_bytes + pre19_bytes, 16U);
}

std::uint32_t compute_swa_ring_slots(const DeepSeekV41Config& cfg) noexcept {
    const std::uint32_t draft_slack =
        (cfg.dspark.present && cfg.dspark.block_size > 0U) ? cfg.dspark.block_size : 0U;
    return cfg.text.csa2.window_size + draft_slack + 1U;
}

ops::StateFieldSlice DeepSeekV41ContextLayout::state_field(std::uint32_t field_idx) const {
    if (!compiled.state_image.has_value() || field_idx >= compiled.state_image->fields.size()) {
        throw std::out_of_range("DeepSeekV41ContextLayout::state_field: invalid field index");
    }
    const auto& f = compiled.state_image->fields[field_idx];
    return ops::StateFieldSlice{
        .offset_bytes       = f.offset_bytes,
        .layer_stride_bytes = f.layer_stride_bytes,
        .per_layer_bytes    = f.spec.per_layer_bytes,
        .dtype              = f.spec.dtype,
        .layers             = f.spec.layers,
    };
}

ops::Csa2CompressedTrackBinding
DeepSeekV41ContextViews::compressed_binding(const DeepSeekV41Config& cfg,
                                            std::uint32_t global_layer) const {
    if (layout == nullptr) { throw std::logic_error("deepseek_v41: unbound context views"); }
    const auto ratio = cfg.text.csa2.ratio_for(global_layer);
    if (ratio == 0U) {
        throw std::invalid_argument("deepseek_v41: SWA-only layer has no compressed track binding");
    }
    const std::uint32_t plane_base =
        (ratio == 2U) ? layout->c2_plane_base : layout->c1_plane_base;
    const std::uint32_t local_idx = cfg.text.csa2.compressed_plane_layer_idx.at(global_layer);
    return ops::Csa2CompressedTrackBinding{main_compressed, plane_base, local_idx};
}

ops::Csa2SwaRingStateView
DeepSeekV41ContextViews::swa_view(const DeepSeekV41Config& cfg, std::uint32_t global_layer,
                                  const ops::StateImageBatchView& state_batch) const {
    if (layout == nullptr) { throw std::logic_error("deepseek_v41: unbound context views"); }
    const bool is_enc = global_layer < cfg.text.csa2.decoder_start_layer;
    const std::uint32_t field_idx =
        is_enc ? layout->encoder_swa_field_idx : layout->decoder_swa_field_idx;
    if (field_idx == UINT32_MAX) {
        throw std::invalid_argument("deepseek_v41: layer SWA ring absent on this stage/role");
    }
    const std::uint32_t base = is_enc ? layout->encoder_layer_begin : layout->decoder_layer_begin;
    const std::uint32_t end  = is_enc ? layout->encoder_layer_end : layout->decoder_layer_end;
    if (global_layer < base || global_layer >= end) {
        throw std::out_of_range("deepseek_v41: layer outside local SWA stage range");
    }
    return ops::Csa2SwaRingStateView{
        .state          = state_batch,
        .swa_field      = layout->state_field(field_idx),
        .layer_idx      = global_layer - base,
        .cp_rank        = layout->dcp_rank,
        .cp_size        = layout->dcp_size,
        .swa_ring_slots = static_cast<std::int32_t>(layout->swa_ring_slots),
        .head_dim       = static_cast<std::int32_t>(cfg.text.csa2.head_dim),
        .quant          = layout->kv_format.swa_kv_quant,
    };
}

ops::Csa2SwaRingStateView
DeepSeekV41ContextViews::dspark_swa_view(const DeepSeekV41Config& cfg, std::uint32_t draft_layer,
                                         const ops::StateImageBatchView& state_batch) const {
    if (layout == nullptr || layout->dspark_swa_field_idx == UINT32_MAX) {
        throw std::invalid_argument("deepseek_v41: dspark_swa ring absent on this stage/role");
    }
    if (draft_layer >= cfg.dspark.num_layers) {
        throw std::out_of_range("deepseek_v41: dspark draft_layer out of range");
    }
    return ops::Csa2SwaRingStateView{
        .state          = state_batch,
        .swa_field      = layout->state_field(layout->dspark_swa_field_idx),
        .layer_idx      = draft_layer,
        .cp_rank        = layout->dcp_rank,
        .cp_size        = layout->dcp_size,
        .swa_ring_slots = static_cast<std::int32_t>(layout->swa_ring_slots),
        .head_dim       = static_cast<std::int32_t>(cfg.text.csa2.head_dim),
        .quant          = layout->kv_format.swa_kv_quant,
    };
}

ops::Csa2CaStateView
DeepSeekV41ContextViews::ca_view(const DeepSeekV41Config& /*cfg*/, std::uint32_t global_layer,
                                 const ops::StateImageBatchView& state_batch) const {
    if (layout == nullptr || layout->ca_kv_field_idx == UINT32_MAX ||
        layout->ca_score_field_idx == UINT32_MAX) {
        throw std::invalid_argument("deepseek_v41: ca_state absent on this stage/role");
    }
    const auto it = std::ranges::find(layout->local_c2_layers, global_layer);
    if (it == layout->local_c2_layers.end()) {
        throw std::out_of_range("deepseek_v41: layer has no local ca_state entry");
    }
    return ops::Csa2CaStateView{
        .state          = state_batch,
        .ca_kv_field    = layout->state_field(layout->ca_kv_field_idx),
        .ca_score_field = layout->state_field(layout->ca_score_field_idx),
        .layer_idx      = static_cast<std::uint32_t>(it - layout->local_c2_layers.begin()),
        .ca_slots       = layout->ca_slots,
    };
}

DeepSeekV41ContextLayout build_context_layout(const DeepSeekV41Config& cfg,
                                              const model::ExecutionTopology& topo,
                                              model::RankId rank,
                                              const ContextBuildOptions& opts) {
    if (opts.serving_role == ServingRole::Unified &&
        opts.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
        throw std::invalid_argument(
            "deepseek_v41: EncoderBridge handoff mode is invalid under Unified serving role");
    }

    const auto& rid    = topo.rank(rank);
    const auto& csa2   = cfg.text.csa2;
    const auto fmt     = resolve_csa2_kv_format(opts.kv_quant, opts.index_cache_quant, opts.block_tokens);
    const auto range   = stage_range_for(cfg, topo, rid.pp.rank);
    const bool enc_only = (opts.serving_role == ServingRole::PrefillOnly &&
                           opts.pd_handoff_mode == model::PdHandoffMode::EncoderBridge);
    if (enc_only && topo.config.pp_size > 1U) {
        throw std::invalid_argument(
            "deepseek_v41: EncoderBridge PrefillOnly requires pp_size == 1");
    }

    DeepSeekV41ContextLayout out{};
    out.kv_format            = fmt;
    out.resolved_kv_quant    = opts.kv_quant;
    out.resolved_index_quant = opts.index_cache_quant.value_or(opts.kv_quant);
    out.encoder_only_prefill = enc_only;
    out.stage_layer_begin    = range.begin;
    out.stage_layer_end      = enc_only ? std::min(range.end, csa2.decoder_start_layer) : range.end;
    out.encoder_layer_begin  = std::min(range.begin, csa2.decoder_start_layer);
    out.encoder_layer_end    = std::min(out.stage_layer_end, csa2.decoder_start_layer);
    out.decoder_layer_begin  = enc_only ? csa2.decoder_start_layer
                                        : std::max(range.begin, csa2.decoder_start_layer);
    out.decoder_layer_end    = enc_only ? csa2.decoder_start_layer
                                        : std::max(out.stage_layer_end, csa2.decoder_start_layer);
    out.owns_l20_kv_bridge =
        !csa2.c1_kv_source_layers.empty() &&
        (enc_only || (csa2.c1_kv_source_layers.front() >= range.begin &&
                      csa2.c1_kv_source_layers.front() < range.end));
    out.owns_dspark_swa = !enc_only && opts.include_dspark_swa && cfg.dspark.present &&
                          cfg.dspark.num_layers > 0U && (rid.pp.rank + 1U == rid.pp.size);

    out.swa_ring_slots       = compute_swa_ring_slots(cfg);
    out.dcp_rank             = rid.dcp.rank;
    out.dcp_size             = std::max<std::uint32_t>(1U, rid.dcp.size);
    out.kv_cp_rank           = rid.kv_cp.rank;
    out.kv_cp_size           = std::max<std::uint32_t>(1U, rid.kv_cp.size);
    out.local_swa_ring_slots = (out.swa_ring_slots + out.dcp_size - 1U) / out.dcp_size;
    out.ca_slots             = kDefaultCaRingSlots;
    out.bridge_row_bytes = (opts.pd_handoff_mode == model::PdHandoffMode::EncoderBridge)
                               ? compute_bridge_row_bytes(cfg.text)
                               : 0U;

    for (const std::uint32_t lid : csa2.c2_kv_source_layers) {
        if (lid >= out.stage_layer_begin && lid < out.stage_layer_end) {
            out.local_c2_layers.push_back(lid);
        }
    }
    for (const std::uint32_t lid : csa2.c1_kv_source_layers) {
        if (enc_only || (lid >= out.stage_layer_begin && lid < out.stage_layer_end)) {
            out.local_c1_layers.push_back(lid);
        }
    }

    const std::uint32_t c2_total = std::max<std::uint32_t>(
        1U, static_cast<std::uint32_t>(csa2.c2_kv_source_layers.size()));
    const std::uint32_t c1_total = std::max<std::uint32_t>(
        1U, static_cast<std::uint32_t>(csa2.c1_kv_source_layers.size()));

    // 1. Sole PagedTrack: main_compressed (c2 + c1 groups; 3 planes/group for Fp8Static, 4 otherwise).
    //    Page stride stays uniform across all stages and roles (including PP2 and Form II P).
    const bool omit_index_scale = (fmt.index_k_quant == context::KvQuantFormat::Fp8Static);
    out.c2_plane_base           = 0U;
    out.c1_plane_base           = omit_index_scale ? 3U : 4U;

    context::PagedTrackSpec track{};
    track.name         = "main_compressed";
    track.residency    = context::TrackResidency::DeviceResident;
    track.block_tokens = opts.block_tokens;
    track.alignment    = 256U;
    track.planes.reserve(out.c1_plane_base * 2U);

    auto append_group = [&](std::string_view prefix, std::uint32_t ratio, std::uint32_t layers) {
        track.planes.push_back(context::PlaneDesc{
            .name           = std::string(prefix) + "_kv_data",
            .dtype          = code_dtype_for_quant(fmt.compressed_kv_quant),
            .quant          = fmt.compressed_kv_quant,
            .leading_extent = csa2.head_dim,
            .head_extent    = 1U,
            .tokens_per_row = ratio,
            .layers         = layers,
            .alignment      = 256U,
        });
        context::PlaneDesc kv_scale{};
        make_scale_plane(kv_scale, std::string(prefix) + "_kv_scale", fmt.compressed_kv_quant,
                         csa2.head_dim, ratio, layers);
        track.planes.push_back(std::move(kv_scale));
        track.planes.push_back(context::PlaneDesc{
            .name           = std::string(prefix) + "_index_k_data",
            .dtype          = code_dtype_for_quant(fmt.index_k_quant),
            .quant          = fmt.index_k_quant,
            .leading_extent = csa2.index_head_dim,
            .head_extent    = 1U,
            .tokens_per_row = ratio,
            .layers         = layers,
            .alignment      = 256U,
        });
        if (!omit_index_scale) {
            context::PlaneDesc idx_scale{};
            make_scale_plane(idx_scale, std::string(prefix) + "_index_k_scale", fmt.index_k_quant,
                             csa2.index_head_dim, ratio, layers);
            track.planes.push_back(std::move(idx_scale));
        }
    };
    append_group("c2", 2U, c2_total);
    append_group("c1", 1U, c1_total);

    // 2. Single-slot two-region StateImage (HybridBoundedReplay, exact_receptive_tokens = window_size).
    context::StateImageSpec state_spec{};
    state_spec.name                   = "csa2_swa_ca_state";
    state_spec.persistence            = context::StatePersistence::HybridBoundedReplay;
    state_spec.exact_receptive_tokens = csa2.window_size;
    state_spec.alignment              = 256U;

    const std::size_t swa_per_layer_bytes =
        fmt.swa_layer_bytes(static_cast<std::int32_t>(csa2.head_dim),
                            static_cast<std::int32_t>(out.local_swa_ring_slots));
    const std::size_t ca_per_layer_bytes =
        static_cast<std::size_t>(csa2.head_dim) * static_cast<std::size_t>(out.ca_slots) *
        sizeof(float);

    // Region 1: encoder_swa + ca_kv + ca_score
    const std::uint32_t enc_layers =
        out.encoder_layer_end > out.encoder_layer_begin
            ? out.encoder_layer_end - out.encoder_layer_begin
            : 0U;
    if (enc_layers > 0U) {
        out.encoder_swa_field_idx = static_cast<std::uint32_t>(state_spec.fields.size());
        state_spec.fields.push_back(context::StateFieldDesc{
            .name            = "encoder_swa",
            .dtype           = DType::U8,
            .layers          = enc_layers,
            .per_layer_bytes = swa_per_layer_bytes,
            .alignment       = 256U,
        });
    }
    if (!out.local_c2_layers.empty()) {
        const auto c2_cnt    = static_cast<std::uint32_t>(out.local_c2_layers.size());
        out.ca_kv_field_idx  = static_cast<std::uint32_t>(state_spec.fields.size());
        state_spec.fields.push_back(context::StateFieldDesc{
            .name            = "ca_kv",
            .dtype           = DType::FP32,
            .layers          = c2_cnt,
            .per_layer_bytes = ca_per_layer_bytes,
            .alignment       = 256U,
        });
        out.ca_score_field_idx = static_cast<std::uint32_t>(state_spec.fields.size());
        state_spec.fields.push_back(context::StateFieldDesc{
            .name            = "ca_score",
            .dtype           = DType::FP32,
            .layers          = c2_cnt,
            .per_layer_bytes = ca_per_layer_bytes,
            .alignment       = 256U,
        });
    }
    const std::size_t region1_field_count = state_spec.fields.size();

    // Region 2 (omitted on Form II Encoder-Only PrefillOnly): decoder_swa + dspark_swa
    if (!enc_only) {
        const std::uint32_t dec_layers =
            out.decoder_layer_end > out.decoder_layer_begin
                ? out.decoder_layer_end - out.decoder_layer_begin
                : 0U;
        if (dec_layers > 0U) {
            out.decoder_swa_field_idx = static_cast<std::uint32_t>(state_spec.fields.size());
            state_spec.fields.push_back(context::StateFieldDesc{
                .name            = "decoder_swa",
                .dtype           = DType::U8,
                .layers          = dec_layers,
                .per_layer_bytes = swa_per_layer_bytes,
                .alignment       = 256U,
            });
        }
        if (out.owns_dspark_swa) {
            out.dspark_swa_field_idx = static_cast<std::uint32_t>(state_spec.fields.size());
            state_spec.fields.push_back(context::StateFieldDesc{
                .name            = "dspark_swa",
                .dtype           = DType::U8,
                .layers          = cfg.dspark.num_layers,
                .per_layer_bytes = swa_per_layer_bytes,
                .alignment       = 256U,
            });
        }
    }

    // Equalize StateImage byte stride across PP stages so rank-0 ContextStore offsets are valid
    // on every pipeline stage (e.g. PP2 Stage 0 1.370 MiB vs Stage 1 1.522 MiB -> both 1.522 MiB).
    if (rid.pp.size > 1U) {
        const std::size_t my_stage_bytes = estimate_stage_state_bytes(
            cfg, topo, rid.pp.rank, fmt, out.local_swa_ring_slots, enc_only,
            opts.include_dspark_swa);
        std::size_t max_stage_bytes = my_stage_bytes;
        for (std::uint32_t p = 0U; p < rid.pp.size; ++p) {
            max_stage_bytes = std::max(
                max_stage_bytes,
                estimate_stage_state_bytes(cfg, topo, p, fmt, out.local_swa_ring_slots, enc_only,
                                           opts.include_dspark_swa));
        }
        if (max_stage_bytes > my_stage_bytes) {
            state_spec.fields.push_back(context::StateFieldDesc{
                .name            = "pp_stride_pad",
                .dtype           = DType::U8,
                .layers          = 1U,
                .per_layer_bytes = max_stage_bytes - my_stage_bytes,
                .alignment       = 256U,
            });
        }
    }

    context::ContextSchema schema{};
    schema.model_id = opts.model_id.empty() ? "deepseek_v41" : opts.model_id;
    schema.kv_abi_tag = 0x44533431U; // "DS41"
    schema.paged_tracks.push_back(std::move(track));
    schema.state_image = std::move(state_spec);
    for (std::uint32_t l = 0U; l < cfg.text.num_hidden_layers; ++l) {
        const auto ratio = csa2.ratio_for(l);
        if (ratio > 0U) {
            schema.layer_bindings.push_back(context::LogicalLayerBinding{
                .logical_layer     = l,
                .track_id          = 0U,
                .plane_group_index = (ratio == 2U) ? 0U : 1U,
            });
        }
    }
    schema.logical_abi_override =
        compute_logical_abi_hash(cfg, fmt, opts.block_tokens, out.swa_ring_slots);
    schema.draft_abi_fingerprint = compute_draft_abi_hash(cfg, fmt, out.swa_ring_slots);

    out.schema   = std::move(schema);
    out.compiled = context::compile_schema(out.schema, opts.reference_arena_bytes);

    if (out.compiled.state_image.has_value()) {
        const auto& fields = out.compiled.state_image->fields;
        if (region1_field_count > 0U && region1_field_count <= fields.size()) {
            const auto& last_r1 = fields[region1_field_count - 1U];
            out.region1_bytes   = align_up_sz(last_r1.offset_bytes + last_r1.total_bytes, 256U);
        }
        out.region2_bytes = out.compiled.state_image->image_bytes > out.region1_bytes
                                ? out.compiled.state_image->image_bytes - out.region1_bytes
                                : 0U;
    }

    // 3. Populate PdEndpointLayout for heterogeneous P/D transfers.
    auto& pd                  = out.pd_layout;
    pd.architecture           = "deepseek_v41";
    pd.model_id               = out.compiled.model_id;
    pd.logical_abi_hash       = out.compiled.logical_abi_fingerprint;
    pd.draft_abi_hash         = out.compiled.draft_abi_fingerprint;
    pd.block_tokens           = out.compiled.block_tokens;
    pd.state_persistence      = context::StatePersistence::HybridBoundedReplay;
    pd.exact_receptive_tokens = csa2.window_size;

    const auto& ctrk = out.compiled.paged_tracks[0];
    model::TrackPdPlacement tpd{};
    tpd.track_id     = 0U;
    tpd.name         = ctrk.spec.name;
    tpd.residency    = ctrk.spec.residency;
    tpd.block_tokens = ctrk.spec.block_tokens;
    for (std::size_t pi = 0U; pi < ctrk.planes.size(); ++pi) {
        const auto& cp     = ctrk.planes[pi];
        const bool is_c2   = (pi < out.c1_plane_base);
        const auto& owned  = is_c2 ? out.local_c2_layers : out.local_c1_layers;
        if (owned.empty()) { continue; }
        const std::size_t rows = ctrk.spec.block_tokens / cp.spec.tokens_per_row;
        const std::size_t row_bytes =
            (static_cast<std::size_t>(cp.spec.leading_extent) * dtype_bits(cp.spec.dtype)) / 8U;
        model::PlanePlacementDesc ppd{};
        ppd.name               = cp.spec.name;
        ppd.logical_layers     = owned;
        ppd.global_heads       = 1U;
        ppd.head_begin         = 0U;
        ppd.head_end           = 1U;
        ppd.head_replicated    = true;
        ppd.tokens_per_row     = cp.spec.tokens_per_row;
        ppd.row_bytes          = row_bytes;
        ppd.head_stride_bytes  = row_bytes * rows;
        ppd.layer_stride_bytes = cp.layer_stride_bytes;
        ppd.plane_offset_bytes = cp.offset_bytes;
        ppd.dtype              = cp.spec.dtype;
        ppd.quant              = cp.spec.quant;
        tpd.planes.push_back(std::move(ppd));
    }
    pd.tracks.push_back(std::move(tpd));

    if (out.compiled.state_image.has_value()) {
        const auto& cfields = out.compiled.state_image->fields;
        auto add_swa_field  = [&](std::uint32_t field_idx, std::uint32_t layer_begin,
                                  std::uint32_t layer_end, bool optional_on_prefill) {
            if (field_idx == UINT32_MAX || layer_end <= layer_begin) { return; }
            const auto& cf = cfields[field_idx];
            model::StateFieldPdPlacement sf{};
            sf.field_idx           = field_idx;
            sf.name                = cf.spec.name;
            sf.optional_on_prefill = optional_on_prefill;
            sf.dtype               = cf.spec.dtype;
            sf.field_offset_bytes  = cf.offset_bytes;
            sf.layer_stride_bytes  = cf.layer_stride_bytes;
            sf.rows_per_layer      = 1U;
            sf.row_pitch_bytes     = cf.spec.per_layer_bytes;
            sf.logical_layers.reserve(layer_end - layer_begin);
            for (std::uint32_t l = layer_begin; l < layer_end; ++l) {
                sf.logical_layers.push_back(l);
            }
            // Note: SWA is sharded strictly by dcp_size (contiguous 134 slots when dcp_size == 1,
            // including PCP > 1 where pcp_last owns all 134 slots).
            sf.segments.push_back(model::StateSegmentDesc{
                .segment_name     = "default",
                .row_offset_bytes = 0U,
                .global_heads     = out.dcp_size,
                .head_begin       = out.dcp_rank,
                .head_end         = out.dcp_rank + 1U,
                .head_replicated  = (out.dcp_size == 1U),
                .bytes_per_head   = cf.spec.per_layer_bytes,
            });
            pd.state_fields.push_back(std::move(sf));
        };

        auto add_ca_field = [&](std::uint32_t field_idx) {
            if (field_idx == UINT32_MAX || out.local_c2_layers.empty()) { return; }
            const auto& cf = cfields[field_idx];
            model::StateFieldPdPlacement sf{};
            sf.field_idx           = field_idx;
            sf.name                = cf.spec.name;
            sf.optional_on_prefill = false;
            sf.dtype               = cf.spec.dtype;
            sf.logical_layers      = out.local_c2_layers;
            sf.field_offset_bytes  = cf.offset_bytes;
            sf.layer_stride_bytes  = cf.layer_stride_bytes;
            sf.rows_per_layer      = 1U;
            sf.row_pitch_bytes     = cf.spec.per_layer_bytes;
            sf.segments.push_back(model::StateSegmentDesc{
                .segment_name     = "default",
                .row_offset_bytes = 0U,
                .global_heads     = 1U,
                .head_begin       = 0U,
                .head_end         = 1U,
                .head_replicated  = true,
                .bytes_per_head   = cf.spec.per_layer_bytes,
            });
            pd.state_fields.push_back(std::move(sf));
        };

        add_swa_field(out.encoder_swa_field_idx, out.encoder_layer_begin, out.encoder_layer_end,
                      false);
        add_ca_field(out.ca_kv_field_idx);
        add_ca_field(out.ca_score_field_idx);
        add_swa_field(out.decoder_swa_field_idx, out.decoder_layer_begin, out.decoder_layer_end,
                      false);
        add_swa_field(out.dspark_swa_field_idx, 0U, cfg.dspark.num_layers, true);
    }

    return out;
}

DeepSeekV41ContextViews bind_context_views(const DeepSeekV41ContextLayout& layout,
                                           MemorySpan device_arena,
                                           std::span<const Tensor> device_page_tables,
                                           std::uint32_t max_pages_per_seq,
                                           std::uint32_t kv_cp_rank, std::uint32_t kv_cp_size) {
    if (device_page_tables.empty()) {
        throw std::invalid_argument("deepseek_v41: missing main_compressed page table");
    }
    const auto& ctrk = layout.compiled.paged_tracks.at(layout.main_compressed_track_idx);
    ops::PagedKvTrackView view{};
    view.arena_base        = device_arena;
    view.page_table        = device_page_tables[layout.main_compressed_track_idx];
    view.residency         = ctrk.spec.residency;
    view.block_tokens      = ctrk.spec.block_tokens;
    view.max_pages_per_seq = max_pages_per_seq;
    view.cp_rank           = kv_cp_rank;
    view.cp_size           = kv_cp_size;
    view.record_bytes      = ctrk.record_bytes;
    view.num_planes        = static_cast<std::uint32_t>(ctrk.planes.size());
    for (std::size_t i = 0U; i < ctrk.planes.size() && i < ops::kMaxPagedTrackPlanes; ++i) {
        const auto& p  = ctrk.planes[i];
        view.planes[i] = ops::PagedPlaneView{
            .offset_bytes       = p.offset_bytes,
            .layer_stride_bytes = p.layer_stride_bytes,
            .dtype              = p.spec.dtype,
            .quant              = p.spec.quant,
            .leading_extent     = p.spec.leading_extent,
            .head_extent        = p.spec.head_extent,
            .tokens_per_row     = p.spec.tokens_per_row,
            .layers             = p.spec.layers,
        };
    }

    DeepSeekV41ContextViews out{};
    out.layout            = &layout;
    out.main_compressed   = view;
    out.state_arena       = device_arena;
    out.state_image_bytes = layout.compiled.device_state_bytes;
    return out;
}

DeepSeekV41ContextViews bind_context_views(const DeepSeekV41ContextLayout& layout,
                                           MemorySpan device_arena, const FixedAuxPool& aux_pool,
                                           std::uint32_t kv_cp_rank) {
    const auto span = aux_pool.device_page_table_span(layout.main_compressed_track_idx);
    const std::uint32_t pages_per_seq = aux_pool.plan().max_logical_pages;
    const std::uint32_t active_seqs   = aux_pool.plan().max_active_seqs;
    const Tensor pt(span.data, span.kind, span.device_id, DType::I32,
                    {static_cast<std::int32_t>(pages_per_seq),
                     static_cast<std::int32_t>(active_seqs)});
    const std::array<Tensor, 1> tables{pt};
    return bind_context_views(layout, device_arena, tables, pages_per_seq, kv_cp_rank,
                              aux_pool.plan().cp_size);
}

model::PdInstanceLayout build_pd_instance_layout(const DeepSeekV41Config& cfg,
                                                 const model::ExecutionTopology& topo,
                                                 const ContextBuildOptions& opts) {
    model::PdInstanceLayout inst{};
    inst.topology = topo;
    inst.rank_layouts.reserve(topo.world_size());
    for (model::RankId r = 0U; r < topo.world_size(); ++r) {
        const auto layout = build_context_layout(cfg, topo, r, opts);
        if (r == 0U) {
            inst.logical_abi_hash = layout.pd_layout.logical_abi_hash;
            inst.draft_abi_hash   = layout.pd_layout.draft_abi_hash;
            inst.block_tokens     = layout.pd_layout.block_tokens;
        }
        inst.rank_layouts.push_back(layout.pd_layout);
    }
    return inst;
}

} // namespace ninfer::models::deepseek_v41
