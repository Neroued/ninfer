#include "qwen4/context_schema.h"

#include "ninfer/hash.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4 {
namespace {

inline model::StageLayerRange resolve_stage_range(const model::ExecutionTopology& topo,
                                                  std::uint32_t pp_rank, std::uint32_t num_layers) {
    if (pp_rank < topo.config.stage_layers.size()) { return topo.config.stage_layers[pp_rank]; }
    const std::uint32_t pp  = std::max<std::uint32_t>(1U, topo.config.pp_size);
    const std::uint32_t q   = num_layers / pp;
    const std::uint32_t rem = num_layers % pp;
    const std::uint32_t beg = pp_rank * q + std::min(pp_rank, rem);
    const std::uint32_t cnt = q + (pp_rank < rem ? 1U : 0U);
    return model::StageLayerRange{beg, beg + cnt};
}

inline std::size_t align256(std::size_t x) noexcept { return ((x + 255U) / 256U) * 256U; }

std::size_t kv_data_row_bytes(std::uint32_t head_dim, context::KvQuantFormat q, DType dt) {
    switch (q) {
    case context::KvQuantFormat::None:
        return static_cast<std::size_t>(head_dim) * (dt == DType::FP16 ? 2U : 2U);
    case context::KvQuantFormat::Int8Group64F16: return static_cast<std::size_t>(head_dim);
    case context::KvQuantFormat::Fp8Group128Ue8m0: return static_cast<std::size_t>(head_dim);
    case context::KvQuantFormat::Nvfp4Group16Ue4m3: return static_cast<std::size_t>(head_dim) / 2U;
    default: throw std::invalid_argument("qwen4: unsupported KvQuantFormat");
    }
}

std::size_t kv_scale_row_bytes(std::uint32_t head_dim, context::KvQuantFormat q) {
    switch (q) {
    case context::KvQuantFormat::Int8Group64F16:
        return static_cast<std::size_t>(head_dim / 64U) * 2U;
    case context::KvQuantFormat::Fp8Group128Ue8m0: return static_cast<std::size_t>(head_dim / 128U);
    case context::KvQuantFormat::Nvfp4Group16Ue4m3: return static_cast<std::size_t>(head_dim / 16U);
    default: return 0U;
    }
}

context::PagedTrackSpec make_kv_track_spec(std::string name, std::uint32_t layers,
                                           std::uint32_t head_dim, std::uint32_t kv_heads,
                                           const ops::AttentionKvFormat& fmt) {
    context::PagedTrackSpec spec{};
    spec.name         = std::move(name);
    spec.residency    = context::TrackResidency::DeviceResident;
    spec.block_tokens = fmt.block_tokens;
    spec.alignment    = 256;

    const std::size_t rows_per_page = static_cast<std::size_t>(kv_heads) * fmt.block_tokens;
    const std::size_t k_per_layer =
        align256(rows_per_page * kv_data_row_bytes(head_dim, fmt.k_quant, DType::BF16));
    const std::size_t v_per_layer = align256(
        rows_per_page * kv_data_row_bytes(head_dim, fmt.v_quant, fmt.v_unquantized_dtype));
    const bool has_sc = fmt.k_quant != context::KvQuantFormat::None ||
                        fmt.v_quant != context::KvQuantFormat::None;

    spec.planes.push_back(context::PlaneDesc{
        .name           = "k_data",
        .dtype          = DType::BF16,
        .quant          = fmt.k_quant,
        .leading_extent = head_dim,
        .head_extent    = kv_heads,
        .tokens_per_row = 1,
        .layers         = layers,
        .alignment      = 256,
        .explicit_bytes = k_per_layer * layers,
    });
    spec.planes.push_back(context::PlaneDesc{
        .name           = "v_data",
        .dtype          = fmt.v_unquantized_dtype,
        .quant          = fmt.v_quant,
        .leading_extent = head_dim,
        .head_extent    = kv_heads,
        .tokens_per_row = 1,
        .layers         = layers,
        .alignment      = 256,
        .explicit_bytes = v_per_layer * layers,
    });
    if (has_sc) {
        const std::size_t ks_per_layer =
            align256(rows_per_page * kv_scale_row_bytes(head_dim, fmt.k_quant));
        const std::size_t vs_per_layer =
            align256(rows_per_page * kv_scale_row_bytes(head_dim, fmt.v_quant));
        spec.planes.push_back(context::PlaneDesc{
            .name           = "k_scale",
            .dtype          = DType::U8,
            .quant          = fmt.k_quant,
            .leading_extent = 1,
            .head_extent    = kv_heads,
            .tokens_per_row = 1,
            .layers         = layers,
            .alignment      = 256,
            .explicit_bytes = ks_per_layer * layers,
        });
        spec.planes.push_back(context::PlaneDesc{
            .name           = "v_scale",
            .dtype          = DType::U8,
            .quant          = fmt.v_quant,
            .leading_extent = 1,
            .head_extent    = kv_heads,
            .tokens_per_row = 1,
            .layers         = layers,
            .alignment      = 256,
            .explicit_bytes = vs_per_layer * layers,
        });
    }
    return spec;
}

context::PagedTrackSpec make_qsa_index_track_spec(std::string name, std::uint32_t layers,
                                                  std::uint32_t index_dim,
                                                  std::uint32_t index_kv_heads,
                                                  std::uint32_t block_tokens,
                                                  std::uint32_t compression) {
    context::PagedTrackSpec spec{};
    spec.name         = std::move(name);
    spec.residency    = context::TrackResidency::DeviceResident;
    spec.block_tokens = block_tokens;
    spec.alignment    = 256;

    const std::size_t blocks_per_page = block_tokens / compression;
    const std::size_t row_bytes       = static_cast<std::size_t>(index_dim) * 2U; // BF16
    const std::size_t per_layer       = align256(blocks_per_page * index_kv_heads * row_bytes);

    spec.planes.push_back(context::PlaneDesc{
        .name           = "index_k",
        .dtype          = DType::BF16,
        .quant          = context::KvQuantFormat::None,
        .leading_extent = index_dim,
        .head_extent    = index_kv_heads,
        .tokens_per_row = compression,
        .layers         = layers,
        .alignment      = 256,
        .explicit_bytes = per_layer * layers,
    });
    return spec;
}

Hash128 compute_qwen4_logical_abi_hash(const Qwen4Config& cfg, const ContextBuildOptions& opts,
                                       const ops::AttentionKvFormat& main_fmt) {
    const auto& tc = cfg.text;
    Hasher128 h(0x5157454E34504431ULL); // "QWEN4PD1"
    h.update("qwen4_logical_abi_v1");
    h.update(opts.model_id);
    h.update_value(opts.block_tokens);
    h.update_value(tc.hidden_size);
    h.update_value(tc.vocab_size);
    h.update_value(tc.num_hidden_layers);
    h.update_value(tc.hc.streams);
    h.update_value(tc.qsa.kv_heads);
    h.update_value(tc.qsa.head_dim);
    h.update_value(tc.qsa.index_heads);
    h.update_value(tc.qsa.index_kv_heads);
    h.update_value(tc.qsa.index_dim);
    h.update_value(tc.qsa.compression);
    h.update_value(tc.qsa.rotary_dim);
    h.update_value(std::bit_cast<std::uint32_t>(tc.qsa.rope_theta));
    for (const auto s : tc.qsa.rope_sections) { h.update_value(s); }
    h.update_value(static_cast<std::uint8_t>(tc.qsa.rope_interleaved ? 1U : 0U));
    h.update_value(static_cast<std::uint8_t>(main_fmt.k_quant));
    h.update_value(static_cast<std::uint8_t>(main_fmt.v_quant));
    h.update_value(static_cast<std::uint8_t>(main_fmt.v_unquantized_dtype));
    h.update_value(static_cast<std::uint8_t>(main_fmt.hadamard_k ? 1U : 0U));
    h.update_value(static_cast<std::uint8_t>(main_fmt.hadamard_v ? 1U : 0U));
    h.update_value(tc.gdn.key_heads);
    h.update_value(tc.gdn.key_dim);
    h.update_value(tc.gdn.value_heads);
    h.update_value(tc.gdn.value_dim);
    h.update_value(tc.gdn.conv_width);
    h.update_value(static_cast<std::uint8_t>(opts.linear_state_dtype));
    h.update_value(static_cast<std::uint8_t>(tc.ple.has_value() ? 1U : 0U));
    if (tc.ple.has_value()) {
        h.update_value(tc.ple->layer);
        h.update_value(tc.ple->conv_width);
        h.update_value(tc.ple->dilation);
    }
    for (const auto lk : tc.layer_types) { h.update_value(static_cast<std::uint8_t>(lk)); }
    return h.finish();
}

Hash128 compute_qwen4_draft_abi_hash(const Qwen4Config& cfg, const ContextBuildOptions& opts,
                                     const ops::AttentionKvFormat& mtp_fmt) {
    const bool has_mtp    = opts.enable_mtp && cfg.mtp.present;
    const bool has_dflash = opts.enable_dflash && cfg.dflash.present;
    if (!has_mtp && !has_dflash) { return Hash128{}; }
    Hasher128 h(0x5134445241465431ULL); // "Q4DRAFT1"
    h.update("qwen4_draft_abi_v1");
    h.update_value(opts.block_tokens);
    h.update_value(static_cast<std::uint8_t>(has_mtp ? 1U : 0U));
    if (has_mtp) {
        h.update_value(cfg.text.residual_width());
        h.update_value(cfg.text.qsa.kv_heads);
        h.update_value(cfg.text.qsa.head_dim);
        h.update_value(cfg.text.qsa.index_dim);
        h.update_value(cfg.text.qsa.compression);
        h.update_value(static_cast<std::uint8_t>(mtp_fmt.k_quant));
        h.update_value(static_cast<std::uint8_t>(mtp_fmt.v_quant));
        h.update_value(static_cast<std::uint8_t>(mtp_fmt.v_unquantized_dtype));
        h.update_value(static_cast<std::uint8_t>(mtp_fmt.hadamard_k ? 1U : 0U));
        h.update_value(static_cast<std::uint8_t>(mtp_fmt.hadamard_v ? 1U : 0U));
    }
    h.update_value(static_cast<std::uint8_t>(has_dflash ? 1U : 0U));
    if (has_dflash) {
        const auto& df = cfg.dflash;
        h.update(df.binding_prefix);
        h.update_value(static_cast<std::uint8_t>(df.is_causal ? 1U : 0U));
        h.update_value(df.num_hidden_layers);
        h.update_value(df.num_key_value_heads);
        h.update_value(df.head_dim);
        h.update_value(df.sliding_window);
        h.update_value(std::bit_cast<std::uint32_t>(df.rope_theta));
        for (const auto lk : df.layer_types) { h.update_value(static_cast<std::uint8_t>(lk)); }
        for (const auto tid : df.target_layer_ids) { h.update_value(tid); }
    }
    return h.finish();
}

model::TrackPdPlacement build_kv_track_pd(const context::CompiledPagedTrackLayout& tr,
                                          std::uint32_t track_id, bool optional_on_prefill,
                                          const std::vector<std::uint32_t>& logical_layers,
                                          std::uint32_t global_heads, std::uint32_t head_begin,
                                          std::uint32_t head_end, bool head_replicated,
                                          std::uint32_t head_dim,
                                          const ops::AttentionKvFormat& fmt) {
    model::TrackPdPlacement tp{};
    tp.track_id              = track_id;
    tp.name                  = tr.spec.name;
    tp.optional_on_prefill   = optional_on_prefill;
    tp.residency             = tr.spec.residency;
    tp.block_tokens          = tr.spec.block_tokens;
    tp.sliding_window_blocks = tr.spec.sliding_window_blocks;
    tp.planes.reserve(tr.planes.size());
    for (const auto& pl : tr.planes) {
        std::size_t row_b = 0;
        bool had          = false;
        if (pl.spec.name == "k_data") {
            row_b = kv_data_row_bytes(head_dim, fmt.k_quant, DType::BF16);
            had   = fmt.hadamard_k;
        } else if (pl.spec.name == "v_data") {
            row_b = kv_data_row_bytes(head_dim, fmt.v_quant, fmt.v_unquantized_dtype);
            had   = fmt.hadamard_v;
        } else if (pl.spec.name == "k_scale") {
            row_b = kv_scale_row_bytes(head_dim, fmt.k_quant);
        } else if (pl.spec.name == "v_scale") {
            row_b = kv_scale_row_bytes(head_dim, fmt.v_quant);
        } else {
            throw std::invalid_argument("qwen4: unknown KV plane name: " + pl.spec.name);
        }
        model::PlanePlacementDesc pd{};
        pd.name               = pl.spec.name;
        pd.logical_layers     = logical_layers;
        pd.global_heads       = global_heads;
        pd.head_begin         = head_begin;
        pd.head_end           = head_end;
        pd.head_replicated    = head_replicated;
        pd.tokens_per_row     = pl.spec.tokens_per_row;
        pd.row_bytes          = row_b;
        pd.head_stride_bytes  = static_cast<std::size_t>(fmt.block_tokens) * row_b;
        pd.layer_stride_bytes = pl.layer_stride_bytes;
        pd.plane_offset_bytes = pl.offset_bytes;
        pd.dtype              = pl.spec.dtype;
        pd.quant              = pl.spec.quant;
        pd.hadamard           = had;
        tp.planes.push_back(std::move(pd));
    }
    return tp;
}

model::TrackPdPlacement build_index_track_pd(const context::CompiledPagedTrackLayout& tr,
                                             std::uint32_t track_id, bool optional_on_prefill,
                                             const std::vector<std::uint32_t>& logical_layers,
                                             std::uint32_t index_kv_heads, std::uint32_t index_dim,
                                             std::uint32_t block_tokens,
                                             std::uint32_t compression) {
    model::TrackPdPlacement tp{};
    tp.track_id              = track_id;
    tp.name                  = tr.spec.name;
    tp.optional_on_prefill   = optional_on_prefill;
    tp.residency             = tr.spec.residency;
    tp.block_tokens          = tr.spec.block_tokens;
    tp.sliding_window_blocks = tr.spec.sliding_window_blocks;
    const auto& pl           = tr.planes.at(0);
    const std::size_t row_b  = static_cast<std::size_t>(index_dim) * 2U;
    model::PlanePlacementDesc pd{};
    pd.name               = pl.spec.name;
    pd.logical_layers     = logical_layers;
    pd.global_heads       = index_kv_heads;
    pd.head_begin         = 0U;
    pd.head_end           = index_kv_heads;
    pd.head_replicated    = true;
    pd.tokens_per_row     = compression;
    pd.row_bytes          = row_b;
    pd.head_stride_bytes  = static_cast<std::size_t>(block_tokens / compression) * row_b;
    pd.layer_stride_bytes = pl.layer_stride_bytes;
    pd.plane_offset_bytes = pl.offset_bytes;
    pd.dtype              = pl.spec.dtype;
    pd.quant              = pl.spec.quant;
    pd.hadamard           = false;
    tp.planes.push_back(std::move(pd));
    return tp;
}

model::StateFieldPdPlacement make_replicated_state_pd(const context::CompiledStateImageLayout& cst,
                                                      std::uint32_t field_idx,
                                                      bool optional_on_prefill,
                                                      std::vector<std::uint32_t> logical_layers,
                                                      std::size_t bytes_per_layer) {
    const auto& cf = cst.fields.at(field_idx);
    model::StateFieldPdPlacement fp{};
    fp.field_idx           = field_idx;
    fp.name                = cf.spec.name;
    fp.optional_on_prefill = optional_on_prefill;
    fp.dtype               = cf.spec.dtype;
    fp.logical_layers      = std::move(logical_layers);
    fp.field_offset_bytes  = cf.offset_bytes;
    fp.layer_stride_bytes  = cf.layer_stride_bytes;
    fp.rows_per_layer      = 1U;
    fp.row_pitch_bytes     = 0U;
    fp.segments.push_back(model::StateSegmentDesc{
        .segment_name     = "default",
        .row_offset_bytes = 0U,
        .global_heads     = 1U,
        .head_begin       = 0U,
        .head_end         = 1U,
        .head_replicated  = true,
        .bytes_per_head   = bytes_per_layer,
    });
    return fp;
}

} // namespace

ops::AttentionKvFormat kv_format_for_kind(model::KvQuantKind kind, std::uint32_t block_tokens) {
    switch (kind) {
    case model::KvQuantKind::Bf16: return ops::make_kv_format_bf16(block_tokens);
    case model::KvQuantKind::Int8G64: return ops::make_kv_format_int8_g64(block_tokens);
    case model::KvQuantKind::Fp8G128: return ops::make_kv_format_fp8_g128(block_tokens);
    case model::KvQuantKind::Nvfp4G16: return ops::make_kv_format_nvfp4_g16(block_tokens);
    case model::KvQuantKind::K8V4: return ops::make_kv_format_k8v4(block_tokens);
    }
    throw std::invalid_argument("qwen4: unknown KvQuantKind");
}

Qwen4ContextLayout build_context_layout(const Qwen4Config& cfg,
                                        const model::ExecutionTopology& topo, model::RankId rank,
                                        const ContextBuildOptions& opts) {
    const auto& tc   = cfg.text;
    const auto& c    = topo.rank(rank);
    const auto range = resolve_stage_range(topo, c.pp.rank, tc.num_hidden_layers);

    if (opts.block_tokens == 0U || (opts.block_tokens % tc.qsa.compression) != 0U) {
        throw std::invalid_argument("qwen4: block_tokens must be a multiple of QSA compression");
    }

    const std::uint32_t attn_tp = topo.config.resolved_attn_tp();
    const std::uint32_t dcp_sz  = std::max<std::uint32_t>(1U, topo.config.dcp_size);
    const std::uint32_t kv_tp   = std::max<std::uint32_t>(1U, attn_tp / dcp_sz);
    const std::uint32_t gdn_div = (attn_tp > 1U) ? attn_tp : topo.config.pcp_size;
    if (tc.qsa.query_heads % attn_tp != 0U || tc.gdn.key_heads % gdn_div != 0U ||
        tc.gdn.value_heads % gdn_div != 0U) {
        throw std::invalid_argument(
            "qwen4: parallel head divisor does not divide QSA/GDN head counts");
    }

    Qwen4ContextLayout out{};
    out.local_qsa_kv_heads = (tc.qsa.kv_heads >= kv_tp) ? (tc.qsa.kv_heads / kv_tp) : 1U;
    out.local_gdn_key_heads   = tc.gdn.key_heads / gdn_div;
    out.local_gdn_value_heads = tc.gdn.value_heads / gdn_div;
    out.local_gdn_conv_ch     = 2U * out.local_gdn_key_heads * tc.gdn.key_dim +
                                out.local_gdn_value_heads * tc.gdn.value_dim;
    out.local_owns_ple_layer = tc.ple.has_value() && range.contains(tc.ple->layer);

    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        if (tc.layer_types[l] == MixerKind::Gdn) {
            ++out.local_gdn_layers;
        } else {
            ++out.local_qsa_layers;
        }
    }

    // Keep track record bytes and StateImage stride uniform across PP stages so Stage 0's
    // EngineCore allocates identical slot/page offsets across every PP stage.
    std::uint32_t schema_qsa_layers = out.local_qsa_layers;
    std::uint32_t schema_gdn_layers = out.local_gdn_layers;
    if (topo.config.pp_size > 1U) {
        for (std::uint32_t stg = 0; stg < topo.config.pp_size; ++stg) {
            const auto rr = resolve_stage_range(topo, stg, tc.num_hidden_layers);
            std::uint32_t gq = 0, gg = 0;
            for (std::uint32_t l = rr.begin; l < rr.end; ++l) {
                if (tc.layer_types[l] == MixerKind::Gdn) { ++gg; } else { ++gq; }
            }
            schema_qsa_layers = std::max(schema_qsa_layers, gq);
            schema_gdn_layers = std::max(schema_gdn_layers, gg);
        }
    }

    context::ContextSchema raw{};
    raw.model_id = opts.model_id;

    // Track 0 & 1: main_kv + main_qsa_index
    out.main_kv_format = kv_format_for_kind(opts.kv_quant, opts.block_tokens);
    if (schema_qsa_layers > 0U) {
        out.main_kv_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kv_track_spec("main_kv", schema_qsa_layers,
                                                      tc.qsa.head_dim, out.local_qsa_kv_heads,
                                                      out.main_kv_format));

        out.main_qsa_index_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_qsa_index_track_spec(
            "main_qsa_index", schema_qsa_layers, tc.qsa.index_dim, tc.qsa.index_kv_heads,
            opts.block_tokens, tc.qsa.compression));
    }

    // Track 2 & 3 (optional): mtp_kv + mtp_qsa_index
    if (opts.enable_mtp && cfg.mtp.present) {
        out.mtp_kv_format   = kv_format_for_kind(opts.kv_quant, opts.block_tokens);
        out.mtp_kv_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kv_track_spec("mtp_kv", 1U, tc.qsa.head_dim,
                                                      out.local_qsa_kv_heads, out.mtp_kv_format));
        raw.paged_tracks.back().frontier_lag_tokens = 1;

        out.mtp_qsa_index_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_qsa_index_track_spec(
            "mtp_qsa_index", 1U, tc.qsa.index_dim, tc.qsa.index_kv_heads, opts.block_tokens,
            tc.qsa.compression));
        raw.paged_tracks.back().frontier_lag_tokens = 1;
    }

    // Single contiguous 12-Field Durable StateImageSpec
    context::StateImageSpec st{};
    st.name        = "qwen4_state";
    st.persistence = context::StatePersistence::Durable;
    st.alignment   = 256;

    // 1 & 2: gdn_recurrent + gdn_conv
    if (schema_gdn_layers > 0U) {
        const std::size_t elem_b = (opts.linear_state_dtype == DType::FP32) ? 4U : 2U;
        const std::size_t rec_layer_bytes = static_cast<std::size_t>(tc.gdn.key_dim) *
                                            tc.gdn.value_dim * out.local_gdn_value_heads * elem_b;
        out.gdn_recurrent_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "gdn_recurrent",
            .dtype           = opts.linear_state_dtype,
            .layers          = schema_gdn_layers,
            .per_layer_bytes = rec_layer_bytes,
            .alignment       = 256,
        });

        const std::size_t conv_layer_bytes =
            static_cast<std::size_t>(out.local_gdn_conv_ch) * (tc.gdn.conv_width - 1U) * 2U;
        out.gdn_conv_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "gdn_conv",
            .dtype           = DType::BF16,
            .layers          = schema_gdn_layers,
            .per_layer_bytes = conv_layer_bytes,
            .alignment       = 256,
        });
    }

    // 3 & 4: main_qsa_raw_keys + main_qsa_first_rope
    const std::size_t qsa_raw_keys_bytes =
        static_cast<std::size_t>(tc.qsa.index_dim) * (tc.qsa.compression - 1U) * 2U;
    constexpr std::size_t kQsaFirstRopeBytes = 3U * sizeof(std::int32_t);
    if (schema_qsa_layers > 0U) {
        out.main_qsa_raw_keys_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "main_qsa_raw_keys",
            .dtype           = DType::BF16,
            .layers          = schema_qsa_layers,
            .per_layer_bytes = qsa_raw_keys_bytes,
            .alignment       = 256,
        });

        out.main_qsa_first_rope_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "main_qsa_first_rope",
            .dtype           = DType::I32,
            .layers          = schema_qsa_layers,
            .per_layer_bytes = kQsaFirstRopeBytes,
            .alignment       = 256,
        });
    }

    // 5 & 6: ple_conv_history + ple_raw_tail (declared across all PP stages for uniform stride)
    const std::size_t ple_conv_bytes =
        tc.ple.has_value() ? (static_cast<std::size_t>(tc.residual_width()) *
                              tc.ple->history_columns() * 2U)
                           : 0U;
    constexpr std::size_t kPleRawTailBytes = 2U * sizeof(std::int32_t);
    if (tc.ple.has_value()) {
        out.ple_conv_history_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "ple_conv_history",
            .dtype           = DType::BF16,
            .layers          = 1U,
            .per_layer_bytes = ple_conv_bytes,
            .alignment       = 256,
        });

        out.ple_raw_tail_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "ple_raw_tail",
            .dtype           = DType::I32,
            .layers          = 1U,
            .per_layer_bytes = kPleRawTailBytes,
            .alignment       = 256,
        });
    }

    // 7: sample_hidden (1H post-final_hc normalized hidden for resume/checkpoint)
    out.sample_hidden_field_idx = static_cast<std::uint32_t>(st.fields.size());
    st.fields.push_back(context::StateFieldDesc{
        .name            = "sample_hidden",
        .dtype           = DType::BF16,
        .layers          = 1U,
        .per_layer_bytes = static_cast<std::size_t>(tc.hidden_size) * 2U,
        .alignment       = 256,
    });

    // 8, 9, 10: mtp_conditioning (4H!) + mtp_qsa_raw_keys + mtp_qsa_first_rope
    const std::size_t mtp_cond_bytes = static_cast<std::size_t>(tc.residual_width()) * 2U;
    if (opts.enable_mtp && cfg.mtp.present) {
        out.mtp_conditioning_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "mtp_conditioning",
            .dtype           = DType::BF16,
            .layers          = 1U,
            .per_layer_bytes = mtp_cond_bytes,
            .alignment       = 256,
        });

        out.mtp_qsa_raw_keys_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "mtp_qsa_raw_keys",
            .dtype           = DType::BF16,
            .layers          = 1U,
            .per_layer_bytes = qsa_raw_keys_bytes,
            .alignment       = 256,
        });

        out.mtp_qsa_first_rope_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "mtp_qsa_first_rope",
            .dtype           = DType::I32,
            .layers          = 1U,
            .per_layer_bytes = kQsaFirstRopeBytes,
            .alignment       = 256,
        });
    }

    // 11 & 12: dflash_swa_k + dflash_swa_v (5 causal SWA layers)
    if (opts.enable_dflash && cfg.dflash.present && cfg.dflash.num_sliding_layers() > 0U) {
        const auto& df            = cfg.dflash;
        out.dflash_swa_layers     = df.num_sliding_layers();
        out.dflash_local_kv_heads = df.num_key_value_heads / topo.config.tp_size;
        out.dflash_swa_capacity   = df.sliding_window;
        out.dflash_swa_padded_cap = ((df.sliding_window + 63U) / 64U) * 64U;

        const std::size_t swa_layer_bytes = static_cast<std::size_t>(df.head_dim) *
                                            out.dflash_swa_padded_cap * out.dflash_local_kv_heads *
                                            2U;

        out.dflash_swa_k_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "dflash_swa_k",
            .dtype           = DType::BF16,
            .layers          = out.dflash_swa_layers,
            .per_layer_bytes = swa_layer_bytes,
            .alignment       = 256,
        });
        out.dflash_swa_v_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "dflash_swa_v",
            .dtype           = DType::FP16,
            .layers          = out.dflash_swa_layers,
            .per_layer_bytes = swa_layer_bytes,
            .alignment       = 256,
        });
    }

    const Hash128 logical_abi = compute_qwen4_logical_abi_hash(cfg, opts, out.main_kv_format);
    const Hash128 draft_abi   = compute_qwen4_draft_abi_hash(cfg, opts, out.mtp_kv_format);
    raw.logical_abi_override  = logical_abi;
    raw.draft_abi_fingerprint = draft_abi;

    raw.state_image = std::move(st);
    out.raw_schema  = std::move(raw);
    out.compiled    = context::compile_schema(out.raw_schema, opts.reference_arena_bytes);

    // Populate declarative polymorphic PdEndpointLayout covering all 4 tracks & all 12 state fields
    const bool is_last_pp = (c.pp.rank + 1U == topo.config.pp_size);
    std::vector<std::uint32_t> local_qsa_logical_layers;
    std::vector<std::uint32_t> local_gdn_logical_layers;
    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        if (tc.layer_types[l] == MixerKind::Gdn) {
            local_gdn_logical_layers.push_back(l);
        } else {
            local_qsa_logical_layers.push_back(l);
        }
    }

    const std::uint32_t kv_lane = c.attn_tp.rank / dcp_sz;
    std::uint32_t kv_head_begin = 0;
    std::uint32_t kv_head_end   = 0;
    bool kv_head_replicated     = false;
    if (tc.qsa.kv_heads >= kv_tp) {
        kv_head_begin      = kv_lane * out.local_qsa_kv_heads;
        kv_head_end        = kv_head_begin + out.local_qsa_kv_heads;
        kv_head_replicated = (dcp_sz > 1U);
    } else {
        const std::uint32_t head_idx = (kv_lane * tc.qsa.kv_heads) / kv_tp;
        kv_head_begin                = head_idx;
        kv_head_end                  = head_idx + 1U;
        kv_head_replicated           = true;
    }

    model::PdEndpointLayout pd{};
    pd.architecture           = "qwen4";
    pd.model_id               = opts.model_id;
    pd.logical_abi_hash       = logical_abi;
    pd.draft_abi_hash         = draft_abi;
    pd.block_tokens           = opts.block_tokens;
    pd.state_persistence      = context::StatePersistence::Durable;
    pd.exact_receptive_tokens = 0U;

    // 4 PagedTracks PD descriptors
    if (out.main_kv_track_id != UINT32_MAX) {
        pd.tracks.push_back(build_kv_track_pd(
            out.compiled.paged_tracks.at(out.main_kv_track_id), out.main_kv_track_id,
            /*optional_on_prefill=*/false, local_qsa_logical_layers, tc.qsa.kv_heads,
            kv_head_begin, kv_head_end, kv_head_replicated, tc.qsa.head_dim, out.main_kv_format));
        pd.tracks.push_back(build_index_track_pd(
            out.compiled.paged_tracks.at(out.main_qsa_index_track_id), out.main_qsa_index_track_id,
            /*optional_on_prefill=*/false, local_qsa_logical_layers, tc.qsa.index_kv_heads,
            tc.qsa.index_dim, opts.block_tokens, tc.qsa.compression));
    }
    if (out.mtp_kv_track_id != UINT32_MAX) {
        std::vector<std::uint32_t> mtp_layers;
        if (is_last_pp) { mtp_layers.push_back(0U); }
        pd.tracks.push_back(build_kv_track_pd(
            out.compiled.paged_tracks.at(out.mtp_kv_track_id), out.mtp_kv_track_id,
            /*optional_on_prefill=*/true, mtp_layers, tc.qsa.kv_heads, kv_head_begin, kv_head_end,
            kv_head_replicated, tc.qsa.head_dim, out.mtp_kv_format));
        pd.tracks.push_back(build_index_track_pd(
            out.compiled.paged_tracks.at(out.mtp_qsa_index_track_id), out.mtp_qsa_index_track_id,
            /*optional_on_prefill=*/true, mtp_layers, tc.qsa.index_kv_heads, tc.qsa.index_dim,
            opts.block_tokens, tc.qsa.compression));
    }

    // 12 StateImage fields PD descriptors
    const auto& cst              = out.compiled.state_image.value();
    const std::uint32_t gdn_rank = (attn_tp > 1U) ? c.attn_tp.rank : c.pcp.rank;
    if (out.gdn_recurrent_field_idx != UINT32_MAX) {
        const auto& cf           = cst.fields.at(out.gdn_recurrent_field_idx);
        const std::size_t elem_b = (opts.linear_state_dtype == DType::FP32) ? 4U : 2U;
        model::StateFieldPdPlacement fp{};
        fp.field_idx           = out.gdn_recurrent_field_idx;
        fp.name                = cf.spec.name;
        fp.optional_on_prefill = false;
        fp.dtype               = cf.spec.dtype;
        fp.logical_layers      = local_gdn_logical_layers;
        fp.field_offset_bytes  = cf.offset_bytes;
        fp.layer_stride_bytes  = cf.layer_stride_bytes;
        fp.rows_per_layer      = 1U;
        fp.row_pitch_bytes     = 0U;
        fp.segments.push_back(model::StateSegmentDesc{
            .segment_name     = "v_heads",
            .row_offset_bytes = 0U,
            .global_heads     = tc.gdn.value_heads,
            .head_begin       = gdn_rank * out.local_gdn_value_heads,
            .head_end         = (gdn_rank + 1U) * out.local_gdn_value_heads,
            .head_replicated  = false,
            .bytes_per_head   = static_cast<std::size_t>(tc.gdn.key_dim) * tc.gdn.value_dim * elem_b,
        });
        pd.state_fields.push_back(std::move(fp));
    }
    if (out.gdn_conv_field_idx != UINT32_MAX) {
        const auto& cf         = cst.fields.at(out.gdn_conv_field_idx);
        const std::size_t dk_b = static_cast<std::size_t>(tc.gdn.key_dim) * 2U;
        const std::size_t dv_b = static_cast<std::size_t>(tc.gdn.value_dim) * 2U;
        const std::size_t q_b  = static_cast<std::size_t>(out.local_gdn_key_heads) * dk_b;
        model::StateFieldPdPlacement fp{};
        fp.field_idx           = out.gdn_conv_field_idx;
        fp.name                = cf.spec.name;
        fp.optional_on_prefill = false;
        fp.dtype               = cf.spec.dtype;
        fp.logical_layers      = local_gdn_logical_layers;
        fp.field_offset_bytes  = cf.offset_bytes;
        fp.layer_stride_bytes  = cf.layer_stride_bytes;
        fp.rows_per_layer      = tc.gdn.conv_width - 1U;
        fp.row_pitch_bytes     = static_cast<std::size_t>(out.local_gdn_conv_ch) * 2U;
        fp.segments.push_back(model::StateSegmentDesc{
            .segment_name     = "q",
            .row_offset_bytes = 0U,
            .global_heads     = tc.gdn.key_heads,
            .head_begin       = gdn_rank * out.local_gdn_key_heads,
            .head_end         = (gdn_rank + 1U) * out.local_gdn_key_heads,
            .head_replicated  = false,
            .bytes_per_head   = dk_b,
        });
        fp.segments.push_back(model::StateSegmentDesc{
            .segment_name     = "k",
            .row_offset_bytes = q_b,
            .global_heads     = tc.gdn.key_heads,
            .head_begin       = gdn_rank * out.local_gdn_key_heads,
            .head_end         = (gdn_rank + 1U) * out.local_gdn_key_heads,
            .head_replicated  = false,
            .bytes_per_head   = dk_b,
        });
        fp.segments.push_back(model::StateSegmentDesc{
            .segment_name     = "v",
            .row_offset_bytes = 2U * q_b,
            .global_heads     = tc.gdn.value_heads,
            .head_begin       = gdn_rank * out.local_gdn_value_heads,
            .head_end         = (gdn_rank + 1U) * out.local_gdn_value_heads,
            .head_replicated  = false,
            .bytes_per_head   = dv_b,
        });
        pd.state_fields.push_back(std::move(fp));
    }
    if (out.main_qsa_raw_keys_field_idx != UINT32_MAX) {
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.main_qsa_raw_keys_field_idx, false, local_qsa_logical_layers,
            qsa_raw_keys_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.main_qsa_first_rope_field_idx, false, local_qsa_logical_layers,
            kQsaFirstRopeBytes));
    }
    if (out.ple_conv_history_field_idx != UINT32_MAX) {
        std::vector<std::uint32_t> ple_layers;
        if (out.local_owns_ple_layer) { ple_layers.push_back(0U); }
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.ple_conv_history_field_idx, false, ple_layers, ple_conv_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.ple_raw_tail_field_idx, false, ple_layers, kPleRawTailBytes));
    }
    if (out.sample_hidden_field_idx != UINT32_MAX) {
        std::vector<std::uint32_t> head_layers;
        if (is_last_pp) { head_layers.push_back(0U); }
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.sample_hidden_field_idx, false, head_layers,
            static_cast<std::size_t>(tc.hidden_size) * 2U));
    }
    if (out.mtp_conditioning_field_idx != UINT32_MAX) {
        std::vector<std::uint32_t> mtp_layers;
        if (is_last_pp) { mtp_layers.push_back(0U); }
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.mtp_conditioning_field_idx, true, mtp_layers, mtp_cond_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.mtp_qsa_raw_keys_field_idx, true, mtp_layers, qsa_raw_keys_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.mtp_qsa_first_rope_field_idx, true, mtp_layers, kQsaFirstRopeBytes));
    }
    if (out.dflash_swa_k_field_idx != UINT32_MAX && out.dflash_swa_v_field_idx != UINT32_MAX) {
        const auto& df              = cfg.dflash;
        const std::uint32_t df_hbeg = c.tp.rank * out.dflash_local_kv_heads;
        const std::size_t bph =
            static_cast<std::size_t>(out.dflash_swa_padded_cap) * df.head_dim * 2U;
        std::vector<std::uint32_t> swa_layers;
        if (is_last_pp) {
            swa_layers.reserve(out.dflash_swa_layers);
            for (std::uint32_t i = 0; i < out.dflash_swa_layers; ++i) { swa_layers.push_back(i); }
        }
        for (const std::uint32_t fidx : {out.dflash_swa_k_field_idx, out.dflash_swa_v_field_idx}) {
            const auto& cf = cst.fields.at(fidx);
            model::StateFieldPdPlacement fp{};
            fp.field_idx           = fidx;
            fp.name                = cf.spec.name;
            fp.optional_on_prefill = true;
            fp.dtype               = cf.spec.dtype;
            fp.logical_layers      = swa_layers;
            fp.field_offset_bytes  = cf.offset_bytes;
            fp.layer_stride_bytes  = cf.layer_stride_bytes;
            fp.rows_per_layer      = 1U;
            fp.row_pitch_bytes     = 0U;
            fp.segments.push_back(model::StateSegmentDesc{
                .segment_name     = "kv_heads",
                .row_offset_bytes = 0U,
                .global_heads     = df.num_key_value_heads,
                .head_begin       = df_hbeg,
                .head_end         = df_hbeg + out.dflash_local_kv_heads,
                .head_replicated  = false,
                .bytes_per_head   = bph,
            });
            pd.state_fields.push_back(std::move(fp));
        }
    }

    out.pd_layout = std::move(pd);
    return out;
}

ops::PagedKvTrackView Qwen4ContextLayout::bind_paged_track(std::uint32_t track_id,
                                                           MemorySpan arena_base,
                                                           const FixedAuxPool& aux_pool,
                                                           std::uint32_t cp_rank,
                                                           std::uint32_t cp_size) const {
    const auto& tr = compiled.paged_tracks.at(track_id);
    const auto pt  = aux_pool.device_page_table_span(track_id);
    ops::PagedKvTrackView view{};
    view.arena_base            = arena_base;
    view.page_table            = Tensor(pt, DType::I32,
                                        {static_cast<std::int32_t>(aux_pool.max_logical_pages()),
                                         static_cast<std::int32_t>(aux_pool.max_active_seqs())});
    view.residency             = tr.spec.residency;
    view.block_tokens          = tr.spec.block_tokens;
    view.max_pages_per_seq     = aux_pool.max_logical_pages();
    view.sliding_window_blocks = tr.spec.sliding_window_blocks;
    view.cp_rank               = cp_rank;
    view.cp_size               = cp_size;
    view.record_bytes          = tr.record_bytes;
    view.num_planes            = static_cast<std::uint32_t>(tr.planes.size());
    for (std::size_t i = 0; i < tr.planes.size(); ++i) {
        const auto& pl = tr.planes[i];
        view.planes[i] = ops::PagedPlaneView{
            .offset_bytes       = pl.offset_bytes,
            .layer_stride_bytes = pl.layer_stride_bytes,
            .dtype              = pl.spec.dtype,
            .quant              = pl.spec.quant,
            .leading_extent     = pl.spec.leading_extent,
            .head_extent        = pl.spec.head_extent,
            .tokens_per_row     = pl.spec.tokens_per_row,
            .layers             = pl.spec.layers,
        };
    }
    return view;
}

ops::StateFieldSlice Qwen4ContextLayout::state_field(std::uint32_t field_idx) const {
    const auto& st = compiled.state_image.value();
    const auto& f  = st.fields.at(field_idx);
    return ops::StateFieldSlice{
        .offset_bytes       = f.offset_bytes,
        .layer_stride_bytes = f.layer_stride_bytes,
        .per_layer_bytes    = f.spec.per_layer_bytes,
        .dtype              = f.spec.dtype,
        .layers             = f.spec.layers,
    };
}

} // namespace ninfer::models::qwen4
