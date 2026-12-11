#include "qwen3_5/context_schema.h"

#include <stdexcept>

namespace ninfer::models::qwen3_5 {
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

std::size_t align256(std::size_t x) noexcept { return ((x + 255U) / 256U) * 256U; }

std::size_t kv_data_row_bytes(std::uint32_t head_dim, context::KvQuantFormat q, DType dt) {
    switch (q) {
    case context::KvQuantFormat::None:
        return static_cast<std::size_t>(head_dim) * (dt == DType::FP16 ? 2U : 2U);
    case context::KvQuantFormat::Int8Group64F16: return static_cast<std::size_t>(head_dim);
    case context::KvQuantFormat::Fp8Group128Ue8m0: return static_cast<std::size_t>(head_dim);
    case context::KvQuantFormat::Nvfp4Group16Ue4m3: return static_cast<std::size_t>(head_dim) / 2U;
    default: throw std::invalid_argument("unsupported KvQuantFormat");
    }
}

std::size_t kv_scale_row_bytes(std::uint32_t head_dim, context::KvQuantFormat q) {
    switch (q) {
    case context::KvQuantFormat::Int8Group64F16: return static_cast<std::size_t>(head_dim / 64U) * 2U;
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
    const std::size_t k_per_layer   = align256(rows_per_page * kv_data_row_bytes(head_dim, fmt.k_quant, DType::BF16));
    const std::size_t v_per_layer   = align256(rows_per_page * kv_data_row_bytes(head_dim, fmt.v_quant, fmt.v_unquantized_dtype));
    const bool has_sc               = fmt.k_quant != context::KvQuantFormat::None ||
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
        const std::size_t ks_per_layer = align256(rows_per_page * kv_scale_row_bytes(head_dim, fmt.k_quant));
        const std::size_t vs_per_layer = align256(rows_per_page * kv_scale_row_bytes(head_dim, fmt.v_quant));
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

} // namespace

ops::AttentionKvFormat kv_format_for_mode(KvQuantMode mode, std::uint32_t block_tokens) {
    switch (mode) {
    case KvQuantMode::Bf16: return ops::make_kv_format_bf16(block_tokens);
    case KvQuantMode::Int8G64: return ops::make_kv_format_int8_g64(block_tokens);
    case KvQuantMode::Fp8G128: return ops::make_kv_format_fp8_g128(block_tokens);
    case KvQuantMode::Nvfp4G16: return ops::make_kv_format_nvfp4_g16(block_tokens);
    case KvQuantMode::K8V4: return ops::make_kv_format_k8v4(block_tokens);
    }
    throw std::invalid_argument("unknown KvQuantMode");
}

Qwen35ContextLayout build_context_layout(const Qwen35Config& cfg,
                                         const model::ExecutionTopology& topo, model::RankId rank,
                                         const ContextBuildOptions& opts) {
    const auto& tc   = cfg.text;
    const auto& c    = topo.rank(rank);
    const auto range = resolve_stage_range(topo, c.pp.rank, tc.num_hidden_layers);

    const std::uint32_t attn_tp = topo.config.resolved_attn_tp();
    const std::uint32_t dcp_sz  = topo.config.dcp_size;
    const std::uint32_t kv_tp   = attn_tp / dcp_sz;
    const std::uint32_t gdn_div = (attn_tp > 1U) ? attn_tp : topo.config.pcp_size;
    if (tc.num_attention_heads % attn_tp != 0U || tc.linear_num_key_heads % gdn_div != 0U ||
        tc.linear_num_value_heads % gdn_div != 0U) {
        throw std::invalid_argument("qwen3_5: parallel head divisor does not divide attention/GDN heads");
    }

    Qwen35ContextLayout out{};
    out.local_attn_kv_heads =
        (tc.num_key_value_heads >= kv_tp) ? (tc.num_key_value_heads / kv_tp) : 1U;
    out.local_gdn_key_heads   = tc.linear_num_key_heads / gdn_div;
    out.local_gdn_value_heads = tc.linear_num_value_heads / gdn_div;
    out.local_gdn_conv_ch =
        2U * out.local_gdn_key_heads * tc.linear_key_head_dim +
        out.local_gdn_value_heads * tc.linear_value_head_dim;

    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        if (tc.layer_types[l] == LayerKind::Gdn) {
            ++out.local_gdn_layers;
        } else {
            ++out.local_full_attn_layers;
        }
    }

    // Under PP > 1, keep ContextSchema track IDs, record bytes, and StateImage stride uniform
    // across all PP stages so Stage 0's EngineCore allocates identical offsets for every stage!
    std::uint32_t schema_full_layers = out.local_full_attn_layers;
    std::uint32_t schema_gdn_layers  = out.local_gdn_layers;
    if (topo.config.pp_size > 1U) {
        for (std::uint32_t stg = 0; stg < topo.config.pp_size; ++stg) {
            const auto rr = resolve_stage_range(topo, stg, tc.num_hidden_layers);
            std::uint32_t gf = 0, gg = 0;
            for (std::uint32_t l = rr.begin; l < rr.end; ++l) {
                if (tc.layer_types[l] == LayerKind::Gdn) { ++gg; } else { ++gf; }
            }
            schema_full_layers = std::max(schema_full_layers, gf);
            schema_gdn_layers  = std::max(schema_gdn_layers, gg);
        }
    }

    context::ContextSchema raw{};
    raw.model_id = opts.model_id;

    // Track 0: main_kv
    out.main_kv_format = kv_format_for_mode(opts.kv_quant, opts.block_tokens);
    if (schema_full_layers > 0U) {
        out.main_kv_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kv_track_spec(
            "main_kv", schema_full_layers, tc.head_dim, out.local_attn_kv_heads,
            out.main_kv_format));
    }

    // Track 1 (optional): mtp_kv (declared on all PP stages so Stage 0 EngineCore allocates pages)
    if (opts.enable_mtp && cfg.mtp.present) {
        out.mtp_kv_format   = kv_format_for_mode(opts.kv_quant, opts.block_tokens);
        out.mtp_kv_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kv_track_spec(
            "mtp_kv", 1U, tc.head_dim, out.local_attn_kv_heads, out.mtp_kv_format));
    }

    // Track 2 (optional): dflash_full_kv
    if (opts.enable_dflash && cfg.dflash.present && cfg.dflash.num_full_layers() > 0U) {
        const std::uint32_t df_kv = cfg.dflash.num_key_value_heads / topo.config.tp_size;
        out.dflash_full_kv_format   = ops::make_kv_format_bf16(opts.block_tokens);
        out.dflash_full_kv_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kv_track_spec(
            "dflash_full_kv", cfg.dflash.num_full_layers(), cfg.dflash.head_dim, df_kv,
            out.dflash_full_kv_format));
    }

    // Single contiguous per-sequence StateImage
    context::StateImageSpec st{};
    st.name        = "qwen3_5_state";
    st.persistence = context::StatePersistence::Durable;
    st.alignment   = 256;

    if (schema_gdn_layers > 0U) {
        const std::size_t elem_b = (opts.gdn_state_dtype == DType::FP32) ? 4U : 2U;
        const std::size_t rec_layer_bytes =
            static_cast<std::size_t>(tc.linear_key_head_dim) * tc.linear_value_head_dim *
            out.local_gdn_value_heads * elem_b;
        out.gdn_recurrent_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "gdn_recurrent",
            .dtype           = opts.gdn_state_dtype,
            .layers          = schema_gdn_layers,
            .per_layer_bytes = rec_layer_bytes,
            .alignment       = 256,
        });

        const std::size_t conv_layer_bytes =
            static_cast<std::size_t>(out.local_gdn_conv_ch) * (tc.linear_conv_kernel_dim - 1U) * 2U;
        out.gdn_conv_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "gdn_conv",
            .dtype           = DType::BF16,
            .layers          = schema_gdn_layers,
            .per_layer_bytes = conv_layer_bytes,
            .alignment       = 256,
        });
    }

    // Continuation hidden state (for MTP / DFlash conditioning across steps)
    out.continuation_field_idx = static_cast<std::uint32_t>(st.fields.size());
    st.fields.push_back(context::StateFieldDesc{
        .name            = "continuation_hidden",
        .dtype           = DType::BF16,
        .layers          = 1U,
        .per_layer_bytes = static_cast<std::size_t>(tc.hidden_size) * 2U,
        .alignment       = 256,
    });

    // Optional DFlash1/DFlash2 cyclic SWA K/V rings
    if (opts.enable_dflash && cfg.dflash.present && cfg.dflash.num_sliding_layers() > 0U) {
        const auto& df           = cfg.dflash;
        out.dflash_swa_layers    = df.num_sliding_layers();
        out.dflash_local_kv_heads = df.num_key_value_heads / topo.config.tp_size;
        out.dflash_swa_capacity  = df.sliding_window;
        out.dflash_swa_padded_cap = ((df.sliding_window + 63U) / 64U) * 64U;

        const std::size_t k_layer_bytes =
            static_cast<std::size_t>(df.head_dim) * out.dflash_swa_padded_cap *
            out.dflash_local_kv_heads * 2U;
        const std::size_t v_layer_bytes = k_layer_bytes; // FP16 V

        out.dflash_swa_k_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "dflash_swa_k",
            .dtype           = DType::BF16,
            .layers          = out.dflash_swa_layers,
            .per_layer_bytes = k_layer_bytes,
            .alignment       = 256,
        });
        out.dflash_swa_v_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "dflash_swa_v",
            .dtype           = DType::FP16,
            .layers          = out.dflash_swa_layers,
            .per_layer_bytes = v_layer_bytes,
            .alignment       = 256,
        });
    }

    raw.state_image = std::move(st);
    out.raw_schema  = std::move(raw);
    out.compiled    = context::compile_schema(out.raw_schema, opts.reference_arena_bytes);
    return out;
}

ops::PagedKvTrackView Qwen35ContextLayout::bind_paged_track(std::uint32_t track_id,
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

ops::StateFieldSlice Qwen35ContextLayout::state_field(std::uint32_t field_idx) const {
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

} // namespace ninfer::models::qwen3_5
