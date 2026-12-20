#include "glm5next/context_schema.h"

#include "ninfer/hash.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>
#include <vector>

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

inline std::size_t align16(std::size_t x) noexcept { return ((x + 15U) / 16U) * 16U; }

context::KvQuantFormat resolve_kpool_quant(model::KvQuantKind kind, const char* what) {
    switch (kind) {
    case model::KvQuantKind::Fp8G128: return context::KvQuantFormat::Fp8Group128Ue8m0;
    case model::KvQuantKind::Bf16: return context::KvQuantFormat::None;
    default:
        throw std::invalid_argument(std::string("glm5next: unsupported ") + what +
                                    " (supported: fp8, bf16)");
    }
}

context::PagedTrackSpec make_kpool_track_spec(std::string name, std::string data_plane_name,
                                              std::string scale_plane_name, std::uint32_t layers,
                                              std::uint32_t dim, std::uint32_t block_tokens,
                                              std::uint32_t tokens_per_row,
                                              context::KvQuantFormat quant) {
    context::PagedTrackSpec spec{};
    spec.name         = std::move(name);
    spec.residency    = context::TrackResidency::DeviceResident;
    spec.block_tokens = block_tokens;
    spec.alignment    = 256;

    const std::size_t rows_per_page = block_tokens / tokens_per_row;
    const bool is_fp8               = (quant == context::KvQuantFormat::Fp8Group128Ue8m0);
    const std::size_t data_row_b    = is_fp8 ? std::size_t{dim} : (std::size_t{dim} * 2U);
    const std::size_t data_per_l    = align16(rows_per_page * data_row_b);

    spec.planes.push_back(context::PlaneDesc{
        .name           = std::move(data_plane_name),
        .dtype          = is_fp8 ? DType::FP8_E4M3FN : DType::BF16,
        .quant          = quant,
        .leading_extent = dim,
        .head_extent    = 1U,
        .tokens_per_row = tokens_per_row,
        .layers         = layers,
        .alignment      = 256,
        .explicit_bytes = data_per_l * layers,
    });

    if (is_fp8) {
        const std::uint32_t groups   = dim / 128U;
        const std::size_t raw_sc_l   = rows_per_page * groups;
        // KPool operand check requires 16B scale-offset alignment when dim > 128.
        const std::size_t sc_per_l   = (dim == 128U) ? raw_sc_l : align16(raw_sc_l);
        spec.planes.push_back(context::PlaneDesc{
            .name           = std::move(scale_plane_name),
            .dtype          = DType::U8,
            .quant          = quant,
            .leading_extent = groups,
            .head_extent    = 1U,
            .tokens_per_row = tokens_per_row,
            .layers         = layers,
            .alignment      = 256,
            .explicit_bytes = sc_per_l * layers,
        });
    }
    return spec;
}

Hash128 compute_glm5next_logical_abi_hash(const Glm5NextConfig& cfg,
                                          const ContextBuildOptions& opts,
                                          const ops::KpoolMlaKvFormat& fmt) {
    const auto& tc = cfg.text;
    Hasher128 h(0x474C4D354E504431ULL); // "GLM5NPD1"
    h.update("glm5next_logical_abi_v1");
    h.update(opts.model_id);
    h.update_value(opts.block_tokens);
    h.update_value(tc.hidden_size);
    h.update_value(tc.vocab_size);
    h.update_value(tc.num_hidden_layers());
    h.update_value(tc.mhc.streams);
    h.update_value(tc.mla.heads);
    h.update_value(tc.mla.query_dim);
    h.update_value(tc.mla.value_dim);
    h.update_value(tc.mla.latent_dim);
    h.update_value(tc.mla.index_heads);
    h.update_value(tc.mla.index_dim);
    h.update_value(tc.mla.pool_size);
    h.update_value(tc.mla.pool_budget);
    h.update_value(static_cast<std::uint8_t>(fmt.latent_quant));
    h.update_value(static_cast<std::uint8_t>(fmt.index_quant));
    h.update_value(static_cast<std::uint8_t>(fmt.index_hadamard ? 1U : 0U));
    h.update_value(tc.kda.heads);
    h.update_value(tc.kda.head_dim);
    h.update_value(tc.kda.conv_width);
    h.update_value(static_cast<std::uint8_t>(opts.linear_state_dtype));
    for (const auto& lc : tc.layers) {
        h.update_value(static_cast<std::uint8_t>(lc.mixer));
        h.update_value(static_cast<std::uint8_t>(lc.ffn));
    }
    return h.finish();
}

Hash128 compute_glm5next_draft_abi_hash(const Glm5NextConfig& cfg,
                                        const ContextBuildOptions& opts,
                                        const ops::KpoolMlaKvFormat& fmt) {
    const bool has_mtp    = opts.enable_mtp && cfg.mtp.present;
    const bool has_dflash = opts.enable_dflash && cfg.dflash.present;
    if (!has_mtp && !has_dflash) { return Hash128{}; }
    Hasher128 h(0x4735445241465431ULL); // "G5DRAFT1"
    h.update("glm5next_draft_abi_v1");
    h.update_value(opts.block_tokens);
    h.update_value(static_cast<std::uint8_t>(has_mtp ? 1U : 0U));
    if (has_mtp) {
        h.update_value(cfg.text.hidden_size);
        h.update_value(cfg.text.mla.latent_dim);
        h.update_value(cfg.text.mla.index_dim);
        h.update_value(cfg.text.mla.pool_size);
        h.update_value(static_cast<std::uint8_t>(fmt.latent_quant));
        h.update_value(static_cast<std::uint8_t>(fmt.index_quant));
        h.update_value(static_cast<std::uint8_t>(fmt.index_hadamard ? 1U : 0U));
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

model::TrackPdPlacement build_kpool_track_pd(const context::CompiledPagedTrackLayout& tr,
                                             std::uint32_t track_id, bool optional_on_prefill,
                                             const std::vector<std::uint32_t>& logical_layers,
                                             std::uint32_t dim, std::uint32_t block_tokens,
                                             std::uint32_t tokens_per_row,
                                             context::KvQuantFormat quant, bool hadamard_data) {
    model::TrackPdPlacement tp{};
    tp.track_id              = track_id;
    tp.name                  = tr.spec.name;
    tp.optional_on_prefill   = optional_on_prefill;
    tp.residency             = tr.spec.residency;
    tp.block_tokens          = tr.spec.block_tokens;
    tp.sliding_window_blocks = tr.spec.sliding_window_blocks;
    tp.planes.reserve(tr.planes.size());

    const std::size_t rows_per_page = block_tokens / tokens_per_row;
    const bool is_fp8               = (quant == context::KvQuantFormat::Fp8Group128Ue8m0);

    for (std::size_t idx = 0; idx < tr.planes.size(); ++idx) {
        const auto& pl        = tr.planes[idx];
        const bool is_scale   = (idx == 1U);
        const std::size_t rb  = is_scale ? std::size_t{dim / 128U}
                                         : (is_fp8 ? std::size_t{dim} : std::size_t{dim} * 2U);
        model::PlanePlacementDesc pd{};
        pd.name               = pl.spec.name;
        pd.logical_layers     = logical_layers;
        pd.global_heads       = 1U;
        pd.head_begin         = 0U;
        pd.head_end           = 1U;
        pd.head_replicated    = true;
        pd.tokens_per_row     = pl.spec.tokens_per_row;
        pd.row_bytes          = rb;
        pd.head_stride_bytes  = rows_per_page * rb;
        pd.layer_stride_bytes = pl.layer_stride_bytes;
        pd.plane_offset_bytes = pl.offset_bytes;
        pd.dtype              = pl.spec.dtype;
        pd.quant              = pl.spec.quant;
        pd.hadamard           = (!is_scale) && hadamard_data;
        tp.planes.push_back(std::move(pd));
    }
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

Glm5NextContextLayout build_context_layout(const Glm5NextConfig& cfg,
                                           const model::ExecutionTopology& topo,
                                           model::RankId rank, const ContextBuildOptions& opts) {
    const auto& tc   = cfg.text;
    const auto& c    = topo.rank(rank);
    const auto range = resolve_stage_range(topo, c.pp.rank, tc.num_hidden_layers());

    const model::KvQuantKind idx_kind =
        opts.index_cache_quant.value_or(model::KvQuantKind::Fp8G128);
    const auto latent_q = resolve_kpool_quant(opts.kv_quant, "kv_quant");
    const auto index_q  = resolve_kpool_quant(idx_kind, "index_cache_quant");

    if (opts.linear_state_dtype != DType::FP32 && opts.linear_state_dtype != DType::BF16) {
        throw std::invalid_argument("glm5next: linear_state_dtype must be FP32 or BF16");
    }
    if (opts.block_tokens < 4U || !std::has_single_bit(opts.block_tokens) ||
        (opts.block_tokens % tc.mla.pool_size) != 0U) {
        throw std::invalid_argument(
            "glm5next: block_tokens must be a power of two >= 4 divisible by index_kpool");
    }
    if (latent_q == context::KvQuantFormat::Fp8Group128Ue8m0 && (tc.mla.latent_dim % 128U) != 0U) {
        throw std::invalid_argument("glm5next: FP8 latent cache requires latent_dim % 128 == 0");
    }
    if (index_q == context::KvQuantFormat::Fp8Group128Ue8m0 && (tc.mla.index_dim % 128U) != 0U) {
        throw std::invalid_argument("glm5next: FP8 index cache requires index_dim % 128 == 0");
    }

    const std::uint32_t tp_sz = topo.config.tp_size;
    if ((tc.kda.heads % tp_sz) != 0U) {
        throw std::invalid_argument("glm5next: tp_size does not divide KDA heads");
    }
    if (opts.enable_dflash && cfg.dflash.present &&
        (cfg.dflash.num_key_value_heads % tp_sz) != 0U) {
        throw std::invalid_argument("glm5next: tp_size does not divide DFlash2 KV heads");
    }

    const bool is_last_pp = (c.pp.rank + 1U == topo.config.pp_size);

    Glm5NextContextLayout out{};
    out.resolved_kv_quant    = opts.kv_quant;
    out.resolved_index_quant = idx_kind;
    out.kv_format            = ops::KpoolMlaKvFormat{
        .latent_quant   = latent_q,
        .index_quant    = index_q,
        .index_hadamard = (index_q == context::KvQuantFormat::Fp8Group128Ue8m0),
        .page_tokens    = opts.block_tokens,
    };
    out.local_kda_heads   = tc.kda.heads / tp_sz;
    out.local_kda_width   = out.local_kda_heads * tc.kda.head_dim;
    out.local_kda_conv_ch = 3U * out.local_kda_width;
    out.owns_lm_head      = is_last_pp;

    std::vector<std::uint32_t> local_mla_logical_layers;
    std::vector<std::uint32_t> local_kda_logical_layers;
    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        if (tc.layers[l].mixer == MixerKind::Kda) {
            ++out.local_kda_layers;
            local_kda_logical_layers.push_back(l);
        } else {
            ++out.local_mla_layers;
            local_mla_logical_layers.push_back(l);
        }
    }

    // Keep paged track record bytes & StateImage stride uniform across PP stages so Stage 0's
    // EngineCore allocates identical slot/page offsets across every PP stage.
    std::uint32_t schema_mla_layers = out.local_mla_layers;
    std::uint32_t schema_kda_layers = out.local_kda_layers;
    if (topo.config.pp_size > 1U) {
        for (std::uint32_t stg = 0U; stg < topo.config.pp_size; ++stg) {
            const auto rr     = resolve_stage_range(topo, stg, tc.num_hidden_layers());
            std::uint32_t gm  = 0U;
            std::uint32_t gk  = 0U;
            for (std::uint32_t l = rr.begin; l < rr.end; ++l) {
                if (tc.layers[l].mixer == MixerKind::Kda) { ++gk; } else { ++gm; }
            }
            schema_mla_layers = std::max(schema_mla_layers, gm);
            schema_kda_layers = std::max(schema_kda_layers, gk);
        }
    }

    context::ContextSchema raw{};
    raw.model_id = opts.model_id;

    // 1. Paged Tracks: main_latent, main_index, optional mtp_latent & mtp_index
    if (schema_mla_layers > 0U) {
        out.main_latent_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kpool_track_spec(
            "main_latent", "latent_data", "latent_scale", schema_mla_layers, tc.mla.latent_dim,
            opts.block_tokens, 1U, out.kv_format.latent_quant));

        out.main_index_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kpool_track_spec(
            "main_index", "index_data", "index_scale", schema_mla_layers, tc.mla.index_dim,
            opts.block_tokens, tc.mla.pool_size, out.kv_format.index_quant));
    }

    if (opts.enable_mtp && cfg.mtp.present) {
        out.mtp_latent_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kpool_track_spec(
            "mtp_latent", "latent_data", "latent_scale", 1U, tc.mla.latent_dim, opts.block_tokens,
            1U, out.kv_format.latent_quant));
        raw.paged_tracks.back().frontier_lag_tokens = 1U;

        out.mtp_index_track_id = static_cast<std::uint32_t>(raw.paged_tracks.size());
        raw.paged_tracks.push_back(make_kpool_track_spec(
            "mtp_index", "index_data", "index_scale", 1U, tc.mla.index_dim, opts.block_tokens,
            tc.mla.pool_size, out.kv_format.index_quant));
        raw.paged_tracks.back().frontier_lag_tokens = 1U;
    }

    // 2. Durable 256B-aligned StateImage
    context::StateImageSpec st{};
    st.name        = "glm5next_state";
    st.persistence = context::StatePersistence::Durable;
    st.alignment   = 256;

    if (schema_kda_layers > 0U) {
        const std::size_t elem_b = (opts.linear_state_dtype == DType::FP32) ? 4U : 2U;
        const std::size_t rec_layer_bytes = static_cast<std::size_t>(tc.kda.head_dim) *
                                            tc.kda.head_dim * out.local_kda_heads * elem_b;
        out.kda_recurrent_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "kda_recurrent",
            .dtype           = opts.linear_state_dtype,
            .layers          = schema_kda_layers,
            .per_layer_bytes = rec_layer_bytes,
            .alignment       = 256,
        });

        const std::size_t conv_layer_bytes =
            static_cast<std::size_t>(out.local_kda_conv_ch) * (tc.kda.conv_width - 1U) * 2U;
        out.kda_conv_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "kda_conv",
            .dtype           = DType::BF16,
            .layers          = schema_kda_layers,
            .per_layer_bytes = conv_layer_bytes,
            .alignment       = 256,
        });
    }

    const std::size_t kpool_tail_bytes =
        static_cast<std::size_t>(tc.mla.index_dim) * (tc.mla.pool_size - 1U) * 2U;
    if (schema_mla_layers > 0U) {
        out.main_kpool_raw_keys_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "main_kpool_raw_keys",
            .dtype           = DType::BF16,
            .layers          = schema_mla_layers,
            .per_layer_bytes = kpool_tail_bytes,
            .alignment       = 256,
        });

        out.main_kpool_raw_gates_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "main_kpool_raw_gates",
            .dtype           = DType::BF16,
            .layers          = schema_mla_layers,
            .per_layer_bytes = kpool_tail_bytes,
            .alignment       = 256,
        });
    }

    const std::size_t hidden_bytes = static_cast<std::size_t>(tc.hidden_size) * 2U;
    out.sample_hidden_field_idx    = static_cast<std::uint32_t>(st.fields.size());
    st.fields.push_back(context::StateFieldDesc{
        .name            = "sample_hidden",
        .dtype           = DType::BF16,
        .layers          = 1U,
        .per_layer_bytes = hidden_bytes,
        .alignment       = 256,
    });

    if (opts.enable_mtp && cfg.mtp.present) {
        out.mtp_conditioning_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "mtp_conditioning",
            .dtype           = DType::BF16,
            .layers          = 1U,
            .per_layer_bytes = hidden_bytes,
            .alignment       = 256,
        });

        out.mtp_kpool_raw_keys_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "mtp_kpool_raw_keys",
            .dtype           = DType::BF16,
            .layers          = 1U,
            .per_layer_bytes = kpool_tail_bytes,
            .alignment       = 256,
        });

        out.mtp_kpool_raw_gates_field_idx = static_cast<std::uint32_t>(st.fields.size());
        st.fields.push_back(context::StateFieldDesc{
            .name            = "mtp_kpool_raw_gates",
            .dtype           = DType::BF16,
            .layers          = 1U,
            .per_layer_bytes = kpool_tail_bytes,
            .alignment       = 256,
        });
    }

    // DFlash2 SWA K (BF16) and V (FP16) fields placed strictly adjacent for single-copy COW.
    if (opts.enable_dflash && cfg.dflash.present && cfg.dflash.num_sliding_layers() > 0U) {
        const auto& df            = cfg.dflash;
        out.dflash_swa_layers     = df.num_sliding_layers();
        out.dflash_local_kv_heads = df.num_key_value_heads / tp_sz;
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

    const Hash128 logical_abi = compute_glm5next_logical_abi_hash(cfg, opts, out.kv_format);
    const Hash128 draft_abi   = compute_glm5next_draft_abi_hash(cfg, opts, out.kv_format);
    raw.logical_abi_override  = logical_abi;
    raw.draft_abi_fingerprint = draft_abi;

    raw.state_image = std::move(st);
    out.raw_schema  = std::move(raw);
    out.compiled    = context::compile_schema(out.raw_schema, opts.reference_arena_bytes);

    // 3. Topology-invariant PdEndpointLayout
    model::PdEndpointLayout pd{};
    pd.architecture           = "glm5next";
    pd.model_id               = opts.model_id;
    pd.logical_abi_hash       = logical_abi;
    pd.draft_abi_hash         = draft_abi;
    pd.block_tokens           = opts.block_tokens;
    pd.state_persistence      = context::StatePersistence::Durable;
    pd.exact_receptive_tokens = 0U;

    if (out.main_latent_track_id != UINT32_MAX) {
        pd.tracks.push_back(build_kpool_track_pd(
            out.compiled.paged_tracks.at(out.main_latent_track_id), out.main_latent_track_id,
            /*optional_on_prefill=*/false, local_mla_logical_layers, tc.mla.latent_dim,
            opts.block_tokens, 1U, out.kv_format.latent_quant, /*hadamard_data=*/false));
        pd.tracks.push_back(build_kpool_track_pd(
            out.compiled.paged_tracks.at(out.main_index_track_id), out.main_index_track_id,
            /*optional_on_prefill=*/false, local_mla_logical_layers, tc.mla.index_dim,
            opts.block_tokens, tc.mla.pool_size, out.kv_format.index_quant,
            out.kv_format.index_hadamard));
    }

    if (out.mtp_latent_track_id != UINT32_MAX) {
        std::vector<std::uint32_t> mtp_layers;
        if (is_last_pp) { mtp_layers.push_back(0U); }
        pd.tracks.push_back(build_kpool_track_pd(
            out.compiled.paged_tracks.at(out.mtp_latent_track_id), out.mtp_latent_track_id,
            /*optional_on_prefill=*/true, mtp_layers, tc.mla.latent_dim, opts.block_tokens, 1U,
            out.kv_format.latent_quant, /*hadamard_data=*/false));
        pd.tracks.push_back(build_kpool_track_pd(
            out.compiled.paged_tracks.at(out.mtp_index_track_id), out.mtp_index_track_id,
            /*optional_on_prefill=*/true, mtp_layers, tc.mla.index_dim, opts.block_tokens,
            tc.mla.pool_size, out.kv_format.index_quant, out.kv_format.index_hadamard));
    }

    const auto& cst = out.compiled.state_image.value();
    if (out.kda_recurrent_field_idx != UINT32_MAX) {
        const auto& cf           = cst.fields.at(out.kda_recurrent_field_idx);
        const std::size_t elem_b = (opts.linear_state_dtype == DType::FP32) ? 4U : 2U;
        model::StateFieldPdPlacement fp{};
        fp.field_idx           = out.kda_recurrent_field_idx;
        fp.name                = cf.spec.name;
        fp.optional_on_prefill = false;
        fp.dtype               = cf.spec.dtype;
        fp.logical_layers      = local_kda_logical_layers;
        fp.field_offset_bytes  = cf.offset_bytes;
        fp.layer_stride_bytes  = cf.layer_stride_bytes;
        fp.rows_per_layer      = 1U;
        fp.row_pitch_bytes     = 0U;
        fp.segments.push_back(model::StateSegmentDesc{
            .segment_name     = "heads",
            .row_offset_bytes = 0U,
            .global_heads     = tc.kda.heads,
            .head_begin       = c.tp.rank * out.local_kda_heads,
            .head_end         = (c.tp.rank + 1U) * out.local_kda_heads,
            .head_replicated  = false,
            .bytes_per_head   = static_cast<std::size_t>(tc.kda.head_dim) * tc.kda.head_dim * elem_b,
        });
        pd.state_fields.push_back(std::move(fp));
    }

    if (out.kda_conv_field_idx != UINT32_MAX) {
        const auto& cf        = cst.fields.at(out.kda_conv_field_idx);
        const std::size_t d_b = static_cast<std::size_t>(tc.kda.head_dim) * 2U;
        const std::size_t w_b = static_cast<std::size_t>(out.local_kda_width) * 2U;
        model::StateFieldPdPlacement fp{};
        fp.field_idx           = out.kda_conv_field_idx;
        fp.name                = cf.spec.name;
        fp.optional_on_prefill = false;
        fp.dtype               = cf.spec.dtype;
        fp.logical_layers      = local_kda_logical_layers;
        fp.field_offset_bytes  = cf.offset_bytes;
        fp.layer_stride_bytes  = cf.layer_stride_bytes;
        fp.rows_per_layer      = tc.kda.conv_width - 1U;
        fp.row_pitch_bytes     = 3U * w_b;
        const std::array<const char*, 3> seg_names{"q", "k", "v"};
        for (std::size_t s = 0; s < 3U; ++s) {
            fp.segments.push_back(model::StateSegmentDesc{
                .segment_name     = seg_names[s],
                .row_offset_bytes = s * w_b,
                .global_heads     = tc.kda.heads,
                .head_begin       = c.tp.rank * out.local_kda_heads,
                .head_end         = (c.tp.rank + 1U) * out.local_kda_heads,
                .head_replicated  = false,
                .bytes_per_head   = d_b,
            });
        }
        pd.state_fields.push_back(std::move(fp));
    }

    if (out.main_kpool_raw_keys_field_idx != UINT32_MAX) {
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.main_kpool_raw_keys_field_idx, false, local_mla_logical_layers,
            kpool_tail_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.main_kpool_raw_gates_field_idx, false, local_mla_logical_layers,
            kpool_tail_bytes));
    }

    if (out.sample_hidden_field_idx != UINT32_MAX) {
        std::vector<std::uint32_t> head_layers;
        if (is_last_pp) { head_layers.push_back(0U); }
        pd.state_fields.push_back(
            make_replicated_state_pd(cst, out.sample_hidden_field_idx, false, head_layers,
                                     hidden_bytes));
    }

    if (out.mtp_conditioning_field_idx != UINT32_MAX) {
        std::vector<std::uint32_t> mtp_layers;
        if (is_last_pp) { mtp_layers.push_back(0U); }
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.mtp_conditioning_field_idx, true, mtp_layers, hidden_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.mtp_kpool_raw_keys_field_idx, true, mtp_layers, kpool_tail_bytes));
        pd.state_fields.push_back(make_replicated_state_pd(
            cst, out.mtp_kpool_raw_gates_field_idx, true, mtp_layers, kpool_tail_bytes));
    }

    if (out.dflash_swa_k_field_idx != UINT32_MAX && out.dflash_swa_v_field_idx != UINT32_MAX) {
        const auto& df              = cfg.dflash;
        const std::uint32_t df_hbeg = c.tp.rank * out.dflash_local_kv_heads;
        const std::size_t bph =
            static_cast<std::size_t>(out.dflash_swa_padded_cap) * df.head_dim * 2U;
        std::vector<std::uint32_t> swa_layers;
        if (is_last_pp) {
            swa_layers.reserve(out.dflash_swa_layers);
            for (std::uint32_t i = 0U; i < out.dflash_swa_layers; ++i) { swa_layers.push_back(i); }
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

ops::PagedKvTrackView Glm5NextContextLayout::bind_paged_track(std::uint32_t track_id,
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

ops::StateFieldSlice Glm5NextContextLayout::state_field(std::uint32_t field_idx) const {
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

ops::KpoolRawRecordWriteView Glm5NextReplayRecords::kpool_layer(std::uint32_t layer) const {
    return ops::KpoolRawRecordWriteView{
        .raw_keys  = kpool_raw_keys.slice(3, static_cast<std::int32_t>(layer), 1),
        .raw_gates = kpool_raw_gates.slice(3, static_cast<std::int32_t>(layer), 1),
        .offsets   = offsets,
    };
}

ops::KpoolRawRecordReadView Glm5NextReplayRecords::kpool_read_view() const {
    return ops::KpoolRawRecordReadView{
        .raw_keys       = kpool_raw_keys,
        .raw_gates      = kpool_raw_gates,
        .base_positions = base_positions,
        .valid_columns  = valid_columns,
    };
}

Glm5NextReplayRecordLayout plan_glm5next_replay_records(const TextConfig& cfg,
                                                        const Glm5NextContextLayout& ctx,
                                                        int max_width, int max_batch) {
    if (max_width < 1 || max_batch < 1) {
        throw std::invalid_argument("glm5next: replay max_width and max_batch must be positive");
    }

    Glm5NextReplayRecordLayout p{};
    LayoutBuilder a;

    if (ctx.local_kda_layers > 0U) {
        const ops::LinearAttentionGeometry geom{
            static_cast<std::int32_t>(cfg.kda.head_dim),
            static_cast<std::int32_t>(cfg.kda.head_dim),
            static_cast<std::int32_t>(ctx.local_kda_heads),
            static_cast<std::int32_t>(ctx.local_kda_heads),
        };
        p.kda = ops::plan_linear_replay_records(ops::LinearReplayRecordSpec{
            .kind            = ops::LinearReplayKind::Kda,
            .layers          = static_cast<std::int32_t>(ctx.local_kda_layers),
            .record_capacity = max_batch,
            .width           = max_width,
            .conv_channels   = static_cast<std::int32_t>(ctx.local_kda_conv_ch),
            .geometry        = geom,
            .normalize_qk    = true,
        });
        p.kda_storage = a.add(p.kda.total_bytes, 256, "KDA replay transitions");
    }

    const auto mla_n = static_cast<std::int32_t>(ctx.local_mla_layers);
    if (mla_n > 0) {
        const auto di = static_cast<std::int32_t>(cfg.mla.index_dim);
        p.kpool_raw_keys =
            a.add_tensor(DType::BF16, {di, max_width, max_batch, mla_n}, 256, "KPool raw keys");
        p.kpool_raw_gates =
            a.add_tensor(DType::BF16, {di, max_width, max_batch, mla_n}, 256, "KPool raw gates");
    }

    p.base_positions = a.add_tensor(DType::I32, {max_batch}, 256, "replay base_positions");
    p.valid_columns  = a.add_tensor(DType::I32, {max_batch}, 256, "replay valid_columns");
    p.token_ids      = a.add_tensor(DType::I32, {max_width, max_batch}, 256, "replay token_ids");
    p.offsets        = a.add_tensor(DType::I32, {max_batch}, 256, "replay offsets");
    p.total_bytes    = a.finish(256, "Glm5NextReplayRecordLayout");
    return p;
}

Glm5NextReplayRecords Glm5NextReplayRecordLayout::bind(MemorySpan storage, int width,
                                                       int batch) const {
    if (width < 1 || batch < 1 || width > token_ids.shape[0] || batch > token_ids.shape[1]) {
        throw std::invalid_argument("glm5next: replay dimensions exceed planned slot");
    }
    if (storage.data == nullptr || storage.bytes < total_bytes) {
        throw std::invalid_argument("glm5next: replay storage backing is too small");
    }
    if ((reinterpret_cast<std::uintptr_t>(storage.data) & 255U) != 0U) {
        throw std::invalid_argument("glm5next: replay storage backing must be 256-byte aligned");
    }

    Glm5NextReplayRecords r{};
    if (kda.total_bytes > 0U) {
        r.kda = ops::bind_linear_replay_records(kda_storage.bind(storage), kda.with_width(width));
    }
    auto bind_kpool_plane = [&](const TensorRegion& tr) {
        return Tensor(tr.region.bind(storage), tr.dtype, {tr.shape[0], width, batch, tr.shape[3]});
    };
    if (kpool_raw_keys.region.bytes > 0U) {
        r.kpool_raw_keys  = bind_kpool_plane(kpool_raw_keys);
        r.kpool_raw_gates = bind_kpool_plane(kpool_raw_gates);
    }
    r.base_positions = base_positions.bind(storage).slice(0, 0, batch);
    r.valid_columns  = valid_columns.bind(storage).slice(0, 0, batch);
    r.token_ids      = Tensor(token_ids.region.bind(storage), DType::I32, {width, batch});
    r.offsets        = offsets.bind(storage).slice(0, 0, batch);
    return r;
}

} // namespace ninfer::models::glm5next
