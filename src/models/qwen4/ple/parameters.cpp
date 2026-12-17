#include "qwen4/ple/parameters.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/core/nf4.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4::ple {
namespace {

inline std::size_t align256(std::size_t x) noexcept { return ((x + 255U) / 256U) * 256U; }

model::StageLayerRange resolve_stage_range(const model::ExecutionTopology& topo,
                                           std::uint32_t pp_rank, std::uint32_t num_layers) {
    if (pp_rank < topo.config.stage_layers.size()) { return topo.config.stage_layers[pp_rank]; }
    const std::uint32_t pp  = std::max<std::uint32_t>(1U, topo.config.pp_size);
    const std::uint32_t q   = num_layers / pp;
    const std::uint32_t rem = num_layers % pp;
    const std::uint32_t beg = pp_rank * q + std::min(pp_rank, rem);
    const std::uint32_t cnt = q + (pp_rank < rem ? 1U : 0U);
    return model::StageLayerRange{beg, beg + cnt};
}

bool rank_owns_ple(const TextConfig& text_cfg, const model::ExecutionTopology& topo,
                   model::RankId rank) {
    if (!text_cfg.ple.has_value()) { return false; }
    const auto& rid = topo.rank(rank);
    const auto rng  = resolve_stage_range(topo, rid.pp.rank, text_cfg.num_hidden_layers);
    return rng.contains(text_cfg.ple->layer);
}

bool is_supported_ple_format(QType fmt, QuantLayout lay, std::uint32_t width) noexcept {
    if (fmt == QType::NF4_G16_E4M3FN) {
        return lay == QuantLayout::RowPagedG16_4K && width > 0U && (width % 16U) == 0U;
    }
    if (fmt == QType::Q8_G32_FP16) {
        return (lay == QuantLayout::RowPagedG32_4K || lay == QuantLayout::RowSplit) &&
               width > 0U && (width % 32U) == 0U;
    }
    if (fmt == QType::BF16) {
        return lay == QuantLayout::Contiguous && width > 0U && (width % 8U) == 0U;
    }
    return false;
}

std::size_t upload_slot_bytes(const LookupParameters& params,
                              std::uint32_t max_step_tokens) noexcept {
    const std::size_t per_slot =
        align256(static_cast<std::size_t>(std::max<std::uint32_t>(1U, max_step_tokens)) *
                 params.embedding_bytes());
    return per_slot;
}

std::size_t host_aux_bytes(const LookupParameters& params, std::uint32_t max_step_tokens) noexcept {
    const std::size_t pinned_slots = kUploadSlotCount * upload_slot_bytes(params, max_step_tokens);
    // Handoff token staging + decoder scratch + shard metadata overhead (~4 MiB cushion).
    const std::size_t handoff =
        align256(static_cast<std::size_t>(std::max<std::uint32_t>(1U, max_step_tokens)) *
                 sizeof(std::int32_t) * 4U);
    return pinned_slots + handoff + (std::size_t{4} << 20);
}

std::size_t disk_aux_bytes(const LookupParameters& params, std::uint32_t max_step_tokens,
                           std::size_t disk_cache_bytes) noexcept {
    // 4K-aligned DirectReadQueue bounce buffers (io_depth * 64 KiB max) + raw page cache + pinned upload.
    const std::size_t io_ring = static_cast<std::size_t>(kDefaultDiskIoDepth) * (std::size_t{64} << 10);
    return host_aux_bytes(params, max_step_tokens) + disk_cache_bytes + io_ring;
}

} // namespace

ops::NgramHashParameters HashControls::to_ops() const noexcept {
    ops::NgramHashParameters out{};
    for (std::size_t i = 0; i < 3U; ++i) {
        out.multipliers[i] = static_cast<std::uint64_t>(multipliers[i]);
    }
    for (std::size_t i = 0; i < kHeads; ++i) {
        out.vocab_sizes[i] = static_cast<std::uint32_t>(vocab_sizes[i]);
        out.offsets[i]     = static_cast<std::uint32_t>(offsets[i]);
    }
    return out;
}

std::size_t LookupParameters::shard_index(std::uint32_t global_row) const {
    if (global_row >= total_rows) {
        throw std::out_of_range("ple::LookupParameters: global row exceeds table");
    }
    const auto it = std::upper_bound(
        shards.begin(), shards.end(), global_row,
        [](std::uint32_t row, const TableShardMeta& shard) { return row < shard.row_end; });
    return static_cast<std::size_t>(it - shards.begin());
}

std::size_t LookupParameters::total_table_bytes() const noexcept {
    return range_table_bytes(0U, static_cast<std::uint32_t>(shards.size()));
}

std::size_t LookupParameters::range_table_bytes(std::uint32_t shard_begin,
                                                std::uint32_t shard_end) const noexcept {
    std::size_t sum = 0;
    const std::uint32_t hi = std::min<std::uint32_t>(shard_end, static_cast<std::uint32_t>(shards.size()));
    for (std::uint32_t s = shard_begin; s < hi; ++s) {
        sum += static_cast<std::size_t>(shards[s].geometry.bytes);
    }
    return sum;
}

std::size_t LookupParameters::aligned_range_table_bytes(std::uint32_t shard_begin,
                                                        std::uint32_t shard_end) const noexcept {
    const std::uint32_t hi =
        std::min<std::uint32_t>(shard_end, static_cast<std::uint32_t>(shards.size()));
    std::size_t cursor    = 0;
    std::size_t max_align = 256U;
    for (std::uint32_t s = shard_begin; s < hi; ++s) {
        const auto& g          = shards[s].geometry;
        const std::size_t aln  = std::max<std::size_t>(1U, static_cast<std::size_t>(g.alignment));
        cursor                 = ((cursor + aln - 1U) / aln) * aln + static_cast<std::size_t>(g.bytes);
        max_align              = std::max(max_align, aln);
    }
    if (cursor > 0U && max_align > 256U) { cursor += max_align - 1U; }
    return cursor;
}

void validate_ngram_override_artifact(const artifact::Reader& base_reader,
                                      const artifact::Reader& override_reader,
                                      const TextConfig& text_cfg,
                                      std::span<const std::byte> base_controls) {
    using namespace artifact;
    if (!text_cfg.ple.has_value()) {
        throw ArtifactError("ple: base model has no PLE tables to override");
    }
    const auto& ple_cfg = *text_cfg.ple;
    const auto& base_dir = base_reader.directory();
    const auto& ovr_dir  = override_reader.directory();

    const auto ovr_it = ovr_dir.components.find("text");
    if (ovr_it == ovr_dir.components.end()) {
        throw ArtifactError("n-gram table override artifact is missing 'text' component");
    }
    const auto& ovr_comp = ovr_it->second;
    const auto ovr_cfg   = ovr_comp.config;

    const auto archs = ovr_cfg.at("architectures");
    if (!archs.is_array() || archs.size() != 1U ||
        require_id(archs.at(0), "override architectures[0]") != "NInferTableOverride") {
        throw ArtifactError(
            "n-gram table override artifact must declare architectures=[\"NInferTableOverride\"]");
    }
    if (require_id(ovr_cfg.at("model_type"), "override model_type") != "ninfer_table_override") {
        throw ArtifactError(
            "n-gram table override artifact must declare model_type=\"ninfer_table_override\"");
    }
    if (require_id(ovr_cfg.at("override_kind"), "override_kind") != "ngram_table") {
        throw ArtifactError(
            "n-gram table override artifact must declare override_kind=\"ngram_table\"");
    }

    const auto base_cfg    = base_dir.component("text").config;
    const auto base_arch   = require_id(base_cfg.at("architectures").at(0), "base architecture");
    const auto base_type   = require_id(base_cfg.at("model_type"), "base model_type");
    const auto target_arch = require_id(ovr_cfg.at("target_architecture"), "target_architecture");
    const auto target_type = require_id(ovr_cfg.at("target_model_type"), "target_model_type");
    if (target_arch != base_arch || target_type != base_type) {
        throw ArtifactError("n-gram table override target (" + target_arch + "/" + target_type +
                            ") does not match base model (" + base_arch + "/" + base_type + ")");
    }

    const auto layer_ids = ovr_cfg.at("ple_layer_ids");
    if (!layer_ids.is_array() || layer_ids.size() != 1U ||
        require_u64(layer_ids.at(0), "override ple_layer_ids[0]", false) != ple_cfg.layer) {
        throw ArtifactError("n-gram table override ple_layer_ids does not match base model");
    }
    if (require_u64(ovr_cfg.at("ple_embed_dim"), "override ple_embed_dim", true) !=
            ple_cfg.embedding ||
        require_u64(ovr_cfg.at("ngram_size"), "override ngram_size", true) != ple_cfg.ngram_size ||
        require_u64(ovr_cfg.at("heads_per_ngram"), "override heads_per_ngram", true) !=
            ple_cfg.heads_per_ngram ||
        require_u64(ovr_cfg.at("split_ngram_parts"), "override split_ngram_parts", true) !=
            ple_cfg.shards) {
        throw ArtifactError("n-gram table override PLE geometry does not match base model");
    }

    const auto shard_shape = ovr_cfg.at("ple_shard_shape");
    if (!shard_shape.is_array() || shard_shape.size() != 2U ||
        require_u64(shard_shape.at(0), "override ple_shard_shape[0]", true) !=
            ple_cfg.rows_per_shard ||
        require_u64(shard_shape.at(1), "override ple_shard_shape[1]", true) != ple_cfg.row_width) {
        throw ArtifactError("n-gram table override ple_shard_shape does not match base model");
    }

    const std::string table_key = "text/layers/" + std::to_string(ple_cfg.layer) + "/ple/table";
    if (ovr_dir.bindings.size() != 1U || !ovr_dir.bindings.contains(table_key)) {
        throw ArtifactError("n-gram table override must bind only " + table_key);
    }

    const auto ctrl_it = ovr_comp.resources.find("ple_hash_controls");
    if (ctrl_it == ovr_comp.resources.end()) {
        throw ArtifactError("n-gram table override is missing resource ple_hash_controls");
    }
    const auto ovr_controls = override_reader.read_object(ctrl_it->second);
    if (ovr_controls.size() != base_controls.size() ||
        std::memcmp(ovr_controls.data(), base_controls.data(), base_controls.size()) != 0) {
        throw ArtifactError("n-gram table override ple_hash_controls differs from base model");
    }
}

LookupParameters load_lookup_parameters(const artifact::Reader& reader, const TextConfig& text_cfg,
                                        std::span<const std::byte> controls) {
    using namespace artifact;
    if (!text_cfg.ple.has_value()) {
        throw ArtifactError("ple::load_lookup_parameters: model has no PLE config");
    }
    const auto& ple_cfg = *text_cfg.ple;
    if (ple_cfg.ngram_size != 3U || ple_cfg.heads_per_ngram != kHeads / 2U) {
        throw ArtifactError("ple: requires 3-gram with 8 heads per n-gram (16 heads total)");
    }

    const std::string table_key =
        "text/layers/" + std::to_string(ple_cfg.layer) + "/ple/table";
    const auto bit = reader.directory().bindings.find(table_key);
    if (bit == reader.directory().bindings.end()) {
        throw ArtifactError("ple: missing binding " + table_key);
    }
    const Binding& table = bit->second;
    if (table.parts.empty()) { throw ArtifactError("ple: table binding has no shards"); }
    if (table.parts.size() != ple_cfg.shards) {
        throw ArtifactError("ple: table binding shard count (" +
                            std::to_string(table.parts.size()) +
                            ") does not match config split_ngram_parts (" +
                            std::to_string(ple_cfg.shards) + ")");
    }

    LookupParameters out{};
    out.shards.reserve(table.parts.size());

    std::uint64_t row_cursor = 0;
    for (const auto& part : table.parts) {
        const auto& g = reader.geometry(part.object);
        if (g.shape.size() != 2U || part.begin != 0U || part.end != g.elements) {
            throw ArtifactError("ple: shards must be complete 2D tensor objects");
        }
        const auto width = static_cast<std::uint32_t>(g.shape[1]);
        if (out.shards.empty()) {
            out.format    = g.format;
            out.layout    = g.layout;
            out.row_width = width;
            if (!is_supported_ple_format(out.format, out.layout, out.row_width)) {
                throw ArtifactError("ple: unsupported PLE table format/layout/width");
            }
        } else if (g.format != out.format || g.layout != out.layout || width != out.row_width) {
            throw ArtifactError("ple: inconsistent shard format/layout/width across PLE table");
        }
        if (width != ple_cfg.row_width) {
            throw ArtifactError("ple: shard width does not match config ple_shard_shape[1]");
        }
        if (ple_cfg.rows_per_shard > 0U && g.shape[0] != ple_cfg.rows_per_shard) {
            throw ArtifactError("ple: shard row count does not match config ple_shard_shape[0]");
        }

        const auto next_cursor = checked_add(row_cursor, g.shape[0], "ple total rows");
        if (next_cursor > std::numeric_limits<std::uint32_t>::max()) {
            throw ArtifactError("ple: total table rows exceed uint32");
        }

        float divisor = 1.0F;
        if (g.format == QType::NF4_G16_E4M3FN) {
            std::array<std::byte, 4> word{};
            const auto off = checked_add(reader.directory().tensor(part.object).offset,
                                         g.matrix_scale_offset, "ple divisor offset");
            reader.read_into(off, word);
            divisor = std::bit_cast<float>(read_u32_le(word.data()));
            if (!(divisor > 0.0F) || !std::isfinite(divisor)) {
                throw ArtifactError("ple: NF4 shard divisor must be positive and finite");
            }
        }

        out.shards.push_back(TableShardMeta{
            .object    = part.object,
            .geometry  = g,
            .row_begin = static_cast<std::uint32_t>(row_cursor),
            .rows      = static_cast<std::uint32_t>(g.shape[0]),
            .row_end   = static_cast<std::uint32_t>(next_cursor),
            .divisor   = divisor,
        });
        row_cursor = next_cursor;
    }

    out.total_rows = static_cast<std::uint32_t>(row_cursor);
    if (checked_mul(row_cursor, out.row_width, "ple total elements") != table.elements) {
        throw ArtifactError("ple: shard elements do not match table binding extent");
    }

    if (controls.size() != 280U) {
        throw ArtifactError("ple: ple_hash_controls resource must be exactly 280 bytes");
    }
    auto read_i64 = [&](std::size_t idx) -> std::int64_t {
        return std::bit_cast<std::int64_t>(read_u64_le(controls.data() + idx * 8U));
    };
    for (std::size_t i = 0; i < 3U; ++i) { out.hash.multipliers[i] = read_i64(i); }
    for (std::size_t i = 0; i < kHeads; ++i) {
        out.hash.vocab_sizes[i] = read_i64(3U + i);
        out.hash.offsets[i]     = read_i64(19U + i);
        if (out.hash.vocab_sizes[i] <= 0 || out.hash.offsets[i] < 0 ||
            static_cast<std::uint64_t>(out.hash.offsets[i]) > out.total_rows ||
            static_cast<std::uint64_t>(out.hash.vocab_sizes[i]) >
                static_cast<std::uint64_t>(out.total_rows) -
                    static_cast<std::uint64_t>(out.hash.offsets[i])) {
            throw ArtifactError("ple: hash head offset/vocab exceeds table rows");
        }
    }
    return out;
}

PleDeviceShardAssignment compute_device_shard_assignment(const TextConfig& text_cfg,
                                                         const model::ExecutionTopology& topo,
                                                         model::RankId rank,
                                                         std::uint32_t total_shards) {
    PleDeviceShardAssignment out{};
    if (!rank_owns_ple(text_cfg, topo, rank)) { return out; }
    out.owns_ple_layer = true;

    const auto& self = topo.rank(rank);
    // Under ADP > 1, each ADP lane runs an independent batch -> shard Device PLE across attn_tp only.
    // Under ADP == 1, all ranks in the same (dp, pp) stage see identical tokens at ple_layer ->
    // shard Device PLE across the entire stage (tp * pcp) to minimize per-GPU HBM footprint!
    for (const auto& peer : topo.ranks) {
        if (peer.dp.rank != self.dp.rank || peer.pp.rank != self.pp.rank) { continue; }
        if (topo.config.adp_size > 1U &&
            (peer.pcp.rank != self.pcp.rank || peer.adp.rank != self.adp.rank)) {
            continue;
        }
        if (peer.rank == self.rank) {
            out.group_rank = static_cast<std::uint32_t>(out.group_members.size());
        }
        out.group_members.push_back(peer.rank);
    }
    out.group_size = std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(out.group_members.size()));

    const std::uint32_t base = total_shards / out.group_size;
    const std::uint32_t rem  = total_shards % out.group_size;
    out.shard_begin          = out.group_rank * base + std::min(out.group_rank, rem);
    out.shard_end            = out.shard_begin + base + (out.group_rank < rem ? 1U : 0U);
    return out;
}

PleNodeSharingInfo compute_node_sharing_info(const TextConfig& text_cfg,
                                             const model::ExecutionTopology& topo,
                                             model::RankId rank) {
    PleNodeSharingInfo out{};
    if (!rank_owns_ple(text_cfg, topo, rank)) { return out; }
    out.owns_ple_layer = true;

    const auto& self = topo.rank(rank);
    bool first       = true;
    for (const auto& peer : topo.ranks) {
        if (peer.locality.node_id != self.locality.node_id) { continue; }
        if (!rank_owns_ple(text_cfg, topo, peer.rank)) { continue; }
        if (first) {
            out.loader_global_rank = peer.rank;
            first                  = false;
        }
        if (peer.rank == self.rank) {
            out.local_ple_rank_index = out.node_ple_ranks;
            out.is_node_ple_loader   = (peer.rank == out.loader_global_rank);
        }
        ++out.node_ple_ranks;
    }
    return out;
}

PlePlacementDecision resolve_ple_placement(const LookupParameters& params,
                                           const PleDeviceShardAssignment& device_shards,
                                           const PleNodeSharingInfo& node_sharing,
                                           const PlePlacementBudgetInput& budget) {
    const std::size_t dev_shards_bytes =
        params.aligned_range_table_bytes(device_shards.shard_begin, device_shards.shard_end);
    const std::size_t dev_lut_bytes =
        (params.format == QType::NF4_G16_E4M3FN)
            ? align256(static_cast<std::size_t>(device_shards.local_shard_count()) *
                       sizeof(Nf4Bf16Lut))
            : 0U;
    const std::size_t dev_total_bytes = dev_shards_bytes + dev_lut_bytes;

    const std::size_t staging_dev_bytes =
        (kUploadSlotCount + 1U) * upload_slot_bytes(params, budget.max_step_tokens);
    const std::size_t host_table_bytes =
        params.total_table_bytes() +
        ((params.format == QType::NF4_G16_E4M3FN)
             ? (params.shards.size() * sizeof(Nf4Bf16Lut))
             : 0U);
    const std::size_t per_rank_host_aux = host_aux_bytes(params, budget.max_step_tokens);
    const std::size_t per_rank_disk_aux =
        disk_aux_bytes(params, budget.max_step_tokens, budget.disk_cache_bytes);

    auto make_device = [&]() {
        return PlePlacementDecision{
            .placement               = ResolvedPlacement::Device,
            .device_weight_bytes     = dev_total_bytes,
            .device_staging_bytes    = 0U,
            .node_shared_host_bytes  = 0U,
            .per_rank_host_aux_bytes = 0U,
        };
    };
    auto make_host = [&]() {
        return PlePlacementDecision{
            .placement               = ResolvedPlacement::Host,
            .device_weight_bytes     = 0U,
            .device_staging_bytes    = staging_dev_bytes,
            .node_shared_host_bytes  = host_table_bytes,
            .per_rank_host_aux_bytes = per_rank_host_aux,
        };
    };
    auto make_disk = [&]() {
        return PlePlacementDecision{
            .placement               = ResolvedPlacement::Disk,
            .device_weight_bytes     = 0U,
            .device_staging_bytes    = staging_dev_bytes,
            .node_shared_host_bytes  = 0U,
            .per_rank_host_aux_bytes = per_rank_disk_aux,
        };
    };

    const bool device_fits = !budget.offload_moe_experts &&
                             (dev_total_bytes <= budget.device_available_for_ple);
    const std::uint32_t n_ple_node = std::max<std::uint32_t>(1U, node_sharing.node_ple_ranks);
    const std::size_t total_node_host_needed =
        host_table_bytes + static_cast<std::size_t>(n_ple_node) * per_rank_host_aux;
    const bool host_fits = !budget.shared_physical_memory &&
                           (total_node_host_needed <= budget.node_host_available_bytes) &&
                           (per_rank_host_aux <= budget.per_rank_host_staging_budget) &&
                           (staging_dev_bytes <= budget.device_available_for_ple);

    switch (budget.requested) {
    case model::NgramPlacement::Host:
        if (budget.shared_physical_memory) {
            throw std::invalid_argument(
                "Qwen4: --ngram-placement host is unsupported on unified memory (UMA) devices; "
                "use --ngram-placement device, disk, or auto");
        }
        if (total_node_host_needed > budget.node_host_available_bytes) {
            throw std::invalid_argument(
                "Qwen4: --ngram-placement host requires " +
                std::to_string(total_node_host_needed >> 20) +
                " MiB node Host RAM (1x shared table + per-rank staging), exceeding available " +
                std::to_string(budget.node_host_available_bytes >> 20) + " MiB");
        }
        return make_host();

    case model::NgramPlacement::Device:
        if (dev_total_bytes > budget.device_available_for_ple) {
            throw std::invalid_argument(
                "Qwen4: --ngram-placement device requires " +
                std::to_string(dev_total_bytes >> 20) +
                " MiB Device VRAM for local PLE shards, exceeding available headroom " +
                std::to_string(budget.device_available_for_ple >> 20) + " MiB");
        }
        return make_device();

    case model::NgramPlacement::Disk:
        return make_disk();

    case model::NgramPlacement::Auto:
        if (device_fits) { return make_device(); }
        if (host_fits) { return make_host(); }
        return make_disk();
    }
    return make_disk();
}

ResolvedPlacement sync_ple_placement_across_stage(
    const model::ModelLoadOptions::EndpointExchangeFn& exchange,
    const model::ExecutionTopology& topo, model::RankId rank, const TextConfig& text_cfg,
    ResolvedPlacement local_choice) {
    if (topo.world_size() <= 1U || !exchange) { return local_choice; }
    // Exchange across all world ranks with a fixed domain tag (0x504C4530 = "PLE0") so every
    // rank participates cleanly in startup rendezvous without hanging non-PLE PP stages.
    const std::uint8_t val =
        rank_owns_ple(text_cfg, topo, rank) ? static_cast<std::uint8_t>(local_choice) : 0U;
    std::array<std::byte, 1> payload{static_cast<std::byte>(val)};
    const auto peers = exchange(0x504C4530U, topo.world_size(), rank, payload, 30'000);
    std::uint8_t agreed = val;
    for (const auto& p : peers) {
        if (!p.empty()) {
            const auto v = static_cast<std::uint8_t>(p[0]);
            if (v > agreed) { agreed = v; }
        }
    }
    if (agreed == 0U) { return local_choice; }
    return static_cast<ResolvedPlacement>(agreed);
}

} // namespace ninfer::models::qwen4::ple
