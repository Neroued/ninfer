#include "common/eplb_host.h"

#include "ninfer/core/log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <link.h>
#include <stdexcept>

namespace ninfer::models::common {
namespace {

// Read the linked executable's GNU build ID directly from the mapped program notes.
std::string build_fingerprint() {
    std::string id;
    dl_iterate_phdr(
        [](dl_phdr_info* info, std::size_t, void* data) {
            if (info->dlpi_name && *info->dlpi_name) return 0;
            auto& out = *static_cast<std::string*>(data);
            for (std::size_t i = 0; i < info->dlpi_phnum; ++i) {
                const auto& ph = info->dlpi_phdr[i];
                if (ph.p_type != PT_NOTE) continue;
                auto p = reinterpret_cast<const unsigned char*>(info->dlpi_addr + ph.p_vaddr);
                const auto* end = p + ph.p_memsz;
                while (static_cast<std::size_t>(end - p) >= sizeof(ElfW(Nhdr))) {
                    ElfW(Nhdr) note;
                    std::memcpy(&note, p, sizeof(note));
                    p += sizeof(note);
                    const auto align = [](std::size_t n) { return (n + 3) & ~std::size_t{3}; };
                    const auto size  = align(note.n_namesz) + align(note.n_descsz);
                    if (size > static_cast<std::size_t>(end - p)) break;
                    if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                        std::memcmp(p, "GNU", 4) == 0) {
                        constexpr char hex[] = "0123456789abcdef";
                        for (std::size_t j = 0; j < note.n_descsz; ++j) {
                            const auto b = p[4 + j];
                            out += hex[b >> 4];
                            out += hex[b & 15];
                        }
                        return 1;
                    }
                    p += size;
                }
            }
            return 1;
        },
        &id);
    if (id.empty()) id = __DATE__ " " __TIME__;
    return id;
}

} // namespace

bool EplbModelHost::resolve_enabled(const model::ModelLoadOptions& opt,
                                    const model::RankIdentity& rid, bool host_offload_active) {
    const bool requested = opt.eplb.mode == eplb::EplbMode::On;
    if (host_offload_active) {
        if (requested)
            throw std::invalid_argument(
                "EPLB cannot be enabled together with CPU MoE host offload (--expert-cache)");
        return false;
    }
    if (rid.ep.size <= 1U) {
        if (requested) log::info("eplb", "EPLB inactive with ep_size == 1");
        return false;
    }
    return requested || opt.eplb.mode == eplb::EplbMode::Auto;
}

ExpertBankDeviceView EplbLayerBinding::bind(EplbLoadPlan* plan, ParallelWeightLoader& loader,
                                            std::string_view gate_up, std::string_view down,
                                            ops::ActivationPolicy gate_up_policy,
                                            ops::ActivationPolicy down_policy,
                                            const ops::ExpertActivationCalibration& calibration,
                                            std::optional<std::uint32_t> top_k_override) {
    if (!plan) return loader.bind_expert_bank(gate_up, down);
    auto bank =
        loader.bind_expert_bank_for_eplb(gate_up, down, top_k_override.value_or(plan->top_k));
    host                            = &plan->host;
    layer_id                        = static_cast<std::uint32_t>(plan->layers.size());
    auto& reg                       = plan->layers.emplace_back();
    reg.layer_id                    = layer_id;
    reg.top_k_override              = top_k_override;
    reg.signature                   = bank.signature;
    reg.slot_payload                = bank.slot_payload;
    reg.bank_view                   = bank.bank;
    reg.logical_to_physical_dev     = bank.logical_to_physical_dev;
    reg.initial_logical_to_physical = std::move(bank.initial_logical_to_physical);
    reg.ffn_spec.gate_up_policy     = gate_up_policy;
    reg.ffn_spec.down_policy        = down_policy;
    reg.ffn_spec.activation         = plan->activation;
    reg.calibration                 = calibration;
    return bank.bank;
}

eplb::CalibCacheKey EplbModelHost::calibration_key(const DeviceProperties& props,
                                                   const model::RankIdentity& rank,
                                                   std::string_view backend,
                                                   const eplb::MoeLayerSignature& signature) {
    eplb::CalibCacheKey key;
    key.ep_size             = rank.ep.size;
    key.etp_size            = rank.etp.size;
    key.moe_backend_name    = backend;
    key.signature           = signature;
    key.gpu_sku_fingerprint = props.name + "|sm=" + std::to_string(props.compute_capability_major) +
                              std::to_string(props.compute_capability_minor) +
                              "|mp=" + std::to_string(props.multiprocessor_count) +
                              "|l2=" + std::to_string(props.l2_cache_bytes) +
                              "|clk=" + std::to_string(props.gpu_clock_khz) +
                              "|mclk=" + std::to_string(props.mem_clock_khz);
    key.kernel_build_fingerprint = build_fingerprint();
    return key;
}

std::uint32_t EplbModelHost::max_routed_tokens_per_call(
    std::span<const std::unique_ptr<comm::MoeBackend>> backends) {
    std::uint32_t cap = 0;
    for (const auto& backend : backends) {
        const auto limit = backend->max_routed_tokens_per_call();
        if (limit && (!cap || limit < cap)) cap = limit;
    }
    return cap;
}

void EplbModelHost::initialize(const model::ModelLoadOptions& opt,
                               const model::ExecutionTopology& topo, model::RankId rank,
                               DeviceContext& dev_ctx, comm::CollectiveGroup* ep_group,
                               std::string_view backend,
                               std::vector<eplb::EplbLayerRegistration> layers,
                               StartupMemoryPlanner* planner, std::uint32_t max_routed_tokens_per_call) {
    if (layers.empty()) return;
    const auto& rid = topo.rank(rank);
    const auto gid  = topo.role_group("ep", rank);
    if (!gid || !ep_group) throw std::invalid_argument("EPLB requires the model EP group");
    eplb::TransferChannelConfig transfer;
    transfer.ep_rank          = rid.ep.rank;
    transfer.ep_size          = rid.ep.size;
    transfer.device_id        = opt.device_id;
    transfer.max_rx_slots = std::max(4U, eplb::IncrementalPlanOptions{}.max_parallel_rounds + 1U);
    for (const auto& layer : layers)
        transfer.max_slot_bytes = std::max(transfer.max_slot_bytes, layer.signature.slot_bytes);
    // Bootstrap gathers by opaque ID, independently of the registered collective groups.
    transfer.transfer_group_id =
        topo.role_group("eplb_transfer", rank).value_or(*gid + 0x40000000U);
    transfer.endpoint_exchange = opt.endpoint_exchange;
    for (const auto member : topo.group(*gid).members) {
        const auto& peer = topo.rank(member);
        transfer.ep_peer_global_ranks.push_back(member);
        transfer.ep_peer_device_ids.push_back(static_cast<std::int32_t>(peer.device_id));
        transfer.ep_peer_localities.push_back(peer.locality);
        transfer.all_peers_same_node &= peer.locality.node_id == rid.locality.node_id;
    }
    const bool discrete = !dev_ctx.properties().memory_profile.shared_physical_memory;
    transfer.step_chunk_bytes =
        opt.eplb.step_chunk_bytes ? opt.eplb.step_chunk_bytes
                                  : (transfer.all_peers_same_node && discrete ? 16ULL : 2ULL) << 20;
    auto channel = eplb::make_expert_transfer_channel(transfer, dev_ctx);
    const std::size_t staging_bytes = channel->staging_device_bytes();
    if (planner)
        planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, staging_bytes);
    const auto key = calibration_key(dev_ctx.properties(), rid, backend, layers.front().signature);
    eplb::EplbRuntimeConfig cfg;
    cfg.max_routed_tokens_per_call = max_routed_tokens_per_call;
    cfg.config                   = opt.eplb;
    cfg.serving_role             = opt.serving_role;
    cfg.ep_rank                  = rid.ep.rank;
    cfg.ep_size                  = key.ep_size;
    cfg.etp_size                 = key.etp_size;
    cfg.ep_group_id              = *gid;
    cfg.device_id                = opt.device_id;
    cfg.moe_backend_name         = key.moe_backend_name;
    cfg.gpu_sku_fingerprint      = key.gpu_sku_fingerprint;
    cfg.kernel_build_fingerprint = key.kernel_build_fingerprint;
    cfg.has_cross_node_peers     = channel->has_cross_node_peers();
    cfg.endpoint_exchange        = opt.endpoint_exchange;
    runtime_ = std::make_unique<eplb::EplbRuntime>(std::move(cfg), ep_group, std::move(channel),
                                                   nullptr, &dev_ctx);
    for (auto& layer : layers) (void)runtime_->register_layer(std::move(layer));
    const auto exec   = dev_ctx.compute_view();
    const auto t_cal0 = std::chrono::steady_clock::now();
    runtime_->finalize_and_calibrate(&exec);
    const double calib_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cal0).count();
    if (!rid.ep.rank) {
        const auto st     = runtime_->stats();
        const auto& c0    = runtime_->curve(0);
        const auto extra  = opt.eplb.resolved_extra_slots(opt.serving_role);
        char sbuf[256];
        std::snprintf(
            sbuf, sizeof(sbuf),
            "eplb_startup layers=%u extra_slots=%u calib_ms=%.2f cache_hits=%llu cache_misses=%llu "
            "t1_us=%.2f n_split=%.1f beta_tail=%.3f slot_tax_us=%.1f staging_mib=%.2f",
            runtime_->layer_count(), extra, calib_ms,
            static_cast<unsigned long long>(st.calib_cache_hits),
            static_cast<unsigned long long>(st.calib_cache_misses), c0.t_hat[0], c0.n_split,
            c0.beta_tail, st.calibrated_slot_tax_us,
            static_cast<double>(staging_bytes) / (1024.0 * 1024.0));
        log::info("eplb", sbuf);
        if (!opt.eplb.enable_calibration &&
            (opt.eplb.calib_cache_dir.empty() || st.calib_cache_misses)) {
            log::warn(
                "eplb",
                "Calibration disabled. Layers without explicit cached curves will only observe routes");
        }
    }
}

void EplbModelHost::on_step_begin(model::StepId id, const model::CollectiveEnvelope& envelope,
                                  const ExecutionView& compute) {
    if (warming_up_) return;
    auto tokens = envelope.global_active_tokens;
    if (!tokens) {
        for (const auto& cmd : envelope.replica_commands) {
            if (cmd.mode == model::StepMode::ZeroSource) continue;
            for (const auto& row : cmd.work) {
                tokens += (row.kind == model::SequenceWorkKind::SpecVerify)
                              ? (row.token_count + row.draft_budget)
                              : row.token_count;
            }
        }
    }
    runtime_->on_step_begin(id, tokens, envelope.eplb_directives, &compute);
}

bool EplbModelHost::on_step_end(model::StepId id, const ExecutionView& compute,
                                eplb::EplbAckState* ack) {
    if (warming_up_) return false;
    bool pending = false;
    auto result  = runtime_->on_step_end(id, &compute, ack ? &pending : nullptr);
    if (ack) *ack = std::move(result);
    return pending;
}

void EplbModelHost::reset_after_warmup(const ExecutionView& compute) {
    if (runtime_) runtime_->reset_observations_after_warmup(&compute);
    warming_up_ = false;
}

} // namespace ninfer::models::common
