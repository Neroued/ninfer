#include "ninfer/distributed/execution_driver.h"

#include "ninfer/core/log.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/distributed/media_transfer.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/eplb/lockstep.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/net/mux.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <unistd.h>

namespace ninfer::distributed {

obs::RankInventory describe_rank(obs::RankInventory out, const model::RankIdentity& rank,
                                 const model::ModelRuntimeDescriptor& desc,
                                 std::string_view comm_backend, double model_load_ms,
                                 const model::ModelWarmupReport& warmup) {
    char hostname[256]{};
    if (::gethostname(hostname, sizeof(hostname)) == 0) out.hostname = hostname;
    out.rank       = rank.rank;
    out.local_rank = rank.local_rank;
    out.node_id    = rank.locality.node_id;
    if (!desc.device_name.empty()) out.device_name = desc.device_name;
    if (!desc.compute_capability.empty()) out.compute_capability = desc.compute_capability;
    out.unified_memory = desc.shared_physical_memory;
    out.comm_backend   = comm_backend;
    out.coords        = {rank.dp.rank,    rank.pp.rank, rank.pcp.rank, rank.tp.rank,  rank.dcp.rank,
                         rank.kv_cp.rank, rank.sp.rank, rank.ep.rank,  rank.etp.rank, rank.vocab_tp.rank};
    out.model_load_ms = model_load_ms;
    out.warmup_total_ms        = warmup.total_ms;
    out.warmup_graphs_captured = warmup.graphs_captured;
    auto& mem                  = out.memory;
    const auto& mrep           = desc.memory_report;
    if (mrep.physical_device_total) mem.device_total_bytes = mrep.physical_device_total;
    mem.device_ceiling_bytes      = mrep.device_ceiling_bytes;
    mem.device_weights_bytes      = mrep.zone1_weights_device;
    mem.device_expert_cache_bytes = mrep.zone1_expert_cache_device;
    mem.device_workspace_bytes    = mrep.zone2_workspace_device;
    mem.device_aux_bytes          = mrep.zone2_aux_and_meta_device + mrep.zone2_backend_staging_dev;
    mem.device_vision_pool_bytes  = mrep.zone2_vision_output_device;
    mem.device_comm_retained_bytes = mrep.comm_and_retained_device;
    mem.device_arena_bytes         = mrep.zone3_device_bytes;
    mem.device_warmup_growth_bytes = mrep.warmup_driver_growth_dev;
    mem.device_free_post_boot_bytes =
        mrep.post_warmup_reconciled ? mrep.final_device_available : mrep.initial_device_available;
    mem.host_total_bytes  = mrep.physical_host_total;
    mem.host_arena_bytes  = mrep.zone3_host_bytes;
    mem.host_pinned_bytes = mrep.tracked_host_total();
    mem.host_free_post_boot_bytes =
        mrep.post_warmup_reconciled ? mrep.final_host_available : mrep.initial_host_available;
    return out;
}

std::vector<obs::RankInventory> exchange_rank_inventory(BootstrapClient& client,
                                                        std::uint32_t world_size,
                                                        const obs::RankInventory& local,
                                                        int timeout_ms) {
    const auto blobs =
        client.exchange_group_endpoints(kObsRankInventoryGroupId, world_size, local.rank,
                                        obs::encode_rank_inventory(local), timeout_ms);
    if (local.rank != 0) return {};
    if (blobs.size() != world_size) throw std::runtime_error("incomplete startup rank inventory");
    std::vector<obs::RankInventory> ranks;
    ranks.reserve(world_size);
    for (const auto& blob : blobs) {
        auto peer = obs::decode_rank_inventory(blob);
        if (peer.rank != ranks.size())
            throw std::runtime_error("unexpected rank in startup inventory");
        ranks.push_back(std::move(peer));
    }
    return ranks;
}

namespace {

void append_u8(std::vector<std::byte>& buf, std::uint8_t v) {
    buf.push_back(static_cast<std::byte>(v));
}

void append_u32(std::vector<std::byte>& buf, std::uint32_t v) {
    const std::size_t off = buf.size();
    buf.resize(off + 4U);
    std::memcpy(buf.data() + off, &v, 4U);
}

void append_u64(std::vector<std::byte>& buf, std::uint64_t v) {
    const std::size_t off = buf.size();
    buf.resize(off + 8U);
    std::memcpy(buf.data() + off, &v, 8U);
}

void append_optional_size(std::vector<std::byte>& buf, std::optional<std::size_t> bytes) {
    append_u8(buf, bytes.has_value() ? 1U : 0U);
    append_u64(buf, bytes.value_or(0U));
}

void append_f64(std::vector<std::byte>& buf, double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(buf, bits);
}

void append_str(std::vector<std::byte>& buf, std::string_view s) {
    append_u32(buf, static_cast<std::uint32_t>(s.size()));
    const auto* p = reinterpret_cast<const std::byte*>(s.data());
    buf.insert(buf.end(), p, p + s.size());
}

std::uint8_t read_u8(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 1U > b.size()) throw std::runtime_error("execution_driver truncated u8");
    return static_cast<std::uint8_t>(b[pos++]);
}

std::uint32_t read_u32(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 4U > b.size()) { throw std::runtime_error("distributed control frame truncated (u32)"); }
    std::uint32_t v = 0;
    std::memcpy(&v, b.data() + pos, 4U);
    pos += 4U;
    return v;
}

void read_mask_slice(std::span<const std::byte> bytes, std::size_t& pos, std::uint32_t origin,
                     std::uint32_t& word_begin, std::vector<std::uint32_t>& words) {
    const auto count = read_u32(bytes, pos);
    if (count == 0) return;
    if (count > (bytes.size() - pos) / sizeof(std::uint32_t)) {
        throw std::runtime_error("distributed control frame truncated (bitmap)");
    }
    word_begin = origin;
    words.resize(count);
    std::memcpy(words.data(), bytes.data() + pos, count * sizeof(std::uint32_t));
    pos += count * sizeof(std::uint32_t);
}

std::uint64_t read_u64(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 8U > b.size()) { throw std::runtime_error("distributed control frame truncated (u64)"); }
    std::uint64_t v = 0;
    std::memcpy(&v, b.data() + pos, 8U);
    pos += 8U;
    return v;
}

std::optional<std::size_t> read_optional_size(std::span<const std::byte> b, std::size_t& pos) {
    const auto present = read_u8(b, pos);
    if (present > 1U) throw std::runtime_error("invalid optional memory size flag");
    const auto value = static_cast<std::size_t>(read_u64(b, pos));
    return present ? std::optional{value} : std::nullopt;
}

double read_f64(std::span<const std::byte> b, std::size_t& pos) {
    const std::uint64_t bits = read_u64(b, pos);
    double v                 = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

std::string read_str(std::span<const std::byte> b, std::size_t& pos) {
    const std::uint32_t n = read_u32(b, pos);
    if (n > b.size() - pos) { throw std::runtime_error("distributed control frame truncated (str)"); }
    std::string s(reinterpret_cast<const char*>(b.data() + pos), n);
    pos += n;
    return s;
}

void append_blob(std::vector<std::byte>& buf, std::span<const std::byte> blob) {
    append_u32(buf, static_cast<std::uint32_t>(blob.size()));
    buf.insert(buf.end(), blob.begin(), blob.end());
}

std::vector<std::byte> read_blob(std::span<const std::byte> b, std::size_t& pos) {
    const std::uint32_t n = read_u32(b, pos);
    if (n > b.size() - pos) { throw std::runtime_error("distributed control frame truncated (blob)"); }
    std::vector<std::byte> out(b.begin() + static_cast<std::ptrdiff_t>(pos),
                               b.begin() + static_cast<std::ptrdiff_t>(pos + n));
    pos += n;
    return out;
}

void append_str_vec(std::vector<std::byte>& buf, const std::vector<std::string>& v) {
    append_u32(buf, static_cast<std::uint32_t>(v.size()));
    for (const auto& s : v) { append_str(buf, s); }
}

std::vector<std::string> read_str_vec(std::span<const std::byte> b, std::size_t& pos) {
    const std::uint32_t n = read_u32(b, pos);
    std::vector<std::string> v;
    v.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) { v.push_back(read_str(b, pos)); }
    return v;
}

std::uint64_t now_steady_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::string shell_quote(std::string_view s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

std::string default_worker_binary() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const auto sibling = self.parent_path() / "ninfer-worker";
        if (std::filesystem::exists(sibling, ec)) { return sibling.string(); }
    }
    return "ninfer-worker";
}

std::string join_u32_csv(std::span<const std::uint32_t> vals) {
    std::ostringstream oss;
    for (std::size_t i = 0; i < vals.size(); ++i) {
        if (i > 0U) { oss << ','; }
        oss << vals[i];
    }
    return oss.str();
}

struct StepReplicaKey {
    model::StepId step_id    = 0;
    std::uint32_t replica_id = 0;
    bool operator==(const StepReplicaKey&) const noexcept = default;
};

struct StepReplicaKeyHash {
    std::size_t operator()(const StepReplicaKey& k) const noexcept {
        return std::hash<std::uint64_t>{}(k.step_id) ^
               (std::hash<std::uint32_t>{}(k.replica_id) << 1U);
    }
};

} // namespace

constexpr std::uint32_t kWorkerSpecMagic = 0x4E495753U; // "NIWS"

std::vector<std::byte> encode_worker_runtime_spec(const WorkerRuntimeSpec& spec) {
    const auto& o = spec.model_options;
    const auto& q = o.parallel;
    std::vector<std::byte> buf;
    buf.reserve(512U);
    append_u32(buf, kWorkerSpecMagic);
    append_str(buf, spec.log_level);
    append_u32(buf, spec.media_port);
    append_str(buf, o.artifact_path);
    append_str(buf, o.ngram_artifact_path);
    append_str(buf, o.model_id);
    append_u8(buf, static_cast<std::uint8_t>(o.kv_quant));
    append_u8(buf, o.index_cache_quant.has_value() ? 1U : 0U);
    append_u8(buf, o.index_cache_quant.has_value()
                       ? static_cast<std::uint8_t>(*o.index_cache_quant)
                       : 0U);
    append_u8(buf, static_cast<std::uint8_t>(o.linear_state_dtype));
    append_u32(buf, o.max_context_tokens);
    append_u32(buf, o.max_batch_size);
    append_u32(buf, o.max_prefill_tokens);
    append_u8(buf, static_cast<std::uint8_t>(o.speculative));
    append_u32(buf, o.draft_tokens);
    append_u8(buf, static_cast<std::uint8_t>(o.proposal_head));
    append_u8(buf, static_cast<std::uint8_t>(o.ngram_placement));
    append_u8(buf, o.enable_vision ? 1U : 0U);
    append_u8(buf, o.enable_graph ? 1U : 0U);
    append_u8(buf, o.enable_warmup ? 1U : 0U);
    append_u8(buf, o.enable_prefix_cache ? 1U : 0U);
    append_u8(buf, o.enable_decode_overlap ? 1U : 0U);
    append_optional_size(buf, o.memory.device_headroom);
    append_u64(buf, static_cast<std::uint64_t>(o.memory.device_memory_budget));
    append_u64(buf, static_cast<std::uint64_t>(o.memory.kv_cache_budget));
    append_u32(buf, o.memory.min_kv_tokens);
    append_u8(buf, o.memory.host_cache_auto ? 1U : 0U);
    append_u64(buf, static_cast<std::uint64_t>(o.memory.host_cache_budget));
    append_optional_size(buf, o.memory.host_headroom);
    append_u8(buf, o.memory.expert_cache_auto ? 1U : 0U);
    append_u64(buf, static_cast<std::uint64_t>(o.memory.expert_cache_budget));
    append_u64(buf, static_cast<std::uint64_t>(o.memory.vision_memory_budget));
    append_optional_size(buf, o.memory.media_cache_bytes);
    append_str(buf, o.comm_backend);
    append_str(buf, o.moe_backend);
    append_str(buf, o.moe_decode_backend);
    append_str(buf, o.moe_prefill_backend);
    append_str(buf, o.ep_wire_format);
    append_u8(buf, static_cast<std::uint8_t>(o.serving_role));
    append_u8(buf, static_cast<std::uint8_t>(o.pd_handoff_mode));
    const auto& e = o.eplb;
    append_u8(buf, static_cast<std::uint8_t>(e.mode));
    append_u8(buf, static_cast<std::uint8_t>(e.pool_mode));
    append_u32(buf, std::bit_cast<std::uint32_t>(e.extra_slots_per_rank));
    append_u32(buf, e.slow_window_steps);
    append_u32(buf, e.fast_window_steps);
    append_u64(buf, e.window_token_budget);
    append_f64(buf, e.drift_cosine_threshold);
    append_f64(buf, e.ema_alpha_slow);
    append_f64(buf, e.ema_alpha_drift);
    append_u32(buf, e.max_moves_per_layer);
    append_f64(buf, e.roi_factor);
    append_u32(buf, e.amort_horizon_steps);
    append_u64(buf, e.step_chunk_bytes);
    append_str(buf, e.calib_cache_dir);
    append_u8(buf, e.enable_calibration ? 1U : 0U);
    append_f64(buf, e.slot_tax_us_override);

    append_u32(buf, q.dp_size);
    append_u32(buf, q.pp_size);
    append_u32(buf, q.pcp_size);
    append_u32(buf, q.tp_size);
    append_u32(buf, q.dcp_size);
    append_u32(buf, q.sp_size);
    append_u32(buf, q.ep_size);
    append_u32(buf, q.etp_size);
    append_u32(buf, q.vocab_tp_size);
    append_u32(buf, q.ranks_per_node);
    append_u32(buf, q.ranks_per_clique);
    append_u8(buf, static_cast<std::uint8_t>(q.draft_expert_policy));

    append_u32(buf, static_cast<std::uint32_t>(q.rank_localities.size()));
    for (const auto& loc : q.rank_localities) {
        append_u32(buf, loc.node_id);
        append_u32(buf, loc.domain_id);
        append_u32(buf, loc.clique_id);
        append_u32(buf, loc.numa_node);
    }
    append_u32(buf, static_cast<std::uint32_t>(q.rank_device_ids.size()));
    for (const auto d : q.rank_device_ids) { append_u32(buf, d); }
    append_u32(buf, static_cast<std::uint32_t>(q.stage_layers.size()));
    for (const auto& sl : q.stage_layers) {
        append_u32(buf, sl.begin);
        append_u32(buf, sl.end);
    }
    const auto& pt = o.pd_transfer;
    append_u8(buf, pt.enabled);
    append_u8(buf, static_cast<std::uint8_t>(pt.pool_role));
    append_str_vec(buf, pt.transfer_backends);
    append_str_vec(buf, pt.intra_node_backends);
    append_str_vec(buf, pt.inter_node_backends);
    append_str(buf, pt.data_bind_host);
    append_str(buf, pt.advertised_host);
    append_str_vec(buf, pt.rdma_hcas);
    append_u32(buf, static_cast<std::uint32_t>(pt.rdma_gid_index));
    append_u8(buf, pt.rdma_traffic_class);
    append_u8(buf, pt.rdma_sl);
    append_u32(buf, pt.rdma_qps_per_rail);
    append_u32(buf, pt.staging_ring_mb);
    append_u32(buf, pt.staging_chunk_kb);
    append_u32(buf, pt.max_concurrent_staged_lanes);
    append_u32(buf, pt.rdma_ctrl_srq_slots);
    append_u32(buf, pt.rdma_shared_cq_entries);
    append_u32(buf, pt.rdma_max_inflight_per_peer);
    append_u32(buf, pt.max_inflight_ipc_transfers);
    append_u32(buf, pt.transfer_timeout_ms);
    append_u32(buf, pt.disconnect_deadline_ms);
    return buf;
}

WorkerRuntimeSpec decode_worker_runtime_spec(std::span<const std::byte> bytes) {
    std::size_t pos = 0;
    const std::uint32_t magic = read_u32(bytes, pos);
    if (magic != kWorkerSpecMagic) {
        throw std::runtime_error("WorkerRuntimeSpec: invalid magic");
    }
    WorkerRuntimeSpec spec{};
    auto& o                    = spec.model_options;
    auto& q                    = o.parallel;
    spec.log_level             = read_str(bytes, pos);
    spec.media_port            = static_cast<std::uint16_t>(read_u32(bytes, pos));
    o.artifact_path            = read_str(bytes, pos);
    o.ngram_artifact_path      = read_str(bytes, pos);
    o.model_id                 = read_str(bytes, pos);
    const auto kv_q = read_u8(bytes, pos);
    if (kv_q > static_cast<std::uint8_t>(model::KvQuantKind::K8V4)) {
        throw std::invalid_argument("WorkerRuntimeSpec: invalid kv_quant");
    }
    o.kv_quant = static_cast<model::KvQuantKind>(kv_q);
    const auto has_icq = read_u8(bytes, pos);
    if (has_icq > 1U) {
        throw std::invalid_argument("WorkerRuntimeSpec: invalid index_cache_quant flag");
    }
    const auto icq_val = read_u8(bytes, pos);
    if (has_icq) {
        if (icq_val > static_cast<std::uint8_t>(model::KvQuantKind::K8V4)) {
            throw std::invalid_argument("WorkerRuntimeSpec: invalid index_cache_quant");
        }
        o.index_cache_quant = static_cast<model::KvQuantKind>(icq_val);
    } else {
        o.index_cache_quant.reset();
    }
    o.linear_state_dtype       = static_cast<DType>(read_u8(bytes, pos));
    if (o.linear_state_dtype != DType::FP32 && o.linear_state_dtype != DType::BF16) {
        throw std::invalid_argument("WorkerRuntimeSpec: invalid linear_state_dtype");
    }
    o.max_context_tokens          = read_u32(bytes, pos);
    o.max_batch_size              = read_u32(bytes, pos);
    o.max_prefill_tokens          = read_u32(bytes, pos);
    o.speculative                 = static_cast<model::SpeculativeKind>(read_u8(bytes, pos));
    o.draft_tokens                = read_u32(bytes, pos);
    const auto proposal_head = read_u8(bytes, pos);
    if (proposal_head > static_cast<std::uint8_t>(model::ProposalHeadMode::Main)) {
        throw std::invalid_argument("WorkerRuntimeSpec: invalid proposal_head");
    }
    const auto ngram_placement = read_u8(bytes, pos);
    if (ngram_placement > static_cast<std::uint8_t>(model::NgramPlacement::Disk)) {
        throw std::invalid_argument("WorkerRuntimeSpec: invalid ngram_placement");
    }
    o.proposal_head               = static_cast<model::ProposalHeadMode>(proposal_head);
    o.ngram_placement               = static_cast<model::NgramPlacement>(ngram_placement);
    const auto read_flag = [&]() {
        const auto value = read_u8(bytes, pos);
        if (value > 1U) throw std::invalid_argument("WorkerRuntimeSpec: invalid boolean");
        return value != 0U;
    };
    o.enable_vision               = read_flag();
    o.enable_graph                = read_flag();
    o.enable_warmup               = read_flag();
    o.enable_prefix_cache         = read_flag();
    o.enable_decode_overlap       = read_flag();
    o.memory.device_headroom      = read_optional_size(bytes, pos);
    o.memory.device_memory_budget    = static_cast<std::size_t>(read_u64(bytes, pos));
    o.memory.kv_cache_budget      = static_cast<std::size_t>(read_u64(bytes, pos));
    o.memory.min_kv_tokens        = read_u32(bytes, pos);
    o.memory.host_cache_auto      = read_flag();
    o.memory.host_cache_budget    = static_cast<std::size_t>(read_u64(bytes, pos));
    o.memory.host_headroom        = read_optional_size(bytes, pos);
    o.memory.expert_cache_auto    = read_flag();
    o.memory.expert_cache_budget  = static_cast<std::size_t>(read_u64(bytes, pos));
    o.memory.vision_memory_budget = static_cast<std::size_t>(read_u64(bytes, pos));
    o.memory.media_cache_bytes    = read_optional_size(bytes, pos);
    o.comm_backend             = read_str(bytes, pos);
    o.moe_backend              = read_str(bytes, pos);
    o.moe_decode_backend       = read_str(bytes, pos);
    o.moe_prefill_backend      = read_str(bytes, pos);
    o.ep_wire_format           = read_str(bytes, pos);
    o.serving_role             = static_cast<ServingRole>(read_u8(bytes, pos));
    o.pd_handoff_mode          = static_cast<model::PdHandoffMode>(read_u8(bytes, pos));
    auto& e                    = o.eplb;
    e.mode                     = static_cast<eplb::EplbMode>(read_u8(bytes, pos));
    e.pool_mode                = static_cast<eplb::EplbPoolMode>(read_u8(bytes, pos));
    e.extra_slots_per_rank     = std::bit_cast<std::int32_t>(read_u32(bytes, pos));
    e.slow_window_steps        = read_u32(bytes, pos);
    e.fast_window_steps        = read_u32(bytes, pos);
    e.window_token_budget      = read_u64(bytes, pos);
    e.drift_cosine_threshold   = read_f64(bytes, pos);
    e.ema_alpha_slow           = read_f64(bytes, pos);
    e.ema_alpha_drift          = read_f64(bytes, pos);
    e.max_moves_per_layer      = read_u32(bytes, pos);
    e.roi_factor               = read_f64(bytes, pos);
    e.amort_horizon_steps      = read_u32(bytes, pos);
    e.step_chunk_bytes         = read_u64(bytes, pos);
    e.calib_cache_dir          = read_str(bytes, pos);
    e.enable_calibration       = read_flag();
    e.slot_tax_us_override     = read_f64(bytes, pos);
    if (o.serving_role > ServingRole::DecodeOnly ||
        o.pd_handoff_mode > model::PdHandoffMode::EncoderBridge || e.mode > eplb::EplbMode::On ||
        e.pool_mode > eplb::EplbPoolMode::PdDecode || e.extra_slots_per_rank < -1 ||
        !e.slow_window_steps || !e.fast_window_steps) {
        throw std::invalid_argument(
            "WorkerRuntimeSpec: invalid serving role, PD handoff mode, or EPLB options");
    }

    q.dp_size          = read_u32(bytes, pos);
    q.pp_size          = read_u32(bytes, pos);
    q.pcp_size         = read_u32(bytes, pos);
    q.tp_size          = read_u32(bytes, pos);
    q.dcp_size         = read_u32(bytes, pos);
    q.sp_size          = read_u32(bytes, pos);
    q.ep_size          = read_u32(bytes, pos);
    q.etp_size         = read_u32(bytes, pos);
    q.vocab_tp_size    = read_u32(bytes, pos);
    q.ranks_per_node   = read_u32(bytes, pos);
    q.ranks_per_clique = read_u32(bytes, pos);
    const auto policy = read_u8(bytes, pos);
    if (policy > static_cast<std::uint8_t>(model::DraftExpertPolicy::ReplicatedAcrossDomain))
        throw std::invalid_argument("WorkerRuntimeSpec: invalid draft_expert_policy");
    q.draft_expert_policy = static_cast<model::DraftExpertPolicy>(policy);

    const std::uint32_t nloc = read_u32(bytes, pos);
    q.rank_localities.resize(nloc);
    for (std::uint32_t i = 0; i < nloc; ++i) {
        q.rank_localities[i].node_id   = read_u32(bytes, pos);
        q.rank_localities[i].domain_id = read_u32(bytes, pos);
        q.rank_localities[i].clique_id = read_u32(bytes, pos);
        q.rank_localities[i].numa_node = read_u32(bytes, pos);
    }
    const std::uint32_t ndev = read_u32(bytes, pos);
    q.rank_device_ids.resize(ndev);
    for (std::uint32_t i = 0; i < ndev; ++i) { q.rank_device_ids[i] = read_u32(bytes, pos); }
    const std::uint32_t nsl = read_u32(bytes, pos);
    q.stage_layers.resize(nsl);
    for (std::uint32_t i = 0; i < nsl; ++i) {
        q.stage_layers[i].begin = read_u32(bytes, pos);
        q.stage_layers[i].end   = read_u32(bytes, pos);
    }
    auto& pt                  = o.pd_transfer;
    pt.enabled = read_flag();
    pt.pool_role = static_cast<model::PdPoolRole>(read_u8(bytes, pos));
    pt.transfer_backends      = read_str_vec(bytes, pos);
    pt.intra_node_backends    = read_str_vec(bytes, pos);
    pt.inter_node_backends    = read_str_vec(bytes, pos);
    pt.data_bind_host         = read_str(bytes, pos);
    pt.advertised_host        = read_str(bytes, pos);
    pt.rdma_hcas              = read_str_vec(bytes, pos);
    pt.rdma_gid_index         = static_cast<int>(read_u32(bytes, pos));
    pt.rdma_traffic_class     = read_u8(bytes, pos);
    pt.rdma_sl                = read_u8(bytes, pos);
    pt.rdma_qps_per_rail      = read_u32(bytes, pos);
    pt.staging_ring_mb        = read_u32(bytes, pos);
    pt.staging_chunk_kb = read_u32(bytes, pos);
    pt.max_concurrent_staged_lanes = read_u32(bytes, pos);
    pt.rdma_ctrl_srq_slots = read_u32(bytes, pos);
    pt.rdma_shared_cq_entries = read_u32(bytes, pos);
    pt.rdma_max_inflight_per_peer = read_u32(bytes, pos);
    pt.max_inflight_ipc_transfers = read_u32(bytes, pos);
    pt.transfer_timeout_ms    = read_u32(bytes, pos);
    pt.disconnect_deadline_ms = read_u32(bytes, pos);
    if (pos != bytes.size()) {
        throw std::runtime_error("WorkerRuntimeSpec: trailing bytes after decode");
    }
    return spec;
}

std::string resolve_local_bootstrap_host(std::string_view bind_host) {
    if (bind_host.empty() || bind_host == "0.0.0.0" || bind_host == "::" || bind_host == "[::]") {
        return "127.0.0.1";
    }
    return std::string(bind_host);
}

std::vector<std::string> build_worker_model_args(const model::ModelLoadOptions& opt,
                                                 const std::string& bootstrap_host,
                                                 std::uint16_t bootstrap_port,
                                                 int connect_timeout_ms) {
    std::vector<std::string> args;
    auto push = [&](const char* flag, const std::string& val) {
        args.emplace_back(flag);
        args.push_back(val);
    };
    push("--artifact", opt.artifact_path);
    if (!opt.ngram_artifact_path.empty()) { push("--ngram-artifact", opt.ngram_artifact_path); }
    if (!opt.model_id.empty()) { push("--model", opt.model_id); }
    push("--kv-quant", std::string(model::kv_quant_kind_name(opt.kv_quant)));
    if (opt.index_cache_quant.has_value()) {
        push("--index-cache-quant", std::string(model::kv_quant_kind_name(*opt.index_cache_quant)));
    }
    push("--linear-state-dtype", opt.linear_state_dtype == DType::BF16 ? "bf16" : "fp32");
    push("--max-context",
         opt.max_context_tokens == 0U ? std::string("auto") : std::to_string(opt.max_context_tokens));
    push("--max-batch", std::to_string(opt.max_batch_size));
    push("--prefill-chunk", std::to_string(opt.max_prefill_tokens));
    push("--speculative", std::string(model::speculative_kind_name(opt.speculative)));
    if (opt.draft_tokens > 0U) { push("--draft-tokens", std::to_string(opt.draft_tokens)); }
    push("--proposal-head", std::string(model::proposal_head_mode_name(opt.proposal_head)));
    push("--ngram-placement", std::string(model::ngram_placement_name(opt.ngram_placement)));
    if (!opt.pd_transfer.rdma_hcas.empty()) {
        std::string csv;
        for (const auto& name : opt.pd_transfer.rdma_hcas) {
            if (!csv.empty()) csv += ',';
            csv += name;
        }
        push("--rdma-hcas", csv);
    }
    push("--vision", opt.enable_vision ? "1" : "0");
    push("--graph", opt.enable_graph ? "1" : "0");
    push("--warmup", opt.enable_warmup ? "1" : "0");
    push("--prefix-cache", opt.enable_prefix_cache ? "1" : "0");
    push("--overlap", opt.enable_decode_overlap ? "1" : "0");
    if (opt.memory.device_headroom.has_value()) {
        push("--device-headroom", std::to_string(*opt.memory.device_headroom));
    }
    if (opt.memory.device_memory_budget > 0U) {
        push("--device-memory-budget", std::to_string(opt.memory.device_memory_budget));
    }
    if (opt.memory.kv_cache_budget > 0U) {
        push("--kv-cache-budget", std::to_string(opt.memory.kv_cache_budget));
    }
    if (opt.memory.min_kv_tokens > 0U) {
        push("--min-kv-tokens", std::to_string(opt.memory.min_kv_tokens));
    }
    if (opt.memory.host_cache_auto) {
        push("--host-cache-budget", "auto");
    } else if (opt.memory.host_cache_budget > 0U) {
        push("--host-cache-budget", std::to_string(opt.memory.host_cache_budget));
    }
    if (opt.memory.host_headroom.has_value()) {
        push("--host-headroom", std::to_string(*opt.memory.host_headroom));
    }
    if (opt.memory.expert_cache_auto) {
        push("--expert-cache", "auto");
    } else if (opt.memory.expert_cache_budget > 0U) {
        push("--expert-cache", std::to_string(opt.memory.expert_cache_budget));
    }
    if (opt.memory.vision_memory_budget > 0U) {
        push("--vision-memory-budget", std::to_string(opt.memory.vision_memory_budget));
    }
    if (opt.memory.media_cache_bytes.has_value()) {
        push("--media-cache", std::to_string(*opt.memory.media_cache_bytes));
    }
    if (!opt.comm_backend.empty()) { push("--comm-backend", opt.comm_backend); }
    if (!opt.moe_backend.empty()) { push("--moe-backend", opt.moe_backend); }
    if (!opt.moe_decode_backend.empty() && opt.moe_decode_backend != "inherit") {
        push("--moe-decode-backend", opt.moe_decode_backend);
    }
    if (!opt.moe_prefill_backend.empty() && opt.moe_prefill_backend != "inherit") {
        push("--moe-prefill-backend", opt.moe_prefill_backend);
    }
    if (!opt.ep_wire_format.empty()) { push("--ep-wire", opt.ep_wire_format); }

    if (opt.serving_role != ServingRole::Unified)
        push("--role", opt.serving_role == ServingRole::PrefillOnly ? "prefill" : "decode");
    if (opt.pd_handoff_mode != model::PdHandoffMode::FullState)
        push("--pd-handoff-mode", "encoder-bridge");
    const auto& e = opt.eplb;
    const eplb::EplbConfig defaults;
    if (e.mode != defaults.mode) push("--eplb", std::string(model::eplb_mode_name(e.mode)));
    if (e.pool_mode != defaults.pool_mode)
        push("--eplb-pool", std::string(model::eplb_pool_name(e.pool_mode)));
    if (e.extra_slots_per_rank >= 0)
        push("--eplb-extra-slots", std::to_string(e.extra_slots_per_rank));
    if (!e.calib_cache_dir.empty()) push("--eplb-calib-cache", e.calib_cache_dir);
    if (e.slow_window_steps != defaults.slow_window_steps)
        push("--eplb-window", std::to_string(e.slow_window_steps));
    if (e.fast_window_steps != defaults.fast_window_steps)
        push("--eplb-fast-window", std::to_string(e.fast_window_steps));
    if (e.window_token_budget != defaults.window_token_budget)
        push("--eplb-window-tokens", std::to_string(e.window_token_budget));
    if (e.step_chunk_bytes != defaults.step_chunk_bytes)
        push("--eplb-step-chunk", std::to_string(e.step_chunk_bytes));
    if (e.max_moves_per_layer != defaults.max_moves_per_layer)
        push("--eplb-max-moves", std::to_string(e.max_moves_per_layer));
    if (e.roi_factor != defaults.roi_factor) {
        char buf[64];
        const auto result = std::to_chars(buf, buf + sizeof(buf), e.roi_factor);
        push("--eplb-roi", std::string(buf, result.ptr));
    }
    if (!e.enable_calibration) args.emplace_back("--eplb-no-calib");

    const auto& p = opt.parallel;
    push("--dp", std::to_string(p.dp_size));
    push("--pp", std::to_string(p.pp_size));
    push("--pcp", std::to_string(p.pcp_size));
    push("--tp", std::to_string(p.tp_size));
    push("--dcp", std::to_string(p.dcp_size));
    push("--sp", std::to_string(p.sp_size));
    push("--ep", std::to_string(p.ep_size));
    push("--etp", std::to_string(p.etp_size));
    push("--vocab-tp", std::to_string(p.vocab_tp_size));
    push("--ranks-per-node", std::to_string(p.ranks_per_node));
    push("--ranks-per-clique", std::to_string(p.ranks_per_clique));
    push("--draft-expert-policy",
         p.draft_expert_policy == model::DraftExpertPolicy::ReplicatedAcrossDomain
             ? "replicated-across-domain" : "co-located-with-last-stage");
    if (!p.rank_localities.empty()) {
        std::ostringstream rl;
        for (std::size_t i = 0; i < p.rank_localities.size(); ++i) {
            if (i > 0U) { rl << ','; }
            const auto& loc = p.rank_localities[i];
            rl << loc.node_id << ':' << loc.domain_id << ':' << loc.clique_id << ':'
               << loc.numa_node;
        }
        push("--rank-localities", rl.str());
    }
    if (!p.rank_device_ids.empty()) {
        push("--rank-device-ids", join_u32_csv(p.rank_device_ids));
    }
    if (!p.stage_layers.empty()) {
        std::ostringstream sl;
        for (std::size_t i = 0; i < p.stage_layers.size(); ++i) {
            if (i > 0U) { sl << ','; }
            sl << p.stage_layers[i].begin << ':' << p.stage_layers[i].end;
        }
        push("--stage-layers", sl.str());
    }

    push("--bootstrap-host", bootstrap_host);
    push("--bootstrap-port", std::to_string(bootstrap_port));
    push("--connect-timeout-ms", std::to_string(connect_timeout_ms));
    return args;
}

struct DistributedExecutionDriver::Impl {
    model::ExecutionTopology topo;
    std::optional<eplb::EplbLockstepCoordinator> lockstep;
    std::uint32_t world_size = 1;
    std::vector<std::uint32_t> worker_ranks; // Ranks managed via ControlBus (excluding Rank 0)

    // Owned resources for production constructor (null/empty in injected-bus test constructor):
    std::unique_ptr<BootstrapCoordinator> coordinator;
    BootstrapClient local_bootstrap;
    ProcessLauncher launcher;
    std::unique_ptr<engine::ShmControlBus> owned_local_shm;
    std::unique_ptr<net::MuxClient> owned_mux_client;
    std::unique_ptr<MuxRemoteControlTransport> owned_remote_tx;
    std::unique_ptr<engine::HierarchicalControlBus> owned_hbus;
    Rank0StartupReport startup;
    std::unique_ptr<model::ModelInstance> owned_local_instance;
    std::unique_ptr<MediaTransferHub> media_hub;

    // Non-owning active pointers (point either to owned_* or to injected references):
    model::ExecutionBackend* local_backend = nullptr;
    engine::ControlBus* bus                = nullptr;

    std::uint64_t next_ctrl_seq = 1;
    std::vector<std::uint32_t> replica_member_counts;

    struct PendingRetire {
        std::uint32_t remaining           = 0;
        std::uint32_t flight_slot         = 0;
        std::uint64_t max_compute_ep      = 0;
        std::uint64_t max_done_ns         = 0;
        std::uint64_t control_wire_ns     = 0;
        std::uint64_t max_stage_launch_ns = 0;
        std::uint64_t max_gpu_active_ns   = 0;
        std::uint64_t min_gpu_active_ns   = 0;
        bool timing_present               = false;
    };
    std::unordered_map<StepReplicaKey, PendingRetire, StepReplicaKeyHash> pending_retires;
    std::atomic<bool> step_timing_enabled{false};

    using RemoteOutcomes = std::vector<std::pair<std::uint32_t, model::StepOutcome>>;
    RemoteOutcomes remote_outcomes;
    RemoteOutcomes polled_outcomes;
    std::deque<model::StepOutcome> local_error_outcomes;
    std::deque<model::DecisionNeeded> remote_decisions;
    struct RankMaskPlan {
        bool reported             = false;
        std::uint32_t dp_rank     = 0;
        std::uint32_t word_begin  = 0;
        std::uint32_t word_count  = 0;
        std::vector<std::uint32_t> served_dp_ranks;

        [[nodiscard]] bool serves_replica(std::uint32_t replica_id) const noexcept {
            return replica_id == dp_rank || std::ranges::binary_search(served_dp_ranks, replica_id);
        }
    };
    std::vector<RankMaskPlan> rank_mask_plans;
    std::uint32_t full_mask_words = 0;

    struct PendingDrain {
        std::unordered_set<std::uint32_t> pending_ranks;
        bool drained = true;
    };
    std::unordered_map<std::uint64_t, PendingDrain> pending_drains;
    std::vector<model::PdTransferResult> failed_pulls;
    std::vector<engine::ArenaTransferResult> arena_results;
    struct PendingArenaTx {
        bool structured = false;
        bool local_done = false;
        std::unordered_set<std::uint32_t> pending_ranks;
    };
    struct PendingPdTx {
        bool local_done = false;
        std::unordered_set<std::uint32_t> pending_ranks;
        bool all_ok           = true;
        bool all_retired      = true;
        std::size_t bytes     = 0;
        double max_ms         = 0.0;
        std::string backend;
        std::string error;
    };
    struct PdRpcReply {
        bool ok = false;
        std::string error;
        std::vector<std::byte> payload;
    };
    struct PdConnKey {
        std::uint32_t local_rank = 0;
        model::PdPeerHandle remote{};
        context::StorageTier tier = context::StorageTier::Device;
        auto operator<=>(const PdConnKey&) const = default;
    };

    std::mutex bus_mu;
    std::chrono::steady_clock::time_point next_liveness_check{};
    std::unordered_map<std::uint64_t, PendingArenaTx> pending_arena_txs;
    std::unordered_map<std::uint64_t, PendingPdTx> pending_pd_txs;
    std::unordered_map<std::uint64_t, std::optional<PdRpcReply>> pd_rpc_replies;
    std::set<PdConnKey> connected_pd_peers;
    std::uint64_t next_pd_rpc_id = 1;
    std::vector<std::optional<model::PdEndpointLayout>> pd_rank_layouts;
    std::optional<model::PdInstanceLayout> full_pd_layout;

    std::unordered_set<std::uint32_t> ready_ranks;
    std::string fatal_error;
    bool fatal_emitted = false;

    void init_replica_counts() {
        const std::uint32_t dp_sz = std::max(1U, topo.config.dp_size);
        replica_member_counts.assign(dp_sz, 0U);
        rank_mask_plans.assign(world_size, RankMaskPlan{});
        pd_rank_layouts.assign(world_size, std::nullopt);
        for (std::uint32_t r = 0; r < world_size; ++r) {
            const auto& rid = topo.rank(r);
            replica_member_counts[rid.dp.rank] += 1U;
            auto& plan = rank_mask_plans[r];
            plan.dp_rank = rid.dp.rank;
            auto& served = plan.served_dp_ranks;
            served.push_back(plan.dp_rank);
            if (auto gid = topo.role_group("vocab_tp", r)) {
                for (auto member : topo.group(*gid).members) {
                    served.push_back(topo.rank(member).dp.rank);
                }
                std::ranges::sort(served);
                served.erase(std::unique(served.begin(), served.end()), served.end());
            }
        }
    }

    [[nodiscard]] bool all_workers_reported_mask_plan() const noexcept {
        if (worker_ranks.empty()) return false;
        for (std::uint32_t r : worker_ranks) {
            if (r >= rank_mask_plans.size() || !rank_mask_plans[r].reported) return false;
        }
        return true;
    }

    [[nodiscard]] bool is_token_authority(std::uint32_t rank,
                                          std::uint32_t replica_id) const noexcept {
        const auto& rid = topo.rank(rank);
        return rid.dp.rank == replica_id && (rid.pp.rank + 1U == rid.pp.size) &&
               rid.tp.rank == 0U && rid.pcp.rank == 0U;
    }

    // Injected-bus constructor (for pure-CPU / ASan unit tests).
    Impl(model::ExecutionTopology t, model::ExecutionBackend& local, engine::ControlBus& b,
         std::vector<std::uint32_t> wranks)
        : topo(std::move(t)),
          world_size(topo.world_size()),
          worker_ranks(std::move(wranks)),
          local_backend(&local),
          bus(&b) {
        if (world_size <= 1U) {
            throw std::invalid_argument("DistributedExecutionDriver requires world_size > 1");
        }
        init_replica_counts();
        lockstep.emplace(topo);
    }

    // Production constructor (Modes A, B, C).
    Impl(DistributedDriverConfig cfg, ModelLoaderFn model_loader) {
        if (!model_loader) {
            throw std::invalid_argument("DistributedExecutionDriver: null model_loader");
        }
        if (cfg.rank0_options.rank != 0U) {
            throw std::invalid_argument("DistributedExecutionDriver Leader must be rank 0");
        }

        // 1. Build ExecutionTopology & apply deployment defaults (preserving explicit CLI overrides)
        if (cfg.deployment.has_value()) {
            DeploymentConfig dcfg = *cfg.deployment;
            if (!cfg.rank0_options.parallel.stage_layers.empty()) {
                dcfg.parallel.stage_layers = cfg.rank0_options.parallel.stage_layers;
            }
            topo                       = build_deployment_topology(dcfg);
            cfg.rank0_options.parallel = topo.config;
            if ((cfg.rank0_options.comm_backend.empty() || cfg.rank0_options.comm_backend == "auto") &&
                !dcfg.comm_policy.backend_name.empty()) {
                cfg.rank0_options.comm_backend = dcfg.comm_policy.backend_name;
            }
            if (cfg.bootstrap_host == "127.0.0.1" && !dcfg.master_host.empty()) {
                cfg.bootstrap_host = dcfg.master_host;
            }
            if (cfg.bootstrap_bind_host == "0.0.0.0" && !dcfg.bootstrap_bind_host.empty()) {
                cfg.bootstrap_bind_host = dcfg.bootstrap_bind_host;
            }
            if (cfg.bootstrap_port == 29500U && dcfg.bootstrap_port != 0U) {
                cfg.bootstrap_port = dcfg.bootstrap_port;
            }
            if (cfg.control_mux_port == 29501U && dcfg.control_mux_port != 0U) {
                cfg.control_mux_port = dcfg.control_mux_port;
            }
            if (cfg.connect_timeout_ms == 120000 && dcfg.bootstrap_timeout_ms > 0U) {
                cfg.connect_timeout_ms = static_cast<int>(dcfg.bootstrap_timeout_ms);
            }
            if (cfg.worker_binary.empty() && !dcfg.worker_binary.empty()) {
                cfg.worker_binary = dcfg.worker_binary;
            }
        } else {
            topo = model::build_topology(cfg.rank0_options.parallel);
        }
        world_size = topo.world_size();
        if (world_size <= 1U) {
            throw std::invalid_argument("DistributedExecutionDriver requires world_size > 1");
        }
        init_replica_counts();
        lockstep.emplace(topo);

        const std::string worker_bin =
            cfg.worker_binary.empty() ? default_worker_binary() : cfg.worker_binary;

        // 2. Partition ranks into Node 0 local workers vs remote NodeProxy nodes
        std::vector<std::uint32_t> local_ranks;
        std::vector<std::uint32_t> local_devs;
        std::vector<std::pair<std::string, std::string>> node0_env;
        std::string node0_artifact_override;
        std::string node0_ngram_artifact_override;
        struct RemoteNodePlan {
            std::uint32_t node_id = 0;
            std::string host;
            std::uint16_t port = 29501;
            std::vector<std::uint32_t> global_ranks;
            std::vector<std::uint32_t> device_ids;
            std::string artifact_override;
            std::string ngram_artifact_override;
            std::optional<NodeLaunchSpec> ssh_spec;
            bool wait_bootstrap_registration = false;
        };
        std::vector<RemoteNodePlan> remote_plans;

        if (cfg.deployment.has_value()) {
            const auto& dcfg    = *cfg.deployment;
            const bool use_ssh  = (dcfg.launcher == ClusterLauncherKind::Ssh);
            const bool external = (dcfg.launcher == ClusterLauncherKind::External);

            if (!dcfg.nodes.empty()) {
                std::uint32_t cur_rank = 0;
                for (const auto& node : dcfg.nodes) {
                    if (node.is_local || node.node_id == 0U) {
                        node0_env = node.effective_env();
                        if (!node.artifact_path.empty()) {
                            node0_artifact_override = node.artifact_path;
                        }
                        if (!node.ngram_artifact_path.empty()) {
                            node0_ngram_artifact_override = node.ngram_artifact_path;
                        }
                        for (std::size_t i = 0; i < node.device_ids.size(); ++i, ++cur_rank) {
                            if (cur_rank == 0U) {
                                cfg.rank0_options.device_id =
                                    static_cast<std::int32_t>(node.device_ids[i]);
                            } else {
                                local_ranks.push_back(cur_rank);
                                local_devs.push_back(node.device_ids[i]);
                            }
                        }
                    } else {
                        RemoteNodePlan rp{};
                        rp.node_id = node.node_id;
                        rp.host    = node.host;
                        rp.port    = (node.control_port != 0U) ? node.control_port
                                                               : cfg.control_mux_port;
                        rp.device_ids                  = node.device_ids;
                        rp.artifact_override           = node.artifact_path;
                        rp.ngram_artifact_override     = node.ngram_artifact_path;
                        rp.wait_bootstrap_registration = true;
                        if (use_ssh) { rp.ssh_spec = node; }
                        for (std::size_t i = 0; i < node.device_ids.size(); ++i, ++cur_rank) {
                            rp.global_ranks.push_back(cur_rank);
                        }
                        if (!rp.global_ranks.empty()) { remote_plans.push_back(std::move(rp)); }
                    }
                }
            } else if (external && dcfg.expected_nodes > 1U) {
                const std::uint32_t gpus_per_node = world_size / dcfg.expected_nodes;
                node0_env                         = dcfg.node_defaults.effective_env();
                if (!dcfg.node_defaults.artifact_path.empty()) {
                    node0_artifact_override = dcfg.node_defaults.artifact_path;
                }
                if (!dcfg.node_defaults.ngram_artifact_path.empty()) {
                    node0_ngram_artifact_override = dcfg.node_defaults.ngram_artifact_path;
                }
                auto dev_for = [&](std::uint32_t li) -> std::uint32_t {
                    return (li < dcfg.node_defaults.device_ids.size())
                               ? dcfg.node_defaults.device_ids[li]
                               : li;
                };
                cfg.rank0_options.device_id = static_cast<std::int32_t>(dev_for(0U));
                for (std::uint32_t li = 1U; li < gpus_per_node; ++li) {
                    local_ranks.push_back(li);
                    local_devs.push_back(dev_for(li));
                }
                for (std::uint32_t nid = 1U; nid < dcfg.expected_nodes; ++nid) {
                    RemoteNodePlan rp{};
                    rp.node_id                     = nid;
                    rp.port                        = cfg.control_mux_port;
                    rp.artifact_override           = dcfg.node_defaults.artifact_path;
                    rp.ngram_artifact_override     = dcfg.node_defaults.ngram_artifact_path;
                    rp.wait_bootstrap_registration = true;
                    for (std::uint32_t li = 0U; li < gpus_per_node; ++li) {
                        rp.global_ranks.push_back(nid * gpus_per_node + li);
                        rp.device_ids.push_back(dev_for(li));
                    }
                    remote_plans.push_back(std::move(rp));
                }
            } else {
                // Single-node local multi-GPU deployment (no remote [[nodes]])
                node0_env = dcfg.node_defaults.effective_env();
                if (!dcfg.node_defaults.artifact_path.empty()) {
                    node0_artifact_override = dcfg.node_defaults.artifact_path;
                }
                if (!dcfg.node_defaults.ngram_artifact_path.empty()) {
                    node0_ngram_artifact_override = dcfg.node_defaults.ngram_artifact_path;
                }
                auto dev_for = [&](std::uint32_t r) -> std::uint32_t {
                    if (r < cfg.local_device_ids.size()) { return cfg.local_device_ids[r]; }
                    if (r < dcfg.node_defaults.device_ids.size()) {
                        return dcfg.node_defaults.device_ids[r];
                    }
                    return r;
                };
                cfg.rank0_options.device_id = static_cast<std::int32_t>(dev_for(0U));
                for (std::uint32_t r = 1U; r < world_size; ++r) {
                    local_ranks.push_back(r);
                    local_devs.push_back(dev_for(r));
                }
            }
        } else if (!cfg.external_node_proxies.empty()) {
            // Legacy Mode C: explicit --node-proxy id=host:port[@ranks]
            std::uint32_t next_unassigned = 1U;
            if (cfg.local_device_ids.size() > 1U) {
                cfg.rank0_options.device_id = static_cast<std::int32_t>(cfg.local_device_ids[0]);
                for (std::size_t i = 1U;
                     i < cfg.local_device_ids.size() && next_unassigned < world_size;
                     ++i, ++next_unassigned) {
                    local_ranks.push_back(next_unassigned);
                    local_devs.push_back(cfg.local_device_ids[i]);
                }
            }
            std::unordered_set<std::uint32_t> explicit_ranks;
            std::size_t auto_proxies = 0U;
            for (const auto& ep : cfg.external_node_proxies) {
                if (ep.global_ranks.empty()) {
                    ++auto_proxies;
                } else {
                    for (auto r : ep.global_ranks) { explicit_ranks.insert(r); }
                }
            }
            std::vector<std::uint32_t> remaining;
            for (std::uint32_t r = next_unassigned; r < world_size; ++r) {
                if (explicit_ranks.find(r) == explicit_ranks.end()) { remaining.push_back(r); }
            }
            std::size_t rem_cursor = 0U;
            std::size_t auto_idx   = 0U;
            for (const auto& ep : cfg.external_node_proxies) {
                RemoteNodePlan rp{};
                rp.node_id                     = ep.node_id;
                rp.host                        = ep.host;
                rp.port                        = ep.port;
                rp.wait_bootstrap_registration = false;
                if (!ep.global_ranks.empty()) {
                    rp.global_ranks = ep.global_ranks;
                } else {
                    const std::size_t left_proxies = auto_proxies - auto_idx;
                    const std::size_t left_ranks   = remaining.size() - rem_cursor;
                    const std::size_t take =
                        (left_proxies > 0U)
                            ? (left_ranks / left_proxies +
                               ((auto_idx < (left_ranks % left_proxies)) ? 1U : 0U))
                            : 0U;
                    for (std::size_t k = 0; k < take; ++k) {
                        rp.global_ranks.push_back(remaining[rem_cursor++]);
                    }
                    ++auto_idx;
                }
                if (!rp.global_ranks.empty()) { remote_plans.push_back(std::move(rp)); }
            }
        } else {
            // Mode A: single-node multi-GPU via local ShmControlBus + ProcessLauncher
            for (std::uint32_t r = 1U; r < world_size; ++r) {
                local_ranks.push_back(r);
                const std::uint32_t dev =
                    (r < cfg.local_device_ids.size()) ? cfg.local_device_ids[r] : r;
                local_devs.push_back(dev);
            }
            if (!cfg.local_device_ids.empty()) {
                cfg.rank0_options.device_id = static_cast<std::int32_t>(cfg.local_device_ids[0]);
            }
        }

        // Apply Node 0 local environment variables & optional per-node artifact overrides.
        for (const auto& [k, v] : node0_env) { ::setenv(k.c_str(), v.c_str(), 1); }
        const std::string global_artifact       = cfg.rank0_options.artifact_path;
        const std::string global_ngram_artifact = cfg.rank0_options.ngram_artifact_path;
        if (!node0_artifact_override.empty()) {
            cfg.rank0_options.artifact_path = node0_artifact_override;
        }
        if (!node0_ngram_artifact_override.empty()) {
            cfg.rank0_options.ngram_artifact_path = node0_ngram_artifact_override;
        }

        worker_ranks.clear();
        for (auto r : local_ranks) { worker_ranks.push_back(r); }
        for (const auto& rp : remote_plans) {
            for (auto r : rp.global_ranks) { worker_ranks.push_back(r); }
        }
        if (worker_ranks.size() + 1U != world_size) {
            throw std::invalid_argument(
                "DistributedExecutionDriver: rank placement covers " +
                std::to_string(worker_ranks.size() + 1U) + " ranks, expected world_size=" +
                std::to_string(world_size));
        }

        // 3. Start BootstrapCoordinator with authoritative WorkerRuntimeSpec & NodeProxy plans
        WorkerRuntimeSpec rspec{};
        rspec.model_options                     = cfg.rank0_options;
        rspec.model_options.artifact_path       = global_artifact;
        rspec.model_options.ngram_artifact_path = global_ngram_artifact;
        rspec.log_level                         = cfg.log_level;
        if (topo.config.dp_size > 1U && cfg.rank0_options.enable_vision) {
            media_hub = std::make_unique<MediaTransferHub>(
                remote_plans.empty() ? resolve_local_bootstrap_host(cfg.bootstrap_bind_host)
                                     : cfg.bootstrap_bind_host,
                topo.config.dp_size);
            rspec.media_port = media_hub->port();
        }

        const std::uint64_t topo_digest = topo.digest.lo ^ topo.digest.hi;
        coordinator = std::make_unique<BootstrapCoordinator>(
            cfg.bootstrap_bind_host, cfg.bootstrap_port, world_size, topo_digest);
        coordinator->set_runtime_spec(encode_worker_runtime_spec(rspec));
        if (!node0_artifact_override.empty()) {
            for (const auto r : local_ranks) {
                coordinator->set_rank_artifact_override(r, node0_artifact_override);
            }
        }
        if (!node0_ngram_artifact_override.empty()) {
            for (const auto r : local_ranks) {
                coordinator->set_rank_ngram_artifact_override(r, node0_ngram_artifact_override);
            }
        }
        if (!remote_plans.empty()) {
            std::vector<NodeProxyPlan> np_plans;
            np_plans.reserve(remote_plans.size());
            for (const auto& rp : remote_plans) {
                np_plans.push_back(NodeProxyPlan{rp.node_id, rp.global_ranks, rp.device_ids,
                                                 rp.artifact_override, rp.ngram_artifact_override});
            }
            coordinator->set_node_proxy_plans(std::move(np_plans));
        }
        coordinator->start();
        const std::uint16_t actual_bp   = coordinator->bound_port();
        const std::string local_bp_host = resolve_local_bootstrap_host(cfg.bootstrap_bind_host);

        log::info("dist_driver",
                  "leader started bootstrap=" + cfg.bootstrap_bind_host + ":" +
                      std::to_string(actual_bp) + " world_size=" + std::to_string(world_size) +
                      " local_workers=" + std::to_string(local_ranks.size()) +
                      " remote_nodes=" + std::to_string(remote_plans.size()));

        try {
            // 4. Spawn local Node 0 sibling ranks over ShmControlBus (fetch authoritative spec)
            if (!local_ranks.empty()) {
                const std::uint32_t max_w =
                    std::max<std::uint32_t>(1U, cfg.rank0_options.draft_tokens + 1U);
                const std::uint32_t eff_vtp_div =
                    (topo.config.dp_size <= 1U && topo.config.vocab_tp_size > 1U)
                        ? topo.config.vocab_tp_size
                        : 1U;
                const auto scfg = engine::recommended_shm_control_config(
                    static_cast<std::uint32_t>(local_ranks.size()),
                    std::max<std::uint32_t>(1U, cfg.rank0_options.max_batch_size), max_w, 262144U,
                    eff_vtp_div);
                owned_local_shm = std::make_unique<engine::ShmControlBus>(scfg);
                for (std::size_t i = 0; i < local_ranks.size(); ++i) {
                    std::vector<std::string> argv{
                        worker_bin,
                        "--mode",
                        "rank-worker",
                        "--rank",
                        std::to_string(local_ranks[i]),
                        "--device",
                        std::to_string(local_devs[i]),
                        "--bootstrap-host",
                        local_bp_host,
                        "--bootstrap-port",
                        std::to_string(actual_bp),
                        "--connect-timeout-ms",
                        std::to_string(cfg.connect_timeout_ms),
                        "--fetch-spec",
                        "1",
                    };
                    launcher.launch_local_worker(
                        local_ranks[i],
                        owned_local_shm->take_worker_fds(static_cast<std::uint32_t>(i)), argv,
                        node0_env);
                }
            }

            // 5. Launch SSH node-proxies (if ssh mode), wait for Bootstrap rendezvous (ssh/external),
            //    and connect 1 persistent MuxSession per remote node.
            std::vector<engine::HierarchicalControlBus::RemoteNodeBinding> remote_bindings;
            if (!remote_plans.empty()) {
                std::size_t waiting_external = 0U;
                for (const auto& rp : remote_plans) {
                    if (rp.ssh_spec.has_value()) {
                        const std::string rbin = rp.ssh_spec->worker_binary.empty()
                                                     ? worker_bin
                                                     : rp.ssh_spec->worker_binary;
                        std::ostringstream cmd;
                        for (const auto& [ek, ev] : rp.ssh_spec->effective_env()) {
                            cmd << ek << '=' << shell_quote(ev) << ' ';
                        }
                        cmd << shell_quote(rbin) << " --mode node-proxy"
                            << " --node-id " << rp.node_id << " --bind 0.0.0.0"
                            << " --port " << rp.port << " --self-bin " << shell_quote(rbin)
                            << " --bootstrap-host " << shell_quote(cfg.bootstrap_host)
                            << " --bootstrap-port " << actual_bp
                            << " --connect-timeout-ms " << cfg.connect_timeout_ms;
                        (void)launcher.launch_remote_ssh(*rp.ssh_spec, cmd.str());
                    } else if (rp.wait_bootstrap_registration) {
                        ++waiting_external;
                    }
                }
                if (waiting_external > 0U) {
                    log::info("dist_driver",
                              "waiting for " + std::to_string(waiting_external) +
                                  " external node-proxy(s) to register on bootstrap=" +
                                  cfg.bootstrap_host + ":" + std::to_string(actual_bp));
                }

                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(cfg.connect_timeout_ms);

                // Resolve dynamic/registered remote (host, mux_port) for SSH & external proxies.
                for (auto& rp : remote_plans) {
                    if (!rp.wait_bootstrap_registration) { continue; }
                    while (true) {
                        const auto dead = launcher.poll_exited();
                        if (!dead.empty()) {
                            throw std::runtime_error(
                                "DistributedExecutionDriver: child exited before node-proxy register: " +
                                dead[0].label + " (status=" + std::to_string(dead[0].exit_status) +
                                " sig=" + std::to_string(dead[0].term_signal) + ")");
                        }
                        if (coordinator->aborted()) {
                            throw std::runtime_error(
                                "DistributedExecutionDriver: bootstrap aborted while waiting for node " +
                                std::to_string(rp.node_id) + ": " + coordinator->failure_reason());
                        }
                        const auto regs = coordinator->registered_node_proxies();
                        bool found      = false;
                        for (const auto& reg : regs) {
                            if (reg.node_id == rp.node_id) {
                                if (!reg.host.empty()) { rp.host = reg.host; }
                                if (reg.mux_port != 0U) { rp.port = reg.mux_port; }
                                found = true;
                                break;
                            }
                        }
                        if (found) { break; }
                        if (std::chrono::steady_clock::now() >= deadline) {
                            throw std::runtime_error(
                                "DistributedExecutionDriver: timed out waiting for node-proxy "
                                "registration (node_id=" +
                                std::to_string(rp.node_id) + ")");
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                }

                owned_mux_client = std::make_unique<net::MuxClient>(1);
                owned_remote_tx  = std::make_unique<MuxRemoteControlTransport>();
                for (const auto& rp : remote_plans) {
                    std::shared_ptr<net::MuxSession> sess;
                    while (true) {
                        const auto dead = launcher.poll_exited();
                        if (!dead.empty()) {
                            throw std::runtime_error(
                                "DistributedExecutionDriver: child exited before node-proxy connect: " +
                                dead[0].label + " (status=" + std::to_string(dead[0].exit_status) +
                                " sig=" + std::to_string(dead[0].term_signal) + ")");
                        }
                        try {
                            sess = owned_mux_client->connect(rp.host, rp.port, "/internal/mux", {},
                                                             3000);
                            break;
                        } catch (const std::exception&) {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                throw std::runtime_error(
                                    "DistributedExecutionDriver: timed out connecting to node-proxy " +
                                    rp.host + ":" + std::to_string(rp.port));
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        }
                    }
                    owned_remote_tx->attach_node_session(rp.node_id, std::move(sess));
                    remote_bindings.push_back({rp.node_id, rp.global_ranks});
                    log::info("dist_driver", "connected node-proxy node_id=" +
                                                 std::to_string(rp.node_id) + " (" + rp.host + ":" +
                                                 std::to_string(rp.port) + ") ranks=[" +
                                                 join_u32_csv(rp.global_ranks) + "]");
                }
            }

            owned_hbus = std::make_unique<engine::HierarchicalControlBus>(
                world_size, owned_local_shm.get(), local_ranks, owned_remote_tx.get(),
                std::move(remote_bindings));
            bus = owned_hbus.get();

            // 6. Connect local Rank 0 BootstrapClient & load local Rank 0 ModelInstance
            local_bootstrap.connect(local_bp_host, actual_bp, 0U, topo_digest,
                                    cfg.connect_timeout_ms);
            model::ModelLoadOptions opt0 = cfg.rank0_options;
            opt0.rank                    = 0U;
            opt0.endpoint_exchange = [&](std::uint32_t gid, std::uint32_t gsz, std::uint32_t lrk,
                                         std::span<const std::byte> ep, int tms) {
                return local_bootstrap.exchange_group_endpoints(
                    gid, gsz, lrk, ep, std::max(tms, cfg.connect_timeout_ms));
            };
            const auto load_start = std::chrono::steady_clock::now();
            owned_local_instance = model_loader(opt0);
            startup.model_load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - load_start).count();
            if (!owned_local_instance) {
                throw std::runtime_error("DistributedExecutionDriver: model_loader returned null");
            }
            if (opt0.enable_warmup) {
                // P1-5: World barrier after weight load so disk-load skew never pollutes warmup timing.
                local_bootstrap.barrier(0x5741524DU, std::max(cfg.connect_timeout_ms, 120000));
                startup.warmup = owned_local_instance->warmup(model::ModelWarmupOptions{.enabled = true});
                const auto& wrep = startup.warmup;
                log::info("dist_driver",
                          "rank 0 warmup completed in " +
                              std::to_string(static_cast<std::int64_t>(wrep.total_ms)) +
                              " ms (prefill=" +
                              std::to_string(static_cast<std::int64_t>(wrep.prefill_ms)) +
                              " ms, graphs=" + std::to_string(wrep.graphs_captured) + "/" +
                              std::to_string(static_cast<std::int64_t>(wrep.decode_graph_ms)) +
                              " ms, vision=" +
                              std::to_string(static_cast<std::int64_t>(wrep.vision_ms)) + " ms)");
            }
            local_backend = &owned_local_instance->execution_backend();
            const auto& r0_desc = owned_local_instance->descriptor();
            cfg.rank0_hardware.device_id = opt0.device_id;
            const auto inventory =
                describe_rank(std::move(cfg.rank0_hardware), topo.rank(0), r0_desc,
                              opt0.comm_backend, startup.model_load_ms, startup.warmup);
            startup.ranks = exchange_rank_inventory(local_bootstrap, world_size, inventory,
                                                    cfg.connect_timeout_ms);

            if (r0_desc.model_spec.vocab_size > 0U) {
                full_mask_words = (r0_desc.model_spec.vocab_size + 31U) / 32U;
            }
            if (!r0_desc.pd_layout.architecture.empty() && !pd_rank_layouts.empty()) {
                pd_rank_layouts[0] = r0_desc.pd_layout;
            }

            // 7. Wait for WorkerAckOp::Ready from every worker rank (fail fast on error/death)
            const auto ready_deadline = std::chrono::steady_clock::now() +
                                        std::chrono::milliseconds(cfg.connect_timeout_ms);
            while (ready_ranks.size() < worker_ranks.size()) {
                drain_bus_acks();
                if (!fatal_error.empty()) { throw std::runtime_error(fatal_error); }
                const auto dead = launcher.poll_exited();
                if (!dead.empty()) {
                    throw std::runtime_error("DistributedExecutionDriver: worker exited during init: " +
                                             dead[0].label + " (status=" +
                                             std::to_string(dead[0].exit_status) + " sig=" +
                                             std::to_string(dead[0].term_signal) + ")");
                }
                for (auto r : worker_ranks) {
                    if (!bus->peer_alive(r)) {
                        throw std::runtime_error("DistributedExecutionDriver: worker rank " +
                                                 std::to_string(r) +
                                                 " disconnected before signaling Ready");
                    }
                }
                if (std::chrono::steady_clock::now() >= ready_deadline) {
                    throw std::runtime_error(
                        "DistributedExecutionDriver: timed out waiting for worker Ready (" +
                        std::to_string(ready_ranks.size()) + "/" +
                        std::to_string(worker_ranks.size()) + " ready)");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (media_hub && r0_desc.vision_enabled)
                media_hub->wait_connected(std::chrono::milliseconds(cfg.connect_timeout_ms));
            else
                media_hub.reset();
            bool all_pd = cfg.rank0_options.pd_transfer.enabled && !pd_rank_layouts.empty();
            for (const auto& ep : pd_rank_layouts) {
                if (!ep.has_value()) { all_pd = false; break; }
            }
            if (all_pd) {
                model::PdInstanceLayout inst{};
                inst.topology         = topo;
                inst.logical_abi_hash = pd_rank_layouts[0]->logical_abi_hash;
                inst.draft_abi_hash   = pd_rank_layouts[0]->draft_abi_hash;
                inst.block_tokens     = pd_rank_layouts[0]->block_tokens;
                inst.rank_layouts.reserve(pd_rank_layouts.size());
                for (const auto& ep : pd_rank_layouts) { inst.rank_layouts.push_back(*ep); }
                full_pd_layout = std::move(inst);
            }
            log::info("dist_driver", "all " + std::to_string(world_size) +
                                         " ranks ready on two-tier control plane");
        } catch (...) {
            if (coordinator) { coordinator->abort_all(); }
            local_bootstrap.close();
            owned_local_instance.reset();
            launcher.teardown_all(2000);
            media_hub.reset();
            if (coordinator) { coordinator->stop(); }
            throw;
        }
    }

    ~Impl() {
        // Two-phase EPLB shutdown: retire outbound transfer reads and close all imported IPC
        // mappings across every EP rank BEFORE any rank destroys its exported transfer arena.
        try {
            if (bus != nullptr && world_size > 1U && fatal_error.empty()) {
                const auto qseq = next_ctrl_seq++;
                const std::vector<std::byte> qmsg{static_cast<std::byte>(ControlOp::EplbQuiesce)};
                bus->broadcast_step(qseq, qmsg, {});
                if (local_backend != nullptr) { local_backend->quiesce_eplb_transfers(); }
                std::unordered_set<std::uint32_t> quiesced_ranks;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (quiesced_ranks.size() + 1U < world_size &&
                       std::chrono::steady_clock::now() < deadline) {
                    const auto acks = bus->poll_acks();
                    for (const auto& ack : acks) {
                        if (!ack.payload.empty() &&
                            static_cast<WorkerAckOp>(static_cast<std::uint8_t>(ack.payload[0])) ==
                                WorkerAckOp::EplbQuiesced) {
                            quiesced_ranks.insert(ack.rank);
                        }
                    }
                    if (quiesced_ranks.size() + 1U < world_size) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
            } else if (local_backend != nullptr) {
                local_backend->quiesce_eplb_transfers();
            }
        } catch (...) {}
        try {
            if (bus != nullptr) {
                const std::vector<std::byte> bye{static_cast<std::byte>(ControlOp::Shutdown)};
                bus->broadcast_step(next_ctrl_seq++, bye, {});
            }
        } catch (...) {}
        owned_local_instance.reset();
        local_bootstrap.close();
        launcher.teardown_all(2500);
        media_hub.reset();
        owned_hbus.reset();
        owned_remote_tx.reset();
        owned_mux_client.reset();
        owned_local_shm.reset();
        if (coordinator) { coordinator->stop(); }
    }

    void record_fatal(std::string msg) {
        if (fatal_error.empty()) {
            fatal_error = std::move(msg);
            for (const auto& [id, tx] : pending_pd_txs) {
                failed_pulls.push_back({id, false, false, tx.bytes, tx.max_ms, tx.backend,
                                        fatal_error});
            }
            pending_pd_txs.clear();
            for (const auto& [id, tx] : pending_arena_txs) {
                arena_results.push_back({id, false, false, fatal_error});
            }
            pending_arena_txs.clear();
            if (coordinator) { coordinator->abort_all(); }
        }
    }

    // Serialized by bus_mu. The backend's now_ns may be a simulated clock and
    // must not control detection of a real worker exit.
    void check_liveness_if_due() {
        const auto now = std::chrono::steady_clock::now();
        if (now < next_liveness_check) { return; }
        next_liveness_check = now + std::chrono::milliseconds(50);
        check_liveness();
    }

    void check_liveness() {
        if (!fatal_error.empty()) { return; }
        const auto dead = launcher.poll_exited();
        if (!dead.empty()) {
            record_fatal("DistributedExecutionDriver: child exited unexpectedly (" + dead[0].label +
                         ", status=" + std::to_string(dead[0].exit_status) +
                         ", sig=" + std::to_string(dead[0].term_signal) + ")");
            return;
        }
        for (auto r : worker_ranks) {
            if (!bus->peer_alive(r)) {
                record_fatal("DistributedExecutionDriver: worker rank " + std::to_string(r) +
                             " disconnected");
                return;
            }
        }
        if (media_hub) {
            for (std::uint32_t dp = 1U; dp < topo.config.dp_size; ++dp) {
                if (!media_hub->peer_alive(dp)) {
                    record_fatal("DistributedExecutionDriver: DP " + std::to_string(dp) +
                                 " vision media channel disconnected");
                    return;
                }
            }
        }
    }

    std::vector<std::uint64_t> arena_success_ids;

    void poll_arena_locked() {
        drain_bus_acks();
        check_liveness_if_due();
        if (pending_arena_txs.empty()) return;
        for (auto tid : local_backend->poll_arena_transfers()) {
            auto it = pending_arena_txs.find(tid);
            if (it != pending_arena_txs.end()) it->second.local_done = true;
        }
        for (auto it = pending_arena_txs.begin(); it != pending_arena_txs.end();) {
            if (!it->second.local_done || !it->second.pending_ranks.empty()) {
                ++it;
                continue;
            }
            if (it->second.structured) arena_results.push_back({it->first, true, true, {}});
            else arena_success_ids.push_back(it->first);
            it = pending_arena_txs.erase(it);
        }
    }

    void drain_bus_acks() {
        std::vector<engine::WorkerAck> acks;
        try {
            acks = bus->poll_acks();
        } catch (const std::exception& ex) {
            record_fatal(std::string("DistributedExecutionDriver polling workers failed: ") + ex.what());
            return;
        }
        for (const auto& ack : acks) {
            if (ack.payload.empty()) { continue; }
            const auto op   = static_cast<WorkerAckOp>(static_cast<std::uint8_t>(ack.payload[0]));
            const auto body = std::span<const std::byte>(ack.payload.data() + 1U,
                                                         ack.payload.size() - 1U);
            try {
                switch (op) {
                    case WorkerAckOp::Ready: {
                        ready_ranks.insert(ack.rank);
                        if (body.size() >= 8U && ack.rank < rank_mask_plans.size()) {
                            std::size_t pos                     = 0;
                            rank_mask_plans[ack.rank].word_begin = read_u32(body, pos);
                            rank_mask_plans[ack.rank].word_count = read_u32(body, pos);
                            rank_mask_plans[ack.rank].reported   = true;
                            if (pos + 4U <= body.size()) {
                                const auto ep_blob = read_blob(body, pos);
                                if (!ep_blob.empty() && ack.rank < pd_rank_layouts.size()) {
                                    pd_rank_layouts[ack.rank] =
                                        model::decode_pd_endpoint_layout(ep_blob);
                                }
                            }
                        }
                        break;
                    }
                    case WorkerAckOp::StepOutcome: {
                        auto outcome = engine::decode_step_outcome(body);
                        if (!outcome.ok()) {
                            outcome.error = "worker rank " + std::to_string(ack.rank) +
                                            " error: " + outcome.error;
                            record_fatal(outcome.error);
                        }
                        remote_outcomes.emplace_back(ack.rank, std::move(outcome));
                        break;
                    }
                    case WorkerAckOp::DecisionNeeded:
                        remote_decisions.push_back(engine::decode_decision_needed(body));
                        break;
                    case WorkerAckOp::WorkerError: {
                        std::size_t pos = 0;
                        const std::string emsg = read_str(body, pos);
                        record_fatal("worker rank " + std::to_string(ack.rank) + " error: " + emsg);
                        break;
                    }
                    case WorkerAckOp::TransferDone: {
                        std::size_t pos        = 0;
                        const std::uint64_t tid = read_u64(body, pos);
                        if (auto it = pending_arena_txs.find(tid); it != pending_arena_txs.end()) {
                            it->second.pending_ranks.erase(ack.rank);
                        }
                        break;
                    }
                    case WorkerAckOp::InboundDrain: {
                        std::size_t pos = 0;
                        const auto rpc = read_u64(body, pos);
                        const auto status = static_cast<model::InboundDrainStatus>(read_u8(body, pos));
                        auto it = pending_drains.find(rpc);
                        if (it != pending_drains.end() && it->second.pending_ranks.erase(ack.rank)) {
                            it->second.drained &= status == model::InboundDrainStatus::Drained;
                        }
                        break;
                    }
                    case WorkerAckOp::PdReply: {
                        std::size_t pos          = 0;
                        const std::uint64_t rpc  = read_u64(body, pos);
                        PdRpcReply rep{};
                        rep.ok      = (read_u8(body, pos) != 0U);
                        rep.error   = read_str(body, pos);
                        rep.payload = read_blob(body, pos);
                        if (auto it = pd_rpc_replies.find(rpc); it != pd_rpc_replies.end())
                            it->second = std::move(rep);
                        break;
                    }
                    case WorkerAckOp::PdTransferDone: {
                        std::size_t pos         = 0;
                        const std::uint64_t tid = read_u64(body, pos);
                        const bool ok           = (read_u8(body, pos) != 0U);
                        const bool retired      = (read_u8(body, pos) != 0U);
                        const std::size_t bytes = static_cast<std::size_t>(read_u64(body, pos));
                        const double dur_ms     = read_f64(body, pos);
                        const std::string be    = read_str(body, pos);
                        const std::string err   = read_str(body, pos);
                        if (auto it = pending_pd_txs.find(tid); it != pending_pd_txs.end()) {
                            auto& pt = it->second;
                            if (!ok) {
                                pt.all_ok = false;
                                if (pt.error.empty()) { pt.error = err; }
                            }
                            if (!retired) { pt.all_retired = false; }
                            pt.bytes += bytes;
                            if (dur_ms > pt.max_ms) { pt.max_ms = dur_ms; }
                            if (pt.backend.empty() && !be.empty()) { pt.backend = be; }
                            pt.pending_ranks.erase(ack.rank);
                        }
                        break;
                    }
                    case WorkerAckOp::EplbQuiesced:
                        break;
                }
            } catch (const std::exception& ex) {
                record_fatal("decode ack from rank " + std::to_string(ack.rank) +
                             " failed: " + ex.what());
            }
        }
    }

    bool try_broadcast_control_locked(std::span<const std::byte> frame,
                                      std::span<const engine::RankDelta> deltas = {}) {
        check_liveness_if_due();
        if (!fatal_error.empty()) { return false; }
        try {
            bus->broadcast_step(next_ctrl_seq++, frame, deltas);
            return true;
        } catch (const std::exception& ex) {
            check_liveness();
            record_fatal(std::string("DistributedExecutionDriver broadcast failed: ") + ex.what());
            return false;
        }
    }

    bool try_broadcast_control(std::span<const std::byte> frame,
                               std::span<const engine::RankDelta> deltas = {}) {
        std::lock_guard lk(bus_mu);
        return try_broadcast_control_locked(frame, deltas);
    }

    // Each bitmap in a delta is a length-prefixed sequence of shard-local words.
    // The final shard may extend into vocabulary padding.
    static void slice_mask_columns(std::span<const std::uint32_t> words, std::uint32_t cols,
                                   const RankMaskPlan& plan, std::vector<std::byte>& out) {
        if (words.empty()) {
            append_u32(out, 0U);
            return;
        }
        const auto stride = words.size() / cols;
        const auto begin  = std::min<std::size_t>(plan.word_begin, stride);
        const auto avail  = std::min<std::size_t>(plan.word_count, stride - begin);
        append_u32(out, cols * plan.word_count);
        for (std::size_t c = 0; c < cols; ++c) {
            const auto off = out.size();
            out.resize(off + plan.word_count * sizeof(std::uint32_t));
            std::memcpy(out.data() + off, words.data() + c * stride + begin,
                        avail * sizeof(std::uint32_t));
        }
    }

    void process_outcome(std::uint32_t rank, model::StepOutcome&& o,
                         std::vector<model::StepOutcome>& emit) {
        lockstep->observe_ack(rank, o.eplb_ack);
        if (!o.ok()) {
            std::lock_guard lk(bus_mu);
            record_fatal(o.error);
            fatal_emitted = true;
            emit.push_back(std::move(o));
            return;
        }
        if (o.tokens_ready) {
            if (is_token_authority(rank, o.replica_id)) {
                model::StepOutcome tok_only = o;
                tok_only.device_retired     = false;
                emit.push_back(std::move(tok_only));
            }
        }
        if (o.device_retired) {
            const StepReplicaKey key{o.step_id, o.replica_id};
            auto it = pending_retires.find(key);
            if (it == pending_retires.end()) {
                emit.push_back(std::move(o));
                return;
            }
            auto& pr          = it->second;
            pr.max_compute_ep = std::max(pr.max_compute_ep, o.completed_epochs.compute_epoch);
            pr.max_done_ns    = std::max(pr.max_done_ns, o.completed_ns);
            if (o.timing.present) {
                pr.timing_present      = true;
                pr.max_stage_launch_ns = std::max(pr.max_stage_launch_ns, o.timing.stage_launch_ns);
                const auto gpu_ns      = o.timing.gpu_active_ns;
                pr.max_gpu_active_ns   = std::max(pr.max_gpu_active_ns, gpu_ns);
                if (gpu_ns && (!pr.min_gpu_active_ns || gpu_ns < pr.min_gpu_active_ns))
                    pr.min_gpu_active_ns = gpu_ns;
            }
            if (pr.remaining > 0U) { --pr.remaining; }
            if (pr.remaining == 0U) {
                model::StepOutcome ret{};
                ret.step_id                        = o.step_id;
                ret.flight_slot                    = pr.flight_slot;
                ret.replica_id                     = o.replica_id;
                ret.completed_ns                   = pr.max_done_ns;
                ret.tokens_ready                   = false;
                ret.device_retired                 = true;
                ret.completed_epochs.compute_epoch = pr.max_compute_ep;
                if (pr.timing_present) {
                    ret.timing.present         = true;
                    ret.timing.control_wire_ns = pr.control_wire_ns;
                    ret.timing.stage_launch_ns = pr.max_stage_launch_ns;
                    ret.timing.gpu_active_ns     = pr.max_gpu_active_ns;
                    ret.timing.min_gpu_active_ns = pr.min_gpu_active_ns;
                }
                pending_retires.erase(it);
                emit.push_back(std::move(ret));
            }
        }
    }
};

DistributedExecutionDriver::DistributedExecutionDriver(DistributedDriverConfig config,
                                                       ModelLoaderFn model_loader)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(model_loader))) {}

DistributedExecutionDriver::DistributedExecutionDriver(model::ExecutionTopology topology,
                                                       model::ExecutionBackend& local_backend,
                                                       engine::ControlBus& bus,
                                                       std::vector<std::uint32_t> worker_ranks)
    : impl_(std::make_unique<Impl>(std::move(topology), local_backend, bus,
                                   std::move(worker_ranks))) {}

DistributedExecutionDriver::~DistributedExecutionDriver() = default;

void DistributedExecutionDriver::on_execution_thread_start() {
    impl_->local_backend->on_execution_thread_start();
}

void DistributedExecutionDriver::set_step_timing_enabled(bool enabled) {
    impl_->step_timing_enabled.store(enabled, std::memory_order_relaxed);
    impl_->local_backend->set_step_timing_enabled(enabled);
    std::vector<std::byte> frame;
    frame.reserve(2U);
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::SetStepTiming));
    append_u8(frame, enabled ? 1U : 0U);
    (void)impl_->try_broadcast_control(frame);
}

bool DistributedExecutionDriver::step_timing_enabled() const noexcept {
    return impl_->step_timing_enabled.load(std::memory_order_relaxed);
}

void DistributedExecutionDriver::submit_envelope(const model::CollectiveEnvelope& input) {
    const bool timing_enabled = impl_->step_timing_enabled.load(std::memory_order_relaxed);
    const std::uint64_t wire_t0_ns = timing_enabled ? now_steady_ns() : 0ULL;
    auto pending = impl_->lockstep->take_directives();
    auto tokens = input.global_active_tokens;
    if (!tokens) {
        for (const auto& cmd : input.replica_commands) {
            if (cmd.mode == model::StepMode::ZeroSource) { continue; }
            for (const auto& work : cmd.work) {
                tokens += (work.kind == model::SequenceWorkKind::SpecVerify)
                              ? (work.token_count + work.draft_budget)
                              : work.token_count;
            }
        }
    }
    std::optional<model::CollectiveEnvelope> updated;
    if (tokens != input.global_active_tokens || !pending.empty()) {
        updated = input;
        updated->global_active_tokens = tokens;
        for (auto& d : pending) updated->eplb_directives.push_back(std::move(d));
    }
    const auto& envelope = updated ? *updated : input;
    bool any_mask = false, any_prompt_bitmap = false;
    for (const auto& rc : envelope.replica_commands) {
        for (const auto& w : rc.work) {
            any_mask |= !w.grammar_mask.empty();
            any_prompt_bitmap |= !w.prompt_bitmap.empty();
        }
    }

    std::vector<std::byte> enc;
    std::vector<engine::RankDelta> deltas;

    if ((any_mask || any_prompt_bitmap) && impl_->all_workers_reported_mask_plan()) {
        // Every vocabulary shard needs the masks of all replicas in its group.
        model::CollectiveEnvelope stripped = envelope;
        for (auto& rc : stripped.replica_commands) {
            for (auto& w : rc.work) {
                w.grammar_mask.clear();
                w.grammar_mask_word_begin = 0;
                w.prompt_bitmap.clear();
                w.prompt_bitmap_word_begin = 0;
            }
        }
        enc = engine::encode_collective_envelope(stripped);

        deltas.reserve(impl_->worker_ranks.size());
        for (std::uint32_t r : impl_->worker_ranks) {
            const auto& plan = impl_->rank_mask_plans[r];
            if (plan.word_count == 0U) continue;
            std::vector<std::byte> dbuf;
            append_u8(dbuf, 1U); // Envelope bitmaps share a shard origin.
            append_u32(dbuf, plan.word_begin);
            const std::size_t count_off = dbuf.size();
            append_u32(dbuf, 0U);
            std::uint32_t entries = 0U;
            for (std::uint32_t ci = 0; ci < envelope.replica_commands.size(); ++ci) {
                const auto& rc = envelope.replica_commands[ci];
                if (!plan.serves_replica(rc.replica_id)) continue;
                const std::uint32_t w_cap = std::max<std::uint32_t>(1U, rc.verify_width);
                for (std::uint32_t wi = 0; wi < rc.work.size(); ++wi) {
                    const auto& w = rc.work[wi];
                    if (w.grammar_mask.empty() && w.prompt_bitmap.empty()) continue;
                    const auto full_words = impl_->full_mask_words != 0U
                                                ? impl_->full_mask_words
                                                : w.prompt_bitmap.size();
                    const auto cols = full_words && w.grammar_mask.size() >= full_words
                                          ? static_cast<std::uint32_t>(w.grammar_mask.size() / full_words)
                                          : 1U + std::min(w.draft_budget, w_cap - 1U);
                    append_u32(dbuf, ci);
                    append_u32(dbuf, wi);
                    Impl::slice_mask_columns(w.grammar_mask, cols, plan, dbuf);
                    Impl::slice_mask_columns(w.prompt_bitmap, 1U, plan, dbuf);
                    ++entries;
                }
            }
            if (entries > 0U) {
                std::memcpy(dbuf.data() + count_off, &entries, sizeof(entries));
                deltas.push_back({r, std::move(dbuf)});
            }
        }
    } else {
        enc = engine::encode_collective_envelope(envelope);
    }

    std::vector<std::byte> frame;
    frame.reserve(1U + enc.size());
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::Envelope));
    frame.insert(frame.end(), enc.begin(), enc.end());

    // Fan out to local SHM + remote NodeProxy first so transit overlaps local Rank 0 CPU prep.
    // Never throw across EngineRuntime thread on peer death; emit async error StepOutcome instead.
    if (!impl_->try_broadcast_control(frame, deltas)) {
        for (const auto& rc : envelope.replica_commands) {
            model::StepOutcome err{};
            err.step_id        = envelope.step_id;
            err.flight_slot    = envelope.flight_slot;
            err.replica_id     = rc.replica_id;
            err.completed_ns   = now_steady_ns();
            err.tokens_ready   = true;
            err.device_retired = true;
            err.error          = impl_->fatal_error;
            impl_->local_error_outcomes.push_back(std::move(err));
        }
        return;
    }

    std::uint64_t control_wire_ns = 0ULL;
    if (timing_enabled) {
        const std::uint64_t wire_t1_ns = now_steady_ns();
        control_wire_ns = (wire_t1_ns >= wire_t0_ns) ? (wire_t1_ns - wire_t0_ns) : 0ULL;
    }

    for (const auto& rc : envelope.replica_commands) {
        const std::uint32_t cnt =
            (rc.replica_id < impl_->replica_member_counts.size())
                ? impl_->replica_member_counts[rc.replica_id]
                : 1U;
        impl_->pending_retires[StepReplicaKey{envelope.step_id, rc.replica_id}] =
            Impl::PendingRetire{.remaining       = cnt,
                                .flight_slot     = envelope.flight_slot,
                                .control_wire_ns = control_wire_ns,
                                .timing_present  = timing_enabled};
    }
    impl_->local_backend->submit_envelope(envelope);
}

std::vector<model::DecisionNeeded>
DistributedExecutionDriver::poll_decisions(std::uint64_t now_ns) {
    auto out = impl_->local_backend->poll_decisions(now_ns);
    std::lock_guard lk(impl_->bus_mu);
    impl_->drain_bus_acks();
    while (!impl_->remote_decisions.empty()) {
        out.push_back(std::move(impl_->remote_decisions.front()));
        impl_->remote_decisions.pop_front();
    }
    return out;
}

void DistributedExecutionDriver::submit_decisions(const model::DecisionBatch& batch) {
    bool any_mask = false;
    for (const auto& inp : batch.inputs) {
        if (!inp.grammar_mask.empty()) {
            any_mask = true;
            break;
        }
    }

    std::vector<std::byte> enc;
    std::vector<engine::RankDelta> deltas;

    if (any_mask && impl_->all_workers_reported_mask_plan()) {
        model::DecisionBatch stripped = batch;
        for (auto& inp : stripped.inputs) {
            inp.grammar_mask.clear();
            inp.grammar_mask_word_begin = 0;
        }
        enc = engine::encode_decision_batch(stripped);

        deltas.reserve(impl_->worker_ranks.size());
        for (std::uint32_t r : impl_->worker_ranks) {
            const auto& plan = impl_->rank_mask_plans[r];
            if (plan.word_count == 0U || !plan.serves_replica(batch.replica_id)) continue;
            std::vector<std::byte> dbuf;
            append_u8(dbuf, 2U); // DecisionBatch grammar mask delta
            append_u32(dbuf, plan.word_begin);
            const std::size_t count_off = dbuf.size();
            append_u32(dbuf, 0U);
            std::uint32_t entries = 0U;
            for (std::uint32_t ii = 0; ii < batch.inputs.size(); ++ii) {
                const auto& inp = batch.inputs[ii];
                if (inp.grammar_mask.empty()) continue;
                const std::uint32_t cols =
                    static_cast<std::uint32_t>(inp.approved_drafts.size()) + 1U;
                append_u32(dbuf, ii);
                Impl::slice_mask_columns(inp.grammar_mask, cols, plan, dbuf);
                ++entries;
            }
            if (entries > 0U) {
                std::memcpy(dbuf.data() + count_off, &entries, sizeof(entries));
                deltas.push_back({r, std::move(dbuf)});
            }
        }
    } else {
        enc = engine::encode_decision_batch(batch);
    }

    std::vector<std::byte> frame;
    frame.reserve(1U + enc.size());
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::DecisionBatch));
    frame.insert(frame.end(), enc.begin(), enc.end());

    if (!impl_->try_broadcast_control(frame, deltas)) { return; }
    impl_->local_backend->submit_decisions(batch);
}

std::vector<model::StepOutcome> DistributedExecutionDriver::poll_outcomes(std::uint64_t now_ns) {
    std::vector<model::StepOutcome> emit;
    auto loc = impl_->local_backend->poll_outcomes(now_ns);
    auto& rem = impl_->polled_outcomes;
    {
        std::lock_guard lk(impl_->bus_mu);
        impl_->drain_bus_acks();
        impl_->check_liveness_if_due();
        rem.swap(impl_->remote_outcomes);
    }
    for (auto& o : loc) { impl_->process_outcome(0U, std::move(o), emit); }
    for (auto& [rk, o] : rem) { impl_->process_outcome(rk, std::move(o), emit); }
    rem.clear();

    while (!impl_->local_error_outcomes.empty()) {
        emit.push_back(std::move(impl_->local_error_outcomes.front()));
        impl_->local_error_outcomes.pop_front();
        impl_->fatal_emitted = true;
    }

    std::lock_guard lk(impl_->bus_mu);
    if (!impl_->fatal_error.empty()) {
        if (!impl_->pending_retires.empty()) {
            for (const auto& [k, pr] : impl_->pending_retires) {
                model::StepOutcome err{};
                err.step_id        = k.step_id;
                err.flight_slot    = pr.flight_slot;
                err.replica_id     = k.replica_id;
                err.completed_ns   = now_ns;
                err.tokens_ready   = true;
                err.device_retired = true;
                err.error          = impl_->fatal_error;
                emit.push_back(std::move(err));
            }
            impl_->pending_retires.clear();
            impl_->fatal_emitted = true;
        } else if (!impl_->fatal_emitted) {
            impl_->fatal_emitted = true;
            model::StepOutcome err{};
            err.completed_ns = now_ns;
            err.error        = impl_->fatal_error;
            emit.push_back(std::move(err));
        }
    }
    return emit;
}

void DistributedExecutionDriver::on_refit_weights(std::uint64_t new_weight_epoch) {
    std::vector<std::byte> frame;
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::RefitWeights));
    append_u64(frame, new_weight_epoch);
    if (!impl_->try_broadcast_control(frame)) { return; }
    impl_->local_backend->on_refit_weights(new_weight_epoch);
}

void DistributedExecutionDriver::on_release_sequence(std::uint32_t replica_id,
                                                     context::SequenceId seq_id) {
    std::vector<std::byte> frame;
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::ReleaseSequence));
    append_u32(frame, replica_id);
    append_u64(frame, seq_id);
    if (!impl_->try_broadcast_control(frame)) { return; }
    impl_->local_backend->on_release_sequence(replica_id, seq_id);
}

bool DistributedExecutionDriver::submit_arena_transfer(
    std::uint64_t transfer_id, std::span<const context::TransferCopy> copies,
    std::uint32_t replica_id) {
    return submit_arena_shards(transfer_id, copies, {}, replica_id);
}

bool DistributedExecutionDriver::submit_arena_shards(
    std::uint64_t transfer_id, std::span<const context::TransferCopy> copies,
    std::span<const std::uint32_t> cp_ends, std::uint32_t replica_id) {
    auto local_copies = [&](std::uint32_t rank) -> std::span<const context::TransferCopy> {
        const auto& coord = impl_->topo.rank(rank);
        if (coord.dp.rank != replica_id) return {};
        if (cp_ends.empty()) return copies;
        const auto c = coord.kv_cp.rank;
        const auto begin = c ? cp_ends[c - 1] : 0U;
        return copies.subspan(begin, cp_ends[c] - begin);
    };

    Impl::PendingArenaTx tx{};
    tx.structured = !cp_ends.empty();
    std::vector<engine::RankDelta> deltas;
    for (const auto r : impl_->worker_ranks) {
        const auto shard = local_copies(r);
        if (shard.empty()) continue;
        tx.pending_ranks.insert(r);
        auto& frame = deltas.emplace_back(r, std::vector<std::byte>{}).payload;
        frame.reserve(16U + shard.size() * 30U);
        append_u64(frame, transfer_id);
        append_u32(frame, replica_id);
        append_u32(frame, static_cast<std::uint32_t>(shard.size()));
        for (const auto& c : shard) {
            append_u8(frame, static_cast<std::uint8_t>(c.src_tier));
            append_u8(frame, static_cast<std::uint8_t>(c.dst_tier));
            append_u32(frame, c.track_id);
            append_u64(frame, c.src_offset);
            append_u64(frame, c.dst_offset);
            append_u64(frame, static_cast<std::uint64_t>(c.bytes));
        }
    }

    std::lock_guard lk(impl_->bus_mu);
    if (!impl_->fatal_error.empty()) return false;
    const auto local = local_copies(0);
    tx.local_done = local.empty();
    if (!local.empty() &&
        !impl_->local_backend->submit_arena_transfer(transfer_id, local, replica_id)) return false;
    impl_->pending_arena_txs.emplace(transfer_id, std::move(tx));
    if (!deltas.empty()) {
        const std::byte op{static_cast<std::uint8_t>(ControlOp::ArenaTransfer)};
        // A partial broadcast may already have posted DMA. Fatal settlement owns the result.
        (void)impl_->try_broadcast_control_locked({&op, 1}, deltas);
    }
    return true;
}

std::vector<std::uint64_t> DistributedExecutionDriver::poll_arena_transfers() {
    std::vector<std::uint64_t> completed;
    std::lock_guard lk(impl_->bus_mu);
    impl_->poll_arena_locked();
    completed.swap(impl_->arena_success_ids);
    return completed;
}

std::vector<engine::ArenaTransferResult> DistributedExecutionDriver::poll_arena_transfer_results() {
    std::vector<engine::ArenaTransferResult> completed;
    std::lock_guard lk(impl_->bus_mu);
    impl_->poll_arena_locked();
    completed.swap(impl_->arena_results);
    return completed;
}

std::optional<model::PdInstanceLayout> DistributedExecutionDriver::pd_instance_layout() const {
    if (impl_->full_pd_layout.has_value()) { return impl_->full_pd_layout; }
    return impl_->local_backend->pd_instance_layout();
}

std::vector<std::byte> DistributedExecutionDriver::pd_transport_caps() const {
    return impl_->local_backend->pd_transport_caps();
}

std::string DistributedExecutionDriver::pd_select_preferred_backend(
    context::StorageTier tier, std::span<const std::byte> caps,
    std::span<const std::string> exclude) const {
    return impl_->local_backend->pd_select_preferred_backend(tier, caps, exclude);
}

namespace {
std::vector<std::byte> execute_handshake(model::ExecutionBackend& be, ControlOp op,
                                         const model::PdHandshake& h) {
    if (op == ControlOp::PdPrepareOffer)
        return be.pd_prepare_connect_offer(h.local_rank, h.local, h.remote, h.tier,
                                           h.backend_filter);
    if (op == ControlOp::PdAcceptPeer)
        return be.pd_accept_peer(h.local_rank, h.local, h.remote, h.tier, h.blob);
    if (op == ControlOp::PdAbortOffer) {
        be.pd_abort_pending_offer(h.local_rank, h.remote, h.tier);
        return {};
    }
    auto chosen = be.pd_connect_peer(h.local_rank, h.local, h.remote, h.tier, h.blob);
    auto bytes  = std::as_bytes(std::span(chosen));
    return {bytes.begin(), bytes.end()};
}
} // namespace

void DistributedExecutionDriver::handshake(ControlOp op, std::span<model::PdHandshake> batch) {
    // A single bus sequence delivers every rank's work before rank zero starts.
    std::map<std::uint64_t, model::PdHandshake*> pending;
    std::map<std::uint32_t, std::vector<std::byte>> frames;
    std::unique_lock lock(impl_->bus_mu);

    struct Cleanup {
        Impl& impl;
        decltype(pending)& ids;

        ~Cleanup() {
            for (auto [id, _] : ids) impl.pd_rpc_replies.erase(id);
        }
    } cleanup{*impl_, pending};

    for (auto& h : batch)
        if (h.local_rank) {
            auto id     = impl_->next_pd_rpc_id++;
            pending[id] = &h;
            impl_->pd_rpc_replies.try_emplace(id);
            auto& frame = frames[h.local_rank];
            append_u64(frame, id);
            for (const auto& peer : {h.local, h.remote}) {
                append_u64(frame, peer.instance_id);
                append_u64(frame, peer.incarnation_epoch);
                append_u32(frame, peer.global_rank);
            }
            append_u8(frame, static_cast<std::uint8_t>(h.tier));
            append_str(frame, h.backend_filter);
            append_blob(frame, h.blob);
        }
    if (!frames.empty()) {
        std::vector<engine::RankDelta> deltas;
        for (auto& [rank, frame] : frames) deltas.push_back({rank, std::move(frame)});
        const std::byte tag{static_cast<std::uint8_t>(op)};
        if (!impl_->try_broadcast_control_locked({&tag, 1}, deltas))
            throw std::runtime_error("PD handshake broadcast failed: " + impl_->fatal_error);
    }
    auto apply = [&](model::PdHandshake& h, std::vector<std::byte> payload) {
        if (op == ControlOp::PdConnectPeer) {
            h.backend_filter.assign(reinterpret_cast<const char*>(payload.data()), payload.size());
            impl_->connected_pd_peers.insert({h.local_rank, h.remote, h.tier});
        } else
            h.blob = std::move(payload);
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    std::string error;
    for (auto& h : batch)
        if (!h.local_rank) {
            lock.unlock();
            try {
                auto result = execute_handshake(*impl_->local_backend, op, h);
                lock.lock();
                apply(h, std::move(result));
            } catch (const std::exception& e) {
                if (!lock.owns_lock()) lock.lock();
                if (error.empty()) error = e.what();
            }
        }
    while (!pending.empty()) {
        impl_->drain_bus_acks();
        impl_->check_liveness_if_due();
        if (!impl_->fatal_error.empty()) throw std::runtime_error(impl_->fatal_error);
        for (auto it = pending.begin(); it != pending.end();) {
            auto& rep = impl_->pd_rpc_replies.at(it->first);
            if (!rep) {
                ++it;
                continue;
            }
            if (rep->ok)
                apply(*it->second, std::move(rep->payload));
            else if (error.empty())
                error = rep->error;
            impl_->pd_rpc_replies.erase(it->first);
            it = pending.erase(it);
        }
        if (pending.empty()) break;
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("PD worker handshake timed out");
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        lock.lock();
    }
    if (!error.empty()) throw std::runtime_error(error);
}

void DistributedExecutionDriver::pd_prepare_connect_offers(std::span<model::PdHandshake> batch) {
    handshake(ControlOp::PdPrepareOffer, batch);
}

void DistributedExecutionDriver::pd_accept_peers(std::span<model::PdHandshake> batch) {
    handshake(ControlOp::PdAcceptPeer, batch);
}

void DistributedExecutionDriver::pd_connect_peers(std::span<model::PdHandshake> batch) {
    handshake(ControlOp::PdConnectPeer, batch);
}

void DistributedExecutionDriver::pd_abort_pending_offer(std::uint32_t rank,
                                                        const model::PdPeerHandle& remote,
                                                        context::StorageTier tier) {
    model::PdHandshake h{rank, {}, remote, tier};
    handshake(ControlOp::PdAbortOffer, {&h, 1});
}

std::vector<std::byte> DistributedExecutionDriver::pd_prepare_connect_offer(
    std::uint32_t rank, const model::PdPeerHandle& local, const model::PdPeerHandle& remote,
    context::StorageTier tier, std::string_view filter) {
    model::PdHandshake h{rank, local, remote, tier, std::string(filter)};
    pd_prepare_connect_offers({&h, 1});
    return std::move(h.blob);
}

std::vector<std::byte> DistributedExecutionDriver::pd_accept_peer(
    std::uint32_t rank, const model::PdPeerHandle& local, const model::PdPeerHandle& remote,
    context::StorageTier tier, std::span<const std::byte> offer) {
    model::PdHandshake h{rank, local, remote, tier, {}, {offer.begin(), offer.end()}};
    pd_accept_peers({&h, 1});
    return std::move(h.blob);
}

std::string DistributedExecutionDriver::pd_connect_peer(std::uint32_t rank,
                                                        const model::PdPeerHandle& local,
                                                        const model::PdPeerHandle& remote,
                                                        context::StorageTier tier,
                                                        std::span<const std::byte> answer) {
    model::PdHandshake h{rank, local, remote, tier, {}, {answer.begin(), answer.end()}};
    pd_connect_peers({&h, 1});
    return std::move(h.backend_filter);
}

bool DistributedExecutionDriver::pd_is_peer_connected(std::uint32_t local_rank,
                                                      const model::PdPeerHandle& remote_peer,
                                                      context::StorageTier tier) const {
    if (local_rank == 0U) {
        return impl_->local_backend->pd_is_peer_connected(0U, remote_peer, tier);
    }
    std::lock_guard lk(impl_->bus_mu);
    return impl_->connected_pd_peers.contains(Impl::PdConnKey{local_rank, remote_peer, tier});
}

bool DistributedExecutionDriver::submit_pd_transfer(
    std::uint64_t transfer_id, std::span<const model::PdRankTransferJob> jobs) {
    std::map<std::uint32_t, std::vector<model::PdRankTransferJob>> by_rank;
    for (const auto& j : jobs) { by_rank[j.dst_rank].push_back(j); }

    std::lock_guard lk(impl_->bus_mu);
    if (!impl_->fatal_error.empty()) return false;
    bool has_rank0 = false;
    if (auto it = by_rank.find(0U); it != by_rank.end()) {
        has_rank0 = true;
        if (!impl_->local_backend->submit_pd_transfer(transfer_id, it->second)) { return false; }
    }

    std::vector<engine::RankDelta> deltas;
    std::unordered_set<std::uint32_t> pending_remote;
    for (const auto& [r, rjobs] : by_rank) {
        if (r == 0U) { continue; }
        pending_remote.insert(r);
        std::vector<std::byte> d;
        append_u64(d, transfer_id);
        append_u32(d, static_cast<std::uint32_t>(rjobs.size()));
        for (const auto& j : rjobs) {
            append_u64(d, j.remote_peer.instance_id);
            append_u64(d, j.remote_peer.incarnation_epoch);
            append_u32(d, j.remote_peer.global_rank);
            append_u8(d, static_cast<std::uint8_t>(j.tier));
            append_u32(d, static_cast<std::uint32_t>(j.ops.size()));
            for (const auto& op : j.ops) {
                append_u64(d, op.src_offset);
                append_u64(d, op.dst_offset);
                append_u64(d, static_cast<std::uint64_t>(op.bytes));
                append_u64(d, static_cast<std::uint64_t>(op.src_pitch));
                append_u64(d, static_cast<std::uint64_t>(op.dst_pitch));
                append_u64(d, static_cast<std::uint64_t>(op.height));
            }
        }
        deltas.push_back(engine::RankDelta{r, std::move(d)});
    }

    Impl::PendingPdTx tx{};
    tx.local_done                   = !has_rank0;
    tx.pending_ranks                = std::move(pending_remote);
    impl_->pending_pd_txs[transfer_id] = std::move(tx);
    if (!deltas.empty()) {
        std::vector<std::byte> shared;
        append_u8(shared, static_cast<std::uint8_t>(ControlOp::PdSubmitTransfer));
        // Rank zero or a subset of workers may already be reading. Settle via poll.
        (void)impl_->try_broadcast_control_locked(shared, deltas);
    }
    return true;
}

std::vector<model::PdTransferResult> DistributedExecutionDriver::poll_pd_transfers() {
    auto local_done = impl_->local_backend->poll_pd_transfers();
    std::vector<model::PdTransferResult> completed;
    std::lock_guard lk(impl_->bus_mu);
    impl_->drain_bus_acks();
    impl_->check_liveness_if_due();
    completed.swap(impl_->failed_pulls);
    for (auto& c : local_done) {
        if (auto it = impl_->pending_pd_txs.find(c.transfer_id); it != impl_->pending_pd_txs.end()) {
            auto& pt = it->second;
            pt.local_done = true;
            if (!c.ok) {
                pt.all_ok = false;
                if (pt.error.empty()) { pt.error = c.error; }
            }
            if (!c.remote_retired) { pt.all_retired = false; }
            pt.bytes += c.bytes;
            if (c.duration_ms > pt.max_ms) { pt.max_ms = c.duration_ms; }
            if (pt.backend.empty() && !c.backend.empty()) { pt.backend = c.backend; }
        }
    }
    for (auto it = impl_->pending_pd_txs.begin(); it != impl_->pending_pd_txs.end();) {
        if (it->second.local_done && it->second.pending_ranks.empty()) {
            auto& pt = it->second;
            completed.push_back(model::PdTransferResult{it->first, pt.all_ok, pt.all_retired,
                                                        pt.bytes, pt.max_ms,
                                                        std::move(pt.backend),
                                                        std::move(pt.error)});
            it = impl_->pending_pd_txs.erase(it);
        } else {
            ++it;
        }
    }
    return completed;
}

void DistributedExecutionDriver::pd_disconnect_peer(const model::PdPeerHandle& remote_peer,
                                                    std::uint32_t deadline_ms) {
    {
        std::lock_guard lk(impl_->bus_mu);
        for (auto it = impl_->connected_pd_peers.begin(); it != impl_->connected_pd_peers.end();) {
            if (it->remote == remote_peer) {
                it = impl_->connected_pd_peers.erase(it);
            } else {
                ++it;
            }
        }
        std::vector<std::byte> frame;
        append_u8(frame, static_cast<std::uint8_t>(ControlOp::PdDisconnectPeer));
        append_u64(frame, remote_peer.instance_id);
        append_u64(frame, remote_peer.incarnation_epoch);
        append_u32(frame, remote_peer.global_rank);
        append_u32(frame, deadline_ms);
        (void)impl_->try_broadcast_control_locked(frame);
    }
    impl_->local_backend->pd_disconnect_peer(remote_peer, deadline_ms);
}

model::InboundDrainStatus
DistributedExecutionDriver::pd_disconnect_inbound(std::uint64_t instance_id,
                                                  std::uint64_t incarnation_epoch) {
    using Status = model::InboundDrainStatus;
    std::unique_lock lock(impl_->bus_mu);
    const auto rpc = impl_->next_pd_rpc_id++;
    auto& drain = impl_->pending_drains[rpc];
    drain.pending_ranks.insert(impl_->worker_ranks.begin(), impl_->worker_ranks.end());
    std::vector<std::byte> frame;
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::PdDisconnectInbound));
    append_u64(frame, instance_id);
    append_u64(frame, incarnation_epoch);
    append_u64(frame, rpc);
    const bool sent = impl_->try_broadcast_control_locked(frame);
    lock.unlock();
    Status local = Status::Pending;
    try {
        local = impl_->local_backend->pd_disconnect_inbound(instance_id, incarnation_epoch);
    } catch (const std::exception&) {
        // A teardown exception does not prove retirement.
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    lock.lock();
    while (sent && impl_->fatal_error.empty() && !drain.pending_ranks.empty()) {
        impl_->drain_bus_acks();
        impl_->check_liveness_if_due();
        if (drain.pending_ranks.empty() || std::chrono::steady_clock::now() >= deadline) break;
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        lock.lock();
    }
    const bool drained = sent && impl_->fatal_error.empty() && local == Status::Drained &&
                         drain.pending_ranks.empty() && drain.drained;
    impl_->pending_drains.erase(rpc);
    return drained ? Status::Drained : Status::Pending;
}

engine::VisionTransfer* DistributedExecutionDriver::vision_transfer() noexcept {
    return impl_->media_hub.get();
}

const Rank0StartupReport& DistributedExecutionDriver::rank0_startup() const noexcept {
    return impl_->startup;
}

model::ModelInstance* DistributedExecutionDriver::local_instance() noexcept {
    return impl_->owned_local_instance.get();
}

const model::ModelInstance* DistributedExecutionDriver::local_instance() const noexcept {
    return impl_->owned_local_instance.get();
}

const model::ExecutionTopology& DistributedExecutionDriver::topology() const noexcept {
    return impl_->topo;
}

void send_worker_startup_error(engine::ShmControlWorker& shm_worker, std::string_view message) {
    std::vector<std::byte> payload;
    payload.reserve(5U + message.size());
    append_u8(payload, static_cast<std::uint8_t>(WorkerAckOp::WorkerError));
    append_str(payload, message);
    shm_worker.send_ack(0U, -1, payload);
}

int run_rank_worker_loop(engine::ShmControlWorker& shm_worker, model::ExecutionBackend& backend,
                         const std::atomic<bool>& stop_flag,
                         const model::ModelRuntimeDescriptor* descriptor) {
    // Announce readiness immediately (+ local grammar mask shard range if descriptor is provided).
    std::vector<std::byte> ready_msg;
    ready_msg.reserve(9U);
    append_u8(ready_msg, static_cast<std::uint8_t>(WorkerAckOp::Ready));
    if (descriptor != nullptr) {
        append_u32(ready_msg, descriptor->local_mask_word_begin);
        append_u32(ready_msg, descriptor->local_mask_word_count);
        if (backend.pd_instance_layout() && !descriptor->pd_layout.architecture.empty()) {
            append_blob(ready_msg, model::encode_pd_endpoint_layout(descriptor->pd_layout));
        } else {
            append_u32(ready_msg, 0U);
        }
    }
    shm_worker.send_ack(0U, 0, ready_msg);

    std::uint64_t in_flight          = 0;
    std::uint64_t in_flight_transfers    = 0;
    std::uint64_t in_flight_pd_transfers = 0;
    const std::uint32_t my_global_rank   = (descriptor != nullptr) ? descriptor->rank : shm_worker.rank();
    bool shutdown_rx                 = false;
    const std::uint32_t my_dp_rank =
        (descriptor != nullptr) ? descriptor->topology.rank(descriptor->rank).dp.rank : 0U;

    const auto my_cp_rank = descriptor ? descriptor->topology.rank(my_global_rank).kv_cp.rank : 0U;
    auto dispatch_msg = [&](const engine::BroadcastMessage& msg) -> bool {
        const auto& payload = msg.shared_payload;
        if (payload.empty()) { return false; }
        const auto op   = static_cast<ControlOp>(static_cast<std::uint8_t>(payload[0]));
        const auto body = std::span<const std::byte>(payload.data() + 1U, payload.size() - 1U);
        switch (op) {
            case ControlOp::Envelope: {
                auto env = engine::decode_collective_envelope(body);
                if (!msg.rank_delta.empty()) {
                    const std::span<const std::byte> db(msg.rank_delta);
                    std::size_t pos = 0;
                    const std::uint8_t tag = read_u8(db, pos);
                    if (tag == 1U) {
                        const auto origin  = read_u32(db, pos);
                        const auto entries = read_u32(db, pos);
                        for (std::uint32_t e = 0; e < entries; ++e) {
                            const auto ci = read_u32(db, pos);
                            const auto wi = read_u32(db, pos);
                            auto& w = env.replica_commands.at(ci).work.at(wi);
                            read_mask_slice(db, pos, origin, w.grammar_mask_word_begin, w.grammar_mask);
                            read_mask_slice(db, pos, origin, w.prompt_bitmap_word_begin, w.prompt_bitmap);
                        }
                    }
                }
                if (my_cp_rank) {
                    for (auto& cmd : env.replica_commands) {
                        if (cmd.replica_id != my_dp_rank || cmd.cp_context_patches.empty()) continue;
                        auto& bindings = cmd.cp_context_patches[my_cp_rank].state_bindings;
                        if (bindings.empty()) continue;
                        auto capture = cmd.spec_capture_targets.begin();
                        std::size_t next = 0;
                        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
                            const auto sb = bindings.at(next++);
                            auto& work = cmd.work[i];
                            work.table_row = sb.table_row;
                            work.src_state_offset = sb.src_byte_offset;
                            work.dst_state_offset = sb.dst_byte_offset;
                            work.zero_init_state = sb.zero_init_src;
                            if (capture != cmd.spec_capture_targets.end() && capture->work_index == i) {
                                capture->src_state_offset = sb.src_byte_offset;
                                capture->live_state_offset = sb.dst_byte_offset;
                                capture->dst_state_offset = bindings.at(next++).dst_byte_offset;
                                ++capture;
                            }
                            bindings[i] = sb;
                        }
                        bindings.resize(cmd.work.size());
                    }
                }
                backend.submit_envelope(env);
                ++in_flight;
                return true;
            }
            case ControlOp::DecisionBatch: {
                auto batch = engine::decode_decision_batch(body);
                if (!msg.rank_delta.empty()) {
                    const std::span<const std::byte> db(msg.rank_delta);
                    std::size_t pos = 0;
                    const std::uint8_t tag = read_u8(db, pos);
                    if (tag == 2U) {
                        const auto origin  = read_u32(db, pos);
                        const auto entries = read_u32(db, pos);
                        for (std::uint32_t e = 0; e < entries; ++e) {
                            auto& inp = batch.inputs.at(read_u32(db, pos));
                            read_mask_slice(db, pos, origin, inp.grammar_mask_word_begin,
                                            inp.grammar_mask);
                        }
                    }
                }
                backend.submit_decisions(batch);
                break;
            }
            case ControlOp::ReleaseSequence: {
                std::size_t pos   = 0;
                const auto rep_id = read_u32(body, pos);
                const auto seq_id = read_u64(body, pos);
                backend.on_release_sequence(rep_id, seq_id);
                break;
            }
            case ControlOp::RefitWeights: {
                std::size_t pos = 0;
                backend.on_refit_weights(read_u64(body, pos));
                break;
            }
            case ControlOp::ArenaTransfer: {
                if (msg.rank_delta.empty()) break;
                std::size_t pos           = 0;
                const std::uint64_t tid   = read_u64(msg.rank_delta, pos);
                const std::uint32_t rep   = read_u32(msg.rank_delta, pos);
                const std::uint32_t count = read_u32(msg.rank_delta, pos);
                std::vector<context::TransferCopy> copies;
                copies.reserve(count);
                for (std::uint32_t i = 0; i < count; ++i) {
                    context::TransferCopy c{};
                    c.src_tier        = static_cast<context::StorageTier>(read_u8(msg.rank_delta, pos));
                    c.dst_tier        = static_cast<context::StorageTier>(read_u8(msg.rank_delta, pos));
                    c.track_id        = read_u32(msg.rank_delta, pos);
                    c.src_offset = read_u64(msg.rank_delta, pos);
                    c.dst_offset = read_u64(msg.rank_delta, pos);
                    c.bytes           = static_cast<std::size_t>(read_u64(msg.rank_delta, pos));
                    copies.push_back(c);
                }
                if (descriptor == nullptr || my_dp_rank == rep) {
                    if (backend.submit_arena_transfer(tid, copies, rep)) {
                        ++in_flight_transfers;
                    } else {
                        send_worker_startup_error(
                            shm_worker, "rank failed to submit symmetric ArenaTransfer");
                    }
                }
                break;
            }
            case ControlOp::PdPrepareOffer:
            case ControlOp::PdAcceptPeer:
            case ControlOp::PdConnectPeer:
            case ControlOp::PdAbortOffer: {
                std::size_t pos = 0;
                const std::span<const std::byte> db(msg.rank_delta);
                while (pos < db.size()) {
                    const auto rpc = read_u64(db, pos);
                    model::PdHandshake h{};
                    h.local_rank = my_global_rank;
                    for (auto* peer : {&h.local, &h.remote}) {
                        peer->instance_id = read_u64(db, pos);
                        peer->incarnation_epoch = read_u64(db, pos);
                        peer->global_rank = read_u32(db, pos);
                    }
                    h.tier = static_cast<context::StorageTier>(read_u8(db, pos));
                    h.backend_filter = read_str(db, pos);
                    h.blob = read_blob(db, pos);
                    std::vector<std::byte> ack;
                    append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::PdReply));
                    append_u64(ack, rpc);
                    try {
                        const auto result = execute_handshake(backend, op, h);
                        append_u8(ack, 1U);
                        append_str(ack, {});
                        append_blob(ack, result);
                    } catch (const std::exception& ex) {
                        append_u8(ack, 0U);
                        append_str(ack, ex.what());
                        append_u32(ack, 0U);
                    }
                    shm_worker.send_ack(rpc, 0, ack);
                }
                break;
            }
            case ControlOp::PdSubmitTransfer: {
                if (msg.rank_delta.empty()) { break; }
                std::size_t pos          = 0;
                const std::span<const std::byte> db(msg.rank_delta);
                const std::uint64_t tid  = read_u64(db, pos);
                const std::uint32_t nj   = read_u32(db, pos);
                std::vector<model::PdRankTransferJob> jobs;
                jobs.reserve(nj);
                for (std::uint32_t i = 0; i < nj; ++i) {
                    model::PdRankTransferJob j{};
                    j.dst_rank                      = my_global_rank;
                    j.remote_peer.instance_id       = read_u64(db, pos);
                    j.remote_peer.incarnation_epoch = read_u64(db, pos);
                    j.remote_peer.global_rank       = read_u32(db, pos);
                    j.tier = static_cast<context::StorageTier>(read_u8(db, pos));
                    const std::uint32_t nops = read_u32(db, pos);
                    j.ops.reserve(nops);
                    for (std::uint32_t k = 0; k < nops; ++k) {
                        model::PdTransferOp op{};
                        op.src_offset = read_u64(db, pos);
                        op.dst_offset = read_u64(db, pos);
                        op.bytes      = static_cast<std::size_t>(read_u64(db, pos));
                        op.src_pitch  = static_cast<std::size_t>(read_u64(db, pos));
                        op.dst_pitch  = static_cast<std::size_t>(read_u64(db, pos));
                        op.height     = static_cast<std::size_t>(read_u64(db, pos));
                        j.ops.push_back(op);
                    }
                    jobs.push_back(std::move(j));
                }
                if (backend.submit_pd_transfer(tid, jobs)) {
                    ++in_flight_pd_transfers;
                } else {
                    std::vector<std::byte> ack;
                    append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::PdTransferDone));
                    append_u64(ack, tid);
                    append_u8(ack, 0U);
                    append_u8(ack, 1U);
                    append_u64(ack, 0U);
                    append_f64(ack, 0.0);
                    append_str(ack, {});
                    append_str(ack, "worker failed to submit PD transfer");
                    shm_worker.send_ack(tid, -1, ack);
                }
                break;
            }
            case ControlOp::PdDisconnectPeer: {
                std::size_t pos = 0;
                model::PdPeerHandle rp{read_u64(body, pos), read_u64(body, pos), read_u32(body, pos)};
                const std::uint32_t dl_ms = read_u32(body, pos);
                backend.pd_disconnect_peer(rp, dl_ms);
                break;
            }
            case ControlOp::PdDisconnectInbound: {
                std::size_t pos = 0;
                const std::uint64_t iid = read_u64(body, pos);
                const std::uint64_t ep  = read_u64(body, pos);
                const auto rpc = read_u64(body, pos);
                auto status = model::InboundDrainStatus::Pending;
                try {
                    status = backend.pd_disconnect_inbound(iid, ep);
                } catch (const std::exception&) {
                    // Keep the peer quarantined and allow a subsequent drain attempt.
                }
                std::vector<std::byte> ack;
                append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::InboundDrain));
                append_u64(ack, rpc);
                append_u8(ack, static_cast<std::uint8_t>(status));
                shm_worker.send_ack(rpc, 0, ack);
                break;
            }
            case ControlOp::SetStepTiming: {
                std::size_t pos = 0;
                const bool enabled = (read_u8(body, pos) != 0U);
                backend.set_step_timing_enabled(enabled);
                break;
            }
            case ControlOp::EplbQuiesce: {
                backend.quiesce_eplb_transfers();
                const std::vector<std::byte> ack{static_cast<std::byte>(WorkerAckOp::EplbQuiesced)};
                shm_worker.send_ack(msg.step_seq, 0, ack);
                break;
            }
            case ControlOp::Shutdown:
                shutdown_rx = true;
                break;
        }
        return false;
    };

    try {
        while (!stop_flag.load(std::memory_order_acquire) && shm_worker.leader_alive() &&
               !shutdown_rx) {
            const auto wait_us = (in_flight > 0U || in_flight_transfers > 0U || in_flight_pd_transfers > 0U)
                                     ? std::chrono::microseconds(100)
                                     : std::chrono::microseconds(2000);
            if (auto msg = shm_worker.wait_broadcast_with_fds(wait_us, {})) {
                // Poll decisions/outcomes after each Envelope so multi-microbatch PP workers
                // never starve retired-step ACKs behind back-to-back stream-queue-blocked launches.
                bool dispatched_envelope = dispatch_msg(*msg);
                while (!shutdown_rx && !dispatched_envelope) {
                    auto more = shm_worker.poll_broadcast();
                    if (!more) { break; }
                    dispatched_envelope = dispatch_msg(*more);
                }
            }
            if (shutdown_rx) { break; }

            const std::uint64_t now_ns = now_steady_ns();
            const auto decisions       = backend.poll_decisions(now_ns);
            for (const auto& dn : decisions) {
                const auto enc = engine::encode_decision_needed(dn);
                std::vector<std::byte> ack;
                ack.reserve(1U + enc.size());
                append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::DecisionNeeded));
                ack.insert(ack.end(), enc.begin(), enc.end());
                shm_worker.send_ack(dn.step_id, 0, ack);
            }

            const auto outcomes = backend.poll_outcomes(now_ns);
            for (const auto& o : outcomes) {
                if (o.device_retired && in_flight > 0U) { --in_flight; }
                const auto enc = engine::encode_step_outcome(o);
                std::vector<std::byte> ack;
                ack.reserve(1U + enc.size());
                append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::StepOutcome));
                ack.insert(ack.end(), enc.begin(), enc.end());
                shm_worker.send_ack(o.step_id, o.ok() ? 0 : -1, ack);
            }

            if (in_flight_transfers > 0U) {
                for (std::uint64_t tid : backend.poll_arena_transfers()) {
                    if (in_flight_transfers > 0U) { --in_flight_transfers; }
                    std::vector<std::byte> ack;
                    ack.reserve(9U);
                    append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::TransferDone));
                    append_u64(ack, tid);
                    shm_worker.send_ack(tid, 0, ack);
                }
            }

            if (in_flight_pd_transfers > 0U) {
                for (const auto& r : backend.poll_pd_transfers()) {
                    if (in_flight_pd_transfers > 0U) { --in_flight_pd_transfers; }
                    std::vector<std::byte> ack;
                    append_u8(ack, static_cast<std::uint8_t>(WorkerAckOp::PdTransferDone));
                    append_u64(ack, r.transfer_id);
                    append_u8(ack, r.ok ? 1U : 0U);
                    append_u8(ack, r.remote_retired ? 1U : 0U);
                    append_u64(ack, static_cast<std::uint64_t>(r.bytes));
                    append_f64(ack, r.duration_ms);
                    append_str(ack, r.backend);
                    append_str(ack, r.error);
                    shm_worker.send_ack(r.transfer_id, r.ok ? 0 : -1, ack);
                }
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        send_worker_startup_error(shm_worker, ex.what());
        return 1;
    }
}

} // namespace ninfer::distributed
