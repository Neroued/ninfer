#include "ninfer/distributed/execution_driver.h"

#include "ninfer/core/log.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/net/mux.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::distributed {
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

void append_str(std::vector<std::byte>& buf, std::string_view s) {
    append_u32(buf, static_cast<std::uint32_t>(s.size()));
    const auto* p = reinterpret_cast<const std::byte*>(s.data());
    buf.insert(buf.end(), p, p + s.size());
}

std::uint32_t read_u32(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 4U > b.size()) { throw std::runtime_error("distributed control frame truncated (u32)"); }
    std::uint32_t v = 0;
    std::memcpy(&v, b.data() + pos, 4U);
    pos += 4U;
    return v;
}

std::uint64_t read_u64(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 8U > b.size()) { throw std::runtime_error("distributed control frame truncated (u64)"); }
    std::uint64_t v = 0;
    std::memcpy(&v, b.data() + pos, 8U);
    pos += 8U;
    return v;
}

std::string read_str(std::span<const std::byte> b, std::size_t& pos) {
    const std::uint32_t n = read_u32(b, pos);
    if (n > b.size() - pos) { throw std::runtime_error("distributed control frame truncated (str)"); }
    std::string s(reinterpret_cast<const char*>(b.data() + pos), n);
    pos += n;
    return s;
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
    if (!opt.model_id.empty()) { push("--model", opt.model_id); }
    push("--kv-quant", std::string(model::kv_quant_kind_name(opt.kv_quant)));
    push("--gdn-state-dtype", opt.gdn_state_dtype == DType::BF16 ? "bf16" : "fp32");
    push("--max-context", std::to_string(opt.max_context_tokens));
    push("--max-batch", std::to_string(opt.max_batch_size));
    push("--prefill-chunk", std::to_string(opt.max_prefill_tokens));
    if (opt.kv_capacity_tokens > 0U) {
        push("--kv-capacity", std::to_string(opt.kv_capacity_tokens));
    }
    push("--speculative", std::string(model::speculative_kind_name(opt.speculative)));
    if (opt.draft_tokens > 0U) { push("--draft-tokens", std::to_string(opt.draft_tokens)); }
    push("--proposal-head", opt.use_indexed_proposal ? "optimized" : "full");
    push("--vision", opt.enable_vision ? "1" : "0");
    if (opt.vision_memory_budget_bytes > 0U) {
        push("--vision-memory-budget", std::to_string(opt.vision_memory_budget_bytes));
    }
    push("--graph", opt.enable_graph ? "1" : "0");
    push("--warmup", opt.enable_warmup ? "1" : "0");
    push("--prefix-reuse", opt.enable_prefix_cache ? "1" : "0");
    push("--overlap", opt.enable_decode_overlap ? "1" : "0");
    if (opt.expert_cache_bytes > 0U) {
        push("--expert-cache-bytes", std::to_string(opt.expert_cache_bytes));
    }
    if (opt.max_zone3_device_bytes > 0U) {
        push("--max-zone3-bytes", std::to_string(opt.max_zone3_device_bytes));
    }
    if (!opt.comm_backend.empty()) { push("--comm-backend", opt.comm_backend); }
    if (!opt.moe_backend.empty()) { push("--moe-backend", opt.moe_backend); }
    if (!opt.ep_wire_format.empty()) { push("--ep-wire", opt.ep_wire_format); }

    const auto& p = opt.parallel;
    push("--dp", std::to_string(p.dp_size));
    push("--pp", std::to_string(p.pp_size));
    push("--pcp", std::to_string(p.pcp_size));
    push("--tp", std::to_string(p.tp_size));
    push("--adp", std::to_string(p.adp_size));
    push("--dcp", std::to_string(p.dcp_size));
    push("--sp", std::to_string(p.sp_size));
    push("--ep", std::to_string(p.ep_size));
    push("--etp", std::to_string(p.etp_size));
    push("--vocab-tp", std::to_string(p.vocab_tp_size));
    push("--ranks-per-node", std::to_string(p.ranks_per_node));
    push("--ranks-per-clique", std::to_string(p.ranks_per_clique));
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
    std::uint32_t world_size = 1;
    std::vector<std::uint32_t> worker_ranks; // Ranks managed via ControlBus (excluding Rank 0)

    // Owned resources for production constructor (null/empty in injected-bus test constructor):
    std::unique_ptr<BootstrapCoordinator> coordinator;
    BootstrapClient local_bootstrap;
    ProcessLauncher launcher;
    std::unique_ptr<engine::ShmControlBus> owned_local_shm;
    std::unique_ptr<net::MuxClient> owned_mux_client;
    std::unique_ptr<net::MuxRemoteControlTransport> owned_remote_tx;
    std::unique_ptr<engine::HierarchicalControlBus> owned_hbus;
    std::unique_ptr<model::ModelInstance> owned_local_instance;

    // Non-owning active pointers (point either to owned_* or to injected references):
    model::ExecutionBackend* local_backend = nullptr;
    engine::ControlBus* bus                = nullptr;

    std::uint64_t next_ctrl_seq = 1;
    std::vector<std::uint32_t> replica_member_counts;

    struct PendingRetire {
        std::uint32_t remaining      = 0;
        std::uint32_t flight_slot    = 0;
        std::uint64_t max_compute_ep = 0;
        std::uint64_t max_done_ns    = 0;
    };
    std::unordered_map<StepReplicaKey, PendingRetire, StepReplicaKeyHash> pending_retires;

    std::deque<std::pair<std::uint32_t, model::StepOutcome>> remote_outcomes;
    std::deque<model::StepOutcome> local_error_outcomes;
    std::deque<model::DecisionNeeded> remote_decisions;
    std::unordered_set<std::uint32_t> ready_ranks;
    std::string fatal_error;
    bool fatal_emitted = false;

    void init_replica_counts() {
        const std::uint32_t dp_sz = std::max(1U, topo.config.dp_size);
        replica_member_counts.assign(dp_sz, 0U);
        for (std::uint32_t r = 0; r < world_size; ++r) {
            replica_member_counts[topo.rank(r).dp.rank] += 1U;
        }
    }

    [[nodiscard]] bool is_token_authority(std::uint32_t rank,
                                          std::uint32_t replica_id) const noexcept {
        const auto& rid = topo.rank(rank);
        return rid.dp.rank == replica_id && (rid.pp.rank + 1U == rid.pp.size) &&
               rid.tp.rank == 0U && rid.pcp.rank == 0U && rid.adp.rank == 0U;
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
    }

    // Production constructor (Modes A, B, C).
    Impl(DistributedDriverConfig cfg, ModelLoaderFn model_loader) {
        if (!model_loader) {
            throw std::invalid_argument("DistributedExecutionDriver: null model_loader");
        }
        if (cfg.rank0_options.rank != 0U) {
            throw std::invalid_argument("DistributedExecutionDriver Leader must be rank 0");
        }

        // 1. Build ExecutionTopology
        if (cfg.deployment.has_value()) {
            DeploymentConfig dcfg = *cfg.deployment;
            if (dcfg.parallel.stage_layers.empty() && !cfg.rank0_options.parallel.stage_layers.empty()) {
                dcfg.parallel.stage_layers = cfg.rank0_options.parallel.stage_layers;
            }
            topo                  = build_deployment_topology(dcfg);
            cfg.rank0_options.parallel = topo.config;
            if (cfg.rank0_options.comm_backend.empty() && !dcfg.comm_policy.backend_name.empty()) {
                cfg.rank0_options.comm_backend = dcfg.comm_policy.backend_name;
            }
            if (!dcfg.master_host.empty()) { cfg.bootstrap_host = dcfg.master_host; }
            if (dcfg.bootstrap_port != 0U) { cfg.bootstrap_port = dcfg.bootstrap_port; }
            if (dcfg.control_mux_port != 0U) { cfg.control_mux_port = dcfg.control_mux_port; }
            if (dcfg.bootstrap_timeout_ms > 0U) {
                cfg.connect_timeout_ms = static_cast<int>(dcfg.bootstrap_timeout_ms);
            }
        } else {
            topo = model::build_topology(cfg.rank0_options.parallel);
        }
        world_size = topo.world_size();
        if (world_size <= 1U) {
            throw std::invalid_argument("DistributedExecutionDriver requires world_size > 1");
        }
        init_replica_counts();

        const std::string worker_bin =
            cfg.worker_binary.empty() ? default_worker_binary() : cfg.worker_binary;

        // 2. Partition ranks into Node 0 local workers vs remote NodeProxy nodes
        std::vector<std::uint32_t> local_ranks;
        std::vector<std::uint32_t> local_devs;
        struct RemoteNodePlan {
            std::uint32_t node_id = 0;
            std::string host;
            std::uint16_t port = 29501;
            std::vector<std::uint32_t> global_ranks;
            std::vector<std::uint32_t> device_ids;
            std::optional<NodeLaunchSpec> ssh_spec;
        };
        std::vector<RemoteNodePlan> remote_plans;

        if (cfg.deployment.has_value()) {
            const auto& dcfg = *cfg.deployment;
            std::uint32_t cur_rank = 0;
            for (const auto& node : dcfg.nodes) {
                if (node.is_local || node.node_id == 0U) {
                    for (std::size_t i = 0; i < node.device_ids.size(); ++i, ++cur_rank) {
                        if (cur_rank == 0U) {
                            cfg.rank0_options.device_id = static_cast<std::int32_t>(node.device_ids[i]);
                        } else {
                            local_ranks.push_back(cur_rank);
                            local_devs.push_back(node.device_ids[i]);
                        }
                    }
                } else {
                    RemoteNodePlan rp{};
                    rp.node_id    = node.node_id;
                    rp.host       = node.host;
                    rp.port       = cfg.control_mux_port;
                    rp.device_ids = node.device_ids;
                    rp.ssh_spec   = node;
                    for (std::size_t i = 0; i < node.device_ids.size(); ++i, ++cur_rank) {
                        rp.global_ranks.push_back(cur_rank);
                    }
                    if (!rp.global_ranks.empty()) { remote_plans.push_back(std::move(rp)); }
                }
            }
        } else if (!cfg.external_node_proxies.empty()) {
            // Node 0 may host multiple local GPUs if --local-devices has > 1 entries
            std::uint32_t next_unassigned = 1U;
            if (cfg.local_device_ids.size() > 1U) {
                cfg.rank0_options.device_id = static_cast<std::int32_t>(cfg.local_device_ids[0]);
                for (std::size_t i = 1U; i < cfg.local_device_ids.size() && next_unassigned < world_size;
                     ++i, ++next_unassigned) {
                    local_ranks.push_back(next_unassigned);
                    local_devs.push_back(cfg.local_device_ids[i]);
                }
            }
            // Count proxies needing auto-assigned ranks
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
                rp.node_id = ep.node_id;
                rp.host    = ep.host;
                rp.port    = ep.port;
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
                    (r < cfg.local_device_ids.size())
                        ? cfg.local_device_ids[r]
                        : static_cast<std::uint32_t>(cfg.rank0_options.device_id) + r;
                local_devs.push_back(dev);
            }
            if (!cfg.local_device_ids.empty()) {
                cfg.rank0_options.device_id = static_cast<std::int32_t>(cfg.local_device_ids[0]);
            }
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

        // 3. Start BootstrapCoordinator BEFORE launching workers or connecting Mux
        const std::uint64_t topo_digest = topo.digest.lo ^ topo.digest.hi;
        coordinator = std::make_unique<BootstrapCoordinator>(
            cfg.bootstrap_bind_host, cfg.bootstrap_port, world_size, topo_digest);
        coordinator->start();
        const std::uint16_t actual_bp = coordinator->bound_port();

        log::info("dist_driver",
                  "leader started bootstrap=" + cfg.bootstrap_bind_host + ":" +
                      std::to_string(actual_bp) + " world_size=" + std::to_string(world_size) +
                      " local_workers=" + std::to_string(local_ranks.size()) +
                      " remote_nodes=" + std::to_string(remote_plans.size()));

        try {
            // 4. Spawn local Node 0 sibling ranks over ShmControlBus
            if (!local_ranks.empty()) {
                engine::ShmControlConfig scfg{};
                scfg.rank_count = static_cast<std::uint32_t>(local_ranks.size());
                owned_local_shm = std::make_unique<engine::ShmControlBus>(scfg);
                const auto base_args = build_worker_model_args(
                    cfg.rank0_options, "127.0.0.1", actual_bp, cfg.connect_timeout_ms);
                for (std::size_t i = 0; i < local_ranks.size(); ++i) {
                    std::vector<std::string> argv{worker_bin,
                                                  "--mode",
                                                  "rank-worker",
                                                  "--rank",
                                                  std::to_string(local_ranks[i]),
                                                  "--device",
                                                  std::to_string(local_devs[i])};
                    argv.insert(argv.end(), base_args.begin(), base_args.end());
                    launcher.launch_local_worker(
                        local_ranks[i], owned_local_shm->take_worker_fds(static_cast<std::uint32_t>(i)),
                        argv);
                }
            }

            // 5. Launch SSH node-proxies (Mode B) & connect 1 persistent MuxSession per remote node
            std::vector<engine::HierarchicalControlBus::RemoteNodeBinding> remote_bindings;
            if (!remote_plans.empty()) {
                const auto base_args = build_worker_model_args(
                    cfg.rank0_options, cfg.bootstrap_host, actual_bp, cfg.connect_timeout_ms);
                for (const auto& rp : remote_plans) {
                    if (rp.ssh_spec.has_value()) {
                        const std::string rbin = rp.ssh_spec->worker_binary.empty()
                                                     ? worker_bin
                                                     : rp.ssh_spec->worker_binary;
                        std::ostringstream cmd;
                        if (!rp.ssh_spec->roce_hcas.empty()) {
                            cmd << "NINFER_ROCE_HCAS=" << shell_quote(rp.ssh_spec->roce_hcas) << ' ';
                        }
                        if (!rp.ssh_spec->nccl_socket_ifname.empty()) {
                            cmd << "NCCL_SOCKET_IFNAME="
                                << shell_quote(rp.ssh_spec->nccl_socket_ifname) << ' ';
                        }
                        cmd << shell_quote(rbin) << " --mode node-proxy"
                            << " --node-id " << rp.node_id << " --bind 0.0.0.0"
                            << " --port " << rp.port << " --ranks "
                            << join_u32_csv(rp.global_ranks);
                        if (!rp.device_ids.empty()) {
                            cmd << " --devices " << join_u32_csv(rp.device_ids);
                        }
                        cmd << " --self-bin " << shell_quote(rbin);
                        for (const auto& a : base_args) { cmd << ' ' << shell_quote(a); }
                        (void)launcher.launch_remote_ssh(*rp.ssh_spec, cmd.str());
                    }
                }

                owned_mux_client = std::make_unique<net::MuxClient>(1);
                owned_remote_tx  = std::make_unique<net::MuxRemoteControlTransport>();
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(cfg.connect_timeout_ms);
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
            local_bootstrap.connect("127.0.0.1", actual_bp, 0U, topo_digest, cfg.connect_timeout_ms);
            model::ModelLoadOptions opt0 = cfg.rank0_options;
            opt0.rank                    = 0U;
            opt0.endpoint_exchange = [&](std::uint32_t gid, std::uint32_t gsz, std::uint32_t lrk,
                            std::span<const std::byte> ep, int tms) {
        return local_bootstrap.exchange_group_endpoints(gid, gsz, lrk, ep, tms);
    };
            owned_local_instance         = model_loader(opt0);
            if (!owned_local_instance) {
                throw std::runtime_error("DistributedExecutionDriver: model_loader returned null");
            }
            if (opt0.enable_warmup) {
                const auto wrep =
                    owned_local_instance->warmup(model::ModelWarmupOptions{.enabled = true});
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
            log::info("dist_driver", "all " + std::to_string(world_size) +
                                         " ranks ready on two-tier control plane");
        } catch (...) {
            if (coordinator) { coordinator->abort_all(); }
            local_bootstrap.close();
            owned_local_instance.reset();
            launcher.teardown_all(2000);
            if (coordinator) { coordinator->stop(); }
            throw;
        }
    }

    ~Impl() {
        try {
            if (bus != nullptr) {
                const std::vector<std::byte> bye{static_cast<std::byte>(ControlOp::Shutdown)};
                bus->broadcast_step(next_ctrl_seq++, bye, {});
            }
        } catch (...) {}
        owned_local_instance.reset();
        local_bootstrap.close();
        launcher.teardown_all(2500);
        owned_hbus.reset();
        owned_remote_tx.reset();
        owned_mux_client.reset();
        owned_local_shm.reset();
        if (coordinator) { coordinator->stop(); }
    }

    void record_fatal(std::string msg) {
        if (fatal_error.empty()) {
            fatal_error = std::move(msg);
            if (coordinator) { coordinator->abort_all(); }
        }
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
    }

    void drain_bus_acks() {
        const auto acks = bus->poll_acks();
        for (const auto& ack : acks) {
            if (ack.payload.empty()) { continue; }
            const auto op   = static_cast<WorkerAckOp>(static_cast<std::uint8_t>(ack.payload[0]));
            const auto body = std::span<const std::byte>(ack.payload.data() + 1U,
                                                         ack.payload.size() - 1U);
            try {
                switch (op) {
                    case WorkerAckOp::Ready:
                        ready_ranks.insert(ack.rank);
                        break;
                    case WorkerAckOp::StepOutcome:
                        remote_outcomes.emplace_back(ack.rank, engine::decode_step_outcome(body));
                        break;
                    case WorkerAckOp::DecisionNeeded:
                        remote_decisions.push_back(engine::decode_decision_needed(body));
                        break;
                    case WorkerAckOp::WorkerError: {
                        std::size_t pos = 0;
                        const std::string emsg = read_str(body, pos);
                        record_fatal("worker rank " + std::to_string(ack.rank) + " error: " + emsg);
                        break;
                    }
                }
            } catch (const std::exception& ex) {
                record_fatal("decode ack from rank " + std::to_string(ack.rank) +
                             " failed: " + ex.what());
            }
        }
    }

    bool try_broadcast_control(std::span<const std::byte> frame) {
        check_liveness();
        if (!fatal_error.empty()) { return false; }
        try {
            bus->broadcast_step(next_ctrl_seq++, frame, {});
            return true;
        } catch (const std::exception& ex) {
            record_fatal(std::string("DistributedExecutionDriver broadcast failed: ") + ex.what());
            return false;
        }
    }

    void process_outcome(std::uint32_t rank, model::StepOutcome&& o,
                         std::vector<model::StepOutcome>& emit) {
        if (!o.ok()) {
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

void DistributedExecutionDriver::submit_envelope(const model::CollectiveEnvelope& envelope) {
    const auto enc = engine::encode_collective_envelope(envelope);
    std::vector<std::byte> frame;
    frame.reserve(1U + enc.size());
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::Envelope));
    frame.insert(frame.end(), enc.begin(), enc.end());

    // Fan out to local SHM + remote NodeProxy first so transit overlaps local Rank 0 CPU prep.
    // Never throw across EngineRuntime thread on peer death; emit async error StepOutcome instead.
    if (!impl_->try_broadcast_control(frame)) {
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

    for (const auto& rc : envelope.replica_commands) {
        const std::uint32_t cnt =
            (rc.replica_id < impl_->replica_member_counts.size())
                ? impl_->replica_member_counts[rc.replica_id]
                : 1U;
        impl_->pending_retires[StepReplicaKey{envelope.step_id, rc.replica_id}] =
            Impl::PendingRetire{cnt, envelope.flight_slot, 0U, 0U};
    }
    impl_->local_backend->submit_envelope(envelope);
}

std::vector<model::DecisionNeeded>
DistributedExecutionDriver::poll_decisions(std::uint64_t now_ns) {
    impl_->drain_bus_acks();
    auto out = impl_->local_backend->poll_decisions(now_ns);
    while (!impl_->remote_decisions.empty()) {
        out.push_back(std::move(impl_->remote_decisions.front()));
        impl_->remote_decisions.pop_front();
    }
    return out;
}

void DistributedExecutionDriver::submit_decisions(const model::DecisionBatch& batch) {
    const auto enc = engine::encode_decision_batch(batch);
    std::vector<std::byte> frame;
    frame.reserve(1U + enc.size());
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::DecisionBatch));
    frame.insert(frame.end(), enc.begin(), enc.end());

    if (!impl_->try_broadcast_control(frame)) { return; }
    impl_->local_backend->submit_decisions(batch);
}

std::vector<model::StepOutcome> DistributedExecutionDriver::poll_outcomes(std::uint64_t now_ns) {
    impl_->drain_bus_acks();
    impl_->check_liveness();

    std::vector<model::StepOutcome> emit;
    auto loc = impl_->local_backend->poll_outcomes(now_ns);
    for (auto& o : loc) { impl_->process_outcome(0U, std::move(o), emit); }

    while (!impl_->remote_outcomes.empty()) {
        auto [rk, o] = std::move(impl_->remote_outcomes.front());
        impl_->remote_outcomes.pop_front();
        impl_->process_outcome(rk, std::move(o), emit);
    }

    while (!impl_->local_error_outcomes.empty()) {
        emit.push_back(std::move(impl_->local_error_outcomes.front()));
        impl_->local_error_outcomes.pop_front();
        impl_->fatal_emitted = true;
    }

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

void DistributedExecutionDriver::on_eplb_update(
    std::uint64_t new_eplb_epoch, std::span<const std::vector<std::uint32_t>> expert_to_ranks) {
    std::vector<std::byte> frame;
    append_u8(frame, static_cast<std::uint8_t>(ControlOp::EplbUpdate));
    append_u64(frame, new_eplb_epoch);
    append_u32(frame, static_cast<std::uint32_t>(expert_to_ranks.size()));
    for (const auto& v : expert_to_ranks) {
        append_u32(frame, static_cast<std::uint32_t>(v.size()));
        for (auto r : v) { append_u32(frame, r); }
    }
    if (!impl_->try_broadcast_control(frame)) { return; }
    impl_->local_backend->on_eplb_update(new_eplb_epoch, expert_to_ranks);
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
                         const std::atomic<bool>& stop_flag) {
    // Announce readiness immediately so Leader unblocks once all W-1 workers are live.
    const std::vector<std::byte> ready_msg{static_cast<std::byte>(WorkerAckOp::Ready)};
    shm_worker.send_ack(0U, 0, ready_msg);

    std::uint64_t in_flight = 0;
    bool shutdown_rx        = false;

    auto dispatch_msg = [&](const engine::BroadcastMessage& msg) {
        const auto& payload = msg.shared_payload;
        if (payload.empty()) { return; }
        const auto op   = static_cast<ControlOp>(static_cast<std::uint8_t>(payload[0]));
        const auto body = std::span<const std::byte>(payload.data() + 1U, payload.size() - 1U);
        switch (op) {
            case ControlOp::Envelope: {
                const auto env = engine::decode_collective_envelope(body);
                backend.submit_envelope(env);
                ++in_flight;
                break;
            }
            case ControlOp::DecisionBatch: {
                const auto batch = engine::decode_decision_batch(body);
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
            case ControlOp::EplbUpdate: {
                std::size_t pos   = 0;
                const auto epoch  = read_u64(body, pos);
                const auto num_ex = read_u32(body, pos);
                std::vector<std::vector<std::uint32_t>> table(num_ex);
                for (std::uint32_t e = 0; e < num_ex; ++e) {
                    const auto cnt = read_u32(body, pos);
                    table[e].resize(cnt);
                    for (std::uint32_t j = 0; j < cnt; ++j) { table[e][j] = read_u32(body, pos); }
                }
                backend.on_eplb_update(epoch, table);
                break;
            }
            case ControlOp::Shutdown:
                shutdown_rx = true;
                break;
        }
    };

    try {
        while (!stop_flag.load(std::memory_order_acquire) && shm_worker.leader_alive() &&
               !shutdown_rx) {
            const auto wait_us = (in_flight > 0U) ? std::chrono::microseconds(100)
                                                  : std::chrono::microseconds(2000);
            if (auto msg = shm_worker.wait_broadcast_with_fds(wait_us, {})) {
                dispatch_msg(*msg);
                while (!shutdown_rx) {
                    auto more = shm_worker.poll_broadcast();
                    if (!more) { break; }
                    dispatch_msg(*more);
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
        }
        return 0;
    } catch (const std::exception& ex) {
        send_worker_startup_error(shm_worker, ex.what());
        return 1;
    }
}

} // namespace ninfer::distributed
