#include "ninfer/distributed/deployment.h"

#include "ninfer/error.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace ninfer::distributed {
namespace {

std::uint32_t parse_u32_decimal(std::string_view text, std::string_view key) {
    std::uint32_t value = 0U;
    const auto* end     = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (text.empty() || ec != std::errc{} || ptr != end) {
        throw ConfigError("invalid unsigned integer '" + std::string(text) + "'", std::string(key));
    }
    return value;
}

std::uint16_t parse_port_u16(const config::ConfigNode& tbl, std::string_view key,
                             std::uint16_t fallback) {
    const std::uint32_t value = tbl.u32_or(key, fallback);
    if (value > std::numeric_limits<std::uint16_t>::max()) {
        throw ConfigError("port out of range [0, 65535]: " + std::to_string(value),
                          tbl.path().empty() ? std::string(key) : (tbl.path() + "." + std::string(key)));
    }
    return static_cast<std::uint16_t>(value);
}

void hash_u64(std::uint64_t& h, std::uint64_t v) noexcept {
    // 64-bit FNV-1a mix
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
}

std::vector<model::StageLayerRange> parse_stage_layer_ranges(const std::vector<std::string>& items) {
    std::vector<model::StageLayerRange> out;
    out.reserve(items.size());
    for (const auto& item : items) {
        const auto colon = item.find(':');
        if (colon == std::string::npos || colon == 0U || colon + 1U >= item.size()) {
            throw ConfigError("invalid stage_layers entry '" + item + "' (expected 'begin:end')",
                              "parallel.stage_layers");
        }
        const auto b = parse_u32_decimal(
            std::string_view(item).substr(0U, colon), "parallel.stage_layers");
        const auto e = parse_u32_decimal(
            std::string_view(item).substr(colon + 1U), "parallel.stage_layers");
        if (e <= b) {
            throw ConfigError("invalid stage_layers range '" + item + "' (end <= begin)",
                              "parallel.stage_layers");
        }
        out.push_back(model::StageLayerRange{b, e});
    }
    return out;
}

void merge_env_entries(std::vector<std::pair<std::string, std::string>>& dst,
                       const std::vector<std::pair<std::string, std::string>>& overrides) {
    std::map<std::string, std::string> m;
    for (const auto& [k, v] : dst) { m[k] = v; }
    for (const auto& [k, v] : overrides) { m[k] = v; }
    dst.clear();
    dst.reserve(m.size());
    for (auto& [k, v] : m) { dst.emplace_back(std::move(k), std::move(v)); }
}

void parse_node_fields(const config::ConfigNode& nt, NodeLaunchSpec& n, bool is_defaults,
                       std::size_t idx) {
    constexpr std::array<std::string_view, 19> kAllowedNodeKeys = {
        "node_id",       "domain_id",          "clique_id",      "host",
        "data_ip",       "control_port",       "ssh_user",       "ssh_port",
        "ssh_options",   "artifact",           "ngram_artifact", "worker_binary",
        "env",           "rdma_hcas",          "nccl_socket_ifname", "devices",
        "gpus",          "numa_nodes",         "local",
    };
    nt.reject_unknown_keys(kAllowedNodeKeys);

    if (!is_defaults) {
        n.node_id = nt.u32_or("node_id", static_cast<std::uint32_t>(idx));
        n.is_local = nt.bool_or("local", (idx == 0U));
    }
    if (nt.contains("domain_id")) { n.domain_id = nt.u32_or("domain_id", n.domain_id); }
    if (nt.contains("clique_id")) {
        n.clique_id          = nt.u32_or("clique_id", n.clique_id);
        n.clique_id_explicit = true;
    } else if (!is_defaults && !n.clique_id_explicit) {
        n.clique_id = n.node_id;
    }
    if (nt.contains("host")) { n.host = nt.string_or("host", n.host); }
    if (nt.contains("data_ip")) {
        n.data_ip = nt.string_or("data_ip", n.host);
    } else if (!is_defaults) {
        n.data_ip = n.host;
    }
    if (nt.contains("control_port")) {
        n.control_port = parse_port_u16(nt, "control_port", n.control_port);
    }
    if (nt.contains("ssh_user")) { n.ssh_user = nt.string_or("ssh_user", n.ssh_user); }
    if (nt.contains("ssh_port")) {
        n.ssh_port = parse_port_u16(nt, "ssh_port", n.ssh_port);
    }
    if (nt.contains("ssh_options")) { n.ssh_options = nt.string_array("ssh_options"); }
    if (nt.contains("artifact")) { n.artifact_path = nt.string_or("artifact", n.artifact_path); }
    if (nt.contains("ngram_artifact")) {
        n.ngram_artifact_path = nt.string_or("ngram_artifact", n.ngram_artifact_path);
    }
    if (nt.contains("worker_binary")) {
        n.worker_binary = nt.string_or("worker_binary", n.worker_binary);
    }
    if (nt.contains("rdma_hcas")) { n.rdma_hcas = nt.string_or("rdma_hcas", n.rdma_hcas); }
    if (nt.contains("nccl_socket_ifname")) {
        n.nccl_socket_ifname = nt.string_or("nccl_socket_ifname", n.nccl_socket_ifname);
    }
    if (nt.contains("env")) { merge_env_entries(n.env, nt.string_map("env")); }
    if (nt.contains("devices")) {
        n.device_ids = nt.u32_array("devices");
    } else if (nt.contains("gpus")) {
        const std::uint32_t gpus = nt.u32_or("gpus", 1U);
        n.device_ids.clear();
        n.device_ids.reserve(gpus);
        for (std::uint32_t d = 0; d < gpus; ++d) { n.device_ids.push_back(d); }
    } else if (!is_defaults && n.device_ids.empty()) {
        n.device_ids.push_back(0U);
    }
    if (nt.contains("numa_nodes")) { n.numa_nodes = nt.u32_array("numa_nodes"); }
    if (!n.numa_nodes.empty() && !n.device_ids.empty() &&
        n.numa_nodes.size() != n.device_ids.size()) {
        throw ConfigError("numa_nodes length (" + std::to_string(n.numa_nodes.size()) +
                              ") must match devices length (" + std::to_string(n.device_ids.size()) +
                              ") in '" + nt.path() + "'",
                          nt.path());
    }
}

void parse_cluster_fields(const config::ConfigNode& ct, DeploymentConfig& cfg) {
    if (ct.contains("launcher")) {
        cfg.launcher = parse_cluster_launcher_kind(ct.string_or("launcher", "ssh"));
    }
    if (ct.contains("master_host")) {
        cfg.master_host = ct.string_or("master_host", cfg.master_host);
    }
    if (ct.contains("bootstrap_bind_host")) {
        cfg.bootstrap_bind_host = ct.string_or("bootstrap_bind_host", cfg.bootstrap_bind_host);
    }
    if (ct.contains("bootstrap_port")) {
        cfg.bootstrap_port = parse_port_u16(ct, "bootstrap_port", cfg.bootstrap_port);
    }
    if (ct.contains("control_port")) {
        cfg.control_mux_port = parse_port_u16(ct, "control_port", cfg.control_mux_port);
    }
    if (ct.contains("control_mux_port")) {
        cfg.control_mux_port = parse_port_u16(ct, "control_mux_port", cfg.control_mux_port);
    }
    if (ct.contains("connect_timeout_ms")) {
        cfg.bootstrap_timeout_ms = ct.u32_or("connect_timeout_ms", cfg.bootstrap_timeout_ms);
    }
    if (ct.contains("bootstrap_timeout_ms")) {
        cfg.bootstrap_timeout_ms = ct.u32_or("bootstrap_timeout_ms", cfg.bootstrap_timeout_ms);
    }
    if (ct.contains("shutdown_timeout_ms")) {
        cfg.shutdown_timeout_ms = ct.u32_or("shutdown_timeout_ms", cfg.shutdown_timeout_ms);
    }
    if (ct.contains("expected_nodes")) {
        cfg.expected_nodes = ct.u32_or("expected_nodes", cfg.expected_nodes);
    }
    if (ct.contains("worker_binary")) {
        cfg.worker_binary = ct.string_or("worker_binary", cfg.worker_binary);
    }
    if (ct.contains("comm_backend")) {
        const std::string comm_be = ct.string_or("comm_backend", "auto");
        cfg.comm_policy           = (comm_be == "auto" || comm_be.empty())
                                        ? comm::CommSelectionPolicy::auto_select()
                                        : comm::CommSelectionPolicy::explicit_backend(comm_be);
    }
}

void parse_deployment_sections_impl(const config::ConfigNode& root, DeploymentConfig& cfg,
                                    const std::filesystem::path& base_dir,
                                    bool allow_root_cluster_keys, bool allow_include) {
    if (root.contains("topology_file")) {
        if (!allow_include) {
            throw ConfigError("nested topology_file includes are not allowed", "topology_file");
        }
        std::filesystem::path inc(root.string_or("topology_file", ""));
        if (inc.is_relative() && !base_dir.empty()) { inc = base_dir / inc; }
        const auto inc_root = config::ConfigNode::load_file(inc);
        constexpr std::array<std::string_view, 16> kAllowedIncRoot = {
            "launcher",        "master_host",       "bootstrap_bind_host", "bootstrap_port",
            "control_port",    "control_mux_port",  "connect_timeout_ms",  "bootstrap_timeout_ms",
            "shutdown_timeout_ms", "expected_nodes", "worker_binary",      "comm_backend",
            "cluster",         "parallel",          "node_defaults",       "nodes",
        };
        inc_root.reject_unknown_keys(kAllowedIncRoot);
        parse_deployment_sections_impl(inc_root, cfg, inc.parent_path(), true, false);
    }

    if (allow_root_cluster_keys) { parse_cluster_fields(root, cfg); }

    if (const auto ct = root.table("cluster"); ct.valid()) {
        constexpr std::array<std::string_view, 12> kAllowedClusterKeys = {
            "launcher",       "master_host",         "bootstrap_bind_host", "bootstrap_port",
            "control_port",   "control_mux_port",    "connect_timeout_ms",  "bootstrap_timeout_ms",
            "shutdown_timeout_ms", "expected_nodes", "worker_binary",       "comm_backend",
        };
        ct.reject_unknown_keys(kAllowedClusterKeys);
        parse_cluster_fields(ct, cfg);
    }

    if (const auto pt = root.table("parallel"); pt.valid()) {
        cfg.has_parallel = true;
        cfg.ranks_per_node_explicit |= pt.contains("ranks_per_node");
        parse_parallel_table(pt, cfg.parallel);
    }

    if (const auto nd = root.table("node_defaults"); nd.valid()) {
        parse_node_fields(nd, cfg.node_defaults, true, 0U);
    }

    if (root.contains("nodes")) {
        cfg.nodes.clear();
        const auto node_tables = root.array_of_tables("nodes");
        for (std::size_t i = 0; i < node_tables.size(); ++i) {
            NodeLaunchSpec n = cfg.node_defaults;
            if (n.worker_binary.empty() && !cfg.worker_binary.empty()) {
                n.worker_binary = cfg.worker_binary;
            }
            parse_node_fields(node_tables[i], n, false, i);
            cfg.nodes.push_back(std::move(n));
        }
    }
}

} // namespace

ClusterLauncherKind parse_cluster_launcher_kind(std::string_view s) {
    if (s == "local" || s == "Local") return ClusterLauncherKind::Local;
    if (s == "ssh" || s == "Ssh" || s == "SSH") return ClusterLauncherKind::Ssh;
    if (s == "external" || s == "External") return ClusterLauncherKind::External;
    throw ConfigError("invalid cluster.launcher '" + std::string(s) +
                          "' (expected: local | ssh | external)",
                      "cluster.launcher");
}

std::string_view cluster_launcher_kind_name(ClusterLauncherKind kind) noexcept {
    switch (kind) {
    case ClusterLauncherKind::Local: return "local";
    case ClusterLauncherKind::Ssh: return "ssh";
    case ClusterLauncherKind::External: return "external";
    }
    return "ssh";
}

std::vector<std::pair<std::string, std::string>> NodeLaunchSpec::effective_env() const {
    std::map<std::string, std::string> merged;
    if (!rdma_hcas.empty()) { merged["NINFER_RDMA_HCAS"] = rdma_hcas; }
    if (!nccl_socket_ifname.empty()) { merged["NCCL_SOCKET_IFNAME"] = nccl_socket_ifname; }
    for (const auto& [k, v] : env) { merged[k] = v; }
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(merged.size());
    for (auto& [k, v] : merged) { out.emplace_back(std::move(k), std::move(v)); }
    return out;
}

void parse_parallel_table(const config::ConfigNode& pt, model::ParallelConfig& parallel) {
    constexpr std::array<std::string_view, 13> kAllowedParallelKeys = {
        "dp",       "pp",             "pcp",              "tp",
        "dcp",      "sp",             "ep",               "etp",
        "vocab_tp", "ranks_per_node", "ranks_per_clique", "stage_layers",
        "stage_layer_counts",
    };
    pt.reject_unknown_keys(kAllowedParallelKeys);

    parallel.dp_size          = pt.u32_or("dp", parallel.dp_size);
    parallel.pp_size          = pt.u32_or("pp", parallel.pp_size);
    parallel.pcp_size         = pt.u32_or("pcp", parallel.pcp_size);
    parallel.tp_size          = pt.u32_or("tp", parallel.tp_size);
    parallel.dcp_size         = pt.u32_or("dcp", parallel.dcp_size);
    parallel.sp_size          = pt.u32_or("sp", parallel.sp_size);
    parallel.ep_size          = pt.u32_or("ep", parallel.ep_size);
    parallel.etp_size         = pt.u32_or("etp", parallel.etp_size);
    parallel.vocab_tp_size    = pt.u32_or("vocab_tp", parallel.vocab_tp_size);
    parallel.ranks_per_node   = pt.u32_or("ranks_per_node", parallel.ranks_per_node);
    parallel.ranks_per_clique = pt.u32_or("ranks_per_clique", parallel.ranks_per_clique);

    const bool has_ranges = pt.contains("stage_layers");
    const bool has_counts = pt.contains("stage_layer_counts");
    if (has_ranges && has_counts) {
        throw ConfigError("specify either parallel.stage_layers or parallel.stage_layer_counts, not both",
                          "parallel");
    }
    if (has_ranges) {
        parallel.stage_layers = parse_stage_layer_ranges(pt.string_array("stage_layers"));
    } else if (has_counts) {
        const auto counts = pt.u32_array("stage_layer_counts");
        parallel.stage_layers.clear();
        parallel.stage_layers.reserve(counts.size());
        std::uint32_t cur = 0;
        for (const std::uint32_t c : counts) {
            if (c == 0U) {
                throw ConfigError("parallel.stage_layer_counts entries must be > 0",
                                  "parallel.stage_layer_counts");
            }
            parallel.stage_layers.push_back(model::StageLayerRange{cur, cur + c});
            cur += c;
        }
    }
}

void parse_deployment_sections(const config::ConfigNode& root, DeploymentConfig& cfg,
                               const std::filesystem::path& base_dir,
                               bool allow_root_cluster_keys) {
    parse_deployment_sections_impl(root, cfg, base_dir, allow_root_cluster_keys, true);
}

DeploymentConfig parse_deployment_toml(std::string_view toml_text) {
    const auto root = config::ConfigNode::parse_toml(toml_text);
    constexpr std::array<std::string_view, 17> kAllowedStandaloneKeys = {
        "topology_file",   "launcher",          "master_host",       "bootstrap_bind_host",
        "bootstrap_port",  "control_port",      "control_mux_port",  "connect_timeout_ms",
        "bootstrap_timeout_ms", "shutdown_timeout_ms", "expected_nodes", "worker_binary",
        "comm_backend",    "cluster",           "parallel",          "node_defaults",
        "nodes",
    };
    root.reject_unknown_keys(kAllowedStandaloneKeys);
    DeploymentConfig cfg{};
    parse_deployment_sections(root, cfg, {}, true);
    return cfg;
}

DeploymentConfig load_deployment_toml(const std::filesystem::path& path) {
    const auto root = config::ConfigNode::load_file(path);
    constexpr std::array<std::string_view, 17> kAllowedStandaloneKeys = {
        "topology_file",   "launcher",          "master_host",       "bootstrap_bind_host",
        "bootstrap_port",  "control_port",      "control_mux_port",  "connect_timeout_ms",
        "bootstrap_timeout_ms", "shutdown_timeout_ms", "expected_nodes", "worker_binary",
        "comm_backend",    "cluster",           "parallel",          "node_defaults",
        "nodes",
    };
    root.reject_unknown_keys(kAllowedStandaloneKeys);
    DeploymentConfig cfg{};
    parse_deployment_sections(root, cfg, path.parent_path(), true);
    return cfg;
}

model::ExecutionTopology build_deployment_topology(const DeploymentConfig& cfg) {
    model::ParallelConfig pcfg = cfg.parallel;
    if (!cfg.nodes.empty()) {
        pcfg.rank_localities.clear();
        pcfg.rank_device_ids.clear();
        for (const auto& node : cfg.nodes) {
            if (!node.numa_nodes.empty() && node.numa_nodes.size() != node.device_ids.size()) {
                throw std::invalid_argument("DeploymentConfig node " +
                                            std::to_string(node.node_id) +
                                            ": numa_nodes size mismatch with device_ids");
            }
            for (std::size_t local_idx = 0; local_idx < node.device_ids.size(); ++local_idx) {
                ninfer::Locality loc{};
                loc.node_id   = node.node_id;
                loc.domain_id = node.domain_id;
                loc.clique_id = node.clique_id;
                loc.numa_node = (local_idx < node.numa_nodes.size()) ? node.numa_nodes[local_idx]
                                                                     : 0U;
                pcfg.rank_localities.push_back(loc);
                pcfg.rank_device_ids.push_back(node.device_ids[local_idx]);
            }
        }
        const std::uint32_t expected_world = (pcfg.dp_size * pcfg.pp_size * pcfg.pcp_size * pcfg.tp_size);
        if (pcfg.rank_localities.size() != expected_world) {
            throw std::invalid_argument("DeploymentConfig total node GPUs (" +
                                        std::to_string(pcfg.rank_localities.size()) +
                                        ") != parallel world_size (" +
                                        std::to_string(expected_world) + ")");
        }
    } else if (cfg.expected_nodes > 0U) {
        const std::uint32_t expected_world = (pcfg.dp_size * pcfg.pp_size * pcfg.pcp_size * pcfg.tp_size);
        if (expected_world % cfg.expected_nodes != 0U) {
            throw std::invalid_argument("DeploymentConfig parallel world_size (" +
                                        std::to_string(expected_world) +
                                        ") must be divisible by expected_nodes (" +
                                        std::to_string(cfg.expected_nodes) + ")");
        }
        const std::uint32_t gpus_per_node = expected_world / cfg.expected_nodes;
        pcfg.ranks_per_node               = gpus_per_node;
        pcfg.rank_localities.clear();
        pcfg.rank_device_ids.clear();
        for (std::uint32_t nid = 0; nid < cfg.expected_nodes; ++nid) {
            for (std::uint32_t li = 0; li < gpus_per_node; ++li) {
                const std::uint32_t global_rank = nid * gpus_per_node + li;
                ninfer::Locality loc{};
                loc.node_id   = nid;
                loc.domain_id = cfg.node_defaults.domain_id;
                loc.clique_id = (pcfg.ranks_per_clique > 0U)
                                    ? (global_rank / pcfg.ranks_per_clique)
                                    : (cfg.node_defaults.clique_id_explicit
                                           ? cfg.node_defaults.clique_id
                                           : nid);
                loc.numa_node = (li < cfg.node_defaults.numa_nodes.size())
                                    ? cfg.node_defaults.numa_nodes[li]
                                    : 0U;
                pcfg.rank_localities.push_back(loc);
                const std::uint32_t dev = (li < cfg.node_defaults.device_ids.size())
                                              ? cfg.node_defaults.device_ids[li]
                                              : li;
                pcfg.rank_device_ids.push_back(dev);
            }
        }
    }
    return model::build_topology(pcfg);
}

std::uint64_t compute_topology_digest(const model::ExecutionTopology& topology) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    hash_u64(h, topology.digest.lo);
    hash_u64(h, topology.digest.hi);
    for (const auto& r : topology.ranks) {
        hash_u64(h, r.rank);
        hash_u64(h, r.device_id);
        hash_u64(h, r.locality.node_id);
        hash_u64(h, r.locality.domain_id);
        hash_u64(h, r.locality.clique_id);
        hash_u64(h, r.locality.numa_node);
    }
    for (const auto& g : topology.groups) {
        hash_u64(h, g.id);
        hash_u64(h, static_cast<std::uint64_t>(g.usage));
        hash_u64(h, static_cast<std::uint64_t>(g.stream_domain));
        for (const auto m : g.members) { hash_u64(h, m); }
    }
    return h;
}

} // namespace ninfer::distributed
