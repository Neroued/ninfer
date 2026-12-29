#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/core/config.h"
#include "ninfer/model/topology.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::distributed {

enum class ClusterLauncherKind : std::uint8_t {
    Local    = 0, // Single-node local ShmControlBus workers
    Ssh      = 1, // Leader spawns remote node-proxies via SSH
    External = 2, // Orchestrator (K8s/Slurm/Docker/systemd) launches workers symmetrically
};

[[nodiscard]] ClusterLauncherKind parse_cluster_launcher_kind(std::string_view s);
[[nodiscard]] std::string_view cluster_launcher_kind_name(ClusterLauncherKind kind) noexcept;

struct NodeLaunchSpec {
    std::uint32_t node_id      = 0;
    std::uint32_t domain_id    = 0;
    std::uint32_t clique_id    = 0;
    bool clique_id_explicit    = false;
    std::string host           = "127.0.0.1"; // Management / SSH / Mux host
    std::string data_ip        = "127.0.0.1"; // High-speed data / RoCE IP
    std::uint16_t control_port = 0;           // 0 = inherit DeploymentConfig::control_mux_port
    std::string ssh_user;                     // Optional SSH user
    std::uint16_t ssh_port = 0;               // 0 = default SSH port (22)
    std::vector<std::string> ssh_options;     // Optional extra ssh flags
    std::string artifact_path;                // Optional per-node override for .ninfer path
    std::string ngram_artifact_path;          // Optional per-node override for companion n-gram .ninfer path
    std::string worker_binary;                // Optional per-node override for ninfer-worker
    std::vector<std::pair<std::string, std::string>> env; // Generic per-node env vars
    std::string rdma_hcas;                    // Convenience sugar -> NINFER_RDMA_HCAS
    std::string nccl_socket_ifname;           // Convenience sugar -> NCCL_SOCKET_IFNAME
    std::vector<std::uint32_t> device_ids;    // Explicit physical GPU device order
    std::vector<std::uint32_t> numa_nodes;    // Optional per-GPU NUMA node (default 0)
    bool is_local = true;

    // Returns merged environment variables (rdma_hcas + nccl_socket_ifname + explicit env;
    // explicit env entries win on key collision).
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> effective_env() const;
};

struct DeploymentConfig {
    model::ParallelConfig parallel{};
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    ClusterLauncherKind launcher          = ClusterLauncherKind::Ssh;
    std::string master_host               = "127.0.0.1";
    std::string bootstrap_bind_host       = "0.0.0.0";
    std::uint16_t bootstrap_port          = 29500;
    std::uint16_t control_mux_port        = 29501;
    std::uint32_t bootstrap_timeout_ms    = 120000;
    std::uint32_t shutdown_timeout_ms     = 3000;
    std::uint32_t expected_nodes          = 0; // External mode: 0 = infer from nodes.size()
    bool has_parallel                     = false;
    bool ranks_per_node_explicit          = false;
    std::string worker_binary;                 // Default remote worker binary
    NodeLaunchSpec node_defaults{};            // Inherited by every [[nodes]] entry
    std::vector<NodeLaunchSpec> nodes;
};

// Parses [parallel] table (supporting stage_layers and stage_layer_counts) with strict key checks.
void parse_parallel_table(const config::ConfigNode& pt, model::ParallelConfig& parallel);

// Parses cluster/parallel/node_defaults/nodes sections from a TOML root (either standalone
// deployment.toml or unified serve.toml). Supports single-level `topology_file` inclusion.
void parse_deployment_sections(const config::ConfigNode& root, DeploymentConfig& cfg,
                               const std::filesystem::path& base_dir = {},
                               bool allow_root_cluster_keys          = false);

[[nodiscard]] DeploymentConfig parse_deployment_toml(std::string_view toml_text);
[[nodiscard]] DeploymentConfig load_deployment_toml(const std::filesystem::path& path);

// Builds ExecutionTopology with rank_localities & rank_device_ids populated from cfg.nodes
// (or synthesized uniformly for external rendezvous when expected_nodes > 0).
[[nodiscard]] model::ExecutionTopology build_deployment_topology(const DeploymentConfig& cfg);

// Deterministic 64-bit digest covering all 9 parallel axes, rank coordinates, localities, and groups.
[[nodiscard]] std::uint64_t
compute_topology_digest(const model::ExecutionTopology& topology) noexcept;

} // namespace ninfer::distributed
