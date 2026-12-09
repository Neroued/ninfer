#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/model/topology.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::distributed {

struct NodeLaunchSpec {
    std::uint32_t node_id             = 0;
    std::uint32_t clique_id           = 0;
    std::string host                  = "127.0.0.1"; // SSH / management host
    std::string data_ip               = "127.0.0.1"; // High-speed data / RoCE IP
    std::string ssh_user;                            // Optional SSH user
    std::string worker_binary;                       // Optional override path to ninfer-worker
    std::string roce_hcas;                           // e.g. "rocep1s0f0,roceP2p1s0f0"
    std::string nccl_socket_ifname;                  // e.g. "enp1s0f0np0"
    std::vector<std::uint32_t> device_ids;           // Local GPU device IDs hosted on this node
    bool is_local = true;
};

struct DeploymentConfig {
    model::ParallelConfig parallel{};
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    std::string master_host               = "127.0.0.1";
    std::uint16_t bootstrap_port          = 29500;
    std::uint16_t control_mux_port        = 29501;
    std::uint32_t bootstrap_timeout_ms    = 30000;
    std::uint32_t shutdown_timeout_ms     = 3000;
    std::vector<NodeLaunchSpec> nodes;
};

[[nodiscard]] DeploymentConfig parse_deployment_toml(std::string_view toml_text);
[[nodiscard]] DeploymentConfig load_deployment_toml(const std::filesystem::path& path);

// Builds ExecutionTopology with rank_localities & rank_device_ids populated from cfg.nodes.
[[nodiscard]] model::ExecutionTopology build_deployment_topology(const DeploymentConfig& cfg);

// Deterministic 64-bit digest covering all 9 parallel axes, rank coordinates, localities, and groups.
[[nodiscard]] std::uint64_t
compute_topology_digest(const model::ExecutionTopology& topology) noexcept;

} // namespace ninfer::distributed
