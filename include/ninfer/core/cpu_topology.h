#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer {

using CpuAffinity = std::vector<std::uint32_t>; // OS logical CPU IDs.

struct CpuProcessor {
    std::uint32_t cpu = 0;
    std::optional<std::uint32_t> core;
    std::optional<std::uint32_t> cache;
    std::optional<std::uint32_t> numa_node;
    std::optional<std::uint32_t> package;
};

struct CpuCache {
    std::uint32_t id         = 0;
    std::uint32_t level      = 0;
    std::uint64_t bytes      = 0;
    std::uint32_t line_bytes = 0;
};

struct CpuTopologyInfo {
    std::vector<CpuProcessor> processors;
    std::vector<CpuCache> caches;
};

// A snapshot limited to the discovering thread's allowed affinity. Discovery does not bind it.
class CpuTopology {
public:
    CpuTopology();
    ~CpuTopology();
    CpuTopology(const CpuTopology&)            = delete;
    CpuTopology& operator=(const CpuTopology&) = delete;

    [[nodiscard]] const CpuTopologyInfo& info() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend CpuAffinity current_thread_affinity(const CpuTopology&);
    friend void bind_current_thread(const CpuTopology&, std::span<const std::uint32_t>);
};

[[nodiscard]] CpuAffinity current_thread_affinity(const CpuTopology&);
// Only changes the calling thread; requested CPUs must belong to the snapshot.
void bind_current_thread(const CpuTopology&, std::span<const std::uint32_t> cpus);

struct CpuTeamPlan {
    CpuAffinity worker_cpus; // One fixed CPU per worker; order defines rank.
};

// Physical cores first, ordered by visible cache/core; optional SMT siblings follow.
// Unknown core identities remain independent CPUs. These helpers do not create threads.
[[nodiscard]] CpuAffinity cpu_worker_order(const CpuTopologyInfo&, bool use_smt = false);
[[nodiscard]] CpuTeamPlan plan_cpu_team(const CpuTopologyInfo&, std::uint32_t workers,
                                        bool use_smt = false);
void validate_cpu_affinity(const CpuTopologyInfo&, std::span<const std::uint32_t> cpus);


// Process-local OS host and IPC namespace identity (cached once per process).
struct LocalHostIdentity {
    std::string boot_id;
    std::uint64_t ipc_ns_ino = 0;
};

[[nodiscard]] const LocalHostIdentity& query_local_host_identity();
[[nodiscard]] std::uint32_t derive_host_node_id(std::string_view boot_id) noexcept;

// Pure-CPU PCIe/NUMA RDMA HCA affinity descriptor and selection primitives.
struct RdmaHcaAffinity {
    std::string device_name;
    std::string pci_sysfs_path;
    int numa_node         = -1;
    int pcie_common_depth = 0;
    bool same_numa        = true;
    bool is_bonded        = false;
};

[[nodiscard]] int sysfs_common_path_depth(std::string_view path_a,
                                          std::string_view path_b) noexcept;

[[nodiscard]] std::vector<RdmaHcaAffinity>
select_preferred_hca_tier(std::span<const RdmaHcaAffinity> all,
                          std::span<const std::string> explicit_allowlist,
                          bool prefer_closest_tier);

// Deterministic cross-process P2P clique ID derived from sorted unique physical GPU UUIDs.
[[nodiscard]] std::uint32_t
compute_p2p_clique_id(std::span<const std::string> reachable_gpu_uuids) noexcept;

struct RdmaRailMatchEndpoint {
    std::uint8_t link_layer = 0;
    std::uint32_t network   = 0;
};

// Stage 1: exact same-subnet (network != 0) 1:1 matching on identical link_layer.
// Stage 2: when Stage 1 produces 0 pairs (routed L3 RoCE across /24 subnets or IB),
//          1:1 affinity-order pairing on identical link_layer.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>>
match_rdma_rail_endpoints(std::span<const RdmaRailMatchEndpoint> local,
                          std::span<const RdmaRailMatchEndpoint> remote);

} // namespace ninfer
