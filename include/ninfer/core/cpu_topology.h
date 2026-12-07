#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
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

} // namespace ninfer
