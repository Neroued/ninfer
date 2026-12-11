#include "ninfer/core/cpu_topology.h"
#include "ninfer/hash.h"
#include "workers.h"

#include <sys/stat.h>

#include <fstream>

#include <hwloc.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>

namespace ninfer {
namespace {

struct Bitmap {
    Bitmap() : value(hwloc_bitmap_alloc()) {
        if (!value) throw std::bad_alloc();
    }

    ~Bitmap() { hwloc_bitmap_free(value); }

    Bitmap(const Bitmap&)            = delete;
    Bitmap& operator=(const Bitmap&) = delete;
    hwloc_bitmap_t value;
};

void check(int result, const char* operation) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), operation);
}

CpuAffinity cpu_list(hwloc_const_bitmap_t bitmap) {
    CpuAffinity result;
    int cpu;
    hwloc_bitmap_foreach_begin(cpu, bitmap) { result.push_back(cpu); }
    hwloc_bitmap_foreach_end();
    return result;
}

bool data_cache(hwloc_obj_type_t type) {
    return type == HWLOC_OBJ_L1CACHE || type == HWLOC_OBJ_L2CACHE || type == HWLOC_OBJ_L3CACHE ||
           type == HWLOC_OBJ_L4CACHE || type == HWLOC_OBJ_L5CACHE;
}

} // namespace

struct CpuTopology::Impl {
    hwloc_topology_t topology = nullptr;
    CpuTopologyInfo info;

    ~Impl() {
        if (topology) hwloc_topology_destroy(topology);
    }
};

CpuTopology::CpuTopology() : impl_(std::make_unique<Impl>()) {
    auto& state = *impl_;
    check(hwloc_topology_init(&state.topology), "initialize CPU topology");
    check(hwloc_topology_set_flags(state.topology, HWLOC_TOPOLOGY_FLAG_DONT_CHANGE_BINDING),
          "configure CPU topology");
    check(hwloc_topology_set_io_types_filter(state.topology, HWLOC_TYPE_FILTER_KEEP_NONE),
          "disable CPU topology I/O discovery");
    check(hwloc_topology_load(state.topology), "discover CPU topology");
    Bitmap allowed;
    check(hwloc_get_cpubind(state.topology, allowed.value, HWLOC_CPUBIND_THREAD),
          "read CPU affinity");
    hwloc_bitmap_and(allowed.value, allowed.value,
                     hwloc_topology_get_allowed_cpuset(state.topology));
    std::map<hwloc_obj_t, std::uint32_t> caches;
    hwloc_obj_t pu = nullptr;
    while ((pu = hwloc_get_next_obj_by_type(state.topology, HWLOC_OBJ_PU, pu))) {
        if (!hwloc_bitmap_isset(allowed.value, pu->os_index)) continue;
        CpuProcessor processor{pu->os_index, {}, {}, {}, {}};
        hwloc_obj_t cache = nullptr;
        for (auto parent = pu->parent; parent; parent = parent->parent) {
            if (parent->type == HWLOC_OBJ_CORE) processor.core = parent->logical_index;
            if (parent->type == HWLOC_OBJ_PACKAGE && !processor.package)
                processor.package = parent->logical_index;
            if (data_cache(parent->type)) cache = parent;
        }
        const int numa_count = hwloc_get_nbobjs_by_type(state.topology, HWLOC_OBJ_NUMANODE);
        for (int ni = 0; ni < numa_count; ++ni) {
            auto* numa = hwloc_get_obj_by_type(state.topology, HWLOC_OBJ_NUMANODE, ni);
            if (numa && numa->cpuset && hwloc_bitmap_isset(numa->cpuset, pu->os_index)) {
                processor.numa_node = static_cast<std::uint32_t>(numa->os_index);
                break;
            }
        }
        if (cache) {
            const auto [it, inserted] = caches.emplace(cache, state.info.caches.size());
            processor.cache           = it->second;
            if (inserted) {
                state.info.caches.push_back({it->second, cache->attr->cache.depth,
                                             cache->attr->cache.size, cache->attr->cache.linesize});
            }
        }
        state.info.processors.push_back(processor);
    }
    if (state.info.processors.empty()) throw std::runtime_error("no available CPUs");
}

CpuTopology::~CpuTopology() = default;

const CpuTopologyInfo& CpuTopology::info() const noexcept { return impl_->info; }

CpuAffinity current_thread_affinity(const CpuTopology& topology) {
    Bitmap bitmap;
    check(hwloc_get_cpubind(topology.impl_->topology, bitmap.value, HWLOC_CPUBIND_THREAD),
          "read CPU affinity");
    return cpu_list(bitmap.value);
}

void validate_cpu_affinity(const CpuTopologyInfo& topology, std::span<const std::uint32_t> cpus) {
    if (cpus.empty()) throw std::invalid_argument("CPU affinity must not be empty");
    std::set<std::uint32_t> seen;
    for (const auto cpu : cpus) {
        const auto found = std::find_if(topology.processors.begin(), topology.processors.end(),
                                        [=](const auto& p) { return p.cpu == cpu; });
        if (found == topology.processors.end() || !seen.insert(cpu).second)
            throw std::invalid_argument("CPU affinity is unavailable or duplicated");
    }
}

void bind_current_thread(const CpuTopology& topology, std::span<const std::uint32_t> cpus) {
    validate_cpu_affinity(topology.info(), cpus);
    Bitmap requested;
    for (const auto cpu : cpus) hwloc_bitmap_set(requested.value, cpu);
    check(hwloc_set_cpubind(topology.impl_->topology, requested.value,
                            HWLOC_CPUBIND_THREAD | HWLOC_CPUBIND_STRICT),
          "bind CPU thread");
    Bitmap actual;
    check(hwloc_get_cpubind(topology.impl_->topology, actual.value, HWLOC_CPUBIND_THREAD),
          "verify CPU affinity");
    if (!hwloc_bitmap_isequal(actual.value, requested.value))
        throw std::runtime_error("CPU affinity did not match the requested set");
}

CpuAffinity cpu_worker_order(const CpuTopologyInfo& topology, bool use_smt) {
    auto processors = topology.processors;
    std::sort(processors.begin(), processors.end(), [](const auto& a, const auto& b) {
        return std::tie(a.cache, a.core, a.cpu) < std::tie(b.cache, b.core, b.cpu);
    });
    CpuAffinity result, siblings;
    std::set<std::uint32_t> cores;
    for (const auto& p : processors) {
        if (!p.core || cores.insert(*p.core).second)
            result.push_back(p.cpu);
        else
            siblings.push_back(p.cpu);
    }
    if (use_smt) result.insert(result.end(), siblings.begin(), siblings.end());
    return result;
}

CpuTeamPlan plan_cpu_team(const CpuTopologyInfo& topology, std::uint32_t workers, bool use_smt) {
    auto cpus = cpu_worker_order(topology, use_smt);
    if (workers == 0 || workers > cpus.size())
        throw std::invalid_argument("CPU team size exceeds the selected processors");
    cpus.resize(workers);
    return {std::move(cpus)};
}

std::vector<std::thread> cpu_detail::start_workers(std::uint32_t count,
                                                   std::function<void(std::uint32_t)> initialize,
                                                   WorkerBody body, void* argument) {
    if (count == 0 || !initialize || !body)
        throw std::invalid_argument("invalid CPU worker startup");

    struct Startup {
        std::mutex mutex;
        std::condition_variable changed;
        std::uint32_t ready                                   = 0;
        enum class Decision { Pending, Run, Cancel } decision = Decision::Pending;
        std::exception_ptr error;
        std::function<void(std::uint32_t)> initialize;
    };

    auto startup        = std::make_shared<Startup>();
    startup->initialize = std::move(initialize);
    std::vector<std::thread> threads;
    threads.reserve(count);
    try {
        for (std::uint32_t rank = 0; rank < count; ++rank) {
            threads.emplace_back([startup, body, argument, rank]() mutable {
                std::exception_ptr error;
                try {
                    startup->initialize(rank);
                } catch (...) { error = std::current_exception(); }
                bool run;
                {
                    std::unique_lock lock(startup->mutex);
                    if (error && !startup->error) startup->error = error;
                    ++startup->ready;
                    startup->changed.notify_all();
                    startup->changed.wait(
                        lock, [&] { return startup->decision != Startup::Decision::Pending; });
                    run = startup->decision == Startup::Decision::Run;
                }
                startup.reset();
                if (run) body(argument, rank);
            });
        }
        {
            std::unique_lock lock(startup->mutex);
            startup->changed.wait(lock, [&] { return startup->ready == count; });
            if (startup->error) std::rethrow_exception(startup->error);
            startup->decision = Startup::Decision::Run;
        }
        startup->changed.notify_all();
    } catch (...) {
        {
            std::lock_guard lock(startup->mutex);
            startup->decision = Startup::Decision::Cancel;
        }
        startup->changed.notify_all();
        join_workers(threads);
        throw;
    }
    return threads;
}

void cpu_detail::join_workers(std::span<std::thread> workers) noexcept {
    for (auto& worker : workers)
        if (worker.joinable()) worker.join();
}


const LocalHostIdentity& query_local_host_identity() {
    static const LocalHostIdentity kIdentity = []() {
        LocalHostIdentity id{};
        if (std::ifstream f("/proc/sys/kernel/random/boot_id"); f.good()) {
            std::getline(f, id.boot_id);
            while (!id.boot_id.empty() &&
                   (id.boot_id.back() == '\n' || id.boot_id.back() == '\r' ||
                    id.boot_id.back() == ' ')) {
                id.boot_id.pop_back();
            }
        }
        struct stat st {};
        if (::stat("/proc/self/ns/ipc", &st) == 0) {
            id.ipc_ns_ino = static_cast<std::uint64_t>(st.st_ino);
        }
        return id;
    }();
    return kIdentity;
}

std::uint32_t derive_host_node_id(std::string_view boot_id) noexcept {
    if (boot_id.empty()) { return 0U; }
    const auto bh = hash128(boot_id);
    return static_cast<std::uint32_t>(bh.lo ^ (bh.lo >> 32U)) | 1U;
}

int sysfs_common_path_depth(std::string_view path_a, std::string_view path_b) noexcept {
    if (path_a.empty() || path_b.empty()) { return 0; }
    auto next_comp = [](std::string_view s, std::size_t& pos) -> std::string_view {
        while (pos < s.size() && s[pos] == '/') { ++pos; }
        const std::size_t start = pos;
        while (pos < s.size() && s[pos] != '/') { ++pos; }
        return s.substr(start, pos - start);
    };
    std::size_t ia = 0;
    std::size_t ib = 0;
    int depth      = 0;
    while (true) {
        const auto ca = next_comp(path_a, ia);
        const auto cb = next_comp(path_b, ib);
        if (ca.empty() || cb.empty() || ca != cb) { break; }
        ++depth;
    }
    return depth;
}

std::vector<RdmaHcaAffinity>
select_preferred_hca_tier(std::span<const RdmaHcaAffinity> all,
                          std::span<const std::string> explicit_allowlist,
                          bool prefer_closest_tier) {
    std::vector<RdmaHcaAffinity> out;
    if (!explicit_allowlist.empty()) {
        for (const auto& h : all) {
            if (std::find(explicit_allowlist.begin(), explicit_allowlist.end(), h.device_name) !=
                explicit_allowlist.end()) {
                out.push_back(h);
            }
        }
        std::sort(out.begin(), out.end(), [](const RdmaHcaAffinity& a, const RdmaHcaAffinity& b) {
            return std::tuple(!a.same_numa, -a.pcie_common_depth, a.device_name) <
                   std::tuple(!b.same_numa, -b.pcie_common_depth, b.device_name);
        });
        return out;
    }

    for (const auto& h : all) {
        if (!h.is_bonded) { out.push_back(h); }
    }
    if (out.empty()) { return out; }

    std::sort(out.begin(), out.end(), [](const RdmaHcaAffinity& a, const RdmaHcaAffinity& b) {
        return std::tuple(!a.same_numa, -a.pcie_common_depth, a.device_name) <
               std::tuple(!b.same_numa, -b.pcie_common_depth, b.device_name);
    });

    if (prefer_closest_tier) {
        const bool best_numa = out.front().same_numa;
        const int best_depth = out.front().pcie_common_depth;
        out.erase(std::remove_if(out.begin(), out.end(),
                                 [&](const RdmaHcaAffinity& h) {
                                     return h.same_numa != best_numa ||
                                            h.pcie_common_depth != best_depth;
                                 }),
                  out.end());
    }
    return out;
}

std::uint32_t compute_p2p_clique_id(std::span<const std::string> reachable_gpu_uuids) noexcept {
    if (reachable_gpu_uuids.empty()) { return 0U; }
    std::vector<std::string> sorted(reachable_gpu_uuids.begin(), reachable_gpu_uuids.end());
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    std::string joined;
    for (const auto& u : sorted) {
        if (!joined.empty()) { joined.push_back(','); }
        joined += u;
    }
    const auto h = hash128(joined);
    return static_cast<std::uint32_t>(h.lo ^ (h.lo >> 32U) ^ h.hi) | 1U;
}

std::vector<std::pair<std::size_t, std::size_t>>
match_rdma_rail_endpoints(std::span<const RdmaRailMatchEndpoint> local,
                          std::span<const RdmaRailMatchEndpoint> remote) {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::vector<bool> used_r(remote.size(), false);
    for (std::size_t l = 0; l < local.size(); ++l) {
        if (local[l].network == 0U) { continue; }
        for (std::size_t r = 0; r < remote.size(); ++r) {
            if (!used_r[r] && local[l].link_layer == remote[r].link_layer &&
                remote[r].network == local[l].network) {
                pairs.emplace_back(l, r);
                used_r[r] = true;
                break;
            }
        }
    }
    if (!pairs.empty()) { return pairs; }

    // Stage 2: no shared /24 subnet (e.g. L3-routed RoCE v2 across Leaf switches or InfiniBand).
    std::fill(used_r.begin(), used_r.end(), false);
    for (std::size_t l = 0; l < local.size(); ++l) {
        for (std::size_t r = 0; r < remote.size(); ++r) {
            if (!used_r[r] && local[l].link_layer == remote[r].link_layer) {
                pairs.emplace_back(l, r);
                used_r[r] = true;
                break;
            }
        }
    }
    return pairs;
}

} // namespace ninfer
