#pragma once

#include "core/buffer.h"
#include "core/device.h"
#include "core/dtype.h"
#include "distributed/topology.h"
#include "ninfer/observability/execution.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::distributed {

using ninfer::CommunicationPolicy;

enum class Reduction : std::uint8_t { Sum, Max };
enum class Collective : std::uint8_t { AllReduce, Broadcast, AllGather, ReduceScatter };

struct CollectiveCall {
    Collective operation;
    DType dtype;
    std::size_t count;
    Reduction reduction = Reduction::Sum;
    std::uint32_t root  = 0;
};

// Permitted counts are min_count + n*step through max_count, inclusive. AllGather counts
// local input elements; ReduceScatter counts local output elements. Other counts are per rank.
struct CollectiveRequirement {
    Collective operation;
    DType dtype;
    std::size_t min_count, max_count, step = 1;
    Reduction reduction = Reduction::Sum;
    std::uint32_t root  = 0;

    bool operator==(const CollectiveRequirement&) const = default;
    [[nodiscard]] bool contains(const CollectiveCall&) const noexcept;
};

struct PeerRequirement {
    std::uint32_t peer;
    std::size_t send_bytes, receive_bytes;

    bool operator==(const PeerRequirement&) const = default;
};

// First-class device-driven variable-length All-to-All declaration (e.g. MoE dispatch/combine).
// max_peer_* bounds a single peer transfer; zero-byte transfers send zero payload bytes.
struct VariableAllToAllRequirement {
    std::size_t max_peer_send_bytes    = 0;
    std::size_t max_peer_receive_bytes = 0;

    bool operator==(const VariableAllToAllRequirement&) const = default;
};

// Device-driven variable-length All-to-All descriptor (L2 baseline contract, Graph-capturable).
// Per remote peer p != self:
//  - send source: send_base + (send_offsets_dev ? send_offsets_dev[p] : p * send_peer_stride)
//  - send length: send_bytes_dev[p] bytes (device uint64_t[group.size()])
//  - recv dest:   recv_base + (recv_offsets_dev ? recv_offsets_dev[p] : p * recv_peer_stride)
//  - recv length: written to recv_bytes_dev[p] bytes (device uint64_t[group.size()])
// Zero-byte transfers transmit zero payload bytes on the wire and never dereference source/dest.
struct DeviceVarlenAllToAll {
    const void* send_base                 = nullptr;
    void* recv_base                       = nullptr;
    std::size_t send_peer_stride          = 0;
    std::size_t recv_peer_stride          = 0;
    const std::uint64_t* send_offsets_dev = nullptr;
    const std::uint64_t* recv_offsets_dev = nullptr;
    const std::uint64_t* send_bytes_dev   = nullptr;
    std::uint64_t* recv_bytes_dev         = nullptr;
    std::size_t max_peer_send_bytes       = 0;
    std::size_t max_peer_receive_bytes    = 0;
};

struct GroupRequirements {
    GroupId group;
    std::vector<CollectiveRequirement> collectives;
    std::vector<PeerRequirement> peers;
    std::optional<VariableAllToAllRequirement> variable_all_to_all;

    [[nodiscard]] bool empty() const noexcept {
        return collectives.empty() && peers.empty() &&
               (!variable_all_to_all || (!variable_all_to_all->max_peer_send_bytes &&
                                         !variable_all_to_all->max_peer_receive_bytes));
    }
};

// Merges `req` into `target` by `req.group` (appending collectives and taking max bounds for peers
// and variable All-to-All requirements).
void merge_group_requirements(std::vector<GroupRequirements>& target, GroupRequirements req);

struct CommunicationBudget {
    std::uint32_t max_active_groups_per_rank   = 16;
    std::size_t estimated_bytes_per_nccl_group = 64ULL << 20;
    // Zero disables the hard persistent byte ceiling while still reporting estimates.
    std::size_t max_persistent_bytes_per_rank = 0;
};

struct RankCommunicationBudgetReport {
    RankId rank                   = 0;
    std::uint32_t active_groups   = 0;
    std::uint32_t compute_groups  = 0;
    std::uint32_t transfer_groups = 0;
    std::uint32_t pipeline_groups = 0;
    std::size_t estimated_bytes   = 0;
};

// Upfront pre-connect budget check across all active (non-empty) groups of the topology.
[[nodiscard]] std::vector<RankCommunicationBudgetReport>
validate_communication_budget(const ExecutionTopology&,
                              std::span<const GroupRequirements> all_group_requirements,
                              const CommunicationBudget& = {});

struct BackendConnection {
    CommunicationBackend backend;
    std::vector<std::byte> data;
};

struct CollectiveRoute {
    CollectiveRequirement counts;
    CommunicationBackend backend;

    bool operator==(const CollectiveRoute&) const = default;
};

// Frozen after selection and agreed by all group members before backend initialization.
// Peer transfers share one backend, including independently submitted sends and receives.
struct GroupRouting {
    std::vector<CollectiveRoute> collectives;
    std::optional<CommunicationBackend> peers;
    std::optional<CommunicationBackend> variable_all_to_all;

    bool operator==(const GroupRouting&) const = default;
};

struct GroupPreparation {
    GroupRequirements requirements;
    std::vector<BackendConnection> connections;
    GroupRouting routing;
};

struct CommunicationPreparation {
    RankId rank;
    std::vector<GroupPreparation> groups;
    CommunicationPolicy policy = CommunicationPolicy::Auto;
};

struct PeerTransfer {
    std::uint32_t peer;
    ConstMemorySpan send;
    MemorySpan receive;
};

// Optional execution budget hint for communication backends (zero-overhead default).
// Backends on low-CU or CE-capable devices may honor max_ctas / prefer_copy_engine directly.
struct CommExecutionHint {
    std::uint32_t max_ctas  = 0;     // 0 = backend automatic; >0 = cap SM/CU usage under overlap
    bool prefer_copy_engine = false; // Prefer 0-CU Copy Engine when backend supports it
    friend bool operator==(CommExecutionHint, CommExecutionHint) noexcept = default;
};

// Pre-registered symmetric device window handle (abstracts Direct-IPC / CUDA IPC / RDMA MR)
// so Graph capture/replay performs zero runtime address lookup.
struct SymmetricWindowHandle {
    std::uint64_t id = 0;
    MemorySpan local{};

    [[nodiscard]] explicit operator bool() const noexcept { return id != 0; }
    friend bool operator==(const SymmetricWindowHandle& a,
                           const SymmetricWindowHandle& b) noexcept {
        return a.id == b.id && a.local.data == b.local.data && a.local.bytes == b.local.bytes &&
               a.local.device == b.local.device;
    }
};

// Checks agreement before entering any backend connection or device work.
void validate_communication_preparation(const ExecutionTopology&,
                                        std::span<const CommunicationPreparation>);

class CommunicationContext;

// Static pre-connect hardware/topology fabric profile probe invoked when CommunicationContext
// initializes each Group (BEFORE plan_execution and communication_requirements).
// Track B platform backends (e.g. libixml) or tests can register a probe so memory planning,
// GroupRequirements, and MoE backend creation always observe one identical finalized profile.
using FabricProfileProbe = std::function<GroupFabricProfile(
    const DeviceContext&, const GroupDescription&, CommunicationPolicy, GroupFabricProfile)>;

void set_fabric_profile_probe(FabricProfileProbe probe);
[[nodiscard]] FabricProfileProbe current_fabric_profile_probe();

// RAII guard restoring the previous FabricProfileProbe on scope exit (for deterministic tests).
class ScopedFabricProfileProbe {
public:
    explicit ScopedFabricProfileProbe(FabricProfileProbe probe)
        : previous_(current_fabric_profile_probe()) {
        set_fabric_profile_probe(std::move(probe));
    }
    ~ScopedFabricProfileProbe() { set_fabric_profile_probe(std::move(previous_)); }
    ScopedFabricProfileProbe(const ScopedFabricProfileProbe&)            = delete;
    ScopedFabricProfileProbe& operator=(const ScopedFabricProfileProbe&) = delete;

private:
    FabricProfileProbe previous_;
};

// A stable logical group. Preparation installs its resources before execution. The owner
// orders all uses, including cross-stream dependencies, and retains it through Graph retirement.
class Group {
public:
    ~Group();
    Group(const Group&)            = delete;
    Group& operator=(const Group&) = delete;
    [[nodiscard]] GroupId id() const noexcept;
    [[nodiscard]] std::uint32_t rank() const noexcept;
    [[nodiscard]] std::uint32_t size() const noexcept;
    [[nodiscard]] StreamDomain stream_domain() const noexcept;
    [[nodiscard]] Device device() const noexcept;
    [[nodiscard]] GroupFabricProfile fabric_profile() const noexcept;
    [[nodiscard]] CommunicationStatistics statistics() const;
    [[nodiscard]] bool supports_graph_gating() const noexcept;
    [[nodiscard]] CommunicationGraphWork captured_work() const;
    void record_graph(CommunicationGraphWork&, const std::function<void()>&) const;
    void replayed(const CommunicationGraphWork&) const noexcept;
    // Pre-registers a symmetric device buffer window for Graph-safe zero-lookup communication.
    [[nodiscard]] SymmetricWindowHandle register_window(MemorySpan local_span) const;
    void unregister_window(SymmetricWindowHandle) const noexcept;
    // All mutually dependent sends/receives are enqueued together, with one entry per peer.
    // Receive buffers are disjoint from all send buffers and from other receives.
    void exchange(std::span<const PeerTransfer>, CudaExecutionView,
                  CommExecutionHint = {}) const;
    // Device-driven variable-length All-to-All across group peers (Graph-capturable;
    // zero-byte sends transmit zero payload bytes on the wire; zero 64-bit/P2P atomic contract).
    void variable_all_to_all(const DeviceVarlenAllToAll&, CudaExecutionView,
                             CommExecutionHint = {}) const;
    void enqueue(const CollectiveCall&, const void* source, void* destination, CudaExecutionView,
                 CommExecutionHint = {}) const;
private:
    friend class CommunicationContext;
    struct Impl;
    explicit Group(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};

// RAII owner for a Group::register_window handle.
class ScopedSymmetricWindow {
public:
    ScopedSymmetricWindow() noexcept = default;
    ScopedSymmetricWindow(const Group& group, MemorySpan local_span)
        : group_(&group), handle_(group.register_window(local_span)) {}
    ~ScopedSymmetricWindow() noexcept { reset(); }
    ScopedSymmetricWindow(const ScopedSymmetricWindow&)            = delete;
    ScopedSymmetricWindow& operator=(const ScopedSymmetricWindow&) = delete;
    ScopedSymmetricWindow(ScopedSymmetricWindow&& other) noexcept
        : group_(std::exchange(other.group_, nullptr)),
          handle_(std::exchange(other.handle_, SymmetricWindowHandle{})) {}
    ScopedSymmetricWindow& operator=(ScopedSymmetricWindow&& other) noexcept {
        if (this != &other) {
            reset();
            group_  = std::exchange(other.group_, nullptr);
            handle_ = std::exchange(other.handle_, SymmetricWindowHandle{});
        }
        return *this;
    }

    void reset() noexcept {
        if (group_ && handle_) group_->unregister_window(handle_);
        group_  = nullptr;
        handle_ = {};
    }

    [[nodiscard]] SymmetricWindowHandle handle() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return bool(handle_); }

private:
    const Group* group_           = nullptr;
    SymmetricWindowHandle handle_ = {};
};

class CommunicationContext {
public:
    CommunicationContext(const DeviceContext&, const ExecutionTopology&, RankId,
                         std::shared_ptr<std::atomic<bool>> stop = {},
                         CommunicationPolicy policy              = CommunicationPolicy::Auto);
    ~CommunicationContext();
    CommunicationContext(const CommunicationContext&)            = delete;
    CommunicationContext& operator=(const CommunicationContext&) = delete;
    // Candidates are prepared locally, resolved against peers, then selected backends connect
    // and warm up. Empty groups are lazily skipped (zero physical communicators created).
    [[nodiscard]] CommunicationPreparation prepare(std::span<const GroupRequirements>,
                                                   CommunicationPolicy = CommunicationPolicy::Auto);
    [[nodiscard]] CommunicationPreparation select(std::span<const CommunicationPreparation>,
                                                  std::chrono::steady_clock::time_point deadline);
    void connect(std::span<const CommunicationPreparation>,
                 std::chrono::steady_clock::time_point deadline);
    void warmup();
    // An execution window includes all asynchronous consumers. Active windows keep network
    // progress awake; idle windows may park it. Enqueue and replay notifications also wake it.
    void set_active(bool) noexcept;
    [[nodiscard]] const Group& group(GroupId) const;
    // The execution owner calls progress/abort. I/O may only set the atomic stop intent.
    void request_stop() noexcept;
    void check();
    void abort() noexcept;
    void close(std::chrono::steady_clock::time_point deadline);
    [[nodiscard]] std::vector<CommunicationStatistics> statistics() const;
    void sample_startup_memory();
    void reset_statistics();
    void observe_totals(CommunicationWork& eager, CommunicationWork& graph) const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::distributed
