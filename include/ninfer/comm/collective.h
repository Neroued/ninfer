#pragma once

#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
class ExecutionView;
struct DeviceContext;
} // namespace ninfer

namespace ninfer::comm {

enum class Reduction : std::uint8_t { Sum, Max };

enum class Collective : std::uint8_t {
    AllReduce,
    Broadcast,
    AllGather,
    ReduceScatter,
    AllToAll,
};

enum class CommSelectionMode : std::uint8_t {
    Auto,     // Select highest-priority applicable target plugin for (Group, Locality, Requirements)
    Explicit, // Exact match by registered plugin name
};

struct CommSelectionPolicy {
    CommSelectionMode mode = CommSelectionMode::Auto;
    std::string backend_name; // Required when mode == Explicit

    [[nodiscard]] static CommSelectionPolicy auto_select() { return {}; }
    [[nodiscard]] static CommSelectionPolicy explicit_backend(std::string name) {
        return {CommSelectionMode::Explicit, std::move(name)};
    }

    friend bool operator==(const CommSelectionPolicy&, const CommSelectionPolicy&) = default;
};

struct CollectiveCall {
    Collective operation = Collective::AllReduce;
    DType dtype          = DType::BF16;
    std::size_t count    = 0;
    Reduction reduction  = Reduction::Sum;
    std::uint32_t root   = 0;

    friend bool operator==(const CollectiveCall&, const CollectiveCall&) = default;
};

struct CollectiveRequirement {
    Collective operation  = Collective::AllReduce;
    DType dtype           = DType::BF16;
    std::size_t min_count = 0;
    std::size_t max_count = 0;
    std::size_t step      = 1;
    Reduction reduction   = Reduction::Sum;
    std::uint32_t root    = 0;

    friend bool operator==(const CollectiveRequirement&, const CollectiveRequirement&) = default;

    [[nodiscard]] bool contains(const CollectiveCall& call) const noexcept {
        if (call.operation != operation || call.dtype != dtype || call.reduction != reduction ||
            call.root != root) {
            return false;
        }
        if (call.count < min_count || call.count > max_count) { return false; }
        return step <= 1 || ((call.count - min_count) % step) == 0;
    }
};

struct PeerRequirement {
    std::uint32_t peer        = 0;
    std::size_t send_bytes    = 0;
    std::size_t receive_bytes = 0;

    friend bool operator==(const PeerRequirement&, const PeerRequirement&) = default;
};

struct PeerTransfer {
    std::uint32_t peer = 0;
    ConstMemorySpan send;
    MemorySpan receive;
};

// First-class device-driven variable-length All-to-All declaration (MoE dispatch/combine).
struct VariableAllToAllRequirement {
    std::size_t max_peer_send_bytes    = 0;
    std::size_t max_peer_receive_bytes = 0;

    friend bool operator==(const VariableAllToAllRequirement&,
                           const VariableAllToAllRequirement&) = default;
};

// Graph-capturable device-driven variable-length All-to-All descriptor.
// Per peer p:
//   send source: send_base + (send_offsets_dev ? send_offsets_dev[p] : p * send_peer_stride)
//   send length: send_bytes_dev[p] bytes
//   recv dest:   recv_base + (recv_offsets_dev ? recv_offsets_dev[p] : p * recv_peer_stride)
//   recv length: written to recv_bytes_dev[p] bytes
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

struct SymmetricWindowHandle {
    std::uint64_t id = 0;
    MemorySpan local_span;
    // Optional GPU-addressable pointer when local_span is HostPinned mapped into device VA.
    void* device_alias = nullptr;

    [[nodiscard]] explicit operator bool() const noexcept { return id != 0; }
    friend bool operator==(const SymmetricWindowHandle& a, const SymmetricWindowHandle& b) noexcept {
        return a.id == b.id && a.local_span.data == b.local_span.data &&
               a.local_span.bytes == b.local_span.bytes && a.local_span.kind == b.local_span.kind &&
               a.local_span.device_id == b.local_span.device_id && a.device_alias == b.device_alias;
    }
};

// Describes work on other streams, independently of the collective's own stream.
enum class CommOverlapMode : std::uint8_t {
    Exclusive         = 0,
    ConcurrentCompute = 1,
};

struct CommExecutionHint {
    std::uint64_t epoch    = 0;
    bool graph_captured    = false;
    bool pdl_dependent     = true; // Allow SM12x PDL overlap with immediately preceding compute kernel
    std::uint32_t max_ctas = 0;    // Nonzero overrides automatic sizing within transport limits.
    CommOverlapMode overlap = CommOverlapMode::Exclusive;
};

struct GroupRequirements {
    model::GroupId group = 0;
    std::vector<CollectiveRequirement> collectives;
    std::vector<PeerRequirement> peers;
    std::optional<VariableAllToAllRequirement> variable_all_to_all;

    [[nodiscard]] bool empty() const noexcept {
        return collectives.empty() && peers.empty() &&
               (!variable_all_to_all || (!variable_all_to_all->max_peer_send_bytes &&
                                         !variable_all_to_all->max_peer_receive_bytes));
    }
};

void merge_group_requirements(std::vector<GroupRequirements>& target, GroupRequirements req);

// Abstract L1 collective/P2P group implemented by transport plugins.
// Never exposes hardware capability queries (supports_*()); upfront GroupRequirements + prepare/connect
// validate every contract at startup.
class CollectiveGroup {
public:
    virtual ~CollectiveGroup() = default;

    [[nodiscard]] virtual std::string_view backend_name() const noexcept          = 0;
    [[nodiscard]] virtual model::GroupId group_id() const noexcept                = 0;
    [[nodiscard]] virtual std::uint32_t rank() const noexcept                     = 0;
    [[nodiscard]] virtual std::uint32_t size() const noexcept                     = 0;
    [[nodiscard]] virtual StreamDomain stream_domain() const noexcept             = 0;
    [[nodiscard]] virtual Locality locality() const noexcept                      = 0;
    [[nodiscard]] virtual model::GroupFabricProfile fabric_profile() const noexcept = 0;

    // Two-phase multi-rank connection lifecycle (no-op for single-rank noop groups).
    [[nodiscard]] virtual std::vector<std::byte> local_endpoint() { return {}; }
    virtual void connect(std::span<const std::vector<std::byte>> /*peer_endpoints*/,
                         std::chrono::steady_clock::time_point /*deadline*/) {}
    virtual void warmup(const ExecutionView* /*exec*/) {}
    virtual void set_active(bool /*active*/) noexcept {}
    // Host-side failure latch, also observable when a graph replay bypasses enqueue().
    [[nodiscard]] virtual std::exception_ptr async_error() const noexcept { return {}; }
    virtual void check() {
        if (auto error = async_error()) { std::rethrow_exception(error); }
    }
    // Wake blocked streams. Keep their backing storage alive until the caller retires them.
    virtual void abort() noexcept {}
    virtual void close(std::chrono::steady_clock::time_point /*deadline*/) {}

    // Pure L1 contract check: returns true iff this connected group satisfies all declared
    // requirements without host-syncing fallbacks (e.g. device-native variable_all_to_all).
    [[nodiscard]] virtual bool accepts_requirement(const GroupRequirements& req) const noexcept {
        return !req.variable_all_to_all.has_value();
    }

    [[nodiscard]] virtual SymmetricWindowHandle register_window(MemorySpan local_span) = 0;
    virtual void unregister_window(SymmetricWindowHandle handle) noexcept              = 0;

    // Allocates and registers a symmetric window using the transport's native memory API.
    [[nodiscard]] virtual SymmetricWindowHandle alloc_symmetric_window(std::size_t /*bytes*/,
                                                                       std::int32_t /*device_id*/) {
        throw std::logic_error(
            "CollectiveGroup::alloc_symmetric_window is not supported by this transport");
    }
    virtual void free_symmetric_window(SymmetricWindowHandle handle) noexcept {
        unregister_window(handle);
    }

    virtual void enqueue(const CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                         const ExecutionView* exec, CommExecutionHint hint = {}) = 0;
    virtual void exchange(std::span<const PeerTransfer> transfers, const ExecutionView* exec,
                          CommExecutionHint hint = {})                           = 0;
    virtual void variable_all_to_all(const DeviceVarlenAllToAll& desc, const ExecutionView* exec,
                                     CommExecutionHint hint = {})                = 0;
};

// Bound the wait for outstanding stream users before graceful close. On failure, abort
// the entire set before waiting for those users to exit or releasing any group storage.
void close_collective_groups(std::span<const std::unique_ptr<CollectiveGroup>> groups,
                             std::atomic<bool>& stop, const DeviceContext& device,
                             std::chrono::steady_clock::time_point deadline) noexcept;

// RAII owner for CollectiveGroup::register_window.
class ScopedSymmetricWindow {
public:
    ScopedSymmetricWindow() noexcept = default;
    ScopedSymmetricWindow(CollectiveGroup& group, MemorySpan local_span)
        : group_(&group), handle_(group.register_window(local_span)) {}
    ~ScopedSymmetricWindow() noexcept { reset(); }

    ScopedSymmetricWindow(const ScopedSymmetricWindow&)            = delete;
    ScopedSymmetricWindow& operator=(const ScopedSymmetricWindow&) = delete;
    ScopedSymmetricWindow(ScopedSymmetricWindow&& other) noexcept
        : group_(other.group_), handle_(other.handle_) {
        other.group_  = nullptr;
        other.handle_ = {};
    }
    ScopedSymmetricWindow& operator=(ScopedSymmetricWindow&& other) noexcept {
        if (this != &other) {
            reset();
            group_        = other.group_;
            handle_       = other.handle_;
            other.group_  = nullptr;
            other.handle_ = {};
        }
        return *this;
    }

    void reset() noexcept {
        if (group_ && handle_) { group_->unregister_window(handle_); }
        group_  = nullptr;
        handle_ = {};
    }

    [[nodiscard]] SymmetricWindowHandle handle() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

private:
    CollectiveGroup* group_       = nullptr;
    SymmetricWindowHandle handle_{};
};

// RAII owner for CollectiveGroup::alloc_symmetric_window (owns both memory & registration).
class OwnedSymmetricWindow {
public:
    OwnedSymmetricWindow() noexcept = default;
    OwnedSymmetricWindow(CollectiveGroup& group, std::size_t bytes, std::int32_t device_id)
        : group_(&group), handle_(group.alloc_symmetric_window(bytes, device_id)) {}
    ~OwnedSymmetricWindow() noexcept { reset(); }

    OwnedSymmetricWindow(const OwnedSymmetricWindow&)            = delete;
    OwnedSymmetricWindow& operator=(const OwnedSymmetricWindow&) = delete;
    OwnedSymmetricWindow(OwnedSymmetricWindow&& other) noexcept
        : group_(other.group_), handle_(other.handle_) {
        other.group_  = nullptr;
        other.handle_ = {};
    }
    OwnedSymmetricWindow& operator=(OwnedSymmetricWindow&& other) noexcept {
        if (this != &other) {
            reset();
            group_        = other.group_;
            handle_       = other.handle_;
            other.group_  = nullptr;
            other.handle_ = {};
        }
        return *this;
    }

    void reset() noexcept {
        if (group_ && handle_) { group_->free_symmetric_window(handle_); }
        group_  = nullptr;
        handle_ = {};
    }

    [[nodiscard]] SymmetricWindowHandle handle() const noexcept { return handle_; }
    [[nodiscard]] MemorySpan span() const noexcept { return handle_.local_span; }
    [[nodiscard]] std::byte* data() const noexcept { return handle_.local_span.data; }
    [[nodiscard]] std::size_t size() const noexcept { return handle_.local_span.bytes; }
    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

private:
    CollectiveGroup* group_       = nullptr;
    SymmetricWindowHandle handle_{};
};

struct CommGroupCreateParams {
    model::GroupDescription description;
    std::uint32_t local_group_rank        = 0;
    std::int32_t device_id                = 0;
    Locality locality{};
    const GroupRequirements* requirements = nullptr;
    CommSelectionPolicy policy            = CommSelectionPolicy::auto_select();
    std::shared_ptr<std::atomic<bool>> stop;
};

class CommBackendPlugin {
public:
    virtual ~CommBackendPlugin() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept                           = 0;
    // Returns < 0 when this plugin is not applicable for params.
    [[nodiscard]] virtual int priority(const CommGroupCreateParams& params) const noexcept = 0;
    [[nodiscard]] virtual std::unique_ptr<CollectiveGroup>
    create_group(const CommGroupCreateParams& params) const = 0;
};

// Open plugin registry; built-in target plugins register at initialization.
class CommBackendRegistry {
public:
    CommBackendRegistry();
    ~CommBackendRegistry();

    [[nodiscard]] static CommBackendRegistry& instance();

    void register_plugin(std::shared_ptr<CommBackendPlugin> plugin);
    [[nodiscard]] std::shared_ptr<CommBackendPlugin> find(std::string_view name) const;
    [[nodiscard]] std::shared_ptr<CommBackendPlugin>
    select(const CommGroupCreateParams& params) const;
    [[nodiscard]] std::vector<std::string> list_names() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Single-rank zero-overhead built-in collective group (always available, including cpu-only).
[[nodiscard]] std::unique_ptr<CollectiveGroup>
make_noop_collective_group(const model::GroupDescription& description, Locality locality = {});

} // namespace ninfer::comm
