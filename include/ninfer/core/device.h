#pragma once

#include "ninfer/core/cpu_topology.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace ninfer {

// Only Device allocations use this error; pinned Host allocation failures are distinct.
class DeviceAllocationError : public std::runtime_error {
public:
    DeviceAllocationError(const char* operation, std::size_t requested_bytes = 0);

    [[nodiscard]] std::size_t requested_bytes() const noexcept { return requested_bytes_; }

private:
    std::size_t requested_bytes_;
};

// Raw memory observations. available_bytes() is the platform's allocation-planning estimate.
struct DeviceMemorySnapshot {
    std::size_t cuda_free_bytes        = 0;
    std::size_t total_bytes            = 0;
    std::size_t system_available_bytes = 0;
    std::size_t system_total_bytes     = 0;
    bool shared_physical_memory        = false;

    [[nodiscard]] std::size_t available_bytes() const noexcept {
        if (!shared_physical_memory) { return cuda_free_bytes; }
        return system_available_bytes < total_bytes ? system_available_bytes : total_bytes;
    }
};

[[nodiscard]] DeviceMemorySnapshot device_memory_snapshot(std::int32_t device_id);
[[nodiscard]] inline std::int64_t device_memory_growth(DeviceMemorySnapshot before,
                                                       DeviceMemorySnapshot after) noexcept {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

struct DeviceEnvironmentInfo {
    std::int32_t device_id                = 0;
    std::string gpu_name;
    std::string gpu_uuid;
    std::string cuda_compile_version;
    std::string cuda_runtime_version;
    std::string cuda_driver_version;
    std::size_t total_device_memory_bytes = 0;
    int compute_capability_major          = 0;
    int compute_capability_minor          = 0;
};

[[nodiscard]] DeviceEnvironmentInfo query_device_environment(std::int32_t device_id);

// L1 physical device fabric & interconnect topology (cached per device_id).
struct DeviceFabricInfo {
    std::int32_t device_id       = -1;
    LocalHostIdentity host{};
    std::string gpu_uuid;               // 32-hex lowercase physical GPU UUID
    std::string pci_bus_id;             // lowercase canonical PCI BDF
    std::string pci_sysfs_path;         // canonical /sys/bus/pci/devices/<bdf>
    int numa_node                = -1;  // sysfs numa_node (-1 if unavailable/UMA)
    bool wsl2_wddm               = false;
    bool translated_iommu_no_pt  = false;
    std::uint32_t p2p_clique_id  = 0;   // deterministic hash of bidirectionally P2P-reachable GPUs
    std::vector<RdmaHcaAffinity> rdma_hcas; // sorted by (is_bonded asc, same_numa desc, depth desc)
};

[[nodiscard]] const DeviceFabricInfo& probe_device_fabric(std::int32_t device_id);
[[nodiscard]] Locality derive_default_locality(const DeviceFabricInfo& fabric) noexcept;

// Platform-neutral profiler capture range hooks (e.g. cudaProfilerStart/Stop for nsys).
void profiler_start() noexcept;
void profiler_stop() noexcept;
void device_synchronize(std::int32_t device_id) noexcept;

struct GraphMemoryModel {
    std::size_t exec_base_bytes       = 0;
    std::size_t heavy_bytes_per_layer = std::size_t{51} << 10;
    std::size_t zero_source_per_layer = std::size_t{33} << 10;
    std::size_t segmented_layer_bytes = std::size_t{256} << 10;
    std::size_t light_head_bytes      = std::size_t{410} << 10;
};

struct DeviceMemoryProfile {
    std::uint64_t host_node_id                  = 0;
    std::string device_uuid;
    bool shared_physical_memory                 = false;
    std::size_t alloc_granularity_bytes         = std::size_t{2} << 20;
    std::size_t default_device_headroom         = std::size_t{256} << 20;
    std::size_t default_host_headroom           = std::size_t{4} << 30;
    std::size_t runtime_init_reserve_bytes      = 0;
    std::uint32_t zone3_page_table_overhead_ppm = 0;
    GraphMemoryModel graph_model{};

    [[nodiscard]] static DeviceMemoryProfile dedicated_discrete() noexcept { return {}; }
    [[nodiscard]] static DeviceMemoryProfile wsl2_wddm_discrete() noexcept {
        DeviceMemoryProfile profile{};
        profile.default_device_headroom = std::size_t{2} << 30;
        return profile;
    }
    [[nodiscard]] static DeviceMemoryProfile unified_soc(
        std::size_t system_total_bytes = 0) noexcept {
        DeviceMemoryProfile profile{};
        profile.shared_physical_memory        = true;
        profile.default_device_headroom       = 0;
        profile.default_host_headroom         = std::size_t{2} << 30;
        profile.runtime_init_reserve_bytes    = std::size_t{512} << 20;
        profile.zone3_page_table_overhead_ppm = 11'000;
        profile.graph_model = {0, std::size_t{245} << 10, std::size_t{128} << 10,
                               std::size_t{384} << 10, std::size_t{256} << 10};
        if (system_total_bytes >= (std::size_t{96} << 30)) {
            // Large Linux unified-memory nodes (e.g. 128 GiB GB10 / DGX Spark) need full Linux
            // host headroom (matching discrete hosts) and extra CUDA runtime/graph reserve so
            // kswapd never swaps active cudaMalloc weights to disk under automatic Zone 3 sizing.
            profile.default_host_headroom      = std::size_t{4} << 30;
            profile.runtime_init_reserve_bytes = std::size_t{1} << 30;
        }
        return profile;
    }
};

[[nodiscard]] DeviceMemoryProfile probe_device_memory_profile(std::int32_t device_id);

struct DeviceProperties {
    std::int32_t device_id       = 0;
    std::string name;
    std::string uuid;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    int multiprocessor_count     = 0;
    int warp_size                = 32;
    std::size_t total_global_mem = 0;
    std::size_t l2_cache_bytes   = 0;
    int gpu_clock_khz            = 0;
    int mem_clock_khz            = 0;
    DeviceMemoryProfile memory_profile{};
    // Maximum concurrently instantiated execution graphs per process (0 = unbounded).
    std::uint32_t max_graph_executables    = 0;
    bool prefer_eager_light_heads          = false;
    std::size_t min_graph_executable_bytes = 0;
};

// Applied by the selected target during DeviceContext initialization.
void apply_target_device_properties(std::int32_t device_id, DeviceProperties& properties);

class DeviceStream;

// Platform-agnostic borrowed execution stream view.
// Opaque native_stream() is unwrapped strictly inside L1 GPU implementations.
class ExecutionView {
public:
    ExecutionView() noexcept = default;

    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }
    [[nodiscard]] void* native_stream() const noexcept { return native_stream_; }
    [[nodiscard]] void* aux_stream() const noexcept { return aux_stream_; }
    [[nodiscard]] void* aux_fork_event() const noexcept { return aux_fork_event_; }
    [[nodiscard]] void* aux_join_event() const noexcept { return aux_join_event_; }
    [[nodiscard]] StreamDomain domain() const noexcept { return domain_; }
    [[nodiscard]] int multiprocessor_count() const noexcept { return multiprocessor_count_; }
    [[nodiscard]] bool valid() const noexcept { return device_id_ >= 0 && native_stream_ != nullptr; }

private:
    friend struct DeviceContext;
    friend class DeviceStream;

    ExecutionView(std::int32_t device_id, void* native_stream, StreamDomain domain,
                  int multiprocessor_count, void* aux_stream = nullptr,
                  void* aux_fork_event = nullptr, void* aux_join_event = nullptr) noexcept
        : device_id_(device_id), native_stream_(native_stream), domain_(domain),
          multiprocessor_count_(multiprocessor_count), aux_stream_(aux_stream),
          aux_fork_event_(aux_fork_event), aux_join_event_(aux_join_event) {}

    std::int32_t device_id_   = -1;
    void* native_stream_      = nullptr;
    StreamDomain domain_      = StreamDomain::Compute;
    int multiprocessor_count_ = 0;
    void* aux_stream_         = nullptr;
    void* aux_fork_event_     = nullptr;
    void* aux_join_event_     = nullptr;
};

// Synchronizes the stream associated with a borrowed ExecutionView, throwing on device failure.
void synchronize_execution(ExecutionView view);

// Owns per-GPU runtime context and domain-isolated nonblocking streams.
struct DeviceContext {
    explicit DeviceContext(std::int32_t device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;

    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }
    [[nodiscard]] int compute_capability() const noexcept;
    [[nodiscard]] int multiprocessor_count() const noexcept;
    [[nodiscard]] std::size_t total_vram() const noexcept;
    [[nodiscard]] const char* sync_mode() const;
    [[nodiscard]] const DeviceProperties& properties() const noexcept { return properties_; }

    [[nodiscard]] bool has_stream(StreamDomain domain) const noexcept;
    [[nodiscard]] void* native_stream(StreamDomain domain = StreamDomain::Compute) const;
    [[nodiscard]] void* transfer_native_stream() const noexcept { return transfer_stream_; }

    [[nodiscard]] ExecutionView compute_view() const noexcept;
    [[nodiscard]] ExecutionView execution_view() const noexcept { return compute_view(); }
    [[nodiscard]] ExecutionView transfer_view() const noexcept;
    [[nodiscard]] ExecutionView view(StreamDomain domain) const;

    // Admit a non-capturing borrowed stream belonging to this device.
    [[nodiscard]] ExecutionView borrowed_view(const DeviceStream& borrowed_stream,
                                              StreamDomain domain = StreamDomain::Compute) const;
    [[nodiscard]] ExecutionView borrowed_view_native(void* borrowed_stream,
                                                     StreamDomain domain = StreamDomain::Compute) const;

    // Waits for the specified domain stream.
    void synchronize(StreamDomain domain = StreamDomain::Compute) const;

private:
    std::int32_t device_id_       = -1;
    void* compute_stream_         = nullptr;
    void* transfer_stream_        = nullptr;
    void* pipeline_stream_        = nullptr;
    void* comm_stream_            = nullptr;
    void* aux_stream_             = nullptr;
    void* aux_fork_event_         = nullptr;
    void* aux_join_event_         = nullptr;
    void release() noexcept;
    DeviceProperties properties_{};
};

// Temporarily selects a GPU device and restores the previous device on scope exit.
class DeviceScope {
public:
    explicit DeviceScope(std::int32_t device_id);
    ~DeviceScope();

    DeviceScope(const DeviceScope&)            = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int previous_ = -1;
    bool changed_ = false;
};

// Standalone RAII nonblocking GPU stream bound to a DeviceContext's device.
class DeviceStream {
public:
    explicit DeviceStream(const DeviceContext& device);
    ~DeviceStream();

    DeviceStream(const DeviceStream&)            = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
    DeviceStream(DeviceStream&& other) noexcept;
    DeviceStream& operator=(DeviceStream&& other) noexcept;

    [[nodiscard]] void* native_stream() const noexcept { return stream_; }
    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }
    [[nodiscard]] ExecutionView view(StreamDomain domain = StreamDomain::Compute) const noexcept {
        return {device_id_, stream_, domain, multiprocessor_count_};
    }

private:
    std::int32_t device_id_   = -1;
    int multiprocessor_count_ = 0;
    void* stream_             = nullptr;
};

class EventTimer {
public:
    explicit EventTimer(const DeviceContext& ctx);
    EventTimer(const DeviceContext& ctx, ExecutionView view);
    ~EventTimer();

    EventTimer(const EventTimer&)            = delete;
    EventTimer& operator=(const EventTimer&) = delete;
    EventTimer(EventTimer&& other) noexcept;
    EventTimer& operator=(EventTimer&& other) noexcept;

    void start();
    void record_stop();
    void start_external();
    void record_stop_external();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
    void* stream_ = nullptr;
    void* start_  = nullptr;
    void* stop_   = nullptr;
};

// Reusable event for asynchronous control transactions, stream ordering, and optional GPU timing.
class CompletionEvent {
public:
    CompletionEvent() noexcept = default;
    explicit CompletionEvent(std::int32_t device_id, bool enable_timing = false);
    explicit CompletionEvent(const DeviceContext& ctx, bool enable_timing = false);
    ~CompletionEvent();

    CompletionEvent(const CompletionEvent&)            = delete;
    CompletionEvent& operator=(const CompletionEvent&) = delete;
    CompletionEvent(CompletionEvent&& other) noexcept;
    CompletionEvent& operator=(CompletionEvent&& other) noexcept;

    void record(ExecutionView view);
    void record_external(ExecutionView view);

    void wait(ExecutionView view) const;
    void wait_external(ExecutionView view) const;

    [[nodiscard]] bool ready() const;
    void synchronize() const;
    // Non-blocking elapsed time between two completed timing-enabled events (returns 0 if unavailable).
    [[nodiscard]] static std::uint64_t elapsed_ns(const CompletionEvent& start,
                                                  const CompletionEvent& end) noexcept;
    [[nodiscard]] void* native_event() const noexcept { return event_; }
    [[nodiscard]] explicit operator bool() const noexcept { return event_ != nullptr; }

private:
    void* event_ = nullptr;
};

} // namespace ninfer
