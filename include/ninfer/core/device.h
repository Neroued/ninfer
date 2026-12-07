#pragma once

#include "ninfer/target_traits.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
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
    bool shared_physical_memory        = TargetTraits::kSharedPhysicalMemory;

    [[nodiscard]] std::size_t available_bytes() const noexcept {
        if (!shared_physical_memory) { return cuda_free_bytes; }
        return system_available_bytes < total_bytes ? system_available_bytes : total_bytes;
    }
};

[[nodiscard]] DeviceMemorySnapshot device_memory_snapshot(std::int32_t device_id);
[[nodiscard]] std::int64_t device_memory_growth(DeviceMemorySnapshot before,
                                                DeviceMemorySnapshot after) noexcept;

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

struct DeviceProperties {
    std::int32_t device_id       = 0;
    std::string name;
    std::string uuid;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    int multiprocessor_count     = 0;
    int warp_size                = 32;
    std::size_t total_global_mem = 0;
    bool cooperative_launch      = false;
    bool supports_pdl            = false;
    bool shared_physical_memory  = TargetTraits::kSharedPhysicalMemory;
};

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)

// Borrowed execution stream view. Its stream, domain, and device facts come from one owner.
class ExecutionView {
public:
    ExecutionView() noexcept = default;

    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] StreamDomain domain() const noexcept { return domain_; }
    [[nodiscard]] int multiprocessor_count() const noexcept { return multiprocessor_count_; }
    [[nodiscard]] bool valid() const noexcept { return device_id_ >= 0 && stream_ != nullptr; }

private:
    friend struct DeviceContext;

    ExecutionView(std::int32_t device_id, cudaStream_t stream, StreamDomain domain,
                  int multiprocessor_count) noexcept
        : device_id_(device_id), stream_(stream), domain_(domain),
          multiprocessor_count_(multiprocessor_count) {}

    std::int32_t device_id_   = -1;
    cudaStream_t stream_      = nullptr;
    StreamDomain domain_      = StreamDomain::Compute;
    int multiprocessor_count_ = 0;
};

// Owns per-GPU runtime context and domain-isolated nonblocking streams.
// Compute and Transfer streams are created eagerly; Pipeline and Comm streams are created
// lazily on first demand so single-GPU execution pays zero extra stream overhead.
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
    [[nodiscard]] const cudaDeviceProp& raw_properties() const noexcept { return raw_props_; }

    [[nodiscard]] bool has_stream(StreamDomain domain) const noexcept;
    [[nodiscard]] cudaStream_t stream(StreamDomain domain = StreamDomain::Compute) const;
    [[nodiscard]] cudaStream_t transfer_stream() const noexcept { return transfer_stream_; }

    [[nodiscard]] ExecutionView compute_view() const noexcept;
    [[nodiscard]] ExecutionView execution_view() const noexcept { return compute_view(); }
    [[nodiscard]] ExecutionView transfer_view() const noexcept;
    [[nodiscard]] ExecutionView view(StreamDomain domain) const;

    // Admit a non-capturing borrowed stream belonging to this device.
    [[nodiscard]] ExecutionView borrowed_view(cudaStream_t borrowed_stream,
                                              StreamDomain domain = StreamDomain::Compute) const;

    // Waits for the specified domain stream (no-op if lazy domain was never created).
    void synchronize(StreamDomain domain = StreamDomain::Compute) const;

private:
    std::int32_t device_id_       = -1;
    cudaStream_t compute_stream_  = nullptr;
    cudaStream_t transfer_stream_ = nullptr;
    mutable cudaStream_t pipeline_stream_ = nullptr;
    mutable cudaStream_t comm_stream_     = nullptr;
    mutable std::unique_ptr<std::mutex> lazy_mu_;
    int high_priority_            = 0;
    int low_priority_             = 0;
    cudaDeviceProp raw_props_{};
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

    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }

private:
    std::int32_t device_id_ = -1;
    cudaStream_t stream_    = nullptr;
};

class EventTimer {
public:
    explicit EventTimer(const DeviceContext& ctx);
    EventTimer(const DeviceContext& ctx, cudaStream_t stream);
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
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
};

// Reusable non-timing event for asynchronous control transactions and stream ordering.
class CompletionEvent {
public:
    CompletionEvent() noexcept = default;
    explicit CompletionEvent(const DeviceContext& ctx);
    ~CompletionEvent();

    CompletionEvent(const CompletionEvent&)            = delete;
    CompletionEvent& operator=(const CompletionEvent&) = delete;
    CompletionEvent(CompletionEvent&& other) noexcept;
    CompletionEvent& operator=(CompletionEvent&& other) noexcept;

    void record(cudaStream_t stream);
    void record(ExecutionView view) { record(view.stream()); }
    void record_external(cudaStream_t stream);
    void record_external(ExecutionView view) { record_external(view.stream()); }

    void wait(cudaStream_t stream) const;
    void wait(ExecutionView view) const { wait(view.stream()); }
    void wait_external(cudaStream_t stream) const;
    void wait_external(ExecutionView view) const { wait_external(view.stream()); }

    [[nodiscard]] bool ready() const;
    void synchronize() const;
    [[nodiscard]] cudaEvent_t raw() const noexcept { return event_; }
    [[nodiscard]] explicit operator bool() const noexcept { return event_ != nullptr; }

private:
    cudaEvent_t event_ = nullptr;
};

} // namespace ninfer
