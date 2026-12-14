#include "cuda_bridge.h"

#if defined(__has_include)
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#define NINFER_HAS_CUDA_PROFILER_API 1
#endif
#endif

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer {
namespace {

struct SyncSchedule {
    std::string_view name;
    unsigned int flags;
};

constexpr SyncSchedule kSyncSchedules[] = {
    {"spin", cudaDeviceScheduleSpin},
    {"blocking", cudaDeviceScheduleBlockingSync},
    {"yield", cudaDeviceScheduleYield},
    {"auto", cudaDeviceScheduleAuto},
};

unsigned int sync_schedule_from_environment() {
    const char* value = std::getenv("NINFER_CUDA_SYNC");
    if (value == nullptr) { return cudaDeviceScheduleSpin; }
    for (const auto& schedule : kSyncSchedules) {
        if (schedule.name == value) { return schedule.flags; }
    }
    throw std::invalid_argument("NINFER_CUDA_SYNC must be spin, blocking, yield, or auto");
}

std::string cuda_error_message(const char* prefix, cudaError_t err) {
    return std::string(prefix) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
}

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_stream(void*& stream) noexcept {
    if (stream != nullptr) {
        log_cuda_error("cudaStreamDestroy", cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
        stream = nullptr;
    }
}

void destroy_event(void*& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("cudaEventDestroy", cudaEventDestroy(static_cast<cudaEvent_t>(event)));
        event = nullptr;
    }
}

std::string cuda_version_string(int version) {
    if (version <= 0) { return {}; }
    return std::to_string(version / 1000) + '.' + std::to_string((version % 1000) / 10);
}

std::string cuda_uuid_string(const cudaUUID_t& uuid) {
    const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
    char out[48];
    std::snprintf(out, sizeof(out),
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                  b[13], b[14], b[15]);
    return out;
}

void* create_stream_with_priority(int priority, const char* label) {
    cudaStream_t s  = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, priority);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message(label, err));
    }
    return static_cast<void*>(s);
}

} // namespace

DeviceAllocationError::DeviceAllocationError(const char* operation, std::size_t requested_bytes)
    : std::runtime_error(std::string(operation) + ": insufficient Device memory"),
      requested_bytes_(requested_bytes) {}

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) { return; }
    std::fprintf(stderr, "%s:%d: CUDA_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 cudaGetErrorName(err), cudaGetErrorString(err));
    std::abort();
}

DeviceContext::DeviceContext(std::int32_t device_id)
    : device_id_(device_id), lazy_mu_(std::make_unique<std::mutex>()) {
    if (device_id < 0) { throw std::invalid_argument("invalid negative CUDA device id"); }
    const unsigned int sync_flags = sync_schedule_from_environment();
    int count                     = 0;
    cudaError_t err               = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device_id >= count) { throw std::invalid_argument("invalid CUDA device id"); }

    bind_to_current_thread();

    err = cudaSetDeviceFlags(sync_flags);
    if (err != cudaSuccess && err != cudaErrorSetOnActiveProcess) {
        throw std::runtime_error(cuda_error_message("cudaSetDeviceFlags failed", err));
    }
    if (err == cudaErrorSetOnActiveProcess) { (void)cudaGetLastError(); }

    cudaDeviceProp raw_props{};
    err = cudaGetDeviceProperties(&raw_props, device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceProperties failed", err));
    }

    properties_.device_id                = device_id;
    properties_.name                     = raw_props.name;
    properties_.uuid                     = cuda_uuid_string(raw_props.uuid);
    properties_.compute_capability_major = raw_props.major;
    properties_.compute_capability_minor = raw_props.minor;
    properties_.multiprocessor_count     = raw_props.multiProcessorCount;
    properties_.warp_size                = raw_props.warpSize;
    properties_.total_global_mem         = raw_props.totalGlobalMem;
    bool shared_mem = (raw_props.integrated != 0);
#if defined(NINFER_TARGET_SPARK)
    shared_mem = true;
#endif
    properties_.shared_physical_memory = shared_mem;

    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
        low_priority_  = least;
        high_priority_ = greatest;
    } else {
        (void)cudaGetLastError();
    }

    compute_stream_ = create_stream_with_priority(high_priority_, "create compute stream failed");
    try {
        transfer_stream_ =
            create_stream_with_priority(low_priority_, "create transfer stream failed");
    } catch (...) {
        destroy_stream(compute_stream_);
        throw;
    }
}

DeviceContext::~DeviceContext() {
    if (device_id_ >= 0 && (compute_stream_ || transfer_stream_ || pipeline_stream_ || comm_stream_)) {
        bind_to_current_thread_noexcept();
    }
    destroy_stream(comm_stream_);
    destroy_stream(pipeline_stream_);
    destroy_stream(transfer_stream_);
    destroy_stream(compute_stream_);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device_id_(std::exchange(other.device_id_, -1)),
      compute_stream_(std::exchange(other.compute_stream_, nullptr)),
      transfer_stream_(std::exchange(other.transfer_stream_, nullptr)),
      pipeline_stream_(std::exchange(other.pipeline_stream_, nullptr)),
      comm_stream_(std::exchange(other.comm_stream_, nullptr)),
      lazy_mu_(std::move(other.lazy_mu_)),
      high_priority_(other.high_priority_),
      low_priority_(other.low_priority_),
      properties_(std::move(other.properties_)) {}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }
    if (device_id_ >= 0 && (compute_stream_ || transfer_stream_ || pipeline_stream_ || comm_stream_)) {
        bind_to_current_thread_noexcept();
    }
    destroy_stream(comm_stream_);
    destroy_stream(pipeline_stream_);
    destroy_stream(transfer_stream_);
    destroy_stream(compute_stream_);

    device_id_       = std::exchange(other.device_id_, -1);
    compute_stream_  = std::exchange(other.compute_stream_, nullptr);
    transfer_stream_ = std::exchange(other.transfer_stream_, nullptr);
    pipeline_stream_ = std::exchange(other.pipeline_stream_, nullptr);
    comm_stream_     = std::exchange(other.comm_stream_, nullptr);
    lazy_mu_         = std::move(other.lazy_mu_);
    high_priority_   = other.high_priority_;
    low_priority_    = other.low_priority_;
    properties_      = std::move(other.properties_);
    return *this;
}

void DeviceContext::bind_to_current_thread() const {
    const cudaError_t err = cudaSetDevice(device_id_);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice failed", err));
    }
}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {
    log_cuda_error("cudaSetDevice", cudaSetDevice(device_id_));
}

int DeviceContext::compute_capability() const noexcept {
    return properties_.compute_capability_major * 10 + properties_.compute_capability_minor;
}

int DeviceContext::multiprocessor_count() const noexcept {
    return properties_.multiprocessor_count;
}

std::size_t DeviceContext::total_vram() const noexcept { return properties_.total_global_mem; }

const char* DeviceContext::sync_mode() const {
    bind_to_current_thread();
    unsigned int flags    = 0;
    const cudaError_t err = cudaGetDeviceFlags(&flags);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceFlags failed", err));
    }
    for (const auto& schedule : kSyncSchedules) {
        if ((flags & cudaDeviceScheduleMask) == schedule.flags) { return schedule.name.data(); }
    }
    throw std::runtime_error("unknown CUDA synchronization schedule");
}

bool DeviceContext::has_stream(StreamDomain domain) const noexcept {
    switch (domain) {
    case StreamDomain::Compute:  return compute_stream_ != nullptr;
    case StreamDomain::Transfer: return transfer_stream_ != nullptr;
    case StreamDomain::Pipeline: {
        if (!lazy_mu_) { return false; }
        std::lock_guard<std::mutex> lock(*lazy_mu_);
        return pipeline_stream_ != nullptr;
    }
    case StreamDomain::Comm: {
        if (!lazy_mu_) { return false; }
        std::lock_guard<std::mutex> lock(*lazy_mu_);
        return comm_stream_ != nullptr;
    }
    }
    return false;
}

void* DeviceContext::native_stream(StreamDomain domain) const {
    switch (domain) {
    case StreamDomain::Compute:  return compute_stream_;
    case StreamDomain::Transfer: return transfer_stream_;
    case StreamDomain::Pipeline: {
        std::lock_guard<std::mutex> lock(*lazy_mu_);
        if (pipeline_stream_ == nullptr) {
            DeviceScope scope(device_id_);
            pipeline_stream_ =
                create_stream_with_priority(high_priority_, "create pipeline stream failed");
        }
        return pipeline_stream_;
    }
    case StreamDomain::Comm: {
        std::lock_guard<std::mutex> lock(*lazy_mu_);
        if (comm_stream_ == nullptr) {
            DeviceScope scope(device_id_);
            comm_stream_ =
                create_stream_with_priority(high_priority_, "create comm stream failed");
        }
        return comm_stream_;
    }
    }
    throw std::invalid_argument("unknown StreamDomain");
}

ExecutionView DeviceContext::compute_view() const noexcept {
    return {device_id_, compute_stream_, StreamDomain::Compute, multiprocessor_count()};
}

ExecutionView DeviceContext::transfer_view() const noexcept {
    return {device_id_, transfer_stream_, StreamDomain::Transfer, multiprocessor_count()};
}

ExecutionView DeviceContext::view(StreamDomain domain) const {
    return {device_id_, native_stream(domain), domain, multiprocessor_count()};
}

ExecutionView DeviceContext::borrowed_view(const DeviceStream& borrowed_stream,
                                           StreamDomain domain) const {
    return borrowed_view_native(borrowed_stream.native_stream(), domain);
}

ExecutionView DeviceContext::borrowed_view_native(void* borrowed_stream_raw,
                                                  StreamDomain domain) const {
    auto borrowed_stream = static_cast<cudaStream_t>(borrowed_stream_raw);
    DeviceScope scope(device_id_);
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const auto capture_error               = cudaStreamIsCapturing(borrowed_stream, &capture_status);
    if (capture_error == cudaErrorStreamCaptureImplicit ||
        (capture_error == cudaSuccess && capture_status != cudaStreamCaptureStatusNone)) {
        throw std::logic_error("cannot admit a borrowed stream while it is capturing");
    }
    if (capture_error != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaStreamIsCapturing failed", capture_error));
    }
    if (borrowed_stream != nullptr) {
        int ordinal      = -1;
        const auto error = cudaStreamGetDevice(borrowed_stream, &ordinal);
        if (error != cudaSuccess) {
            throw std::runtime_error(cuda_error_message("cudaStreamGetDevice failed", error));
        }
        if (ordinal != device_id_) {
            throw std::invalid_argument("stream belongs to another device");
        }
    }
    return {device_id_, borrowed_stream_raw, domain, multiprocessor_count()};
}

void DeviceContext::synchronize(StreamDomain domain) const {
    if (!has_stream(domain)) { return; }
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream(domain))));
}

DeviceScope::DeviceScope(std::int32_t device_id) {
    if (device_id < 0) { throw std::invalid_argument("DeviceScope requires non-negative device_id"); }
    auto error = cudaGetDevice(&previous_);
    if (error == cudaSuccess && previous_ != device_id) {
        error    = cudaSetDevice(device_id);
        changed_ = (error == cudaSuccess);
    }
    if (error != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("CUDA device selection failed", error));
    }
}

DeviceScope::~DeviceScope() {
    if (changed_) { log_cuda_error("restore CUDA device", cudaSetDevice(previous_)); }
}

DeviceStream::DeviceStream(const DeviceContext& device)
    : device_id_(device.device_id()), multiprocessor_count_(device.multiprocessor_count()) {
    DeviceScope scope(device_id_);
    cudaStream_t s   = nullptr;
    const auto error = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (error != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaStreamCreateWithFlags failed", error));
    }
    stream_ = static_cast<void*>(s);
}

DeviceStream::~DeviceStream() {
    if (stream_ == nullptr) { return; }
    try {
        DeviceScope scope(device_id_);
        destroy_stream(stream_);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA stream cleanup failed: %s\n", error.what());
    }
}

DeviceStream::DeviceStream(DeviceStream&& other) noexcept
    : device_id_(std::exchange(other.device_id_, -1)),
      multiprocessor_count_(std::exchange(other.multiprocessor_count_, 0)),
      stream_(std::exchange(other.stream_, nullptr)) {}

DeviceStream& DeviceStream::operator=(DeviceStream&& other) noexcept {
    if (this != &other) {
        if (stream_ != nullptr) {
            try {
                DeviceScope scope(device_id_);
                destroy_stream(stream_);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "CUDA stream cleanup failed: %s\n", error.what());
            }
        }
        device_id_            = std::exchange(other.device_id_, -1);
        multiprocessor_count_ = std::exchange(other.multiprocessor_count_, 0);
        stream_               = std::exchange(other.stream_, nullptr);
    }
    return *this;
}

EventTimer::EventTimer(const DeviceContext& ctx) : EventTimer(ctx, ctx.compute_view()) {}

EventTimer::EventTimer(const DeviceContext& ctx, ExecutionView view)
    : stream_(view.native_stream()) {
    if (stream_ == nullptr) { throw std::invalid_argument("CUDA timer stream is null"); }
    ctx.bind_to_current_thread();

    cudaEvent_t s   = nullptr;
    cudaEvent_t e   = nullptr;
    cudaError_t err = cudaEventCreate(&s);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventCreate(start) failed", err));
    }
    err = cudaEventCreate(&e);
    if (err != cudaSuccess) {
        void* sv = static_cast<void*>(s);
        destroy_event(sv);
        throw std::runtime_error(cuda_error_message("cudaEventCreate(stop) failed", err));
    }
    start_ = static_cast<void*>(s);
    stop_  = static_cast<void*>(e);
}

EventTimer::~EventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

EventTimer::EventTimer(EventTimer&& other) noexcept
    : stream_(std::exchange(other.stream_, nullptr)),
      start_(std::exchange(other.start_, nullptr)),
      stop_(std::exchange(other.stop_, nullptr)) {}

EventTimer& EventTimer::operator=(EventTimer&& other) noexcept {
    if (this != &other) {
        destroy_event(stop_);
        destroy_event(start_);
        stream_ = std::exchange(other.stream_, nullptr);
        start_  = std::exchange(other.start_, nullptr);
        stop_   = std::exchange(other.stop_, nullptr);
    }
    return *this;
}

void EventTimer::start() {
    CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(start_), static_cast<cudaStream_t>(stream_)));
}
void EventTimer::record_stop() {
    CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(stop_), static_cast<cudaStream_t>(stream_)));
}
void EventTimer::start_external() {
    CUDA_CHECK(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(start_),
                                        static_cast<cudaStream_t>(stream_),
                                        cudaEventRecordExternal));
}
void EventTimer::record_stop_external() {
    CUDA_CHECK(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(stop_),
                                        static_cast<cudaStream_t>(stream_),
                                        cudaEventRecordExternal));
}

float EventTimer::elapsed_ms() const {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start_),
                                    static_cast<cudaEvent_t>(stop_)));
    return ms;
}

float EventTimer::stop_ms() {
    record_stop();
    CUDA_CHECK(cudaEventSynchronize(static_cast<cudaEvent_t>(stop_)));
    return elapsed_ms();
}

CompletionEvent::CompletionEvent(const DeviceContext& ctx) {
    ctx.bind_to_current_thread();
    cudaEvent_t ev        = nullptr;
    const cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventCreateWithFlags failed", err));
    }
    event_ = static_cast<void*>(ev);
}

CompletionEvent::~CompletionEvent() { destroy_event(event_); }

CompletionEvent::CompletionEvent(CompletionEvent&& other) noexcept
    : event_(std::exchange(other.event_, nullptr)) {}

CompletionEvent& CompletionEvent::operator=(CompletionEvent&& other) noexcept {
    if (this != &other) {
        destroy_event(event_);
        event_ = std::exchange(other.event_, nullptr);
    }
    return *this;
}

void CompletionEvent::record(ExecutionView view) {
    if (event_ == nullptr || !view.valid()) {
        throw std::logic_error("CompletionEvent is not recordable");
    }
    const auto status = cudaEventRecord(static_cast<cudaEvent_t>(event_), cuda_stream_of(view));
    if (status != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventRecord failed", status));
    }
}

void CompletionEvent::record_external(ExecutionView view) {
    if (event_ == nullptr || !view.valid()) {
        throw std::logic_error("CompletionEvent is not recordable");
    }
    const auto status = cudaEventRecordWithFlags(static_cast<cudaEvent_t>(event_),
                                                 cuda_stream_of(view), cudaEventRecordExternal);
    if (status != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventRecordWithFlags failed", status));
    }
}

void CompletionEvent::wait(ExecutionView view) const {
    if (event_ == nullptr || !view.valid()) {
        throw std::logic_error("CompletionEvent is not waitable");
    }
    const auto status = cudaStreamWaitEvent(cuda_stream_of(view), static_cast<cudaEvent_t>(event_), 0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaStreamWaitEvent failed", status));
    }
}

void CompletionEvent::wait_external(ExecutionView view) const {
    if (event_ == nullptr || !view.valid()) {
        throw std::logic_error("CompletionEvent is not waitable");
    }
    const auto status = cudaStreamWaitEvent(cuda_stream_of(view), static_cast<cudaEvent_t>(event_),
                                            cudaEventWaitExternal);
    if (status != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaStreamWaitEvent external failed", status));
    }
}

bool CompletionEvent::ready() const {
    if (event_ == nullptr) { throw std::logic_error("CompletionEvent is empty"); }
    const cudaError_t status = cudaEventQuery(static_cast<cudaEvent_t>(event_));
    if (status == cudaSuccess) { return true; }
    if (status == cudaErrorNotReady) { return false; }
    throw std::runtime_error(cuda_error_message("cudaEventQuery failed", status));
}

void CompletionEvent::synchronize() const {
    if (event_ == nullptr) { throw std::logic_error("CompletionEvent is empty"); }
    const cudaError_t status = cudaEventSynchronize(static_cast<cudaEvent_t>(event_));
    if (status != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventSynchronize failed", status));
    }
}

DeviceEnvironmentInfo query_device_environment(std::int32_t device_id) {
    DeviceEnvironmentInfo info{};
    info.device_id            = device_id;
    info.cuda_compile_version = cuda_version_string(CUDART_VERSION);

    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
        info.cuda_runtime_version = cuda_version_string(runtime_version);
    }
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
        info.cuda_driver_version = cuda_version_string(driver_version);
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device_id) == cudaSuccess) {
        info.gpu_name                  = props.name;
        info.gpu_uuid                  = cuda_uuid_string(props.uuid);
        info.total_device_memory_bytes = props.totalGlobalMem;
        info.compute_capability_major  = props.major;
        info.compute_capability_minor  = props.minor;
    }
    return info;
}

void profiler_start() noexcept {
#if defined(NINFER_HAS_CUDA_PROFILER_API)
    (void)cudaProfilerStart();
#endif
}

void profiler_stop() noexcept {
#if defined(NINFER_HAS_CUDA_PROFILER_API)
    (void)cudaProfilerStop();
#endif
}

void device_synchronize(std::int32_t device_id) noexcept {
    int prev            = -1;
    const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!had_prev || prev != device_id) { (void)cudaSetDevice(device_id); }
    (void)cudaDeviceSynchronize();
    if (had_prev && prev != device_id) { (void)cudaSetDevice(prev); }
}

} // namespace ninfer
