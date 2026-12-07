#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

void release_device(std::byte* data, std::int32_t device_id) noexcept {
    if (data == nullptr) { return; }
    try {
        DeviceScope scope(device_id);
        check(cudaFree(data), "cudaFree");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA allocation cleanup failed: %s\n", error.what());
    }
}

void release_pinned(std::byte* data) noexcept {
    if (data == nullptr) { return; }
    const auto error = cudaFreeHost(data);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "cudaFreeHost failed: %s\n", cudaGetErrorString(error));
    }
}

MappedHostView map_host(ConstMemorySpan host, std::int32_t device_id) {
    DeviceScope scope(device_id);
    void* mapped = nullptr;
    if (host.bytes != 0) {
        check(cudaHostGetDevicePointer(&mapped, const_cast<std::byte*>(host.data), 0),
              "cudaHostGetDevicePointer");
    }
    return {{host.data, host.bytes, MemoryKind::HostPinned, -1}, mapped, device_id};
}

void release_registration(MappedHostView view) noexcept {
    if (view.host.bytes == 0 || view.host.data == nullptr) { return; }
    try {
        DeviceScope scope(view.device_id);
        check(cudaHostUnregister(const_cast<std::byte*>(view.host.data)), "cudaHostUnregister");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA registration cleanup failed: %s\n", error.what());
    }
}

} // namespace

HostRegistration::HostRegistration(ConstMemorySpan host, std::int32_t device_id) {
    validate_memory_span(host);
    if (host.kind != MemoryKind::Cpu) {
        throw std::invalid_argument("HostRegistration requires ordinary Cpu backing");
    }
    DeviceScope scope(device_id);
    if (host.bytes != 0) {
        check(cudaHostRegister(const_cast<std::byte*>(host.data), host.bytes,
                               cudaHostRegisterDefault),
              "cudaHostRegister");
    }
    try {
        view_ = map_host(host, device_id);
    } catch (...) {
        release_registration({host, nullptr, device_id});
        throw;
    }
}

HostRegistration::~HostRegistration() { release_registration(view_); }

HostRegistration::HostRegistration(HostRegistration&& other) noexcept
    : view_(std::exchange(other.view_, {})) {}

HostRegistration& HostRegistration::operator=(HostRegistration&& other) noexcept {
    if (this != &other) {
        release_registration(view_);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

PinnedHostBuffer::PinnedHostBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes != 0) {
        void* ptr = nullptr;
        check(cudaMallocHost(&ptr, bytes), "cudaMallocHost");
        data_ = static_cast<std::byte*>(ptr);
    }
}

PinnedHostBuffer::~PinnedHostBuffer() { release_pinned(data_); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
        release_pinned(data_);
        data_  = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

MappedHostView PinnedHostBuffer::mapped_view(std::int32_t device_id) const {
    return map_host(span(), device_id);
}

DeviceBuffer::DeviceBuffer(std::int32_t device_id, std::size_t bytes)
    : bytes_(bytes), device_id_(device_id) {
    DeviceScope scope(device_id);
    if (bytes != 0) {
        void* ptr        = nullptr;
        const auto error = cudaMalloc(&ptr, bytes);
        if (error == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw DeviceAllocationError("cudaMalloc", bytes);
        }
        check(error, "cudaMalloc");
        data_ = static_cast<std::byte*>(ptr);
    }
}

DeviceBuffer::~DeviceBuffer() { release_device(data_, device_id_); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      device_id_(std::exchange(other.device_id_, -1)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        release_device(data_, device_id_);
        data_      = std::exchange(other.data_, nullptr);
        bytes_     = std::exchange(other.bytes_, 0);
        device_id_ = std::exchange(other.device_id_, -1);
    }
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes_ == 0) { return; }
    DeviceScope scope(device_id_);
    check(cudaMemset(data_, byte_value, bytes_), "cudaMemset");
    check(cudaStreamSynchronize(nullptr), "buffer initialization synchronization");
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t offset) {
    const auto destination = span().subspan(offset, count);
    if (count == 0) { return; }
    if (source == nullptr) { throw std::invalid_argument("upload source is null"); }
    DeviceScope scope(device_id_);
    check(cudaMemcpy(destination.data, source, count, cudaMemcpyHostToDevice), "buffer upload");
    // Pageable H2D can return before DMA completes; settle before nonblocking stream consumers.
    check(cudaStreamSynchronize(nullptr), "buffer upload synchronization");
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count, std::size_t offset) const {
    const auto source = span().subspan(offset, count);
    if (count == 0) { return; }
    if (destination == nullptr) { throw std::invalid_argument("readback destination is null"); }
    DeviceScope scope(device_id_);
    check(cudaMemcpy(destination, source.data, count, cudaMemcpyDeviceToHost), "buffer readback");
}

ArenaBacking::ArenaBacking(MemoryKind memory_kind, std::int32_t device_id, std::size_t bytes,
                           ArenaBackingKind backing_kind)
    : bytes_(bytes), memory_kind_(memory_kind), device_id_(device_id),
      backing_kind_(backing_kind) {
    if (backing_kind == ArenaBackingKind::VmmReserved) {
        throw std::logic_error("VmmReserved ArenaBacking is reserved for future coarse-grained VMM");
    }
    if (memory_kind == MemoryKind::HostPinned) {
        device_id_ = -1;
        if (bytes != 0) {
            void* ptr = nullptr;
            check(cudaMallocHost(&ptr, bytes), "ArenaBacking cudaMallocHost");
            data_ = static_cast<std::byte*>(ptr);
        }
        return;
    }
    if (memory_kind == MemoryKind::Device) {
        DeviceScope scope(device_id);
        if (bytes != 0) {
            void* ptr        = nullptr;
            const auto error = cudaMalloc(&ptr, bytes);
            if (error == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                throw DeviceAllocationError("ArenaBacking cudaMalloc", bytes);
            }
            check(error, "ArenaBacking cudaMalloc");
            data_ = static_cast<std::byte*>(ptr);
        }
        return;
    }
    if (memory_kind == MemoryKind::Unified) {
        DeviceScope scope(device_id);
        if (bytes != 0) {
            void* ptr        = nullptr;
            const auto error = cudaMallocManaged(&ptr, bytes, cudaMemAttachGlobal);
            if (error == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                throw DeviceAllocationError("ArenaBacking cudaMallocManaged", bytes);
            }
            check(error, "ArenaBacking cudaMallocManaged");
            data_ = static_cast<std::byte*>(ptr);
        }
        return;
    }
    throw std::invalid_argument("ArenaBacking supports only Device, HostPinned, or Unified memory");
}

ArenaBacking::~ArenaBacking() {
    if (data_ == nullptr) { return; }
    if (memory_kind_ == MemoryKind::HostPinned) {
        release_pinned(data_);
    } else {
        release_device(data_, device_id_);
    }
}

ArenaBacking::ArenaBacking(ArenaBacking&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      memory_kind_(other.memory_kind_),
      device_id_(std::exchange(other.device_id_, -1)),
      backing_kind_(other.backing_kind_) {}

ArenaBacking& ArenaBacking::operator=(ArenaBacking&& other) noexcept {
    if (this != &other) {
        if (data_ != nullptr) {
            if (memory_kind_ == MemoryKind::HostPinned) {
                release_pinned(data_);
            } else {
                release_device(data_, device_id_);
            }
        }
        data_         = std::exchange(other.data_, nullptr);
        bytes_        = std::exchange(other.bytes_, 0);
        memory_kind_  = other.memory_kind_;
        device_id_    = std::exchange(other.device_id_, -1);
        backing_kind_ = other.backing_kind_;
    }
    return *this;
}

void ArenaBacking::zero_fill() {
    if (bytes_ == 0) { return; }
    if (memory_kind_ == MemoryKind::HostPinned) {
        std::memset(data_, 0, bytes_);
        return;
    }
    DeviceScope scope(device_id_);
    check(cudaMemset(data_, 0, bytes_), "ArenaBacking cudaMemset");
    check(cudaStreamSynchronize(nullptr), "ArenaBacking zero_fill synchronization");
}

} // namespace ninfer
