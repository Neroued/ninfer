#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"

#if defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM
#include <cuda.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer {

struct ArenaBacking::VmmState {
#if defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM
    CUdeviceptr base           = 0;
    std::size_t reserved_bytes = 0;
    std::size_t mapped_bytes   = 0;
    std::vector<CUmemGenericAllocationHandle> handles;

    void release(std::int32_t device_id) noexcept {
        try {
            DeviceScope scope(device_id);
            if (base != 0 && mapped_bytes != 0) {
                const auto err = cuMemUnmap(base, mapped_bytes);
                if (err != CUDA_SUCCESS) {
                    const char* name = nullptr;
                    (void)cuGetErrorName(err, &name);
                    std::fprintf(stderr, "cuMemUnmap failed: %s\n", name ? name : "CUDA_ERROR");
                }
            }
            for (const auto handle : handles) {
                const auto err = cuMemRelease(handle);
                if (err != CUDA_SUCCESS) {
                    const char* name = nullptr;
                    (void)cuGetErrorName(err, &name);
                    std::fprintf(stderr, "cuMemRelease failed: %s\n", name ? name : "CUDA_ERROR");
                }
            }
            if (base != 0 && reserved_bytes != 0) {
                const auto err = cuMemAddressFree(base, reserved_bytes);
                if (err != CUDA_SUCCESS) {
                    const char* name = nullptr;
                    (void)cuGetErrorName(err, &name);
                    std::fprintf(stderr, "cuMemAddressFree failed: %s\n",
                                 name ? name : "CUDA_ERROR");
                }
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "CUDA VMM allocation cleanup failed: %s\n", error.what());
        }
        base           = 0;
        reserved_bytes = 0;
        mapped_bytes   = 0;
        handles.clear();
    }
#endif
};

namespace {

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

#if defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM
constexpr std::size_t kVmmChunkTargetBytes = std::size_t{256} << 20;

void check_cu(CUresult error, const char* operation) {
    if (error != CUDA_SUCCESS) {
        const char* name = nullptr;
        const char* desc = nullptr;
        (void)cuGetErrorName(error, &name);
        (void)cuGetErrorString(error, &desc);
        throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA_ERROR") +
                                 (desc ? std::string(" (") + desc + ")" : ""));
    }
}

std::size_t vmm_align_up(std::size_t n, std::size_t align) {
    if (n > std::numeric_limits<std::size_t>::max() - (align - 1)) {
        throw DeviceAllocationError("ArenaBacking VMM size overflow", n);
    }
    return ((n + align - 1) / align) * align;
}
#endif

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

ArenaBacking::ArenaBacking() noexcept = default;

ArenaBacking::ArenaBacking(MemoryKind memory_kind, std::int32_t device_id, std::size_t bytes,
                           ArenaBackingKind backing_kind)
    : bytes_(bytes), memory_kind_(memory_kind), device_id_(device_id),
      backing_kind_(backing_kind) {
    if (backing_kind == ArenaBackingKind::VmmReserved) {
        if (memory_kind != MemoryKind::Device) {
            throw std::invalid_argument("VmmReserved ArenaBacking supports only Device memory");
        }
#if !(defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM)
        throw std::logic_error("VmmReserved ArenaBacking is unsupported on this GPU backend");
#else
        DeviceScope scope(device_id);
        if (bytes == 0) { return; }

        check(cudaFree(nullptr), "ArenaBacking VMM primary context init");
        check_cu(cuInit(0), "ArenaBacking cuInit");
        CUdevice cu_dev = 0;
        check_cu(cuDeviceGet(&cu_dev, device_id), "ArenaBacking cuDeviceGet");
        int vmm_supported = 0;
        check_cu(cuDeviceGetAttribute(&vmm_supported,
                                      CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                      cu_dev),
                 "ArenaBacking cuDeviceGetAttribute(VMM)");
        if (!vmm_supported) {
            throw std::runtime_error("CUDA virtual memory management is not supported on device " +
                                     std::to_string(device_id));
        }

        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id   = device_id;

        std::size_t granularity = 0;
        check_cu(cuMemGetAllocationGranularity(&granularity, &prop,
                                               CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "ArenaBacking cuMemGetAllocationGranularity");
        if (granularity == 0) {
            throw std::runtime_error("ArenaBacking cuMemGetAllocationGranularity returned zero");
        }

        const std::size_t reserved_bytes = vmm_align_up(bytes, granularity);
        const std::size_t chunk_cap =
            vmm_align_up(std::max(kVmmChunkTargetBytes, granularity), granularity);

        auto state = std::make_unique<VmmState>();
        try {
            const CUresult res_err =
                cuMemAddressReserve(&state->base, reserved_bytes, granularity, 0, 0);
            if (res_err == CUDA_ERROR_OUT_OF_MEMORY) {
                throw DeviceAllocationError("ArenaBacking cuMemAddressReserve", reserved_bytes);
            }
            check_cu(res_err, "ArenaBacking cuMemAddressReserve");
            state->reserved_bytes = reserved_bytes;

            const std::size_t chunk_count = (reserved_bytes + chunk_cap - 1) / chunk_cap;
            state->handles.reserve(chunk_count);
            for (std::size_t offset = 0; offset < reserved_bytes;) {
                const std::size_t chunk             = std::min(chunk_cap, reserved_bytes - offset);
                CUmemGenericAllocationHandle handle = 0;
                const CUresult create_err           = cuMemCreate(&handle, chunk, &prop, 0);
                if (create_err == CUDA_ERROR_OUT_OF_MEMORY) {
                    throw DeviceAllocationError("ArenaBacking cuMemCreate", bytes);
                }
                check_cu(create_err, "ArenaBacking cuMemCreate");
                state->handles.push_back(handle);
                check_cu(cuMemMap(state->base + offset, chunk, 0, handle, 0),
                         "ArenaBacking cuMemMap");
                offset += chunk;
                state->mapped_bytes = offset;
            }

            CUmemAccessDesc access{};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id   = device_id;
            access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            check_cu(cuMemSetAccess(state->base, reserved_bytes, &access, 1),
                     "ArenaBacking cuMemSetAccess");
        } catch (...) {
            state->release(device_id);
            throw;
        }
        data_ = reinterpret_cast<std::byte*>(state->base);
        vmm_  = std::move(state);
        return;
#endif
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
#if defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM
    if (backing_kind_ == ArenaBackingKind::VmmReserved) {
        if (vmm_) {
            vmm_->release(device_id_);
            vmm_.reset();
        }
        return;
    }
#endif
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
      backing_kind_(other.backing_kind_),
      vmm_(std::move(other.vmm_)) {}

ArenaBacking& ArenaBacking::operator=(ArenaBacking&& other) noexcept {
    if (this != &other) {
#if defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM
        if (backing_kind_ == ArenaBackingKind::VmmReserved) {
            if (vmm_) {
                vmm_->release(device_id_);
                vmm_.reset();
            }
        } else
#endif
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
        vmm_          = std::move(other.vmm_);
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
