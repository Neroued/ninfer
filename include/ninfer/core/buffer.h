#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer {

// Aligned ordinary Host memory allocation (supports O_DIRECT alignment).
class HostBuffer {
public:
    HostBuffer() noexcept = default;
    explicit HostBuffer(std::size_t bytes, std::size_t alignment = 256);
    ~HostBuffer();

    HostBuffer(const HostBuffer&)            = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    HostBuffer(HostBuffer&& other) noexcept;
    HostBuffer& operator=(HostBuffer&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return data_; }
    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] MemorySpan span() noexcept { return {data_, bytes_, MemoryKind::Cpu, -1}; }
    [[nodiscard]] ConstMemorySpan span() const noexcept {
        return {data_, bytes_, MemoryKind::Cpu, -1};
    }

private:
    std::byte* data_       = nullptr;
    std::size_t bytes_     = 0;
    std::size_t alignment_ = 256;
};

// Owns GPU host-memory registration, not the Host backing. The caller finishes all
// GPU uses before unregistering and keeps the underlying Host backing alive until then.
class HostRegistration {
public:
    HostRegistration() noexcept = default;
    HostRegistration(ConstMemorySpan host, std::int32_t device_id);
    ~HostRegistration();

    HostRegistration(const HostRegistration&)            = delete;
    HostRegistration& operator=(const HostRegistration&) = delete;
    HostRegistration(HostRegistration&& other) noexcept;
    HostRegistration& operator=(HostRegistration&& other) noexcept;

    [[nodiscard]] MappedHostView view() const noexcept { return view_; }

private:
    MappedHostView view_;
};

// Page-locked Host memory allocation suitable for async H2D/D2H transfers.
class PinnedHostBuffer {
public:
    PinnedHostBuffer() noexcept = default;
    explicit PinnedHostBuffer(std::size_t bytes);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return data_; }
    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] MemorySpan span() noexcept { return {data_, bytes_, MemoryKind::HostPinned, -1}; }
    [[nodiscard]] ConstMemorySpan span() const noexcept {
        return {data_, bytes_, MemoryKind::HostPinned, -1};
    }

    // Establish mapped device view once at initialization boundaries.
    [[nodiscard]] MappedHostView mapped_view(std::int32_t device_id) const;

private:
    std::byte* data_   = nullptr;
    std::size_t bytes_ = 0;
};

// General-purpose GPU device memory allocation.
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    DeviceBuffer(std::int32_t device_id, std::size_t bytes);
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return data_; }
    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }
    [[nodiscard]] MemorySpan span() noexcept {
        return {data_, bytes_, MemoryKind::Device, device_id_};
    }
    [[nodiscard]] ConstMemorySpan span() const noexcept {
        return {data_, bytes_, MemoryKind::Device, device_id_};
    }

    // Synchronous initialization/readback for startup and diagnostics only.
    void fill(int byte_value = 0);
    void copy_from_host(const void* source, std::size_t count, std::size_t offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t offset = 0) const;

private:
    std::byte* data_        = nullptr;
    std::size_t bytes_      = 0;
    std::int32_t device_id_ = -1;
};

enum class ArenaBackingKind : std::uint8_t {
    DirectMalloc,
    VmmReserved,
};

// Persistent contiguous virtual-address backing for ExecutionArena / L3 ContextStore.
// DirectMalloc produces a single contiguous allocation compatible with IPC export and
// static RDMA memory registration (ibv_reg_mr).
// VmmReserved maps chunked physical device allocations into one contiguous virtual
// address range so large unified-memory arenas retain 2 MiB large-page mappings.
class ArenaBacking {
public:
    ArenaBacking() noexcept;
    ArenaBacking(MemoryKind memory_kind, std::int32_t device_id, std::size_t bytes,
                 ArenaBackingKind backing_kind = ArenaBackingKind::DirectMalloc);
    ~ArenaBacking();

    ArenaBacking(const ArenaBacking&)            = delete;
    ArenaBacking& operator=(const ArenaBacking&) = delete;
    ArenaBacking(ArenaBacking&& other) noexcept;
    ArenaBacking& operator=(ArenaBacking&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return data_; }
    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] MemoryKind memory_kind() const noexcept { return memory_kind_; }
    [[nodiscard]] std::int32_t device_id() const noexcept { return device_id_; }
    [[nodiscard]] ArenaBackingKind backing_kind() const noexcept { return backing_kind_; }
    [[nodiscard]] MemorySpan span() noexcept { return {data_, bytes_, memory_kind_, device_id_}; }
    [[nodiscard]] ConstMemorySpan span() const noexcept {
        return {data_, bytes_, memory_kind_, device_id_};
    }

    // Startup-only synchronous zero initialization (never invoke inside graph capture).
    void zero_fill();

private:
    struct VmmState;
    std::byte* data_               = nullptr;
    std::size_t bytes_             = 0;
    MemoryKind memory_kind_        = MemoryKind::Device;
    std::int32_t device_id_        = -1;
    ArenaBackingKind backing_kind_ = ArenaBackingKind::DirectMalloc;
    std::unique_ptr<VmmState> vmm_;
};

} // namespace ninfer
