#pragma once

#include "ninfer/comm/collective.h"

#include <cuda_runtime.h>
#include <nccl.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::comm::nccl_detail {

struct DeviceVarlenState;
struct DeviceVarlenDeleter {
    void operator()(DeviceVarlenState* p) const noexcept;
};
using DeviceVarlenPtr = std::unique_ptr<DeviceVarlenState, DeviceVarlenDeleter>;

[[nodiscard]] bool device_api_compiled() noexcept;

// Probes ncclCommQueryProperties and, if the communicator supports zero-host-sync device-side
// communication across all group members (intra-node LSA team or inter-node GIN), creates
// ncclDevComm plus the double-buffered symmetric control window. Returns nullptr otherwise.
[[nodiscard]] DeviceVarlenPtr
try_init_device_varlen(ncclComm_t comm, std::uint32_t rank, std::uint32_t world,
                       std::int32_t device_id);

void destroy_device_varlen(ncclComm_t comm, DeviceVarlenPtr& state) noexcept;

// Allocates a 4096B-aligned symmetric memory buffer via ncclMemAlloc and registers it as a
// ncclWindow_t usable by both LSA and GIN kernels.
struct NcclRegisteredWindow {
    void* ptr          = nullptr;
    std::size_t bytes  = 0;
    void* window_opaque = nullptr; // ncclWindow_t when nccl_device.h is present
};

[[nodiscard]] NcclRegisteredWindow alloc_nccl_window(ncclComm_t comm, std::size_t bytes,
                                                     std::int32_t device_id);
void free_nccl_window(ncclComm_t comm, NcclRegisteredWindow& win) noexcept;

// Pure GPU-stream, zero-host-sync, CUDA-Graph-capturable variable-length All-to-All.
// Requires send_win and recv_win to be registered ncclWindow_t handles matching desc.send_base and
// desc.recv_base.
void launch_device_varlen_a2a(const DeviceVarlenState& state, void* send_win_opaque,
                              void* recv_win_opaque, const DeviceVarlenAllToAll& desc,
                              cudaStream_t stream);

} // namespace ninfer::comm::nccl_detail
