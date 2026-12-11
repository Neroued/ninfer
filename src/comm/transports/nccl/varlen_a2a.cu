#include "comm/transports/nccl/varlen_a2a.h"

#include "ninfer/core/device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#if (!defined(NINFER_COMM_ENABLE_NCCL_DEVICE_API) || NINFER_COMM_ENABLE_NCCL_DEVICE_API) && \
    defined(__has_include)
#if __has_include(<nccl_device.h>)
#define NINFER_HAS_NCCL_DEVICE_API 1
#include <nccl_device.h>
#else
#define NINFER_HAS_NCCL_DEVICE_API 0
#endif
#else
#define NINFER_HAS_NCCL_DEVICE_API 0
#endif

namespace ninfer::comm::nccl_detail {

#if NINFER_HAS_NCCL_DEVICE_API

namespace {

void check_nccl_rt(ncclResult_t rc, const char* what) {
    if (rc != ncclSuccess) {
        throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(rc));
    }
}

void check_cuda_rt(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
    }
}

__device__ __forceinline__ void copy_bytes_cta(uint8_t* __restrict__ dst,
                                               const uint8_t* __restrict__ src,
                                               std::size_t bytes) {
    const std::size_t vec_bytes = bytes & ~std::size_t(15U);
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) & 15U) ==
        0U;
    if (aligned16 && vec_bytes > 0U) {
        auto* d4       = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        const std::size_t n4 = vec_bytes >> 4;
        for (std::size_t i = threadIdx.x; i < n4; i += blockDim.x) { d4[i] = s4[i]; }
        for (std::size_t i = vec_bytes + threadIdx.x; i < bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (std::size_t i = threadIdx.x; i < bytes; i += blockDim.x) { dst[i] = src[i]; }
    }
}

// Two-phase zero-host-sync Varlen All-to-All kernel:
//   1. Pre-transfer barrier guarantees all peers finished consuming prior recv_base contents.
//   2. Per-peer transfer:
//      - Intra-LSA peers: direct peer pointer copy + control word write.
//      - Non-LSA peers (cross-node RDMA / non-P2P): GPU-initiated ncclGin::put + putValue.
//   3. Post-transfer barrier drains puts and guarantees global memory visibility.
//   4. Copy incoming byte counts from double-buffered ctrl_win slot into desc.recv_bytes_dev and
//      advance epoch_dev so back-to-back CUDA Graph replays alternate control slots cleanly.
template <bool IntraLsaOnly>
__global__ void nccl_device_varlen_a2a_kernel(ncclDevComm devComm, ncclWindow_t sendWin,
                                              ncclWindow_t recvWin, ncclWindow_t ctrlWin,
                                              std::size_t send_peer_stride,
                                              std::size_t recv_peer_stride,
                                              const std::uint64_t* __restrict__ send_offsets_dev,
                                              const std::uint64_t* __restrict__ send_bytes_dev,
                                              std::uint64_t* __restrict__ recv_bytes_dev,
                                              std::uint32_t* __restrict__ epoch_dev) {
    ncclCoopCta coop;
    const ncclTeam world = ncclTeamWorld(devComm);
    const ncclTeam lsa   = ncclTeamLsa(devComm);
    const int self       = world.rank;
    const int nranks     = world.nRanks;
    const std::uint32_t slot = (*epoch_dev) & 1U;

    if constexpr (IntraLsaOnly) {
        ncclLsaBarrierSession<ncclCoopCta> bar(coop, devComm, ncclTeamTagLsa{}, 0U);
        bar.sync(coop, cuda::memory_order_acq_rel);

        for (int peer = 0; peer < nranks; ++peer) {
            if (peer == self) { continue; }
            const std::uint64_t bytes = send_bytes_dev[peer];
            const std::size_t src_off = send_offsets_dev != nullptr
                                            ? static_cast<std::size_t>(send_offsets_dev[peer])
                                            : static_cast<std::size_t>(peer) * send_peer_stride;
            const std::size_t dst_off = static_cast<std::size_t>(self) * recv_peer_stride;
            const std::size_t ctrl_off =
                (static_cast<std::size_t>(slot) * static_cast<std::size_t>(nranks) +
                 static_cast<std::size_t>(self)) *
                sizeof(std::uint64_t);
            const int lsa_peer = ncclTeamRankToLsa(devComm, world, peer);
            if (bytes > 0U) {
                uint8_t* dst = ncclSymPtr<uint8_t>(recvWin, dst_off).lsaPtr(lsa_peer);
                const uint8_t* src = ncclSymPtr<uint8_t>(sendWin, src_off).localPtr();
                copy_bytes_cta(dst, src, static_cast<std::size_t>(bytes));
            }
            if (threadIdx.x == 0) {
                *ncclSymPtr<std::uint64_t>(ctrlWin, ctrl_off).lsaPtr(lsa_peer) = bytes;
            }
        }

        bar.sync(coop, cuda::memory_order_acq_rel);
    } else {
        ncclGin gin(devComm, 0);
        ncclBarrierSession<ncclCoopCta> bar(coop, ncclTeamTagWorld{}, gin, 0U);
        bar.sync(coop, cuda::memory_order_acq_rel, ncclGinFenceLevel::None);

        for (int peer = 0; peer < nranks; ++peer) {
            if (peer == self) { continue; }
            const std::uint64_t bytes = send_bytes_dev[peer];
            const std::size_t src_off = send_offsets_dev != nullptr
                                            ? static_cast<std::size_t>(send_offsets_dev[peer])
                                            : static_cast<std::size_t>(peer) * send_peer_stride;
            const std::size_t dst_off = static_cast<std::size_t>(self) * recv_peer_stride;
            const std::size_t ctrl_off =
                (static_cast<std::size_t>(slot) * static_cast<std::size_t>(nranks) +
                 static_cast<std::size_t>(self)) *
                sizeof(std::uint64_t);

            if (ncclTeamRankIsMember(lsa, world, peer)) {
                const int lsa_peer = ncclTeamRankToLsa(devComm, world, peer);
                if (bytes > 0U) {
                    uint8_t* dst = ncclSymPtr<uint8_t>(recvWin, dst_off).lsaPtr(lsa_peer);
                    const uint8_t* src = ncclSymPtr<uint8_t>(sendWin, src_off).localPtr();
                    copy_bytes_cta(dst, src, static_cast<std::size_t>(bytes));
                }
                if (threadIdx.x == 0) {
                    *ncclSymPtr<std::uint64_t>(ctrlWin, ctrl_off).lsaPtr(lsa_peer) = bytes;
                }
            } else {
                if (threadIdx.x == 0) {
                    if (bytes > 0U) {
                        gin.put(world, peer, recvWin, dst_off, sendWin, src_off,
                                static_cast<std::size_t>(bytes));
                    }
                    gin.putValue(world, peer, ctrlWin, ctrl_off, bytes);
                }
            }
        }

        bar.sync(coop, cuda::memory_order_acq_rel, ncclGinFenceLevel::Put);
    }

    if (threadIdx.x == 0) {
        if (recv_bytes_dev != nullptr) {
            const std::uint64_t* ctrl_local =
                ncclSymPtr<std::uint64_t>(
                    ctrlWin,
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(nranks) *
                        sizeof(std::uint64_t))
                    .localPtr();
            for (int peer = 0; peer < nranks; ++peer) {
                if (peer != self) { recv_bytes_dev[peer] = ctrl_local[peer]; }
            }
        }
        *epoch_dev = *epoch_dev + 1U;
    }
}

} // namespace

struct DeviceVarlenState {
    ncclDevComm dev_comm{};
    bool dev_comm_created  = false;
    bool intra_lsa_only    = false;
    std::int32_t device_id = 0;
    std::uint32_t world    = 0;
    NcclRegisteredWindow ctrl_win{};
    std::uint32_t* epoch_dev = nullptr;
};

bool device_api_compiled() noexcept { return true; }

void DeviceVarlenDeleter::operator()(DeviceVarlenState* p) const noexcept { delete p; }

DeviceVarlenPtr try_init_device_varlen(ncclComm_t comm, std::uint32_t /*rank*/,
                                                          std::uint32_t world,
                                                          std::int32_t device_id) {
    if (comm == nullptr || world < 2U) { return nullptr; }
    DeviceScope scope(device_id);

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    if (ncclCommQueryProperties(comm, &props) != ncclSuccess) { return nullptr; }

    const bool all_in_lsa = (props.nLsaTeams == 1);
    const bool has_gin =
        (props.ginType != NCCL_GIN_TYPE_NONE) || props.ginSupport[NCCL_GIN_TYPE_GDAKI] ||
        props.ginSupport[NCCL_GIN_TYPE_PROXY] || props.ginSupport[NCCL_GIN_TYPE_GPI];
    if (!props.deviceApiSupport || (!all_in_lsa && !has_gin)) { return nullptr; }

    DeviceVarlenPtr st(new DeviceVarlenState());
    st->intra_lsa_only = all_in_lsa;
    st->device_id      = device_id;
    st->world          = world;

    const std::size_t ctrl_bytes =
        std::max<std::size_t>(4096U, static_cast<std::size_t>(2U) * world * sizeof(std::uint64_t));
    try {
        st->ctrl_win = alloc_nccl_window(comm, ctrl_bytes, device_id);
        check_cuda_rt(cudaMalloc(&st->epoch_dev, sizeof(std::uint32_t)), "cudaMalloc epoch_dev");
        check_cuda_rt(cudaMemset(st->epoch_dev, 0, sizeof(std::uint32_t)), "cudaMemset epoch_dev");

    #if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
        if (all_in_lsa) {
            reqs.lsaBarrierCount = 1;
        } else {
            reqs.barrierCount      = 1;
            reqs.lsaBarrierCount   = 1;
            reqs.ginForceEnable    = true;
            reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
            reqs.ginContextCount   = 1;
            reqs.ginSignalCount    = 1;
        }
        const ncclResult_t rc = ncclDevCommCreate(comm, &reqs, &st->dev_comm);
        if (rc != ncclSuccess) {
            destroy_device_varlen(comm, st);
            return nullptr;
        }
        st->dev_comm_created = true;
        return st;
    } catch (...) {
        destroy_device_varlen(comm, st);
        return nullptr;
    }
}

void destroy_device_varlen(ncclComm_t comm, DeviceVarlenPtr& state) noexcept {
    if (!state) { return; }
    try {
        DeviceScope scope(state->device_id);
        if (state->dev_comm_created && comm != nullptr) {
            (void)ncclDevCommDestroy(comm, &state->dev_comm);
            state->dev_comm_created = false;
        }
        if (comm != nullptr) { free_nccl_window(comm, state->ctrl_win); }
        if (state->epoch_dev != nullptr) {
            (void)cudaFree(state->epoch_dev);
            state->epoch_dev = nullptr;
        }
    } catch (...) {}
    state.reset();
}

NcclRegisteredWindow alloc_nccl_window(ncclComm_t comm, std::size_t bytes, std::int32_t device_id) {
    if (comm == nullptr) { throw std::logic_error("alloc_nccl_window: communicator not connected"); }
    DeviceScope scope(device_id);
    const std::size_t raw     = std::max<std::size_t>(bytes, 4096U);
    const std::size_t aligned = (raw + 4095U) & ~std::size_t{4095U};
    NcclRegisteredWindow out{};
    out.bytes = aligned;
    check_nccl_rt(ncclMemAlloc(&out.ptr, aligned), "ncclMemAlloc");
    try {
        check_cuda_rt(cudaMemset(out.ptr, 0, aligned), "cudaMemset ncclMemAlloc");
        ncclWindow_t win{};
        check_nccl_rt(ncclCommWindowRegister(comm, out.ptr, aligned, &win, NCCL_WIN_DEFAULT),
                      "ncclCommWindowRegister");
        out.window_opaque = static_cast<void*>(win);
    } catch (...) {
        (void)ncclMemFree(out.ptr);
        out.ptr   = nullptr;
        out.bytes = 0;
        throw;
    }
    return out;
}

void free_nccl_window(ncclComm_t comm, NcclRegisteredWindow& win) noexcept {
    if (win.window_opaque != nullptr && comm != nullptr) {
        (void)ncclCommWindowDeregister(comm, static_cast<ncclWindow_t>(win.window_opaque));
        win.window_opaque = nullptr;
    }
    if (win.ptr != nullptr) {
        (void)ncclMemFree(win.ptr);
        win.ptr = nullptr;
    }
    win.bytes = 0;
}

void launch_device_varlen_a2a(const DeviceVarlenState& state, void* send_win_opaque,
                              void* recv_win_opaque, const DeviceVarlenAllToAll& desc,
                              cudaStream_t stream) {
    if (!state.dev_comm_created || send_win_opaque == nullptr || recv_win_opaque == nullptr) {
        throw std::logic_error("launch_device_varlen_a2a: missing ncclDevComm or registered window");
    }
    if (desc.recv_offsets_dev != nullptr) {
        throw std::invalid_argument(
            "nccl device variable_all_to_all requires uniform recv_peer_stride (recv_offsets_dev must be null)");
    }
    const auto send_win = static_cast<ncclWindow_t>(send_win_opaque);
    const auto recv_win = static_cast<ncclWindow_t>(recv_win_opaque);
    const auto ctrl_win = static_cast<ncclWindow_t>(state.ctrl_win.window_opaque);
    if (state.intra_lsa_only) {
        nccl_device_varlen_a2a_kernel<true><<<1U, 256U, 0, stream>>>(
            state.dev_comm, send_win, recv_win, ctrl_win, desc.send_peer_stride,
            desc.recv_peer_stride, desc.send_offsets_dev, desc.send_bytes_dev, desc.recv_bytes_dev,
            state.epoch_dev);
    } else {
        nccl_device_varlen_a2a_kernel<false><<<1U, 256U, 0, stream>>>(
            state.dev_comm, send_win, recv_win, ctrl_win, desc.send_peer_stride,
            desc.recv_peer_stride, desc.send_offsets_dev, desc.send_bytes_dev, desc.recv_bytes_dev,
            state.epoch_dev);
    }
    check_cuda_rt(cudaGetLastError(), "launch_device_varlen_a2a");
}

#else

struct DeviceVarlenState {};
bool device_api_compiled() noexcept { return false; }
void DeviceVarlenDeleter::operator()(DeviceVarlenState* p) const noexcept { delete p; }

DeviceVarlenPtr try_init_device_varlen(ncclComm_t, std::uint32_t, std::uint32_t,
                                                          std::int32_t) {
    return nullptr;
}
void destroy_device_varlen(ncclComm_t, DeviceVarlenPtr& state) noexcept {
    state.reset();
}
NcclRegisteredWindow alloc_nccl_window(ncclComm_t, std::size_t, std::int32_t) {
    throw std::logic_error("NCCL build lacks nccl_device.h (< 2.28); symmetric windows unavailable");
}
void free_nccl_window(ncclComm_t, NcclRegisteredWindow& win) noexcept { win = {}; }
void launch_device_varlen_a2a(const DeviceVarlenState&, void*, void*, const DeviceVarlenAllToAll&,
                              cudaStream_t) {
    throw std::logic_error("NCCL build lacks nccl_device.h (< 2.28); device varlen A2A unavailable");
}

#endif

} // namespace ninfer::comm::nccl_detail
