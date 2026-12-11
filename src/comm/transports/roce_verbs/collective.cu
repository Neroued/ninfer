#include "comm/transports/roce_verbs/protocol.h"

#include "cuda_bridge.h"
#include "pdl.cuh"

#include <cuda.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::comm::roce {
namespace {

__device__ __forceinline__ std::uint64_t acquire_sys(const Signal& s) {
    return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(
               const_cast<std::uint64_t&>(s.value))
        .load(cuda::memory_order_acquire);
}

__device__ __forceinline__ std::uint64_t relaxed_sys(const Signal& s) {
    return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(
               const_cast<std::uint64_t&>(s.value))
        .load(cuda::memory_order_relaxed);
}

__device__ __forceinline__ void release_sys(Signal& s, std::uint64_t v) {
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(s.value)
        .store(v, cuda::memory_order_release);
}

__device__ __forceinline__ bool is_aborted(const Control& ctrl) {
    return relaxed_sys(ctrl.abort) != 0ULL;
}

__device__ __forceinline__ bool wait_ge(const Signal& sig, std::uint64_t target,
                                        const Control& ctrl) {
    unsigned spins = 0;
    while (relaxed_sys(sig) < target) {
        if ((spins++ & 63U) == 0U && is_aborted(ctrl)) { return false; }
        __nanosleep(16);
    }
    (void)acquire_sys(sig);
    return !is_aborted(ctrl);
}

template <class T>
__device__ __forceinline__ T combine_scalar(T a, T b, unsigned reduction) {
    if (reduction == static_cast<unsigned>(Reduction::Max)) { return a > b ? a : b; }
    return a + b;
}

template <>
__device__ __forceinline__ __nv_bfloat16 combine_scalar(__nv_bfloat16 a, __nv_bfloat16 b,
                                                        unsigned reduction) {
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return __float2bfloat16_rn(reduction == static_cast<unsigned>(Reduction::Max)
                                   ? (fa > fb ? fa : fb)
                                   : (fa + fb));
}

template <>
__device__ __forceinline__ __half combine_scalar(__half a, __half b, unsigned reduction) {
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half_rn(reduction == static_cast<unsigned>(Reduction::Max)
                               ? (fa > fb ? fa : fb)
                               : (fa + fb));
}

template <class T>
__device__ __forceinline__ uint4 combine_vec16(uint4 a, uint4 b, unsigned reduction) {
    uint4 out{};
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (reduction == static_cast<unsigned>(Reduction::Sum)) {
            const auto* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
            const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
            auto* po       = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
            for (int i = 0; i < 4; ++i) { po[i] = __hadd2(pa[i], pb[i]); }
            return out;
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        if (reduction == static_cast<unsigned>(Reduction::Sum)) {
            const auto* pa = reinterpret_cast<const __half2*>(&a);
            const auto* pb = reinterpret_cast<const __half2*>(&b);
            auto* po       = reinterpret_cast<__half2*>(&out);
#pragma unroll
            for (int i = 0; i < 4; ++i) { po[i] = __hadd2(pa[i], pb[i]); }
            return out;
        }
    }
    const auto* pa = reinterpret_cast<const T*>(&a);
    const auto* pb = reinterpret_cast<const T*>(&b);
    auto* po       = reinterpret_cast<T*>(&out);
    constexpr unsigned kCount = 16U / sizeof(T);
#pragma unroll
    for (unsigned i = 0; i < kCount; ++i) { po[i] = combine_scalar<T>(pa[i], pb[i], reduction); }
    return out;
}

__device__ __forceinline__ void copy_block_bytes(std::byte* dst, const std::byte* src,
                                                 std::size_t bytes) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(dst) |
                           reinterpret_cast<std::uintptr_t>(src)) &
                          15U) == 0U;
    if (aligned) {
        const std::size_t vecs  = bytes >> 4;
        auto* dv                = reinterpret_cast<uint4*>(dst);
        const auto* sv          = reinterpret_cast<const uint4*>(src);
        const std::size_t stride = std::size_t(blockDim.x) * 4U;
        std::size_t i            = threadIdx.x;
        for (; i + std::size_t(blockDim.x) * 3U < vecs; i += stride) {
            const uint4 v0 = sv[i];
            const uint4 v1 = sv[i + blockDim.x];
            const uint4 v2 = sv[i + std::size_t(blockDim.x) * 2U];
            const uint4 v3 = sv[i + std::size_t(blockDim.x) * 3U];
            dv[i]                                   = v0;
            dv[i + blockDim.x]                      = v1;
            dv[i + std::size_t(blockDim.x) * 2U]    = v2;
            dv[i + std::size_t(blockDim.x) * 3U]    = v3;
        }
        for (; i < vecs; i += blockDim.x) { dv[i] = sv[i]; }
        for (std::size_t b = (vecs << 4) + threadIdx.x; b < bytes; b += blockDim.x) {
            dst[b] = src[b];
        }
    } else {
        for (std::size_t b = threadIdx.x; b < bytes; b += blockDim.x) { dst[b] = src[b]; }
    }
}

template <class T, bool Reduce>
__device__ __forceinline__ void combine_or_copy_block(std::byte* dst, const std::byte* remote_src,
                                                      const std::byte* local_src,
                                                      std::size_t bytes, unsigned reduction) {
    if constexpr (!Reduce) {
        copy_block_bytes(dst, remote_src, bytes);
    } else {
        const bool aligned = ((reinterpret_cast<std::uintptr_t>(dst) |
                               reinterpret_cast<std::uintptr_t>(remote_src) |
                               reinterpret_cast<std::uintptr_t>(local_src)) &
                              15U) == 0U;
        if (aligned) {
            const std::size_t vecs = bytes >> 4;
            auto* dv               = reinterpret_cast<uint4*>(dst);
            const auto* rv         = reinterpret_cast<const uint4*>(remote_src);
            const auto* lv         = reinterpret_cast<const uint4*>(local_src);
            for (std::size_t i = threadIdx.x; i < vecs; i += blockDim.x) {
                dv[i] = combine_vec16<T>(lv[i], rv[i], reduction);
            }
            const std::size_t tail_off = vecs << 4;
            const std::size_t rem_el   = (bytes - tail_off) / sizeof(T);
            auto* dt                   = reinterpret_cast<T*>(dst + tail_off);
            const auto* rt             = reinterpret_cast<const T*>(remote_src + tail_off);
            const auto* lt             = reinterpret_cast<const T*>(local_src + tail_off);
            for (std::size_t i = threadIdx.x; i < rem_el; i += blockDim.x) {
                dt[i] = combine_scalar<T>(lt[i], rt[i], reduction);
            }
        } else {
            const std::size_t count = bytes / sizeof(T);
            auto* dt                = reinterpret_cast<T*>(dst);
            const auto* rt          = reinterpret_cast<const T*>(remote_src);
            const auto* lt          = reinterpret_cast<const T*>(local_src);
            for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
                dt[i] = combine_scalar<T>(lt[i], rt[i], reduction);
            }
        }
    }
}

// ============================================================================
// C1 + C2 + C6: Non-Cooperative Ultra-Low-Latency Small Fast Path (<= 64 KiB)
// - 1 CTA for <= 8 KiB (1 rail, minimal latency)
// - 2 CTAs for 8..64 KiB (2 rails in parallel, zero cooperative launch overhead!)
// - kSmallSlots = 8 monotonic tx_reusable/rx_consumed (C2 piggybacked credits)
// - SM12x PDL wait_for_dependencies / trigger_dependents overlap (C6)
// ============================================================================
template <class T, bool Reduce, bool Pdl>
__global__ void small_transfer_kernel(Operation op) {
    if constexpr (Pdl) { ninfer::pdl::wait_for_dependencies(); }

    const unsigned lane = blockIdx.x;
    __shared__ bool ok_shared;

    // 1. Transmit slice for this lane (if participating in TX).
    if (lane < op.tx.lanes && op.send_bytes > 0U) {
        const std::size_t tx_off = std::size_t(lane) * op.tx.tile_bytes;
        const std::size_t tx_len =
            tx_off < op.send_bytes
                ? ((op.send_bytes - tx_off) < op.tx.tile_bytes ? (op.send_bytes - tx_off)
                                                               : op.tx.tile_bytes)
                : 0U;
        if (tx_len > 0U) {
            const std::uint64_t tx_seq = op.send.state->send[lane] + 1ULL;
            const unsigned tx_slot     = static_cast<unsigned>(tx_seq % op.send.slots);
            if (threadIdx.x == 0U) {
                bool ok = !is_aborted(*op.send.control);
                if (ok && tx_seq > op.send.slots) {
                    ok = wait_ge(op.send.control->tx_reusable[lane], tx_seq - op.send.slots,
                                 *op.send.control);
                }
                ok_shared = ok;
            }
            __syncthreads();
            if (!ok_shared) { return; }

            auto* pkt_base = op.send.send + std::size_t(tx_slot) * op.send.slot_stride +
                             std::size_t(lane) * op.send.packet_stride;
            copy_block_bytes(pkt_base + kHeaderBytes, op.input + tx_off, tx_len);
            if (threadIdx.x == 0U) {
                auto* hdr = reinterpret_cast<Packet*>(pkt_base);
                hdr->sequence    = tx_seq;
                hdr->total_bytes = op.send_bytes;
                hdr->offset      = tx_off;
                hdr->bytes       = static_cast<std::uint32_t>(tx_len);
                hdr->operation   = op.kind;
                hdr->dtype       = op.dtype;
                hdr->reduction   = op.reduction;
                hdr->root        = op.root;
                hdr->pad         = 0U;
            }
            __syncthreads();
            if (threadIdx.x == 0U) {
                release_sys(op.send.control->ready[tx_slot][lane], tx_seq);
                op.send.state->send[lane] = tx_seq;
            }
        }
    }

    // 2. Overlapped local copy (e.g. AllGather own slice or Broadcast root out-of-place).
    if (op.local_copy != nullptr && op.local_copy_bytes > 0U) {
        const unsigned copy_lanes = gridDim.x;
        const std::size_t chunk   = align_up((op.local_copy_bytes + copy_lanes - 1U) / copy_lanes, 16U);
        const std::size_t off     = std::size_t(lane) * chunk;
        if (off < op.local_copy_bytes) {
            const std::size_t len = (op.local_copy_bytes - off) < chunk
                                        ? (op.local_copy_bytes - off)
                                        : chunk;
            copy_block_bytes(op.local_copy + off, op.local + off, len);
        }
    }

    // 3. Receive slice for this lane (if participating in RX).
    if (lane < op.rx.lanes && op.receive_bytes > 0U) {
        const std::size_t rx_off = std::size_t(lane) * op.rx.tile_bytes;
        const std::size_t rx_len =
            rx_off < op.receive_bytes
                ? ((op.receive_bytes - rx_off) < op.rx.tile_bytes ? (op.receive_bytes - rx_off)
                                                                  : op.rx.tile_bytes)
                : 0U;
        if (rx_len > 0U) {
            const std::uint64_t rx_seq = op.receive.state->receive[lane] + 1ULL;
            const unsigned rx_slot     = static_cast<unsigned>(rx_seq % op.receive.slots);
            if (threadIdx.x == 0U) {
                ok_shared = wait_ge(op.receive.control->received[rx_slot][lane], rx_seq,
                                    *op.receive.control);
            }
            __syncthreads();
            if (!ok_shared) { return; }

            const auto* pkt_base = op.receive.receive + std::size_t(rx_slot) * op.receive.slot_stride +
                                   std::size_t(lane) * op.receive.packet_stride;
            combine_or_copy_block<T, Reduce>(op.output + rx_off, pkt_base + kHeaderBytes,
                                             op.local + rx_off, rx_len, op.reduction);
            __syncthreads();
            if (threadIdx.x == 0U) {
                release_sys(op.receive.control->rx_consumed[lane], rx_seq);
                op.receive.state->receive[lane] = rx_seq;
            }
        }
    }

    if constexpr (Pdl) { ninfer::pdl::trigger_dependents(); }
}

// ============================================================================
// C2: High-Throughput Multi-Lane Bulk Ring (> 64 KiB fallback for Device buffers)
// ============================================================================
template <class T, bool Reduce>
__global__ void bulk_transfer_kernel(Operation op) {
    const bool split_peer = false;
    const bool tx_role    = split_peer ? (blockIdx.x < op.tx.lanes) : (op.send_bytes > 0U);
    const bool rx_role    = split_peer ? (blockIdx.x >= op.tx.lanes) : (op.receive_bytes > 0U);
    const unsigned lane   = split_peer && rx_role ? (blockIdx.x - op.tx.lanes) : blockIdx.x;

    __shared__ bool ok_shared;
    std::uint64_t tx_seq = (tx_role && lane < op.tx.lanes) ? op.send.state->send[lane] : 0ULL;
    std::uint64_t rx_seq = (rx_role && lane < op.rx.lanes) ? op.receive.state->receive[lane] : 0ULL;

    const unsigned tx_steps =
        (tx_role && lane < op.tx.lanes && lane < op.tx.tiles)
            ? (1U + (op.tx.tiles - 1U - lane) / op.tx.lanes)
            : 0U;
    const unsigned rx_steps =
        (rx_role && lane < op.rx.lanes && lane < op.rx.tiles)
            ? (1U + (op.rx.tiles - 1U - lane) / op.rx.lanes)
            : 0U;

    bool local_copy_done = (op.local_copy == nullptr || op.local_copy_bytes == 0U);
    unsigned tx_i = 0;
    unsigned rx_i = 0;
    while (tx_i < tx_steps || rx_i < rx_steps) {
        // Pipeline up to 2 TX tiles ahead across our 2-slot ring so wire stays saturated.
        while (tx_i < tx_steps && (tx_i <= rx_i + 1U || rx_i >= rx_steps)) {
            const std::size_t tile_idx = std::size_t(tx_i) * op.tx.lanes + lane;
            const std::size_t tx_off   = tile_idx * op.tx.tile_bytes;
            const std::size_t tx_len   = (op.send_bytes - tx_off) < op.tx.tile_bytes
                                             ? (op.send_bytes - tx_off)
                                             : op.tx.tile_bytes;
            ++tx_seq;
            const unsigned tx_slot = static_cast<unsigned>(tx_seq % op.send.slots);
            if (threadIdx.x == 0U) {
                bool ok = !is_aborted(*op.send.control);
                if (ok && tx_seq > op.send.slots) {
                    ok = wait_ge(op.send.control->tx_reusable[lane], tx_seq - op.send.slots,
                                 *op.send.control);
                }
                ok_shared = ok;
            }
            __syncthreads();
            if (!ok_shared) { return; }

            auto* pkt_base = op.send.send + std::size_t(tx_slot) * op.send.slot_stride +
                             std::size_t(lane) * op.send.packet_stride;
            copy_block_bytes(pkt_base + kHeaderBytes, op.input + tx_off, tx_len);
            if (threadIdx.x == 0U) {
                auto* hdr        = reinterpret_cast<Packet*>(pkt_base);
                hdr->sequence    = tx_seq;
                hdr->total_bytes = op.send_bytes;
                hdr->offset      = tx_off;
                hdr->bytes       = static_cast<std::uint32_t>(tx_len);
                hdr->operation   = op.kind;
                hdr->dtype       = op.dtype;
                hdr->reduction   = op.reduction;
                hdr->root        = op.root;
                hdr->pad         = 0U;
            }
            __syncthreads();
            if (threadIdx.x == 0U) { release_sys(op.send.control->ready[tx_slot][lane], tx_seq); }
            ++tx_i;
        }

        // Overlap local copy with in-flight NIC DMA right after priming TX queue!
        if (!local_copy_done) {
            const std::size_t chunk = align_up((op.local_copy_bytes + gridDim.x - 1U) / gridDim.x, 16U);
            const std::size_t off   = std::size_t(blockIdx.x) * chunk;
            if (off < op.local_copy_bytes) {
                const std::size_t len = (op.local_copy_bytes - off) < chunk
                                            ? (op.local_copy_bytes - off)
                                            : chunk;
                copy_block_bytes(op.local_copy + off, op.local + off, len);
            }
            local_copy_done = true;
        }

        if (rx_i < rx_steps) {
            const std::size_t tile_idx = std::size_t(rx_i) * op.rx.lanes + lane;
            const std::size_t rx_off   = tile_idx * op.rx.tile_bytes;
            const std::size_t rx_len   = (op.receive_bytes - rx_off) < op.rx.tile_bytes
                                             ? (op.receive_bytes - rx_off)
                                             : op.rx.tile_bytes;
            ++rx_seq;
            const unsigned rx_slot = static_cast<unsigned>(rx_seq % op.receive.slots);
            if (threadIdx.x == 0U) {
                ok_shared = wait_ge(op.receive.control->received[rx_slot][lane], rx_seq,
                                    *op.receive.control);
            }
            __syncthreads();
            if (!ok_shared) { return; }

            const auto* pkt_base = op.receive.receive +
                                   std::size_t(rx_slot) * op.receive.slot_stride +
                                   std::size_t(lane) * op.receive.packet_stride;
            combine_or_copy_block<T, Reduce>(op.output + rx_off, pkt_base + kHeaderBytes,
                                             op.local + rx_off, rx_len, op.reduction);
            __syncthreads();
            if (threadIdx.x == 0U) { release_sys(op.receive.control->rx_consumed[lane], rx_seq); }
            ++rx_i;
        }
    }

    if (threadIdx.x == 0U) {
        if (tx_role && lane < op.tx.lanes) { op.send.state->send[lane] = tx_seq; }
        if (rx_role && lane < op.rx.lanes) { op.receive.state->receive[lane] = rx_seq; }
    }
}

// ============================================================================
// C3: Direct Zero-Copy Symmetric Window Kernel (0 GPU Bounce Copies!)
// ============================================================================
template <bool Pdl>
__global__ void direct_post_kernel(DirectOperation op) {
    if constexpr (Pdl) { ninfer::pdl::wait_for_dependencies(); }
    // Dekker-ordered reset against Link::signal_abort() so cuStreamWaitValue32 can never deadlock.
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(op.control->direct_done_flag.value)
        .store(0U, cuda::memory_order_release);
    __threadfence_system();
    if (is_aborted(*op.control)) {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(
            op.control->direct_done_flag.value)
            .store(1U, cuda::memory_order_release);
        if constexpr (Pdl) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const std::uint64_t seq = op.state->direct_seq + 1ULL;
    op.state->direct_seq    = seq;
    const unsigned slot     = static_cast<unsigned>(seq & (kDirectSlots - 1U));
    auto& req               = op.control->direct_req[slot];
    req.sequence            = seq;
    req.send_offset         = op.send_offset;
    req.recv_offset         = op.recv_offset;
    req.send_bytes          = op.send_bytes;
    req.recv_bytes          = op.recv_bytes;
    req.src_win_id          = op.src_win_id;
    req.dst_win_id          = op.dst_win_id;
    req.flags               = op.flags;
    req.pad                 = 0U;
    release_sys(op.control->direct_ready[slot], seq);
    if constexpr (Pdl) { ninfer::pdl::trigger_dependents(); }
}

bool device_supports_stream_mem_ops(int device_id, bool& out_can_flush) noexcept {
    static int cached_dev    = -2;
    static bool cached_ops   = false;
    static bool cached_flush = false;
    if (cached_dev == device_id) {
        out_can_flush = cached_flush;
        return cached_ops;
    }
    CUdevice cudev = 0;
    int ops_val    = 0;
    int flush_val  = 0;
    if (cuDeviceGet(&cudev, device_id) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&ops_val, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, cudev) ==
            CUDA_SUCCESS) {
        (void)cuDeviceGetAttribute(&flush_val, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, cudev);
    }
    cached_dev    = device_id;
    cached_ops    = (ops_val != 0);
    cached_flush  = (flush_val != 0);
    out_can_flush = cached_flush;
    return cached_ops;
}

template <bool Pdl>
__global__ void direct_transfer_kernel(DirectOperation op) {
    if constexpr (Pdl) { ninfer::pdl::wait_for_dependencies(); }

    __shared__ std::uint64_t seq_s;
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        __threadfence_system();
        const std::uint64_t seq = op.state->direct_seq + 1ULL;
        op.state->direct_seq    = seq;
        seq_s                   = seq;
        const unsigned slot     = static_cast<unsigned>(seq & (kDirectSlots - 1U));
        auto& req               = op.control->direct_req[slot];
        req.sequence            = seq;
        req.send_offset         = op.send_offset;
        req.recv_offset         = op.recv_offset;
        req.send_bytes          = op.send_bytes;
        req.recv_bytes          = op.recv_bytes;
        req.src_win_id          = op.src_win_id;
        req.dst_win_id          = op.dst_win_id;
        req.flags               = op.flags;
        req.pad                 = 0U;
        release_sys(op.control->direct_ready[slot], seq);
    }

    // Stripe local copy across ALL CTAs in parallel with zero-copy dual-rail RDMA!
    if (op.local_dst != nullptr && op.local_src != nullptr && op.local_copy_bytes > 0U) {
        const std::size_t chunk = align_up((op.local_copy_bytes + gridDim.x - 1U) / gridDim.x, 16U);
        const std::size_t off   = std::size_t(blockIdx.x) * chunk;
        if (off < op.local_copy_bytes) {
            const std::size_t len = (op.local_copy_bytes - off) < chunk
                                        ? (op.local_copy_bytes - off)
                                        : chunk;
            copy_block_bytes(op.local_dst + off, op.local_src + off, len);
        }
    }

    if (blockIdx.x == 0U) {
        __syncthreads();
        if (threadIdx.x == 0U) {
            const std::uint64_t seq = seq_s;
            const unsigned slot     = static_cast<unsigned>(seq & (kDirectSlots - 1U));
            (void)wait_ge(op.control->direct_done[slot], seq, *op.control);
        }
        __syncthreads();
    }
    if constexpr (Pdl) { ninfer::pdl::trigger_dependents(); }
}

// ============================================================================
// Graph-Capturable Device-Driven Variable-Length All-to-All (MoE EP Dispatch/Combine)
// ============================================================================
__device__ __forceinline__ StreamPlan plan_varlen_dev(std::size_t bytes, unsigned max_lanes,
                                                      unsigned capacity) {
    if (bytes == 0U) { return {1U, 0U, 1U}; }
    const unsigned limit = bytes <= 8192U         ? 1U
                         : bytes <= 65536U        ? min(max_lanes, 2U)
                         : bytes <= (256U << 10)  ? min(max_lanes, 4U)
                         : bytes <= (2U << 20)    ? min(max_lanes, 8U)
                                                  : max_lanes;
    const unsigned lanes = static_cast<unsigned>(
        min(static_cast<std::size_t>(limit), (bytes + 8191U) / 8192U));
    const unsigned cap   = min(capacity, kPeerTileBytes);
    const std::size_t r  = (bytes + lanes - 1U) / lanes;
    const unsigned tb    = static_cast<unsigned>(min(std::size_t(cap), ((r + 15U) / 16U) * 16U));
    const unsigned tiles = static_cast<unsigned>((bytes + tb - 1U) / tb);
    return {lanes, tb, tiles};
}

__device__ __forceinline__ bool wait_varlen_epoch(DeviceState& st, std::uint64_t target,
                                                  const Control& ctrl) {
    auto flag      = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>(st.varlen_rx_epoch);
    unsigned spins = 0;
    while (flag.load(cuda::memory_order_relaxed) < target) {
        if ((spins++ & 63U) == 0U && is_aborted(ctrl)) { return false; }
        __nanosleep(16);
    }
    (void)flag.load(cuda::memory_order_acquire);
    return !is_aborted(ctrl);
}

__global__ void transfer_varlen_kernel(VarlenOperation op) {
    const unsigned max_lanes = op.view.lanes;
    const bool is_tx         = blockIdx.x < max_lanes;
    const unsigned lane      = is_tx ? blockIdx.x : (blockIdx.x - max_lanes);
    const unsigned remote    = 1U - op.rank;

    __shared__ bool ok_shared;
    __shared__ std::uint64_t total_s;
    __shared__ std::uint64_t offset_s;
    __shared__ std::uint64_t epoch_s;

    if (threadIdx.x == 0U) {
        epoch_s = op.view.state->epoch + 1ULL;
    }
    __syncthreads();
    const std::uint64_t epoch = epoch_s;

    if (is_tx) {
        if (threadIdx.x == 0U) {
            total_s  = op.send_bytes_dev != nullptr ? op.send_bytes_dev[remote] : 0ULL;
            offset_s = op.send_offset_dev != nullptr ? op.send_offset_dev[remote] : 0ULL;
        }
        __syncthreads();
        const std::size_t tx_total = total_s;
        const auto plan            = plan_varlen_dev(tx_total, max_lanes, op.view.capacity);
        const std::byte* src_base  = op.send_base + offset_s;
        std::uint64_t tx_seq       = op.view.state->send[lane];

        const unsigned tx_steps =
            (lane < plan.lanes && lane < plan.tiles)
                ? (1U + (plan.tiles - 1U - lane) / plan.lanes)
                : 0U;
        for (unsigned step = 0; step < tx_steps; ++step) {
            const std::size_t tx_off =
                std::size_t(step * plan.lanes + lane) * std::size_t(plan.tile_bytes);
            const std::size_t tx_len =
                tx_total == 0U ? 0U
                               : ((tx_total - tx_off) < plan.tile_bytes ? (tx_total - tx_off)
                                                                        : plan.tile_bytes);
            ++tx_seq;
            const unsigned tx_slot = static_cast<unsigned>(tx_seq % op.view.slots);
            if (threadIdx.x == 0U) {
                bool ok = !is_aborted(*op.view.control);
                if (ok && tx_seq > op.view.slots) {
                    ok = wait_ge(op.view.control->tx_reusable[lane], tx_seq - op.view.slots,
                                 *op.view.control);
                }
                ok_shared = ok;
            }
            __syncthreads();
            if (!ok_shared) { return; }

            auto* pkt_base = op.view.send + std::size_t(tx_slot) * op.view.slot_stride +
                             std::size_t(lane) * op.view.packet_stride;
            if (tx_len > 0U) { copy_block_bytes(pkt_base + kHeaderBytes, src_base + tx_off, tx_len); }
            if (threadIdx.x == 0U) {
                auto* hdr        = reinterpret_cast<Packet*>(pkt_base);
                hdr->sequence    = tx_seq;
                hdr->total_bytes = tx_total;
                hdr->offset      = tx_off;
                hdr->bytes       = static_cast<std::uint32_t>(tx_len);
                hdr->operation   = kVarlenPeerOperation;
                hdr->dtype       = 0U;
                hdr->reduction   = 0U;
                hdr->root        = 0U;
                hdr->pad         = 0U;
            }
            __syncthreads();
            if (threadIdx.x == 0U) { release_sys(op.view.control->ready[tx_slot][lane], tx_seq); }
        }
        if (threadIdx.x == 0U && tx_steps > 0U) { op.view.state->send[lane] = tx_seq; }
    } else {
        if (threadIdx.x == 0U) {
            offset_s = op.recv_offset_dev != nullptr ? op.recv_offset_dev[remote] : 0ULL;
        }
        __syncthreads();
        std::byte* dst_base  = op.recv_base + offset_s;
        std::uint64_t rx_seq = op.view.state->receive[lane];

        if (lane == 0U) {
            // Lane 0 receives tile 0 first to discover rx_total_bytes and broadcast to sibling RX blocks.
            ++rx_seq;
            const unsigned rx_slot0 = static_cast<unsigned>(rx_seq % op.view.slots);
            const auto* pkt0        = reinterpret_cast<const Packet*>(
                op.view.receive + std::size_t(rx_slot0) * op.view.slot_stride);
            if (threadIdx.x == 0U) {
                bool ok = wait_ge(op.view.control->received[rx_slot0][0], rx_seq, *op.view.control);
                if (ok) {
                    const std::uint64_t rx_tot = pkt0->total_bytes;
                    total_s                    = rx_tot;
                    if (op.recv_bytes_dev != nullptr) { op.recv_bytes_dev[remote] = rx_tot; }
                    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>(
                        op.view.state->varlen_rx_bytes)
                        .store(rx_tot, cuda::memory_order_relaxed);
                    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>(
                        op.view.state->varlen_rx_epoch)
                        .store(epoch, cuda::memory_order_release);
                }
                ok_shared = ok;
            }
            __syncthreads();
            if (!ok_shared) { return; }

            const std::size_t rx_total = total_s;
            const auto plan            = plan_varlen_dev(rx_total, max_lanes, op.view.capacity);
            const std::size_t rx_len0  = rx_total == 0U
                                             ? 0U
                                             : (rx_total < plan.tile_bytes ? rx_total : plan.tile_bytes);
            if (rx_len0 > 0U) {
                copy_block_bytes(dst_base, reinterpret_cast<const std::byte*>(pkt0) + kHeaderBytes,
                                 rx_len0);
            }
            __syncthreads();
            if (threadIdx.x == 0U) { release_sys(op.view.control->rx_consumed[0], rx_seq); }

            const unsigned rx_steps = 1U + (plan.tiles - 1U) / plan.lanes;
            for (unsigned step = 1U; step < rx_steps; ++step) {
                const std::size_t rx_off =
                    std::size_t(step * plan.lanes) * std::size_t(plan.tile_bytes);
                const std::size_t rx_len = (rx_total - rx_off) < plan.tile_bytes
                                               ? (rx_total - rx_off)
                                               : plan.tile_bytes;
                ++rx_seq;
                const unsigned rx_slot = static_cast<unsigned>(rx_seq % op.view.slots);
                if (threadIdx.x == 0U) {
                    ok_shared = wait_ge(op.view.control->received[rx_slot][0], rx_seq,
                                        *op.view.control);
                }
                __syncthreads();
                if (!ok_shared) { return; }
                const auto* pkt = op.view.receive + std::size_t(rx_slot) * op.view.slot_stride;
                copy_block_bytes(dst_base + rx_off, pkt + kHeaderBytes, rx_len);
                __syncthreads();
                if (threadIdx.x == 0U) { release_sys(op.view.control->rx_consumed[0], rx_seq); }
            }
            if (threadIdx.x == 0U) { op.view.state->receive[0] = rx_seq; }
        } else {
            if (threadIdx.x == 0U) {
                ok_shared = wait_varlen_epoch(*op.view.state, epoch, *op.view.control);
                total_s   = ok_shared
                                ? cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>(
                                      op.view.state->varlen_rx_bytes)
                                      .load(cuda::memory_order_relaxed)
                                : 0ULL;
            }
            __syncthreads();
            if (!ok_shared) { return; }

            const std::size_t rx_total = total_s;
            const auto plan            = plan_varlen_dev(rx_total, max_lanes, op.view.capacity);
            const unsigned rx_steps =
                (lane < plan.lanes && lane < plan.tiles)
                    ? (1U + (plan.tiles - 1U - lane) / plan.lanes)
                    : 0U;
            for (unsigned step = 0; step < rx_steps; ++step) {
                const std::size_t rx_off =
                    std::size_t(step * plan.lanes + lane) * std::size_t(plan.tile_bytes);
                const std::size_t rx_len = (rx_total - rx_off) < plan.tile_bytes
                                               ? (rx_total - rx_off)
                                               : plan.tile_bytes;
                ++rx_seq;
                const unsigned rx_slot = static_cast<unsigned>(rx_seq % op.view.slots);
                if (threadIdx.x == 0U) {
                    ok_shared = wait_ge(op.view.control->received[rx_slot][lane], rx_seq,
                                        *op.view.control);
                }
                __syncthreads();
                if (!ok_shared) { return; }
                const auto* pkt = op.view.receive + std::size_t(rx_slot) * op.view.slot_stride +
                                  std::size_t(lane) * op.view.packet_stride;
                copy_block_bytes(dst_base + rx_off, pkt + kHeaderBytes, rx_len);
                __syncthreads();
                if (threadIdx.x == 0U) { release_sys(op.view.control->rx_consumed[lane], rx_seq); }
            }
            if (threadIdx.x == 0U && rx_steps > 0U) { op.view.state->receive[lane] = rx_seq; }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0U) {
        if (atomicAdd(&op.view.state->completed, 1U) == gridDim.x - 1U) {
            op.view.state->completed = 0U;
            op.view.state->epoch     = epoch;
        }
    }
}

template <class T, bool Reduce>
void dispatch_small_typed(const Operation& op, cudaStream_t stream) {
    const unsigned grid_x =
        std::max<unsigned>(1U, std::max(op.tx.lanes, op.rx.lanes));
    const unsigned threads =
        std::max(op.send_bytes, op.receive_bytes) >= 4096U ? 512U : 256U;
    if (op.pdl_dependent) {
        const ninfer::pdl::LaunchConfig cfg{dim3(grid_x), dim3(threads), 0, stream};
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, small_transfer_kernel<T, Reduce, true>, op));
    } else {
        small_transfer_kernel<T, Reduce, false><<<grid_x, threads, 0, stream>>>(op);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class T, bool Reduce>
void dispatch_bulk_typed(const Operation& op, cudaStream_t stream) {
    const bool split_peer = false;
    const unsigned blocks =
        split_peer ? (op.tx.lanes + op.rx.lanes) : std::max(op.tx.lanes, op.rx.lanes);
    // Each lane CTA owns an independent TX/RX ring without inter-CTA sync; regular launch
    // avoids cooperative launch overhead and GB10 cooperative-in-Graph restrictions.
    bulk_transfer_kernel<T, Reduce><<<dim3(blocks), dim3(512U), 0, stream>>>(op);
    CUDA_CHECK(cudaGetLastError());
}

template <class Fn>
void dispatch_dtype(const Operation& op, bool reduces, Fn&& fn) {
    if (!reduces) {
        fn.template operator()<std::uint8_t, false>();
        return;
    }
    switch (static_cast<DType>(op.dtype)) {
    case DType::BF16: fn.template operator()<__nv_bfloat16, true>(); return;
    case DType::FP16: fn.template operator()<__half, true>(); return;
    case DType::FP32: fn.template operator()<float, true>(); return;
    case DType::I8:   fn.template operator()<std::int8_t, true>(); return;
    case DType::U8:   fn.template operator()<std::uint8_t, true>(); return;
    case DType::I32:  fn.template operator()<std::int32_t, true>(); return;
    case DType::U32:  fn.template operator()<std::uint32_t, true>(); return;
    case DType::I64:  fn.template operator()<std::int64_t, true>(); return;
    case DType::U64:  fn.template operator()<std::uint64_t, true>(); return;
    default: throw std::invalid_argument("roce_verbs: unsupported collective DType");
    }
}

} // namespace

void launch_small(const Operation& op, const ExecutionView& exec) {
    const bool reduces = op.kind == static_cast<unsigned>(Collective::AllReduce) ||
                         op.kind == static_cast<unsigned>(Collective::ReduceScatter);
    dispatch_dtype(op, reduces, [&]<class T, bool R>() {
        dispatch_small_typed<T, R>(op, cuda_stream_of(exec));
    });
}

void launch_bulk(const Operation& op, const ExecutionView& exec) {
    const bool reduces = op.kind == static_cast<unsigned>(Collective::AllReduce) ||
                         op.kind == static_cast<unsigned>(Collective::ReduceScatter);
    dispatch_dtype(op, reduces, [&]<class T, bool R>() {
        dispatch_bulk_typed<T, R>(op, cuda_stream_of(exec));
    });
}

void launch_direct(const DirectOperation& op, const ExecutionView& exec) {
    const bool has_local_copy = (op.local_dst != nullptr && op.local_copy_bytes > 0U);
    bool can_flush            = false;
    if (!has_local_copy && device_supports_stream_mem_ops(exec.device_id(), can_flush)) {
        cudaStream_t stream = cuda_stream_of(exec);
        if (op.pdl_dependent) {
            const ninfer::pdl::LaunchConfig cfg{dim3(1U), dim3(1U), 0, stream};
            CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, direct_post_kernel<true>, op));
        } else {
            direct_post_kernel<false><<<1U, 1U, 0, stream>>>(op);
            CUDA_CHECK(cudaGetLastError());
        }
        const unsigned wait_flags =
            static_cast<unsigned>(CU_STREAM_WAIT_VALUE_EQ) |
            (can_flush ? static_cast<unsigned>(CU_STREAM_WAIT_VALUE_FLUSH) : 0U);
        const CUresult cu_rc = cuStreamWaitValue32(
            reinterpret_cast<CUstream>(stream),
            reinterpret_cast<CUdeviceptr>(&op.control->direct_done_flag.value), 1U, wait_flags);
        if (cu_rc != CUDA_SUCCESS) {
            const char* err_str = nullptr;
            (void)cuGetErrorString(cu_rc, &err_str);
            throw std::runtime_error(std::string("roce_verbs: cuStreamWaitValue32 failed: ") +
                                     (err_str ? err_str : "unknown error"));
        }
        return;
    }

    const unsigned grid_x  = has_local_copy ? 16U : 1U;
    const unsigned threads = grid_x > 1U ? 512U : 256U;
    if (op.pdl_dependent) {
        const ninfer::pdl::LaunchConfig cfg{dim3(grid_x), dim3(threads), 0, cuda_stream_of(exec)};
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, direct_transfer_kernel<true>, op));
    } else {
        direct_transfer_kernel<false><<<grid_x, threads, 0, cuda_stream_of(exec)>>>(op);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_varlen(const VarlenOperation& op, const ExecutionView& exec) {
    auto* fn            = transfer_varlen_kernel;
    void* args[]        = {const_cast<VarlenOperation*>(&op)};
    const unsigned grid = 2U * op.view.lanes;
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(fn), dim3(grid), dim3(512U),
                                           args, 0, cuda_stream_of(exec)));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::comm::roce
