#pragma once

#include "quant_common.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {
using Moments         = NinferQuantMoments;
using Diag            = NinferQuantDiagBuffers;
constexpr int threads = 256;
constexpr int warps   = threads / 32;

struct Params {
    const void* input;
    int dtype;
    int64_t n, k;
    void* codes;
    void* scales;
    int flags;
    const float* src     = nullptr;
    const float* weights = nullptr;
    float lp = 0, alpha = 0;
    int grid = 0, refine = -1;
    int mode = 0, block_rows = 0, count = 0;
    int* invalid     = nullptr;
    Moments* moments = nullptr;
    float* eta       = nullptr;
    float* chop      = nullptr;
    float threshold  = -1;
};

template <typename T, bool maximum = false, int width = 32>
__device__ __forceinline__ T warp(T x) {
#pragma unroll
    for (int i = width / 2; i; i >>= 1) {
        constexpr unsigned bits = 0xffffffffu >> (32 - width);
        const unsigned mask     = bits << (threadIdx.x & (32 - width));
        T y                     = __shfl_xor_sync(mask, x, i, width);
        x                       = maximum ? (x > y ? x : y) : x + y;
    }
    return x;
}

template <bool block, bool maximum = false, int width = 32, class T>
__device__ __forceinline__ T reduce(T x) {
    x = warp<T, maximum, width>(x);
    if constexpr (block) {
        __shared__ T tmp[warps];
        if (!(threadIdx.x % 32)) tmp[threadIdx.x / 32] = x;
        __syncthreads();
        x = tmp[threadIdx.x % warps];
        __syncthreads(); // Every reader must finish before the next reduction reuses tmp.
#pragma unroll
        for (int i = warps / 2; i; i >>= 1) {
            T y = __shfl_xor_sync(0xffffffff, x, i);
            x   = maximum ? (x > y ? x : y) : x + y;
        }
    }
    return x;
}

__device__ float load(const void* ptr, int dtype, int64_t i) {
    return dtype ? __uint_as_float(uint32_t(static_cast<const uint16_t*>(ptr)[i]) << 16)
                 : static_cast<const float*>(ptr)[i];
}

__device__ float eta(double sum, double sq, float peak, int64_t size) {
    if (size < 2) return 0;
    const double var = (sq - sum * sum / size) / size;
    return var > 0 ? float(peak / sqrt(var * 2 * log(double(size)))) : 0;
}

struct Stats {
    Moments m{};
    double sum         = 0;
    int64_t peak_index = INT64_MAX;
    float chop         = 0;

    __device__ void add(float x, double y, int64_t j, float peak, float threshold) {
        double a = x, b = y, d = a - b, relative = a ? fabs(d / a) : 0;
        sum += a;
        m.signal += a * a;
        m.noise += d * d;
        m.reconstructed += b * b;
        m.dot += a * b;
        m.max_relative = fmax(m.max_relative, relative);
        if (threshold >= 0 && fabsf(x) >= threshold) {
            m.top01_ref_sq += a * a;
            m.top01_err_sq += d * d;
        }
        if (fabsf(x) == peak && j < peak_index) {
            peak_index = j;
            chop       = relative;
        }
    }

    template <bool block, int width = 32>
    __device__ void store(const Params& a, int64_t idx, int64_t size, float peak) {
        const bool writer   = block ? !threadIdx.x : !(threadIdx.x % width);
        const int64_t first = -reduce<block, true, width>(-peak_index);
        if (a.chop && peak_index == first) a.chop[idx] = chop;
        double sq = reduce<block, false, width>(m.signal);
        if (a.eta) {
            double total = reduce<block, false, width>(sum);
            if (writer) a.eta[idx] = eta(total, sq, peak, size);
        }
        if (a.moments) {
            Moments result{sq,
                           reduce<block, false, width>(m.noise),
                           reduce<block, false, width>(m.reconstructed),
                           reduce<block, false, width>(m.dot),
                           reduce<block, true, width>(m.max_relative),
                           reduce<block, false, width>(m.top01_ref_sq),
                           reduce<block, false, width>(m.top01_err_sq)};
            if (writer) a.moments[idx] = result;
        }
    }
};

__global__ void finish(const Moments* units, int64_t count, Moments* out) {
    Moments m{};
    for (int64_t i = threadIdx.x; i < count; i += threads) {
        const Moments x = units[i];
        m.signal += x.signal;
        m.noise += x.noise;
        m.reconstructed += x.reconstructed;
        m.dot += x.dot;
        m.max_relative = fmax(m.max_relative, x.max_relative);
        m.top01_ref_sq += x.top01_ref_sq;
        m.top01_err_sq += x.top01_err_sq;
    }
    Moments total{reduce<true>(m.signal),
                  reduce<true>(m.noise),
                  reduce<true>(m.reconstructed),
                  reduce<true>(m.dot),
                  reduce<true, true>(m.max_relative),
                  reduce<true>(m.top01_ref_sq),
                  reduce<true>(m.top01_err_sq)};
    if (!threadIdx.x) *out = total;
}

// Calls synchronize before returning, so each host thread can reuse one
// mapped error flag across calls and streams. Only invalid inputs write it.
struct ErrorFlag {
    int* host = nullptr;

    ~ErrorFlag() {
        if (host) cudaFreeHost(host);
    }

    bool reset(int** device) {
        if (!host && cudaHostAlloc(&host, sizeof(int),
                                   cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
            return false;
        *host = 0;
        return cudaHostGetDevicePointer(device, host, 0) == cudaSuccess;
    }
};

struct Scratch {
    cudaStream_t stream;
    void* ptr = nullptr;

    ~Scratch() {
        if (ptr) cudaFreeAsync(ptr, stream);
    }
};

template <class Launch>
int run(Params a, int64_t count, Diag* diag, void* handle, Launch launch) {
    if (!a.input || !a.codes || !a.scales || a.n <= 0 || a.k <= 0 || unsigned(a.dtype) > 1)
        return NINFER_QUANT_ERR_INVALID_ARG;
    auto stream = static_cast<cudaStream_t>(handle);
    Scratch scratch{stream};
    const bool moments = diag && diag->moments_out;
    static thread_local ErrorFlag invalid;
    if (!invalid.reset(&a.invalid)) return NINFER_QUANT_ERR_RUNTIME;
    if (moments &&
        cudaMallocAsync(&scratch.ptr, (count + 1) * sizeof(Moments), stream) != cudaSuccess)
        return NINFER_QUANT_ERR_RUNTIME;
    if (diag) {
        a.eta       = diag->unit_eta_out;
        a.chop      = diag->unit_peak_chop_out;
        a.threshold = diag->top01_threshold;
        if (moments) a.moments = static_cast<Moments*>(scratch.ptr);
    }

    if (!launch(a, stream)) return NINFER_QUANT_ERR_RUNTIME;
    if (cudaGetLastError() != cudaSuccess) return NINFER_QUANT_ERR_RUNTIME;
    if (moments) {
        finish<<<1, threads, 0, stream>>>(a.moments, count, a.moments + count);
        if (cudaMemcpyAsync(diag->moments_out, a.moments + count, sizeof(Moments),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return NINFER_QUANT_ERR_RUNTIME;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return NINFER_QUANT_ERR_RUNTIME;
    if (*invalid.host == 2) return NINFER_QUANT_ERR_INVALID_ARG;
    return *invalid.host ? NINFER_QUANT_ERR_NONFINITE : NINFER_QUANT_OK;
}
} // namespace
