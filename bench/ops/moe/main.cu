#include "ninfer/eplb/types.h"
#include "../common/bench_harness.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "ninfer/ops/weight_preparer.h"
#include "common/moe/operands.h"
#include "common/target_hardware.h"
#include "common/quant/csf32.h"
#include "common/testing/moe/weight_factory.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::bench;

namespace {

// ---------------------------------------------------------------------------
// Hardware physical Roofline anchors (auto-detected from GPU properties)
// ---------------------------------------------------------------------------
struct MoeHwRoofline {
    std::string name;
    int sm_count         = 0;
    double peak_bw_gbps  = 1000.0; // physical DRAM/HBM peak
    double meas_bw_gbps  = 0.0;    // measured device copy peak
    double live_read_gbs = 0.0;    // live calibrated sustained read peak
    double peak_bf16_tf  = 200.0;
    double peak_fp8_tf   = 400.0;
    double peak_fp4_tf   = 400.0;
    double peak_int8_tf  = 400.0;
};

__global__ void bw_probe_kernel(const uint4* __restrict__ src, std::uint32_t* __restrict__ dst,
                                std::size_t count_vec4) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count_vec4; i += stride) {
        const uint4 v      = src[i];
        dst[i * 4 + 0]     = v.x;
        dst[i * 4 + 1]     = v.y;
        dst[i * 4 + 2]     = v.z;
        dst[i * 4 + 3]     = v.w;
    }
}

MoeHwRoofline detect_moe_roofline(const DeviceContext& dev) {
    const auto& prof = common::target_chip_profile(dev.device_id());
    MoeHwRoofline hw{};
    hw.name         = prof.name;
    hw.sm_count     = prof.sm_count;
    hw.peak_bw_gbps = prof.dram_spec_gbps > 0.0 ? prof.dram_spec_gbps : prof.hbm_bw_gbps;
    hw.peak_bf16_tf = prof.bf16_tflops;
    hw.peak_fp8_tf  = prof.fp8_tflops;
    hw.peak_fp4_tf  = prof.fp4_tflops > 0.0 ? prof.fp4_tflops : prof.fp8_tflops;
    hw.peak_int8_tf = prof.int8_tflops > 0.0 ? prof.int8_tflops : prof.fp8_tflops;

    constexpr std::size_t kBytes = 256ULL << 20;
    DeviceBuffer a(dev.device_id(), kBytes), b(dev.device_id(), kBytes);
    CUDA_CHECK(cudaMemset(a.data(), 0x5A, kBytes));
    CUDA_CHECK(cudaMemset(b.data(), 0x00, kBytes));
    const auto stream      = ninfer::cuda_stream_of(dev.compute_view());
    const std::size_t vecs = kBytes / sizeof(uint4);
    for (int i = 0; i < 3; ++i) {
        bw_probe_kernel<<<1024, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(a.data()),
            reinterpret_cast<std::uint32_t*>(b.data()), vecs);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t s = nullptr, e = nullptr;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s, stream));
    constexpr int kReps = 10;
    for (int i = 0; i < kReps; ++i) {
        bw_probe_kernel<<<1024, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(a.data()),
            reinterpret_cast<std::uint32_t*>(b.data()), vecs);
    }
    CUDA_CHECK(cudaEventRecord(e, stream));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    hw.meas_bw_gbps = (2.0 * static_cast<double>(kBytes) * kReps) / (static_cast<double>(ms) * 1e6);
    return hw;
}

double peak_tflops_for(const MoeHwRoofline& hw, QType qt) {
    if (qt == QType::NVFP4 || qt == QType::NVFP4_MUL) { return hw.peak_fp4_tf; }
    if (qt == QType::INT4_ROW_FP32 || qt == QType::EXL3_MUL1_B2 ||
        qt == QType::EXL3_MUL1_B3 || qt == QType::EXL3_MUL1_B4) {
        return hw.peak_int8_tf;
    }
    if (qt == QType::FP8_E4M3FN_BLOCK128X128_BF16 || qt == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
        qt == QType::FP8_E4M3FN_BLOCK64X64_BF16 || qt == QType::FP8_E4M3FN_ROW_BF16 ||
        qt == QType::MXFP8 || qt == QType::FP4_E2M1_G256_FP32) {
        return hw.peak_fp8_tf;
    }
    return hw.peak_bf16_tf;
}

// ---------------------------------------------------------------------------
// Fast GPU fixture initializers (non-degenerate, non-compressible)
// ---------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t hash32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352DU;
    x ^= x >> 15;
    x *= 0x846CA68BU;
    x ^= x >> 16;
    return x;
}

__global__ void fill_random_u32_kernel(std::uint32_t* dst, std::size_t n, std::uint32_t seed) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t s = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t k = i; k < n; k += s) {
        dst[k] = hash32(static_cast<std::uint32_t>(k) ^ seed);
    }
}

__global__ void fill_bf16_kernel(__nv_bfloat16* dst, std::size_t n, std::uint32_t seed, float amp) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t s = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t k = i; k < n; k += s) {
        const std::uint32_t h = hash32(static_cast<std::uint32_t>(k) ^ seed);
        const float u         = (static_cast<float>(h & 0xFFFFU) / 32768.0F - 1.0F) * amp;
        dst[k]                = __float2bfloat16(u);
    }
}

__global__ void fill_fp8_scales_kernel(std::uint8_t* dst, std::size_t n, std::uint32_t seed,
                                       std::uint8_t base, std::uint8_t span) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t s = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t k = i; k < n; k += s) {
        const std::uint32_t h = hash32(static_cast<std::uint32_t>(k) ^ seed);
        dst[k]                = static_cast<std::uint8_t>(base + (h % span));
    }
}

__global__ void fill_fp16_scales_kernel(std::uint16_t* dst, std::size_t n, std::uint32_t seed) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t s = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t k = i; k < n; k += s) {
        const std::uint32_t h = hash32(static_cast<std::uint32_t>(k) ^ seed);
        dst[k]                = static_cast<std::uint16_t>(0x2C00U | (h & 0x07FFU));
    }
}

__global__ void fill_f32_scales_kernel(float* dst, std::size_t n, std::uint32_t seed, float lo,
                                       float hi) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t s = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t k = i; k < n; k += s) {
        const std::uint32_t h = hash32(static_cast<std::uint32_t>(k) ^ seed);
        dst[k]                = lo + (hi - lo) * (static_cast<float>(h & 0xFFFFU) / 65535.0F);
    }
}

__global__ void fill_fp8_codes_kernel(std::uint8_t* dst, std::size_t n, std::uint32_t seed) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t s = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t k = i; k < n; k += s) {
        const std::uint32_t h = hash32(static_cast<std::uint32_t>(k) ^ seed);
        std::uint8_t b        = static_cast<std::uint8_t>(h & 0xFFU);
        if ((b & 0x7FU) == 0x7FU) { b &= 0xFEU; }
        dst[k] = b;
    }
}

struct GpuBenchBank {
    DeviceBuffer storage;
    WeightParent parent{};
    WeightBankLayout layout{};
    WeightBankView view{};
    std::vector<float> host_matrix_scales;
    std::uint64_t bytes_per_expert = 0;

    GpuBenchBank(const DeviceContext& dev, QType qtype, QuantLayout qlayout, std::uint64_t E,
                 std::uint64_t rows, std::uint64_t cols, std::uint32_t seed,
                 bool typical_csf = false) {
        const int dev_id = dev.device_id();
        std::vector<std::uint64_t> shape;
        if (qlayout == QuantLayout::RowSplit || qlayout == QuantLayout::RowScale ||
            qlayout == QuantLayout::BlockScaleM128K128 || qlayout == QuantLayout::BlockScaleM64K64 ||
            qlayout == QuantLayout::RowGroupScale ||
            (qlayout == QuantLayout::BlockScaleK16M128x4 && E == 1) ||
            (qlayout == QuantLayout::Contiguous && E == 1)) {
            shape = {E * rows, cols};
        } else {
            shape = {E, rows, cols};
        }

        WeightLayoutParameters params{};
        std::vector<std::uint8_t> csf_bases;
        std::vector<std::uint8_t> csf_nibbles;
        std::vector<std::uint16_t> csf_offsets;
        std::vector<std::uint32_t> csf_page_bases;
        std::vector<std::uint16_t> csf_exceptions;

        if (qlayout == QuantLayout::Csf32) {
            // Encode 1 expert with exact csf32_encode_bank_scales and replicate across E experts
            const std::uint64_t scols = cols / 16;
            std::vector<std::uint8_t> one_scales(rows * scols);
            std::uint64_t rng = seed ^ 0x9E3779B97F4A7C15ULL;
            auto next64       = [&]() {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return rng * 0x2545F4914F6CDD1DULL;
            };
            for (std::uint64_t r = 0; r < rows; ++r) {
                for (std::uint64_t g = 0; g < scols; ++g) {
                    const std::uint64_t rv = next64();
                    const std::uint8_t b   = static_cast<std::uint8_t>(48 + (r % 12));
                    // Anchor the encoder's row quantile at b. Otherwise an apparently sparse
                    // high tail also produces low exceptions and distorts the Csf32 workload.
                    // The native benchmark targets 0.2832% exceptions.
                    const bool exception = typical_csf ? rv % 353 == 0 : (rv & 63U) == 0;
                    const auto offset = typical_csf ? (g % 4 ? rv % 16 : 0) : rv % 10;
                    one_scales[r * scols + g] =
                        static_cast<std::uint8_t>(b + (exception ? 22 : offset));
                }
            }
            const auto enc1 = csf32_encode_bank_scales(1, rows, cols, one_scales.data());
            csf_bases.resize(E * enc1.bases.size());
            csf_nibbles.resize(E * enc1.nibbles.size());
            csf_offsets.resize(E * enc1.offsets.size());
            csf_page_bases.resize(E * enc1.page_bases.size());
            csf_exceptions.resize(E * enc1.exceptions.size());
            for (std::uint64_t e = 0; e < E; ++e) {
                std::memcpy(csf_bases.data() + e * enc1.bases.size(), enc1.bases.data(), enc1.bases.size());
                std::memcpy(csf_nibbles.data() + e * enc1.nibbles.size(), enc1.nibbles.data(), enc1.nibbles.size());
                std::memcpy(csf_offsets.data() + e * enc1.offsets.size(), enc1.offsets.data(),
                            enc1.offsets.size() * sizeof(std::uint16_t));
                const std::uint32_t exc_byte_off =
                    static_cast<std::uint32_t>(e * enc1.exceptions.size() * sizeof(std::uint16_t));
                for (std::size_t p = 0; p < enc1.page_bases.size(); ++p) {
                    csf_page_bases[e * enc1.page_bases.size() + p] = enc1.page_bases[p] + exc_byte_off;
                }
                if (!enc1.exceptions.empty()) {
                    std::memcpy(csf_exceptions.data() + e * enc1.exceptions.size(),
                                enc1.exceptions.data(),
                                enc1.exceptions.size() * sizeof(std::uint16_t));
                }
            }
            params.exception_count = csf_exceptions.size();
        }

        parent.geometry = weight_geometry(qtype, qlayout, shape, params);
        const auto& g   = parent.geometry;
        const WeightUsage usage =
            (E == 1U) ? WeightUsage::LinearMatrix : WeightUsage::ExpertBank;
        auto preparer = ninfer::ops::make_weight_preparer();
        const ninfer::artifact::WeightPrepRequest prep_req{g, usage, 0U};
        ninfer::artifact::WeightPrepPlan prep{};
        if (preparer) { prep = preparer->plan_device_weight(prep_req); }
        const std::size_t alloc_bytes =
            std::max<std::size_t>(static_cast<std::size_t>(g.bytes),
                                  static_cast<std::size_t>(prep.total_bytes));
        storage = DeviceBuffer(dev_id, alloc_bytes);

        std::byte* base_ptr = storage.data();
        if (qtype == QType::BF16) {
            fill_bf16_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(base_ptr), g.elements,
                                            seed, 0.05F);
        } else if (qlayout == QuantLayout::Csf32) {
            const std::size_t code_bytes = static_cast<std::size_t>(E * rows * (cols / 2));
            fill_random_u32_kernel<<<1024, 256>>>(reinterpret_cast<std::uint32_t*>(base_ptr),
                                                  code_bytes / 4, seed);
            host_matrix_scales.resize(E);
            for (std::uint64_t e = 0; e < E; ++e) {
                host_matrix_scales[e] = 0.05F + 0.005F * static_cast<float>(e % 8);
            }
            CUDA_CHECK(cudaMemcpy(base_ptr + g.matrix_scale_offset, host_matrix_scales.data(),
                                  E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(base_ptr + g.csf.bases_offset, csf_bases.data(), csf_bases.size(),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(base_ptr + g.csf.nibbles_offset, csf_nibbles.data(),
                                  csf_nibbles.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(base_ptr + g.csf.offsets_offset, csf_offsets.data(),
                                  csf_offsets.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(base_ptr + g.csf.page_bases_offset, csf_page_bases.data(),
                                  csf_page_bases.size() * sizeof(std::uint32_t),
                                  cudaMemcpyHostToDevice));
            if (!csf_exceptions.empty()) {
                CUDA_CHECK(cudaMemcpy(base_ptr + g.csf.exceptions_offset, csf_exceptions.data(),
                                      csf_exceptions.size() * sizeof(std::uint16_t),
                                      cudaMemcpyHostToDevice));
            }
        } else if (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) {
            const std::size_t code_bytes  = static_cast<std::size_t>(g.scale_offset);
            const std::size_t scale_bytes = static_cast<std::size_t>(E * rows * g.scale_row_bytes);
            fill_random_u32_kernel<<<1024, 256>>>(reinterpret_cast<std::uint32_t*>(base_ptr),
                                                  code_bytes / 4, seed);
            fill_fp8_scales_kernel<<<1024, 256>>>(
                reinterpret_cast<std::uint8_t*>(base_ptr + g.scale_offset), scale_bytes, seed + 1,
                48, 16);
            host_matrix_scales.resize(E);
            for (std::uint64_t e = 0; e < E; ++e) {
                host_matrix_scales[e] =
                    (qtype == QType::NVFP4) ? (8.0F + float(e % 4)) : (0.06F + 0.004F * float(e % 8));
            }
            if (g.matrix_scale_count > 0) {
                CUDA_CHECK(cudaMemcpy(base_ptr + g.matrix_scale_offset, host_matrix_scales.data(),
                                      E * sizeof(float), cudaMemcpyHostToDevice));
            }
        } else if (qtype == QType::MXFP8) {
            const std::size_t code_bytes  = static_cast<std::size_t>(g.scale_offset);
            const std::size_t scale_bytes = static_cast<std::size_t>(g.bytes - g.scale_offset);
            fill_fp8_codes_kernel<<<1024, 256>>>(reinterpret_cast<std::uint8_t*>(base_ptr),
                                                 code_bytes, seed);
            fill_fp8_scales_kernel<<<1024, 256>>>(
                reinterpret_cast<std::uint8_t*>(base_ptr + g.scale_offset), scale_bytes, seed + 1,
                122, 8);
        } else if (qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16 ||
                   qtype == QType::FP8_E4M3FN_BLOCK64X64_BF16 ||
                   qtype == QType::FP8_E4M3FN_ROW_BF16) {
            const std::size_t code_bytes  = static_cast<std::size_t>(g.scale_offset);
            const std::size_t scale_elems = static_cast<std::size_t>((g.bytes - g.scale_offset) / 2);
            fill_fp8_codes_kernel<<<1024, 256>>>(reinterpret_cast<std::uint8_t*>(base_ptr),
                                                 code_bytes, seed);
            fill_bf16_kernel<<<1024, 256>>>(
                reinterpret_cast<__nv_bfloat16*>(base_ptr + g.scale_offset), scale_elems, seed + 1,
                0.08F);
        } else if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
            const std::size_t code_bytes  = static_cast<std::size_t>(g.scale_offset);
            const std::size_t scale_elems = static_cast<std::size_t>((g.bytes - g.scale_offset) / 4);
            fill_fp8_codes_kernel<<<1024, 256>>>(reinterpret_cast<std::uint8_t*>(base_ptr),
                                                 code_bytes, seed);
            fill_f32_scales_kernel<<<1024, 256>>>(
                reinterpret_cast<float*>(base_ptr + g.scale_offset), scale_elems, seed + 1, 0.02F,
                0.08F);
        } else if (qtype == QType::FP4_E2M1_G256_FP32 || qtype == QType::INT4_ROW_FP32) {
            const std::size_t code_bytes  = static_cast<std::size_t>(g.code_bytes);
            const std::size_t scale_elems = static_cast<std::size_t>(g.scale_bytes / 4);
            fill_random_u32_kernel<<<1024, 256>>>(reinterpret_cast<std::uint32_t*>(base_ptr),
                                                  code_bytes / 4, seed);
            fill_f32_scales_kernel<<<1024, 256>>>(
                reinterpret_cast<float*>(base_ptr + g.scale_offset), scale_elems, seed + 1, 0.02F,
                0.08F);
        } else if (qtype == QType::EXL3_MUL1_B2 || qtype == QType::EXL3_MUL1_B3 ||
                   qtype == QType::EXL3_MUL1_B4) {
            const std::size_t code_bytes = static_cast<std::size_t>(g.code_bytes);
            const std::size_t hs_elems   = static_cast<std::size_t>((g.bytes - g.high_offset) / 2);
            fill_random_u32_kernel<<<1024, 256>>>(reinterpret_cast<std::uint32_t*>(base_ptr),
                                                  code_bytes / 4, seed);
            fill_fp16_scales_kernel<<<1024, 256>>>(
                reinterpret_cast<std::uint16_t*>(base_ptr + g.high_offset), hs_elems, seed + 1);
        } else {
            const std::size_t code_bytes  = static_cast<std::size_t>(g.scale_offset);
            const std::size_t scale_elems = static_cast<std::size_t>((g.bytes - g.scale_offset) / 2);
            fill_random_u32_kernel<<<1024, 256>>>(reinterpret_cast<std::uint32_t*>(base_ptr),
                                                  code_bytes / 4, seed);
            fill_fp16_scales_kernel<<<1024, 256>>>(
                reinterpret_cast<std::uint16_t*>(base_ptr + g.scale_offset), scale_elems, seed + 1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        parent.memory_kind = MemoryKind::Device;
        parent.device_id   = dev_id;
        parent.data        = storage.data();
        if (!host_matrix_scales.empty()) { parent.matrix_scales = host_matrix_scales; }
        if (preparer) {
            DeviceBuffer scratch;
            if (prep.scratch_bytes > 0U) {
                scratch = DeviceBuffer(dev_id, static_cast<std::size_t>(prep.scratch_bytes));
            }
            preparer->prepare_device_weight(
                parent, prep_req, storage.span(),
                prep.scratch_bytes > 0U ? scratch.span() : MemorySpan{}, dev.compute_view());
            parent.prepared = prep.meta;
            dev.synchronize();
        }
        if (E == 1 && qlayout == QuantLayout::RowScale) {
            single_only = true;
        } else {
            WeightBankRegion region{};
            region.row_begin  = 0;
            region.count      = static_cast<std::uint32_t>(E);
            region.rows       = rows;
            region.row_stride = rows;
            layout            = describe_weight_bank(parent.geometry, region);
            view              = bind_weight_bank(parent, layout);
        }
        bytes_per_expert = g.bytes / E;
    }

    bool single_only = false;

    Weight as_single_weight(std::uint32_t idx = 0) const {
        if (single_only) {
            WeightView wv{};
            wv.shape = parent.geometry.shape;
            wv.parts.push_back(WeightRegion{&parent, 0U, parent.geometry.elements});
            return native_weight(wv, 1.0F);
        }
        return matrix_weight(view, idx);
    }
};

// ---------------------------------------------------------------------------
// Route generator (matches v1 distributions: independent, same, skew)
// ---------------------------------------------------------------------------
struct RouteData {
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::int32_t unique_experts = 0;
};

RouteData make_routes(std::int32_t T, std::int32_t E, std::int32_t K, std::string_view dist,
                      std::int32_t local_pool = -1, bool balanced = false) {
    if (local_pool <= 0 || local_pool > E) { local_pool = E; }
    RouteData r{};
    r.ids.resize(static_cast<std::size_t>(T) * K);
    r.weights.resize(static_cast<std::size_t>(T) * K);
    std::uint64_t rng = 0x517CC1B727220A95ULL ^ (static_cast<std::uint64_t>(T) * 1315423911ULL);
    auto next_u       = [&]() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };
    std::set<std::int32_t> uniq;
    for (std::int32_t t = 0; t < T; ++t) {
        std::vector<std::int32_t> chosen;
        chosen.reserve(K);
        if (balanced && (dist == "uniform" || dist == "same" || dist == "skew")) {
            // Same workloads as spread/reuse/tail in the TP and native baselines.
            const int hot = dist == "same" ? K : (dist == "skew" ? K / 2 : 0);
            for (int j = 0; j < K; ++j) {
                const int ordinal = j < hot ? j : hot + (t * (K - hot) + j - hot) % (local_pool - hot);
                chosen.push_back((107 * ordinal + 19) % local_pool);
            }
        } else if (dist == "same") {
            for (std::int32_t k = 0; k < K; ++k) { chosen.push_back((k * 7) % local_pool); }
        } else if (dist == "skew") {
            const std::int32_t hot = std::min<std::int32_t>(16, local_pool);
            while (static_cast<std::int32_t>(chosen.size()) < K) {
                const bool use_hot   = (next_u() % 100) < 70;
                const std::int32_t e = static_cast<std::int32_t>(
                    next_u() % static_cast<std::uint64_t>(use_hot ? hot : local_pool));
                if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                    chosen.push_back(e);
                }
            }
        } else {
            while (static_cast<std::int32_t>(chosen.size()) < K) {
                const std::int32_t e =
                    static_cast<std::int32_t>(next_u() % static_cast<std::uint64_t>(local_pool));
                if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                    chosen.push_back(e);
                }
            }
        }
        float wsum = 0.0F;
        for (std::int32_t k = 0; k < K; ++k) {
            r.ids[t * K + k]     = chosen[k];
            r.weights[t * K + k] = 0.1F + 0.05F * static_cast<float>(K - k);
            wsum += r.weights[t * K + k];
            uniq.insert(chosen[k]);
        }
        for (std::int32_t k = 0; k < K; ++k) { r.weights[t * K + k] /= wsum; }
    }
    r.unique_experts = static_cast<std::int32_t>(uniq.size());
    return r;
}

RouteData load_routes_from_file(const std::string& path, std::int32_t T, std::int32_t E,
                                  std::int32_t K) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot open --route-ids file: " + path); }
    RouteData r{};
    r.ids.resize(static_cast<std::size_t>(T) * K);
    r.weights.resize(static_cast<std::size_t>(T) * K);
    std::set<std::int32_t> uniq;
    for (std::int32_t t = 0; t < T; ++t) {
        double wsum = 0.0;
        for (std::int32_t k = 0; k < K; ++k) {
            std::int32_t id = -1;
            if (!(in >> id) || id < 0 || id >= E) {
                throw std::runtime_error("invalid or missing expert ID in --route-ids at token " +
                                         std::to_string(t));
            }
            for (std::int32_t j = 0; j < k; ++j) {
                if (r.ids[static_cast<std::size_t>(t) * K + j] == id) {
                    throw std::runtime_error("duplicate expert ID in --route-ids at token " +
                                             std::to_string(t));
                }
            }
            r.ids[static_cast<std::size_t>(t) * K + k] = id;
            const double val = 0.75 - static_cast<double>(k) / 32.0;
            const double w   = std::exp(2.0 * val);
            r.weights[static_cast<std::size_t>(t) * K + k] = static_cast<float>(w);
            wsum += w;
            uniq.insert(id);
        }
        for (std::int32_t k = 0; k < K; ++k) {
            r.weights[static_cast<std::size_t>(t) * K + k] =
                static_cast<float>(r.weights[static_cast<std::size_t>(t) * K + k] / wsum);
        }
    }
    if (!(in >> std::ws).eof()) {
        throw std::runtime_error("extra route IDs after final token in --route-ids: " + path);
    }
    r.unique_experts = static_cast<std::int32_t>(uniq.size());
    return r;
}

void print_row(const MoeHwRoofline& hw, const HardwareRoofline& bench_hw, AuditSummary& audit,
               const char* suite, const char* case_name, const char* fmt, const char* shape,
               const char* dist, int T, int uniq_e, bool cold, const TimingStats& st,
               double semantic_bytes, double semantic_flops, QType qt,
               bool intra_call_reuse = true, double write_bytes = 0.0) {
    const double s          = st.median_us * 1e-6;
    const double eff_gbps   = (s > 0.0) ? (semantic_bytes / (s * 1e9)) : 0.0;
    const double bw_pct     = 100.0 * eff_gbps / hw.peak_bw_gbps;
    const double eff_tflops = (s > 0.0) ? (semantic_flops / (s * 1e12)) : 0.0;
    const double tf_pct     = 100.0 * eff_tflops / peak_tflops_for(hw, qt);
    const auto cache        = cold ? CacheProtocol::ColdPerCall : CacheProtocol::WarmUpperBound;
    const auto chk          = evaluate_roofline_check(
        bench_hw, st,
        WorkloadModel{semantic_bytes - write_bytes, write_bytes, semantic_flops,
                      peak_tflops_for(hw, qt), intra_call_reuse},
        cache);
    audit.record(chk);
    std::printf("%s,%s,%s,%s,%s,%d,%d,%s,%.2f,%.2f,%.2f,%.1f,%.1f%%,%.2f,%.1f%%,%.0f,%.0f%s\n", suite,
                case_name, fmt, shape, dist, T, uniq_e,
                cold ? "cold" : "warm[WARM_CACHE_ONLY]", st.median_us,
                st.min_us, st.p95_us, eff_gbps, bw_pct, eff_tflops, tf_pct, semantic_bytes, semantic_flops,
                chk.flag_over_live_bw ? ",CHECK:OVER_LIVE_BW" : "");
    std::fflush(stdout);
}

struct Options {
    std::string suite        = "all";
    std::string case_name    = "all";
    std::string format       = "all";
    std::string dist         = "independent";
    std::string route_ids    = "";
    std::string op           = "routed"; // routed | fused | both
    std::string epilogue     = "auto";   // auto | write | add
    std::string routed_dtype = "auto";   // auto | bf16 | fp32
    std::string cache        = "cold";   // cold | warm | both
    bool use_graph           = true;
    int graph_batch          = 1;
    int warmup               = 5;
    int repeat               = 30;
    std::size_t flush_mib    = 0;
    std::vector<int> tokens{1, 2, 4, 8, 16, 32, 64, 256, 512, 2048, 4096};
    std::vector<int> workers{1, 8, 16};
};

MeasureConfig make_moe_measure_cfg(const Options& opt, bool cold, int calls = -1) {
    return MeasureConfig{
        .cache            = cold ? CacheProtocol::ColdPerCall : CacheProtocol::WarmUpperBound,
        .timing           = opt.use_graph ? TimingMode::GraphBody : TimingMode::Eager,
        .warmup           = opt.warmup,
        .repeat           = opt.repeat,
        .calls_per_sample = calls > 0 ? calls : opt.graph_batch,
    };
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) { out.push_back(std::stoi(tok)); }
    }
    return out;
}

Options parse_args(int argc, char** argv) {
    Options o;
    bool explicit_tokens = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next           = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + a); }
            return argv[++i];
        };
        if (a == "--suite") { o.suite = next(); }
        else if (a == "--case") { o.case_name = next(); }
        else if (a == "--format") { o.format = next(); }
        else if (a == "--dist") { o.dist = next(); }
        else if (a == "--route-ids") { o.route_ids = next(); }
        else if (a == "--op") { o.op = next(); }
        else if (a == "--epilogue") { o.epilogue = next(); }
        else if (a == "--routed-dtype") { o.routed_dtype = next(); }
        else if (a == "--cache") { o.cache = next(); }
        else if (a == "--graph") { o.use_graph = std::stoi(next()) != 0; }
        else if (a == "--body-timing") { o.use_graph = true; } // GPU graphs use body timing.
        else if (a == "--graph-batch") { o.graph_batch = std::stoi(next()); }
        else if (a == "--flush-mib") { o.flush_mib = std::stoull(next()); }
        else if (a == "--warmup") { o.warmup = std::stoi(next()); }
        else if (a == "--repeat") { o.repeat = std::stoi(next()); }
        else if (a == "--tokens") {
            o.tokens = parse_csv_ints(next());
            explicit_tokens = true;
        }
        else if (a == "--workers") { o.workers = parse_csv_ints(next()); }
        else if (a == "--help" || a == "-h") {
            std::puts(
                "ninfer_bench_moe --suite all|routing|qwen4|qwen35|glm|glm5next|inkling|exl3|ep|cpu\n"
                "  --suite ep --case observe --tokens 1,64,512,4096\n"
                "  --suite exl3 --case main_etp2|main_full|dspark_etp2|dspark_full\n"
                "               --format exl3_b3|exl3_b3_a16|exl3_b2_b3|exl3_b2_b3_a16|exl3_b3_b2|exl3_b2|exl3_b2_a16|exl3_b4|exl3_b4_a16\n"
                "  --suite glm5next --case tp2|ep2 --format "
                "nvfp4|nvfp4_csf|fp8_b128|nvfp4_mul_a16\n"
                "  --body-timing --graph-batch N  --format "
                "all|nvfp4|nvfp4_csf|fp8_b128|fp8_b64|mxfp8|bf16|q4_q5|q4_q6|q8_q8\n"
                "  --op routed|fused|both  --dist independent|uniform|same|skew|all  --route-ids "
                "FILE\n"
                "    Path placeholders: {case} {format} {dist} {T}\n"
                "  --epilogue auto|write|add  --routed-dtype auto|bf16|fp32\n"
                "  --tokens 1,2,4,8,...    --cache cold|warm|both  --graph 0|1\n"
                "  --warmup 5 --repeat 30  --workers 1,8,16");
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown arg: " + a);
        }
    }
    if (o.suite == "glm5next" && !explicit_tokens) {
        o.tokens = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
                    512, 768, 1024, 1536, 2048, 3072, 4096};
    }
    if (o.suite == "glm5next" && o.dist != "all" && o.dist != "uniform" && o.dist != "same" &&
        o.dist != "skew" && o.dist != "independent") {
        throw std::invalid_argument("unknown routing distribution: " + o.dist);
    }
    if (o.cache == "cold" || o.cache == "both") {
        validate_unindexed_measure_config(make_moe_measure_cfg(o, true));
    }
    if (o.cache == "warm" || o.cache == "both") {
        validate_unindexed_measure_config(make_moe_measure_cfg(o, false));
    }
    return o;
}

bool want_suite(const Options& o, std::string_view name) {
    return o.suite == "all" || o.suite == name;
}
bool want_case(const Options& o, std::string_view name) {
    return o.case_name == "all" || o.case_name == name;
}
bool want_format(const Options& o, std::string_view name) {
    return o.format == "all" || o.format == name;
}

// ---------------------------------------------------------------------------
// Suite 1: Routing + MoeTokenPacket
// ---------------------------------------------------------------------------
void run_suite_routing(const DeviceContext& dev, const MoeHwRoofline& hw,
                       const HardwareRoofline& bench_hw, AuditSummary& audit, const Options& opt,
                       const L2FlushContext& flush) {
    struct RouteCase {
        const char* name;
        MoeRoutingSpec spec;
        bool mixed = false;
    };
    const std::vector<RouteCase> cases = {
        {"softmax_qwen4", {2560, 512, 10, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1}},
        {"softmax_qwen35", {2048, 256, 8, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1}},
        {"sigmoid_glm", {4096, 288, 8, MoeRoutingKind::TopKSigmoid, false, true, 2.5F, 1e-20F, 1, 1}},
        {"sqrt_softplus", {5120, 384, 6, MoeRoutingKind::TopKSqrtSoftplus, false, true, 1.5F, 1e-20F, 1, 1, 0.8F}},
        {"sqrt_softplus_vl", {5120, 384, 6, MoeRoutingKind::TopKSqrtSoftplus, false, true, 1.5F, 1e-20F, 1, 1, 0.8F}, true},
        {"sqrt_softplus_small", {5120, 128, 3, MoeRoutingKind::TopKSqrtSoftplus, false, true, 1.5F, 1e-20F, 1, 1, 0.8F}},
        {"group_ds", {7168, 256, 8, MoeRoutingKind::GroupLimitedTopK, false, true, 2.5F, 1e-20F, 8, 4}},
    };

    const int max_T = *std::max_element(opt.tokens.begin(), opt.tokens.end());
    std::vector<bool> caches;
    if (opt.cache == "cold" || opt.cache == "both") caches.push_back(true);
    if (opt.cache == "warm" || opt.cache == "both") caches.push_back(false);

    for (const auto& rc : cases) {
        if (!want_case(opt, rc.name)) { continue; }
        const int H = rc.spec.hidden;
        const int E = rc.spec.experts;
        const int K = rc.spec.top_k;
        const int R = E + (rc.spec.has_shared_gate ? 1 : 0);

        DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(max_T) * H * 2);
        GpuBenchBank rw_bank(dev, QType::BF16, QuantLayout::Contiguous, 1, R, H, 102);
        DeviceBuffer d_bias(dev.device_id(), static_cast<std::size_t>(E) * 4);
        DeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(max_T) * K * 4);
        DeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(max_T) * K * 4);
        DeviceBuffer d_sh(dev.device_id(), static_cast<std::size_t>(max_T) * 4);

        fill_bf16_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_x.data()),
                                        static_cast<std::size_t>(max_T) * H, 101, 0.5F);
        fill_f32_scales_kernel<<<256, 256>>>(reinterpret_cast<float*>(d_bias.data()), E, 103,
                                             -0.1F, 0.1F);
        CUDA_CHECK(cudaDeviceSynchronize());

        DeviceBuffer d_vl, d_mask;
        if (rc.mixed) {
            d_vl   = DeviceBuffer(dev.device_id(), E * sizeof(float));
            d_mask = DeviceBuffer(dev.device_id(), max_T);
            std::vector<std::uint8_t> mask(max_T);
            for (int t = 0; t < max_T; ++t) { mask[t] = (t % 2 == 0); }
            fill_f32_scales_kernel<<<256, 256>>>(reinterpret_cast<float*>(d_vl.data()), E, 104,
                                                 -0.1F, 0.1F);
            CUDA_CHECK(cudaMemcpy(d_mask.data(), mask.data(), max_T, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        const std::size_t ws_cap = route_tokens_workspace_capacity_bytes(rc.spec, 1, max_T);
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
        WorkspaceArena ws(MemorySpan{d_ws.data(), d_ws.size(), MemoryKind::Device, dev.device_id()});

        MoeRoutingInputs rw{};
        rw.control = rw_bank.as_single_weight(0);
        if (rc.spec.kind != MoeRoutingKind::TopKSoftmax) {
            rw.correction_bias = Tensor(
                MemorySpan{d_bias.data(), d_bias.size(), MemoryKind::Device, dev.device_id()},
                DType::FP32, {E});
        }

        char shape_buf[64];
        std::snprintf(shape_buf, sizeof(shape_buf), "H%d_E%d_K%d", H, E, K);

        for (int T : opt.tokens) {
            if (rc.mixed) {
                rw.correction_bias_vl = Tensor(d_vl.span(), DType::FP32, {E});
                rw.image_token_mask = Tensor(d_mask.span().subspan(0, T), DType::U8, {T});
            }
            Tensor tx(MemorySpan{d_x.data(), static_cast<std::size_t>(T) * H * 2,
                                 MemoryKind::Device, dev.device_id()},
                      DType::BF16, {H, T});
            ExpertRoutes routes{
                Tensor(MemorySpan{d_ids.data(), static_cast<std::size_t>(T) * K * 4,
                                  MemoryKind::Device, dev.device_id()},
                       DType::I32, {K, T}),
                Tensor(MemorySpan{d_wts.data(), static_cast<std::size_t>(T) * K * 4,
                                  MemoryKind::Device, dev.device_id()},
                       DType::FP32, {K, T}),
            };
            Tensor tsh =
                rc.spec.has_shared_gate
                    ? Tensor(MemorySpan{d_sh.data(), static_cast<std::size_t>(T) * 4,
                                        MemoryKind::Device, dev.device_id()},
                             DType::FP32, {T})
                    : Tensor{};
            const double bytes =
                static_cast<double>(R) * H * 2.0 +
                (rc.spec.kind == MoeRoutingKind::TopKSoftmax ? 0.0 : E * 4.0) +
                // The one-token VL case reads only the image bias.
                (rc.mixed ? T + (T > 1 ? E * 4.0 : 0.0) : 0.0) +
                static_cast<double>(T) * (H * 2.0 + K * 8.0 + (rc.spec.has_shared_gate ? 4.0 : 0.0));
            const double flops = 2.0 * static_cast<double>(T) * R * H;

            for (bool cold : caches) {
                const auto st = measure_op(dev, make_moe_measure_cfg(opt, cold), flush, [&]() {
                    ws.reset();
                    route_tokens(tx, rc.spec, rw, routes,
                                 rc.spec.has_shared_gate ? &tsh : nullptr, ws,
                                 dev.compute_view());
                });
                print_row(hw, bench_hw, audit, "routing", rc.name, "bf16", shape_buf, "na", T, E,
                          cold, st, bytes, flops, QType::BF16, /*intra_call_reuse=*/false,
                          T * (K * 8.0 + (rc.spec.has_shared_gate ? 4.0 : 0.0)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Generic GPU Routed / Fused MoE benchmark runner (Suites 2, 3, 4)
// ---------------------------------------------------------------------------
struct MoeBenchConfig {
    const char* suite;
    const char* case_name;
    const char* fmt_name;
    int H, I, E, K;
    QType gu_q, dn_q;
    QuantLayout gu_l, dn_l;
    ActivationPolicy act_policy;
    MoeActivationSpec act;
    MoeRoutingKind route_kind;
    bool has_shared;
    SharedExpertKind shared_kind;
    int shared_I;
    QType shared_q;
    QuantLayout shared_l;
    int local_experts; // < E uses MaskOnes (EP subset)
};

void run_moe_config(const DeviceContext& dev, const MoeHwRoofline& hw,
                    const HardwareRoofline& bench_hw, AuditSummary& audit, const Options& opt,
                    const MoeBenchConfig& cfg, const L2FlushContext& flush) {
    const int max_T = *std::max_element(opt.tokens.begin(), opt.tokens.end());

    const bool glm5next = std::string_view(cfg.suite) == "glm5next";
    const bool local = glm5next && cfg.local_experts < cfg.E;
    const bool interleaved = local && cfg.gu_q == QType::NVFP4_MUL;
    const bool calibrated = glm5next && cfg.gu_l == QuantLayout::Csf32;
    const int matrices = local ? cfg.local_experts : cfg.E;
    const bool is_exl3 = (cfg.gu_q == QType::EXL3_MUL1_B2 || cfg.gu_q == QType::EXL3_MUL1_B3 ||
                          cfg.gu_q == QType::EXL3_MUL1_B4);
    GpuBenchBank gu_bank(dev, cfg.gu_q, cfg.gu_l, matrices, is_exl3 ? cfg.I : (2 * cfg.I), cfg.H,
                         201, calibrated);
    std::unique_ptr<GpuBenchBank> up_bank;
    if (is_exl3) {
        up_bank = std::make_unique<GpuBenchBank>(dev, cfg.gu_q, cfg.gu_l, matrices, cfg.I, cfg.H,
                                                 205, false);
    }
    GpuBenchBank dn_bank(dev, cfg.dn_q, cfg.dn_l, matrices, cfg.H, cfg.I, 202, calibrated);
    auto bank = is_exl3 ? device_expert_bank(gu_bank.view, up_bank->view, dn_bank.view)
                        : device_expert_bank(gu_bank.view, dn_bank.view);
    const auto logical_id = [&](int e) { return interleaved ? 2 * e : e; };
    DeviceBuffer slots;
    if (local) {
        std::vector<std::uint32_t> mapping(cfg.E, UINT32_MAX);
        for (int e = 0; e < matrices; ++e) {
            mapping[logical_id(e)] = interleaved ? matrices - 1 - e : e;
        }
        slots = DeviceBuffer(dev.device_id(), mapping.size() * sizeof(std::uint32_t));
        slots.copy_from_host(mapping.data(), slots.size());
        bank.count = cfg.E;
        bank.gate_up.expert_indices = reinterpret_cast<const std::uint32_t*>(slots.data());
        bank.down.expert_indices = bank.gate_up.expert_indices;
    }

    DeviceBuffer divisors;
    ExpertActivationCalibration nvfp4_cal{};
    if (calibrated) {
        // Csf32 uses per-expert activation scales indexed by global ID even on EP ranks.
        std::vector<float> values(2 * cfg.E);
        std::mt19937 generator(113);
        std::uniform_real_distribution<float> scale(1.0F / 512.0F, 1.5F / 512.0F);
        for (float& divisor : values) { divisor = 1.0F / scale(generator); }
        divisors = DeviceBuffer(dev.device_id(), values.size() * sizeof(float));
        divisors.copy_from_host(values.data(), divisors.size());
        nvfp4_cal.gate_up_scales = reinterpret_cast<const float*>(divisors.data());
        nvfp4_cal.down_scales = nvfp4_cal.gate_up_scales + cfg.E;
        nvfp4_cal.gate_up_count = nvfp4_cal.down_count = cfg.E;
    } else if ((cfg.gu_q == QType::NVFP4 || cfg.gu_q == QType::NVFP4_MUL) &&
               cfg.act_policy == ActivationPolicy::AllowA4) {
        nvfp4_cal.gate_up_scalar = 719.7991333F;
        nvfp4_cal.down_scalar    = 313.927002F;
    }
    const MoeExpertsView experts_view{bank, nvfp4_cal};

    std::unique_ptr<GpuBenchBank> sh_gu_bank, sh_dn_bank;
    if (cfg.has_shared && opt.op != "routed") {
        sh_gu_bank = std::make_unique<GpuBenchBank>(dev, cfg.shared_q, cfg.shared_l, 1,
                                                    2 * cfg.shared_I, cfg.H, 203);
        sh_dn_bank = std::make_unique<GpuBenchBank>(dev, cfg.shared_q, cfg.shared_l, 1,
                                                    cfg.H, cfg.shared_I, 204);
    }

    RoutedMoeSpec rspec{};
    rspec.experts            = cfg.E;
    rspec.top_k              = cfg.K;
    rspec.ffn.hidden         = cfg.H;
    rspec.ffn.intermediate   = cfg.I;
    rspec.ffn.gate_up_qtype  = cfg.gu_q;
    rspec.ffn.down_qtype     = cfg.dn_q;
    rspec.ffn.gate_up_layout = cfg.gu_l;
    rspec.ffn.down_layout    = cfg.dn_l;
    rspec.ffn.gate_up_policy = cfg.act_policy;
    rspec.ffn.down_policy    = cfg.act_policy;
    rspec.ffn.activation     = cfg.act;

    FusedMoeSpec fspec{};
    fspec.routing.hidden          = cfg.H;
    fspec.routing.experts         = cfg.E;
    fspec.routing.top_k           = cfg.K;
    fspec.routing.kind            = cfg.route_kind;
    fspec.routing.has_shared_gate = (cfg.shared_kind == SharedExpertKind::Scaled);
    fspec.routing.renormalize     = true;
    fspec.routing.scaling_factor  = (cfg.route_kind == MoeRoutingKind::TopKSigmoid) ? 2.5F : 1.0F;
    fspec.routed                  = rspec;
    fspec.shared.kind             = cfg.has_shared ? cfg.shared_kind : SharedExpertKind::None;
    if (cfg.has_shared) {
        fspec.shared.ffn.hidden         = cfg.H;
        fspec.shared.ffn.intermediate   = cfg.shared_I;
        fspec.shared.ffn.gate_up_qtype  = cfg.shared_q;
        fspec.shared.ffn.down_qtype     = cfg.shared_q;
        fspec.shared.ffn.gate_up_layout = cfg.shared_l;
        fspec.shared.ffn.down_layout    = cfg.shared_l;
        fspec.shared.ffn.gate_up_policy =
            (cfg.shared_q == QType::BF16 || cfg.shared_q == QType::Q8_G32_FP16 ||
             cfg.shared_q == QType::FP8_E4M3FN_BLOCK128X128_FP32)
                ? ActivationPolicy::A16Only
                : ((cfg.shared_q == QType::FP8_E4M3FN_ROW_BF16 || cfg.shared_q == QType::MXFP8)
                       ? ActivationPolicy::AllowA8
                       : cfg.act_policy);
        fspec.shared.ffn.down_policy = fspec.shared.ffn.gate_up_policy;
        fspec.shared.ffn.activation  = cfg.act;
    }

    const ExpertSubsetKind sk =
        (cfg.local_experts < cfg.E) ? ExpertSubsetKind::MaskOnes : ExpertSubsetKind::All;
    DeviceBuffer d_mask(dev.device_id(), static_cast<std::size_t>(cfg.E) * 4);
    std::vector<std::uint32_t> h_mask(cfg.E, 0U);
    for (int e = 0; e < cfg.local_experts; ++e) { h_mask[logical_id(e)] = 1U; }
    d_mask.copy_from_host(h_mask.data(), d_mask.size());
    ExpertSubset subset{};
    subset.kind = sk;
    if (sk == ExpertSubsetKind::MaskOnes) {
        subset.mask =
            Tensor(MemorySpan{d_mask.data(), d_mask.size(), MemoryKind::Device, dev.device_id()},
                   DType::U32, {cfg.E});
    }

    DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.H * 2);
    DeviceBuffer d_out_f32(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.H * 4);
    DeviceBuffer d_out_bf16(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.H * 2);
    DeviceBuffer d_res_bf16(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.H * 2);
    DeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.K * 4);
    DeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.K * 4);

    const int router_rows = cfg.E + (fspec.routing.has_shared_gate ? 1 : 0);
    GpuBenchBank rw_bank(dev, QType::BF16, QuantLayout::Contiguous, 1, router_rows,
                         cfg.H, 303);
    DeviceBuffer d_rbias(dev.device_id(), static_cast<std::size_t>(cfg.E) * 4);
    const bool controlled_routing = (router_rows <= cfg.H);
    if (controlled_routing) {
        // Match origin/master block_scaled fixture: diagonal router weights so fused_moe routes
        // the exact requested expert IDs (whether synthetic distribution or --route-ids trace).
        std::vector<__nv_bfloat16> h_router(static_cast<std::size_t>(router_rows) * cfg.H,
                                            __float2bfloat16(0.0F));
        for (int r = 0; r < router_rows; ++r) {
            h_router[static_cast<std::size_t>(r) * cfg.H + r] = __float2bfloat16(2.0F);
        }
        CUDA_CHECK(cudaMemcpy(rw_bank.storage.data(), h_router.data(),
                              h_router.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_rbias.data(), 0, d_rbias.size()));
    } else {
        fill_f32_scales_kernel<<<256, 256>>>(reinterpret_cast<float*>(d_rbias.data()), cfg.E, 304,
                                             -0.1F, 0.1F);
    }

    fill_bf16_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_x.data()),
                                    static_cast<std::size_t>(max_T) * cfg.H, 301, 0.5F);
    fill_bf16_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_res_bf16.data()),
                                    static_cast<std::size_t>(max_T) * cfg.H, 302, 0.2F);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool default_write = glm5next || std::string_view(cfg.suite) == "qwen4";
    const QType compute_type =
        cfg.act_policy == ActivationPolicy::A16Only ? QType::BF16 : cfg.gu_q;
    const DType routed_out_dtype =
        (opt.routed_dtype == "bf16")
            ? DType::BF16
            : ((opt.routed_dtype == "fp32")
                   ? DType::FP32
                   : (default_write ? DType::BF16 : DType::FP32));
    const MoeEpilogue fused_epilogue =
        (opt.epilogue == "write")
            ? MoeEpilogue::Write
            : ((opt.epilogue == "add")
                   ? MoeEpilogue::AddResidual
                   : (default_write ? MoeEpilogue::Write : MoeEpilogue::AddResidual));

    const bool do_routed = (opt.op == "routed" || opt.op == "both");
    const bool do_fused  = (opt.op == "fused" || opt.op == "both");
    const SharedExpertSpec no_sh{};
    const std::size_t ws_r = !do_routed ? 0 : routed_moe_workspace_capacity_bytes(
        rspec, no_sh, sk, routed_out_dtype, MoeEpilogue::Write, 1, max_T);
    const std::size_t ws_f = !do_fused ? 0 : fused_moe_workspace_capacity_bytes(
        fspec, sk, DType::BF16, fused_epilogue, 1, max_T);
    const std::size_t ws_rt = route_tokens_workspace_capacity_bytes(fspec.routing, 1, max_T);
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>({ws_r, ws_f, ws_rt, 4096}));
    WorkspaceArena ws(MemorySpan{d_ws.data(), d_ws.size(), MemoryKind::Device, dev.device_id()});
    DeviceBuffer d_probe_ids(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.K * 4);
    DeviceBuffer d_probe_wts(dev.device_id(), static_cast<std::size_t>(max_T) * cfg.K * 4);
    DeviceBuffer d_probe_sh(dev.device_id(), static_cast<std::size_t>(max_T) * 4);

    std::vector<std::string> dists;
    if (!opt.route_ids.empty() && opt.tokens.size() != 1 &&
        opt.route_ids.find("{T}") == std::string::npos) {
        throw std::invalid_argument("--route-ids requires {T} for multiple token counts");
    }
    if (!opt.route_ids.empty() && opt.route_ids.find("{dist}") == std::string::npos) {
        dists = {"trace"};
    } else if (opt.dist == "all") {
        dists = {glm5next ? "uniform" : "independent", "same", "skew"};
    } else {
        dists = {opt.dist};
    }
    std::vector<bool> caches;
    if (opt.cache == "cold" || opt.cache == "both") caches.push_back(true);
    if (opt.cache == "warm" || opt.cache == "both") caches.push_back(false);

    char shape_buf[64];
    std::snprintf(shape_buf, sizeof(shape_buf), "H%d_I%d_E%d_K%d", cfg.H, cfg.I, cfg.E, cfg.K);

    for (const auto& dist : dists) {
        for (int T : opt.tokens) {
            auto path = opt.route_ids;
            const auto expand = [&](std::string_view key, std::string_view value) {
                if (const auto pos = path.find(key); pos != std::string::npos) {
                    path.replace(pos, key.size(), value);
                }
            };
            expand("{case}", cfg.case_name);
            expand("{format}", cfg.fmt_name);
            expand("{dist}", dist);
            expand("{T}", std::to_string(T));
            auto rd = !path.empty()
                          ? load_routes_from_file(path, T, cfg.E, cfg.K)
                          : make_routes(T, cfg.E, cfg.K, dist, cfg.local_experts, glm5next);
            if (interleaved && opt.route_ids.empty()) {
                for (auto& id : rd.ids) { id = logical_id(id); }
            }
            CUDA_CHECK(cudaMemcpy(d_ids.data(), rd.ids.data(), rd.ids.size() * 4,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts.data(), rd.weights.data(), rd.weights.size() * 4,
                                  cudaMemcpyHostToDevice));
            if (controlled_routing) {
                std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(T) * cfg.H);
                std::uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(T) * 151ULL);
                auto next_f = [&]() -> float {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    const std::uint64_t v = rng * 0x2545F4914F6CDD1DULL;
                    return -0.7F + 1.4F * (static_cast<float>(v & 0xFFFFU) / 65535.0F);
                };
                for (int t = 0; t < T; ++t) {
                    const std::size_t base = static_cast<std::size_t>(t) * cfg.H;
                    for (int h = 0; h < cfg.H; ++h) {
                        h_x[base + h] = __float2bfloat16(h < cfg.E ? -0.75F : next_f());
                    }
                    for (int k = 0; k < cfg.K; ++k) {
                        const int eid = rd.ids[static_cast<std::size_t>(t) * cfg.K + k];
                        h_x[base + eid] = __float2bfloat16(0.75F - static_cast<float>(k) / 32.0F);
                    }
                    if (fspec.routing.has_shared_gate) {
                        h_x[base + cfg.E] = __float2bfloat16(0.0F);
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice));
            }

            // Pageable H2D copies can return after staging. The nonblocking
            // compute stream must see the whole trace before the router probe.
            CUDA_CHECK(cudaStreamSynchronize(nullptr));

            Tensor tx(MemorySpan{d_x.data(), static_cast<std::size_t>(T) * cfg.H * 2,
                                 MemoryKind::Device, dev.device_id()},
                      DType::BF16, {cfg.H, T});
            Tensor tout_f32(MemorySpan{d_out_f32.data(), static_cast<std::size_t>(T) * cfg.H * 4,
                                       MemoryKind::Device, dev.device_id()},
                            DType::FP32, {cfg.H, T});
            Tensor tout_bf16(MemorySpan{d_out_bf16.data(), static_cast<std::size_t>(T) * cfg.H * 2,
                                        MemoryKind::Device, dev.device_id()},
                             DType::BF16, {cfg.H, T});
            Tensor tres_bf16(MemorySpan{d_res_bf16.data(), static_cast<std::size_t>(T) * cfg.H * 2,
                                        MemoryKind::Device, dev.device_id()},
                             DType::BF16, {cfg.H, T});
            ExpertRoutes routes{
                Tensor(MemorySpan{d_ids.data(), static_cast<std::size_t>(T) * cfg.K * 4,
                                  MemoryKind::Device, dev.device_id()},
                       DType::I32, {cfg.K, T}),
                Tensor(MemorySpan{d_wts.data(), static_cast<std::size_t>(T) * cfg.K * 4,
                                  MemoryKind::Device, dev.device_id()},
                       DType::FP32, {cfg.K, T}),
            };

            int assignments = T * cfg.K;
            if (sk == ExpertSubsetKind::MaskOnes && !path.empty()) {
                std::set<int> active;
                assignments = 0;
                for (int id : rd.ids) {
                    if (h_mask[id]) {
                        active.insert(id);
                        ++assignments;
                    }
                }
                rd.unique_experts = static_cast<int>(active.size());
            }
            const double per_expert_bytes =
                static_cast<double>(gu_bank.bytes_per_expert +
                                    (up_bank ? up_bank->bytes_per_expert : 0ULL) +
                                    dn_bank.bytes_per_expert) +
                (calibrated ? 2 * sizeof(float) : 0) + (local ? sizeof(std::uint32_t) : 0);
            const double routed_w_bytes = static_cast<double>(rd.unique_experts) * per_expert_bytes;
            const double out_elem_b = (routed_out_dtype == DType::BF16) ? 2.0 : 4.0;
            const double routed_io =
                static_cast<double>(T) * (cfg.H * (2.0 + out_elem_b) + cfg.K * 8.0);
            const double routed_flops =
                2.0 * assignments * (3.0 * cfg.H * cfg.I);

            if (do_routed) {
                SharedExpertTerm no_shared_term{};
                Tensor& tout_routed = (routed_out_dtype == DType::BF16) ? tout_bf16 : tout_f32;
                for (bool cold : caches) {
                    const auto st = measure_op(dev, make_moe_measure_cfg(opt, cold), flush, [&]() {
                        ws.reset();
                        routed_moe(tx, rspec, experts_view, routes, subset, no_shared_term,
                                   MoeEpilogue::Write, tout_routed, ws, dev.compute_view());
                    });
                    std::string cname = std::string(cfg.case_name) + "_routed";
                    print_row(hw, bench_hw, audit, cfg.suite, cname.c_str(), cfg.fmt_name, shape_buf,
                              dist.c_str(), T, rd.unique_experts, cold, st, routed_w_bytes + routed_io,
                              routed_flops, compute_type, false, T * cfg.H * out_elem_b);
                }
            }

            if (do_fused) {
                FusedMoeWeights fw{};
                fw.routing.control = rw_bank.as_single_weight(0);
                if (cfg.route_kind != MoeRoutingKind::TopKSoftmax) {
                    fw.routing.correction_bias = Tensor(
                        MemorySpan{d_rbias.data(), d_rbias.size(), MemoryKind::Device,
                                   dev.device_id()},
                        DType::FP32, {cfg.E});
                }
                fw.routed = experts_view;
                if (cfg.has_shared) {
                    fw.shared.gate_up = sh_gu_bank->as_single_weight(0);
                    fw.shared.down    = sh_dn_bank->as_single_weight(0);
                }
                MoeExecOptions fopts{};
                if (fused_epilogue == MoeEpilogue::AddResidual) {
                    fopts.aux_residual = &tres_bf16;
                }

                // Measure true unique experts routed by fused_moe (never rely on analytical formula).
                ExpertRoutes probe_routes{
                    Tensor(MemorySpan{d_probe_ids.data(), static_cast<std::size_t>(T) * cfg.K * 4,
                                      MemoryKind::Device, dev.device_id()},
                           DType::I32, {cfg.K, T}),
                    Tensor(MemorySpan{d_probe_wts.data(), static_cast<std::size_t>(T) * cfg.K * 4,
                                      MemoryKind::Device, dev.device_id()},
                           DType::FP32, {cfg.K, T}),
                };
                Tensor probe_sh(MemorySpan{d_probe_sh.data(), static_cast<std::size_t>(T) * 4,
                                           MemoryKind::Device, dev.device_id()},
                                DType::FP32, {T});
                ws.reset();
                route_tokens(tx, fspec.routing, fw.routing, probe_routes,
                             fspec.routing.has_shared_gate ? &probe_sh : nullptr, ws,
                             dev.compute_view());
                dev.synchronize();
                std::vector<std::int32_t> h_probe_ids(static_cast<std::size_t>(T) * cfg.K);
                CUDA_CHECK(cudaMemcpy(h_probe_ids.data(), d_probe_ids.data(),
                                      h_probe_ids.size() * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost));
                std::set<std::int32_t> actual_uniq;
                for (std::int32_t id : h_probe_ids) {
                    if (id >= 0 && id < cfg.E && h_mask[id]) { actual_uniq.insert(id); }
                }
                if (!path.empty() && h_probe_ids != rd.ids) {
                    throw std::runtime_error("fused router did not reproduce --route-ids");
                }
                const int true_uniq = static_cast<int>(actual_uniq.size());

                const double sh_bytes =
                    cfg.has_shared
                        ? static_cast<double>(sh_gu_bank->bytes_per_expert + sh_dn_bank->bytes_per_expert)
                        : 0.0;
                const double sh_flops =
                    cfg.has_shared ? (2.0 * static_cast<double>(T) * 3.0 * cfg.H * cfg.shared_I) : 0.0;
                const double router_bytes = static_cast<double>(router_rows) * cfg.H * 2.0 +
                    (cfg.route_kind == MoeRoutingKind::TopKSoftmax ? 0.0 : cfg.E * 4.0);
                const double router_flops = 2.0 * static_cast<double>(T) * router_rows * cfg.H;
                const double fused_bytes = static_cast<double>(true_uniq) * per_expert_bytes +
                                           sh_bytes + router_bytes +
                                           static_cast<double>(T) *
                                               (cfg.H * (fused_epilogue == MoeEpilogue::AddResidual ? 6.0 : 4.0));
                const double fused_flops = routed_flops + sh_flops + router_flops;

                for (bool cold : caches) {
                    const auto st = measure_op(dev, make_moe_measure_cfg(opt, cold), flush, [&]() {
                        ws.reset();
                        fused_moe(tx, fspec, fw, subset, fused_epilogue, tout_bf16,
                                  ws, dev.compute_view(), fopts);
                    });
                    std::string cname = std::string(cfg.case_name) + "_fused";
                    print_row(hw, bench_hw, audit, cfg.suite, cname.c_str(), cfg.fmt_name, shape_buf,
                              dist.c_str(), T, true_uniq, cold, st, fused_bytes, fused_flops,
                              compute_type, false, T * cfg.H * 2.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Suite 5: Multi-GPU EP / TokenValidity / ReplicaGated / HitCounter / TokenPacket
// ---------------------------------------------------------------------------
void run_route_observation(const DeviceContext& dev, const MoeHwRoofline& hw,
                           const HardwareRoofline& bench_hw, AuditSummary& audit,
                           const Options& opt, const L2FlushContext& flush) {
    constexpr int E = 512, K = 10;
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    DeviceBuffer hits(dev.device_id(), 2 * E * 4), bank(dev.device_id(), 4),
        count(dev.device_id(), 8);
    DeviceBuffer sample(dev.device_id(), eplb::kCoactSampleTokens * K * 4);
    // The harness primes once before invoking the per-sample restore callback.
    hits.fill(0);
    count.fill(0);
    bank.fill(0);
    const MoeHitCounter counter{reinterpret_cast<unsigned*>(hits.data()),
                                reinterpret_cast<unsigned*>(bank.data()),
                                E,
                                reinterpret_cast<unsigned*>(count.data()),
                                reinterpret_cast<int*>(sample.data()),
                                eplb::kCoactSampleTokens};
    for (const auto tokens : opt.tokens) {
        const auto routes = make_routes(tokens, E, K, "independent", E);
        DeviceBuffer ids(dev.device_id(), routes.ids.size() * 4);
        ids.copy_from_host(routes.ids.data(), ids.size());
        for (bool cold : {true, false}) {
            if (opt.cache != "both" && opt.cache != (cold ? "cold" : "warm")) { continue; }
            const auto stats = measure_op(
                dev, make_moe_measure_cfg(opt, cold, 1), flush,
                [&] {
                    observe_moe_routes(reinterpret_cast<const int*>(ids.data()), tokens, K, E, {},
                                       counter, exec);
                },
                [&] {
                    CUDA_CHECK(cudaMemsetAsync(hits.data(), 0, hits.size(), stream));
                    CUDA_CHECK(cudaMemsetAsync(count.data(), 0, count.size(), stream));
                });
            const double counters = (routes.unique_experts + 1) * 4.0;
            const double writes   = counters + sample.size();
            print_row(hw, bench_hw, audit, "ep", "observe", "i32", "E512_K10", "independent",
                      tokens, routes.unique_experts, cold, stats,
                      ids.size() + bank.size() + counters + writes, 0, QType::BF16, false, writes);
        }
    }
}

void run_suite_ep(const DeviceContext& dev, const MoeHwRoofline& hw,
                  const HardwareRoofline& bench_hw, AuditSummary& audit, const Options& opt,
                  const L2FlushContext& flush) {
    constexpr int H = 2560, I = 640, E = 512, K = 10;
    constexpr int T_cap = 512;
    GpuBenchBank gu_bank(dev, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, E,
                         2 * I, H, 501);
    GpuBenchBank dn_bank(dev, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, E,
                         H, I, 502);
    const MoeExpertsView experts_view{device_expert_bank(gu_bank.view, dn_bank.view), {}};

    RoutedMoeSpec rspec{};
    rspec.experts            = E;
    rspec.top_k              = K;
    rspec.ffn.hidden         = H;
    rspec.ffn.intermediate   = I;
    rspec.ffn.gate_up_qtype  = QType::NVFP4;
    rspec.ffn.down_qtype     = QType::NVFP4;
    rspec.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
    rspec.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
    rspec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
    rspec.ffn.down_policy    = ActivationPolicy::AllowA4;

    DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(T_cap) * H * 2);
    DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(T_cap) * H * 4);
    DeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T_cap) * K * 4);
    DeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(T_cap) * K * 4);
    DeviceBuffer d_mask(dev.device_id(), static_cast<std::size_t>(E) * 4);
    DeviceBuffer d_replica_meta(dev.device_id(), static_cast<std::size_t>(E) * 4);
    DeviceBuffer d_active(dev.device_id(), 4);
    DeviceBuffer d_hits(dev.device_id(), static_cast<std::size_t>(E) * 2 * 4);

    fill_bf16_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_x.data()),
                                    static_cast<std::size_t>(T_cap) * H, 503, 0.5F);
    const auto rd = make_routes(T_cap, E, K, "independent", E);
    CUDA_CHECK(cudaMemcpy(d_ids.data(), rd.ids.data(), rd.ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts.data(), rd.weights.data(), rd.weights.size() * 4,
                          cudaMemcpyHostToDevice));
    {
        std::vector<std::uint32_t> hm(E, 0U), hb(E, eplb::pack_replica_meta(0, 2, 0));
        for (int e = 0; e < E / 4; ++e) { hm[e] = 1U; }
        CUDA_CHECK(cudaMemcpy(d_mask.data(), hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_replica_meta.data(), hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));
    CUDA_CHECK(cudaDeviceSynchronize());

    const SharedExpertSpec no_sh{};
    const SharedExpertTerm no_sh_term{};
    const std::size_t ws_cap = routed_moe_workspace_capacity_bytes(
        rspec, no_sh, ExpertSubsetKind::ReplicaGated, DType::FP32, MoeEpilogue::Write, 1, T_cap);
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(MemorySpan{d_ws.data(), d_ws.size(), MemoryKind::Device, dev.device_id()});

    Tensor tx(MemorySpan{d_x.data(), d_x.size(), MemoryKind::Device, dev.device_id()}, DType::BF16,
              {H, T_cap});
    Tensor tout(MemorySpan{d_out.data(), d_out.size(), MemoryKind::Device, dev.device_id()},
                DType::FP32, {H, T_cap});
    ExpertRoutes routes{
        Tensor(MemorySpan{d_ids.data(), d_ids.size(), MemoryKind::Device, dev.device_id()},
               DType::I32, {K, T_cap}),
        Tensor(MemorySpan{d_wts.data(), d_wts.size(), MemoryKind::Device, dev.device_id()},
               DType::FP32, {K, T_cap}),
    };

    const double per_e = static_cast<double>(gu_bank.bytes_per_expert + dn_bank.bytes_per_expert);
    const auto ep_cfg = make_moe_measure_cfg(opt, /*cold=*/true, /*calls=*/1);
    {
        ExpertSubset s_all{ExpertSubsetKind::All, {}};
        const auto st_base = measure_op(dev, ep_cfg, flush, [&]() {
            ws.reset();
            routed_moe(tx, rspec, experts_view, routes, s_all, no_sh_term, MoeEpilogue::Write,
                       tout, ws, dev.compute_view());
        });
        print_row(hw, bench_hw, audit, "ep", "all_baseline", "nvfp4", "H2560_I640_E512_K10",
                  "independent", T_cap, rd.unique_experts, true, st_base,
                  rd.unique_experts * per_e + T_cap * (H * 6.0 + K * 8.0),
                  2.0 * T_cap * K * 3.0 * H * I, QType::NVFP4);

        MoeExecOptions ex{};
        ex.hit_counter = {reinterpret_cast<std::uint32_t*>(d_hits.data()), nullptr, E};
        const auto st_hc = measure_op(dev, ep_cfg, flush, [&]() {
            ws.reset();
            routed_moe(tx, rspec, experts_view, routes, s_all, no_sh_term, MoeEpilogue::Write,
                       tout, ws, dev.compute_view(), ex);
        });
        print_row(hw, bench_hw, audit, "ep", "all_hitcounter", "nvfp4", "H2560_I640_E512_K10",
                  "independent", T_cap, rd.unique_experts, true, st_hc,
                  rd.unique_experts * per_e + T_cap * (H * 6.0 + K * 8.0),
                  2.0 * T_cap * K * 3.0 * H * I, QType::NVFP4);

        ExpertSubset s_ep4{
            ExpertSubsetKind::MaskOnes,
            Tensor(MemorySpan{d_mask.data(), d_mask.size(), MemoryKind::Device, dev.device_id()},
                   DType::U32, {E})};
        const auto st_ep4 = measure_op(dev, ep_cfg, flush, [&]() {
            ws.reset();
            routed_moe(tx, rspec, experts_view, routes, s_ep4, no_sh_term, MoeEpilogue::Write,
                       tout, ws, dev.compute_view());
        });
        print_row(hw, bench_hw, audit, "ep", "mask_ones_ep4", "nvfp4", "H2560_I640_E512_K10",
                  "independent", T_cap, E / 4, true, st_ep4,
                  (E / 4) * per_e + T_cap * (H * 6.0 + K * 8.0),
                  2.0 * T_cap * (K * 0.25) * 3.0 * H * I, QType::NVFP4);

        ExpertSubset s_replica{
            ExpertSubsetKind::ReplicaGated,
            Tensor(MemorySpan{d_replica_meta.data(), d_replica_meta.size(), MemoryKind::Device, dev.device_id()},
                   DType::U32, {E})};
        const auto st_replica = measure_op(dev, ep_cfg, flush, [&]() {
            ws.reset();
            routed_moe(tx, rspec, experts_view, routes, s_replica, no_sh_term, MoeEpilogue::Write,
                       tout, ws, dev.compute_view());
        });
        print_row(hw, bench_hw, audit, "ep", "replica_gated_50pct", "nvfp4", "H2560_I640_E512_K10",
                  "independent", T_cap, rd.unique_experts, true, st_replica,
                  rd.unique_experts * per_e + T_cap * (H * 6.0 + K * 8.0),
                  2.0 * T_cap * (K * 0.5) * 3.0 * H * I, QType::NVFP4);
    }

    for (int active : {51, 256, 512}) {
        const std::int32_t act_i = static_cast<std::int32_t>(active);
        CUDA_CHECK(cudaMemcpy(d_active.data(), &act_i, 4, cudaMemcpyHostToDevice));
        MoeExecOptions ex{};
        ex.validity.active_limit = Tensor(d_active.span(), DType::I32, {1});
        ExpertSubset s_all{ExpertSubsetKind::All, {}};
        const auto st = measure_op(dev, ep_cfg, flush, [&]() {
            ws.reset();
            routed_moe(tx, rspec, experts_view, routes, s_all, no_sh_term, MoeEpilogue::Write,
                       tout, ws, dev.compute_view(), ex);
        });
        char cname[64];
        std::snprintf(cname, sizeof(cname), "active_dev_%d_of_%d", active, T_cap);
        print_row(hw, bench_hw, audit, "ep", cname, "nvfp4", "H2560_I640_E512_K10", "independent",
                  active, std::min(E, active * K), true, st,
                  std::min(E, active * K) * per_e + active * (H * 6.0 + K * 8.0),
                  2.0 * active * K * 3.0 * H * I, QType::NVFP4);
    }

    // MoeTokenPacket zero-copy consumption (T=64, 512)
    {
        MoeRoutingSpec rts{H, E, K, MoeRoutingKind::TopKSoftmax, false, true, 1.0F, 1e-20F, 1, 1};
        GpuBenchBank rw_bank(dev, QType::BF16, QuantLayout::Contiguous, 1, E, H, 509);
        MoeRoutingInputs rw{};
        rw.control = rw_bank.as_single_weight(0);

        const auto plan = plan_moe_token_packet(rts, rspec, 1, T_cap);
        DeviceBuffer d_pkt(dev.device_id(), plan.bytes_per_token * static_cast<std::size_t>(T_cap));
        const std::size_t ws_pkt = std::max(ws_cap, plan.prepare_scratch_bytes);
        DeviceBuffer d_ws2(dev.device_id(), std::max<std::size_t>(ws_pkt, 4096));
        WorkspaceArena ws2(
            MemorySpan{d_ws2.data(), d_ws2.size(), MemoryKind::Device, dev.device_id()});
        for (int T : {64, 512}) {
            Tensor tx_sub(MemorySpan{d_x.data(), static_cast<std::size_t>(T) * H * 2,
                                     MemoryKind::Device, dev.device_id()},
                          DType::BF16, {H, T});
            Tensor tout_sub(MemorySpan{d_out.data(), static_cast<std::size_t>(T) * H * 4,
                                       MemoryKind::Device, dev.device_id()},
                            DType::FP32, {H, T});
            MoeTokenPacket pkt{};
            pkt.opaque_storage      = MemorySpan{d_pkt.data(),
                                                 static_cast<std::size_t>(T) * plan.bytes_per_token,
                                                 MemoryKind::Device, dev.device_id()};
            pkt.bytes_per_token     = plan.bytes_per_token;
            pkt.opaque_encoding_tag = plan.opaque_encoding_tag;
            pkt.hidden              = H;
            pkt.top_k               = K;
            pkt.tokens              = T;

            ws2.reset();
            route_and_pack_tokens(tx_sub, rts, rw, plan, pkt, nullptr, ws2, dev.compute_view());
            CUDA_CHECK(cudaDeviceSynchronize());

            ExpertSubset s_all{ExpertSubsetKind::All, {}};
            const auto st = measure_op(dev, ep_cfg, flush, [&]() {
                ws2.reset();
                routed_moe(pkt, rspec, experts_view, s_all, no_sh_term, MoeEpilogue::Write,
                           tout_sub, ws2, dev.compute_view());
            });
            print_row(hw, bench_hw, audit, "ep", "routed_from_packet", "nvfp4",
                      "H2560_I640_E512_K10", "router", T, std::min(E, T * K), true, st,
                      std::min(E, T * K) * per_e + T * (plan.bytes_per_token + H * 4.0),
                      2.0 * T * K * 3.0 * H * I, QType::NVFP4);
        }
    }
}

// ---------------------------------------------------------------------------
// Suite 6: CPU Offload (cpu_routed_moe)
// ---------------------------------------------------------------------------
void run_suite_cpu(const MoeHwRoofline& hw, const HardwareRoofline& bench_hw, AuditSummary& audit,
                   const Options& opt) {
    struct CpuCase {
        const char* name;
        const char* fmt;
        int H, I, E, K;
        QType gu_q, dn_q;
        QuantLayout gu_l, dn_l;
    };
    const std::vector<CpuCase> cases = {
        {"cpu_qwen35", "q4_q5", 2048, 512, 32, 8, QType::Q4_G64_FP16, QType::Q5_G64_FP16,
         QuantLayout::RowSplit, QuantLayout::RowSplit},
        {"cpu_qwen35", "q4_q6", 2048, 512, 32, 8, QType::Q4_G64_FP16, QType::Q6_G64_FP16,
         QuantLayout::RowSplit, QuantLayout::RowSplit},
        {"cpu_qwen4", "nvfp4", 2560, 640, 32, 10, QType::NVFP4, QType::NVFP4,
         QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::BatchedBlockScaleK16M128x4},
        {"cpu_glm", "nvfp4_csf", 4096, 1024, 16, 8, QType::NVFP4_MUL, QType::NVFP4_MUL,
         QuantLayout::Csf32, QuantLayout::Csf32},
    };

    for (const auto& c : cases) {
        if (!want_format(opt, c.fmt)) { continue; }
        auto gu = make_synthetic_moe_bank(c.gu_q, c.gu_l, c.E, 2 * c.I, c.H, 701, 0.2F);
        auto dn = make_synthetic_moe_bank(c.dn_q, c.dn_l, c.E, c.H, c.I, 702, 0.2F);

        RoutedMoeSpec spec{};
        spec.experts            = c.E;
        spec.top_k              = c.K;
        spec.ffn.hidden         = c.H;
        spec.ffn.intermediate   = c.I;
        spec.ffn.gate_up_qtype  = c.gu_q;
        spec.ffn.down_qtype     = c.dn_q;
        spec.ffn.gate_up_layout = c.gu_l;
        spec.ffn.down_layout    = c.dn_l;

        const double per_e =
            static_cast<double>(gu.parent.geometry.bytes + dn.parent.geometry.bytes) / c.E;
        CpuMoeExpertsView exp{gu.bank_view, dn.bank_view};

        for (int T : {1, 4, 16}) {
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(T) * c.H, 0x3C00U);
            std::vector<float> hout(static_cast<std::size_t>(T) * c.H, 0.0F);
            const auto rd = make_routes(T, c.E, c.K, "same", c.E);

            Tensor tx(MemorySpan{reinterpret_cast<std::byte*>(hx.data()), hx.size() * 2,
                                 MemoryKind::Cpu, -1},
                      DType::BF16, {c.H, T});
            Tensor tout(MemorySpan{reinterpret_cast<std::byte*>(hout.data()), hout.size() * 4,
                                   MemoryKind::Cpu, -1},
                        DType::FP32, {c.H, T});
            ExpertRoutes routes{
                Tensor(MemorySpan{const_cast<std::byte*>(
                                      reinterpret_cast<const std::byte*>(rd.ids.data())),
                                  rd.ids.size() * 4, MemoryKind::Cpu, -1},
                       DType::I32, {c.K, T}),
                Tensor(MemorySpan{const_cast<std::byte*>(
                                      reinterpret_cast<const std::byte*>(rd.weights.data())),
                                  rd.weights.size() * 4, MemoryKind::Cpu, -1},
                       DType::FP32, {c.K, T}),
            };

            const std::size_t ws_cap =
                cpu_routed_moe_workspace_capacity_bytes(spec, ExpertSubsetKind::MaskOnes, 1, T);
            std::vector<std::byte> ws_buf(std::max<std::size_t>(ws_cap, 256));
            WorkspaceArena ws(MemorySpan{ws_buf.data(), ws_buf.size(), MemoryKind::Cpu, -1});

            for (int active : {1, 4, 8}) {
                if (active > c.K) { continue; }
                std::vector<std::uint32_t> mask(c.E, 0U);
                for (int k = 0; k < active; ++k) { mask[rd.ids[k]] = 1U; }
                ExpertSubset subset{
                    ExpertSubsetKind::MaskOnes,
                    Tensor(MemorySpan{reinterpret_cast<std::byte*>(mask.data()), mask.size() * 4,
                                      MemoryKind::Cpu, -1},
                           DType::U32, {c.E})};

                CpuTopology topo;
                const CpuAffinity saved_aff = current_thread_affinity(topo);
                for (int w : opt.workers) {
                    const auto plan = plan_cpu_team(topo.info(), static_cast<std::uint32_t>(w));
                    const std::uint32_t eff_w = static_cast<std::uint32_t>(plan.worker_cpus.size());
                    // Create TaskPool while caller still holds full allowed affinity, then pin caller to rank 0.
                    std::unique_ptr<TaskPool> pool;
                    if (eff_w > 1U) {
                        TaskPoolOptions tp{};
                        tp.threads        = eff_w - 1U;
                        tp.queue_capacity = 64;
                        tp.worker_cpus.assign(plan.worker_cpus.begin() + 1, plan.worker_cpus.end());
                        pool = std::make_unique<TaskPool>(tp);
                    }
                    if (!plan.worker_cpus.empty()) {
                        const std::uint32_t c0 = plan.worker_cpus[0];
                        bind_current_thread(topo, std::span<const std::uint32_t>(&c0, 1));
                    }
                    CpuExecutionView exec{pool.get(), eff_w};
                    // Warm caches, branch predictors, and CPU boost clocks for ~50ms (matches sustained serving).
                    const auto warm_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
                    for (int i = 0; i < 5 || std::chrono::steady_clock::now() < warm_end; ++i) {
                        ws.reset();
                        cpu_routed_moe(tx, spec, exp, routes, subset, tout, ws, exec);
                    }
                    std::vector<double> samples;
                    constexpr int kReps = 20;
                    samples.reserve(kReps);
                    for (int i = 0; i < kReps; ++i) {
                        ws.reset();
                        const auto t0 = std::chrono::steady_clock::now();
                        cpu_routed_moe(tx, spec, exp, routes, subset, tout, ws, exec);
                        const auto t1 = std::chrono::steady_clock::now();
                        samples.push_back(
                            std::chrono::duration<double, std::micro>(t1 - t0).count());
                    }
                    if (pool) { pool->shutdown(); }
                    if (!saved_aff.empty()) { bind_current_thread(topo, saved_aff); }
                    std::sort(samples.begin(), samples.end());
                    TimingStats st{samples[samples.size() / 2], samples.front(),
                                   samples[(samples.size() * 95) / 100]};
                    char cname[64];
                    std::snprintf(cname, sizeof(cname), "%s_a%d_w%d", c.name, active, w);
                    char shape_buf[64];
                    std::snprintf(shape_buf, sizeof(shape_buf), "H%d_I%d_K%d", c.H, c.I, c.K);
                    const double bytes = active * per_e + T * (c.H * 6.0);
                    const double flops = 2.0 * T * active * (3.0 * c.H * c.I);
                    print_row(hw, bench_hw, audit, "cpu", cname, c.fmt, shape_buf, "same", T,
                              active, false, st, bytes, flops, c.gu_q);
                }
                if (!saved_aff.empty()) { bind_current_thread(topo, saved_aff); }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const Options opt = parse_args(argc, argv);

    DeviceContext dev(0);
    L2FlushContext flush(dev, opt.flush_mib << 20);
    flush.wake_clocks(dev);
    const HardwareRoofline bench_hw = detect_roofline(dev, &flush);
    MoeHwRoofline hw                = detect_moe_roofline(dev);
    hw.live_read_gbs                = bench_hw.live_read_gbs;
    AuditSummary audit{};

    std::printf("# Device: %s (%d SMs) | Spec BW: %.1f GB/s | Live Read BW: %.1f GB/s | "
                "Measured Copy BW: %.1f GB/s | Flush: %zu MiB (%.1fx L2) | "
                "Peak BF16/FP8/FP4: %.1f/%.1f/%.1f TFLOPS\n",
                hw.name.c_str(), hw.sm_count, hw.peak_bw_gbps, hw.live_read_gbs, hw.meas_bw_gbps,
                flush.bytes() >> 20, flush.l2_multiplier(), hw.peak_bf16_tf, hw.peak_fp8_tf,
                hw.peak_fp4_tf);
    std::puts("suite,case,format,shape,dist,T,unique_experts,cache,median_us,min_us,p95_us,"
              "eff_gbps,bw_pct,eff_tflops,tflops_pct,semantic_bytes,semantic_flops");
    std::fflush(stdout);

    if (want_suite(opt, "routing")) {
        run_suite_routing(dev, hw, bench_hw, audit, opt, flush);
    }

    const auto& caps = common::target_capabilities();
    auto cfg_supported = [&](const MoeBenchConfig& c) {
        if (!caps.supports_moe(c.gu_q, c.gu_l) || !caps.supports_moe(c.dn_q, c.dn_l)) {
            return false;
        }
        if (c.has_shared && !caps.supports_moe(c.shared_q, c.shared_l)) {
            return false;
        }
        return true;
    };

    if (want_suite(opt, "qwen4")) {
        const std::vector<MoeBenchConfig> cfgs = {
            {"qwen4", "qwen4_35b", "nvfp4", 2048, 512, 256, 8, QType::NVFP4, QType::NVFP4,
             QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::BatchedBlockScaleK16M128x4,
             ActivationPolicy::AllowA4, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             true, SharedExpertKind::Scaled, 512, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
             256},
            {"qwen4", "qwen4", "nvfp4", 2560, 640, 512, 10, QType::NVFP4, QType::NVFP4,
             QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::BatchedBlockScaleK16M128x4,
             ActivationPolicy::AllowA4, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             true, SharedExpertKind::Scaled, 640, QType::BF16, QuantLayout::Contiguous, 512},
            {"qwen4", "qwen4", "fp8_b128", 2560, 640, 512, 10,
             QType::FP8_E4M3FN_BLOCK128X128_BF16, QType::FP8_E4M3FN_BLOCK128X128_BF16,
             QuantLayout::BlockScaleM128K128, QuantLayout::BlockScaleM128K128,
             ActivationPolicy::AllowA8, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             true, SharedExpertKind::Scaled, 640, QType::BF16, QuantLayout::Contiguous, 512},
            {"qwen4", "qwen4_etp2", "fp8_b64", 2560, 320, 512, 10,
             QType::FP8_E4M3FN_BLOCK64X64_BF16, QType::FP8_E4M3FN_BLOCK64X64_BF16,
             QuantLayout::BlockScaleM64K64, QuantLayout::BlockScaleM64K64,
             ActivationPolicy::AllowA8, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             false, SharedExpertKind::None, 0, QType::BF16, QuantLayout::Contiguous, 512},
            {"qwen4", "qwen4", "bf16", 2560, 640, 512, 10, QType::BF16, QType::BF16,
             QuantLayout::Contiguous, QuantLayout::Contiguous, ActivationPolicy::A16Only,
             {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax, true,
             SharedExpertKind::Scaled, 640, QType::BF16, QuantLayout::Contiguous, 512},
        };
        for (const auto& c : cfgs) {
            if (cfg_supported(c) && want_case(opt, c.case_name) && want_format(opt, c.fmt_name)) {
                run_moe_config(dev, hw, bench_hw, audit, opt, c, flush);
            }
        }
    }

    if (want_suite(opt, "qwen35")) {
        const std::vector<MoeBenchConfig> cfgs = {
            {"qwen35", "qwen35", "q4_q5", 2048, 512, 256, 8, QType::Q4_G64_FP16, QType::Q5_G64_FP16,
             QuantLayout::RowSplit, QuantLayout::RowSplit, ActivationPolicy::A16Only,
             {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax, true,
             SharedExpertKind::Scaled, 512, QType::Q8_G32_FP16, QuantLayout::RowSplit, 256},
            {"qwen35", "qwen35", "q4_q6", 2048, 512, 256, 8, QType::Q4_G64_FP16, QType::Q6_G64_FP16,
             QuantLayout::RowSplit, QuantLayout::RowSplit, ActivationPolicy::A16Only,
             {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax, true,
             SharedExpertKind::Scaled, 512, QType::Q8_G32_FP16, QuantLayout::RowSplit, 256},
            {"qwen35", "qwen35", "q8_q8", 2048, 512, 256, 8, QType::Q8_G32_FP16, QType::Q8_G32_FP16,
             QuantLayout::RowSplit, QuantLayout::RowSplit, ActivationPolicy::A16Only,
             {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax, true,
             SharedExpertKind::Scaled, 512, QType::Q8_G32_FP16, QuantLayout::RowSplit, 256},
            {"qwen35", "qwen35", "bf16", 2048, 512, 256, 8, QType::BF16, QType::BF16,
             QuantLayout::Contiguous, QuantLayout::Contiguous, ActivationPolicy::A16Only,
             {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax, true,
             SharedExpertKind::Scaled, 512, QType::BF16, QuantLayout::Contiguous, 256},
            {"qwen35", "qwen35", "fp8_row", 2048, 512, 256, 8, QType::FP8_E4M3FN_ROW_BF16,
             QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, QuantLayout::RowScale,
             ActivationPolicy::AllowA8, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             true, SharedExpertKind::Scaled, 512, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
             256},
            {"qwen35", "qwen35", "fp8_b128", 2048, 512, 256, 8, QType::FP8_E4M3FN_BLOCK128X128_BF16,
             QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128,
             QuantLayout::BlockScaleM128K128, ActivationPolicy::AllowA8,
             {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax, true,
             SharedExpertKind::Scaled, 512, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 256},
            {"qwen35", "qwen35", "fp4_g256", 2048, 512, 256, 8, QType::FP4_E2M1_G256_FP32,
             QType::FP4_E2M1_G256_FP32, QuantLayout::RowGroupScale, QuantLayout::RowGroupScale,
             ActivationPolicy::AllowA8, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             true, SharedExpertKind::Scaled, 512, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
             256},
            {"qwen35", "qwen35", "int4_row", 2048, 512, 256, 8, QType::INT4_ROW_FP32,
             QType::INT4_ROW_FP32, QuantLayout::RowScale, QuantLayout::RowScale,
             ActivationPolicy::AllowA8, {MoeActivationKind::SwiGlu}, MoeRoutingKind::TopKSoftmax,
             true, SharedExpertKind::Scaled, 512, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
             256},
        };
        for (const auto& c : cfgs) {
            if (cfg_supported(c) && want_case(opt, c.case_name) && want_format(opt, c.fmt_name)) {
                run_moe_config(dev, hw, bench_hw, audit, opt, c, flush);
            }
        }
    }

    if (want_suite(opt, "glm5next")) {
        struct Recipe {
            const char* name;
            QType experts;
            QuantLayout layout;
            ActivationPolicy policy;
            QType shared;
            QuantLayout shared_layout;
        };
        const Recipe recipes[] = {
            {"nvfp4", QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
             ActivationPolicy::AllowA4, QType::Q8_G32_FP16, QuantLayout::RowSplit},
            {"fp8_b128", QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128,
             ActivationPolicy::AllowA8, QType::Q8_G32_FP16, QuantLayout::RowSplit},
            {"nvfp4_csf", QType::NVFP4_MUL, QuantLayout::Csf32, ActivationPolicy::AllowA4,
             QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128},
            {"nvfp4_mul_a16", QType::NVFP4_MUL, QuantLayout::BatchedBlockScaleK16M128x4,
             ActivationPolicy::A16Only, QType::MXFP8, QuantLayout::RowGroupScale},
        };
        for (bool ep : {false, true}) {
            const auto* name = ep ? "ep2" : "tp2";
            if (!want_case(opt, name)) { continue; }
            for (const auto& r : recipes) {
                if (!want_format(opt, r.name)) { continue; }
                const MoeBenchConfig cfg{
                    "glm5next", name, r.name, 4096, ep ? 2048 : 1024, 288, 8, r.experts, r.experts,
                    r.layout, r.layout, r.policy, {MoeActivationKind::ClampedSwiGlu, 10.0F},
                    MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1024,
                    r.shared, r.shared_layout, ep ? 144 : 288};
                run_moe_config(dev, hw, bench_hw, audit, opt, cfg, flush);
            }
        }
    }

    if (want_suite(opt, "glm")) {
        const std::vector<MoeBenchConfig> cfgs = {
            {"glm", "glm_ep2", "nvfp4", 4096, 2048, 288, 8, QType::NVFP4_MUL, QType::NVFP4_MUL,
             QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::BatchedBlockScaleK16M128x4,
             ActivationPolicy::AllowA4, {MoeActivationKind::ClampedSwiGlu, 7.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1024, QType::BF16,
             QuantLayout::Contiguous, 144},
            {"glm", "glm_ep2", "nvfp4_csf", 4096, 2048, 288, 8, QType::NVFP4_MUL, QType::NVFP4_MUL,
             QuantLayout::Csf32, QuantLayout::Csf32, ActivationPolicy::AllowA4,
             {MoeActivationKind::ClampedSwiGlu, 7.0F}, MoeRoutingKind::TopKSigmoid, true,
             SharedExpertKind::Unscaled, 1024, QType::BF16, QuantLayout::Contiguous, 144},
            {"glm", "glm_ep2", "bf16", 4096, 1536, 128, 8, QType::BF16, QType::BF16,
             QuantLayout::Contiguous, QuantLayout::Contiguous, ActivationPolicy::A16Only,
             {MoeActivationKind::ClampedSwiGlu, 7.0F}, MoeRoutingKind::TopKSigmoid, true,
             SharedExpertKind::Unscaled, 1024, QType::BF16, QuantLayout::Contiguous, 64},
            {"glm", "glm_ep2", "fp8_row", 4096, 2048, 288, 8, QType::FP8_E4M3FN_ROW_BF16,
             QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, QuantLayout::RowScale,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 7.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1024,
             QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 144},
            {"glm", "glm_ep2", "fp8_b128", 4096, 2048, 288, 8,
             QType::FP8_E4M3FN_BLOCK128X128_BF16, QType::FP8_E4M3FN_BLOCK128X128_BF16,
             QuantLayout::BlockScaleM128K128, QuantLayout::BlockScaleM128K128,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 7.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1024, QType::BF16,
             QuantLayout::Contiguous, 144},
            {"glm", "glm_ep2", "fp4_g256", 4096, 2048, 288, 8, QType::FP4_E2M1_G256_FP32,
             QType::FP4_E2M1_G256_FP32, QuantLayout::RowGroupScale, QuantLayout::RowGroupScale,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 7.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1024,
             QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 144},
            {"glm", "glm_ep2", "int4_row", 4096, 2048, 288, 8, QType::INT4_ROW_FP32,
             QType::INT4_ROW_FP32, QuantLayout::RowScale, QuantLayout::RowScale,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 7.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1024,
             QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 144},
        };
        for (const auto& c : cfgs) {
            if (cfg_supported(c) && want_case(opt, c.case_name) && want_format(opt, c.fmt_name)) {
                run_moe_config(dev, hw, bench_hw, audit, opt, c, flush);
            }
        }
    }

    if (want_suite(opt, "inkling")) {
        const std::vector<MoeBenchConfig> cfgs = {
            {"inkling", "inkling", "nvfp4", 2304, 1152, 128, 8, QType::NVFP4_MUL, QType::NVFP4_MUL,
             QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::BatchedBlockScaleK16M128x4,
             ActivationPolicy::AllowA4, {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 5.0F, 5.0F},
             MoeRoutingKind::TopKSoftmax, false, SharedExpertKind::None, 0, QType::BF16,
             QuantLayout::Contiguous, 128},
            {"inkling", "inkling", "mxfp8", 2304, 1152, 128, 8, QType::MXFP8, QType::MXFP8,
             QuantLayout::RowGroupScale, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8,
             {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 5.0F, 5.0F}, MoeRoutingKind::TopKSoftmax,
             false, SharedExpertKind::None, 0, QType::BF16, QuantLayout::Contiguous, 128},
        };
        for (const auto& c : cfgs) {
            if (cfg_supported(c) && want_case(opt, c.case_name) && want_format(opt, c.fmt_name)) {
                run_moe_config(dev, hw, bench_hw, audit, opt, c, flush);
            }
        }
    }

    if (want_suite(opt, "exl3")) {
        const std::vector<MoeBenchConfig> cfgs = {
            {"exl3", "main_etp2", "exl3_b3", 5120, 1152, 384, 6, QType::EXL3_MUL1_B3,
             QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_etp2", "exl3_b3_a16", 5120, 1152, 384, 6, QType::EXL3_MUL1_B3,
             QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::A16Only, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_etp2", "exl3_b2_b3", 5120, 1152, 384, 6, QType::EXL3_MUL1_B2,
             QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_etp2", "exl3_b2_b3_a16", 5120, 1152, 384, 6, QType::EXL3_MUL1_B2,
             QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::A16Only, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_etp2", "exl3_b3_b2", 5120, 1152, 384, 6, QType::EXL3_MUL1_B3,
             QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_etp2", "exl3_b2", 5120, 1152, 384, 6, QType::EXL3_MUL1_B2,
             QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_etp2", "exl3_b2_a16", 5120, 1152, 384, 6, QType::EXL3_MUL1_B2,
             QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::A16Only, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "main_full", "exl3_b3", 5120, 2304, 384, 6, QType::EXL3_MUL1_B3,
             QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 2304, QType::MXFP8,
             QuantLayout::RowGroupScale, 384},
            {"exl3", "dspark_etp2", "exl3_b4", 5120, 1152, 128, 3, QType::EXL3_MUL1_B4,
             QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 128},
            {"exl3", "dspark_etp2", "exl3_b4_a16", 5120, 1152, 128, 3, QType::EXL3_MUL1_B4,
             QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::A16Only, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 1152, QType::MXFP8,
             QuantLayout::RowGroupScale, 128},
            {"exl3", "dspark_full", "exl3_b4", 5120, 2304, 128, 3, QType::EXL3_MUL1_B4,
             QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
             ActivationPolicy::AllowA8, {MoeActivationKind::ClampedSwiGlu, 10.0F},
             MoeRoutingKind::TopKSigmoid, true, SharedExpertKind::Unscaled, 2304, QType::MXFP8,
             QuantLayout::RowGroupScale, 128},
        };
        for (const auto& c : cfgs) {
            if (want_case(opt, c.case_name) && want_format(opt, c.fmt_name)) {
                run_moe_config(dev, hw, bench_hw, audit, opt, c, flush);
            }
        }
    }

    if (want_suite(opt, "ep")) {
        if (want_case(opt, "observe")) { run_route_observation(dev, hw, bench_hw, audit, opt, flush); }
        if (opt.case_name != "observe" && caps.supports_moe(QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4)) {
            run_suite_ep(dev, hw, bench_hw, audit, opt, flush);
        }
    }

    if (want_suite(opt, "cpu")) {
        run_suite_cpu(hw, bench_hw, audit, opt);
    }

    print_audit_footer(flush, make_moe_measure_cfg(opt, opt.cache != "warm"), bench_hw, audit);
    return 0;
}
