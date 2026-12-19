#include "backend.h"
#include "common/quant/nvfp4.h"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"
#include <cublasLt.h>

namespace ninfer::ops::bench {
namespace {
using namespace sm12x;

void check(cublasStatus_t code, const char* operation) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with cuBLASLt status " +
                                 std::to_string(int(code)));
}

#define LT_CHECK(call) check((call), #call)

struct Matmul {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t a{}, b{}, out{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t result{};

    template <class T>
    void set(cublasLtMatmulDescAttributes_t attr, T value) {
        LT_CHECK(cublasLtMatmulDescSetAttribute(desc, attr, &value, sizeof(T)));
    }

    ~Matmul() {
        auto destroy = [](cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "cuBLASLt cleanup failed (%d)\n", int(status));
                std::terminate();
            }
        };
        if (pref) destroy(cublasLtMatmulPreferenceDestroy(pref));
        if (out) destroy(cublasLtMatrixLayoutDestroy(out));
        if (b) destroy(cublasLtMatrixLayoutDestroy(b));
        if (a) destroy(cublasLtMatrixLayoutDestroy(a));
        if (desc) destroy(cublasLtMatmulDescDestroy(desc));
        if (handle) destroy(cublasLtDestroy(handle));
    }
};

__global__ void convert_scales(const void* input, float* output, bool bf16, int rows, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * groups) {
        const int row = i / groups, group = i % groups;
        output[group * rows + row] =
            bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(input)[i])
                 : static_cast<const float*>(input)[i];
    }
}

// The library requires 128-row by four-scale tiles on both inputs. Row-major
// scales use the same swizzle for groups of 16 FP4 or 32 FP8 values.
__global__ void tile_scales(const uint8_t* input, uint8_t* output, int rows, int groups,
                            int padded_groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i / padded_groups, g = i % padded_groups;
    if (r < ((rows + 127) / 128) * 128)
        output[common::nvfp4_scale_byte_offset(r, g, padded_groups * 16)] =
            r < rows && g < groups ? input[r * groups + g] : 0;
}

// SM120 may expose raw FP8 MMA while refusing outer-vector and 128x128
// scale modes. Keep the scale multiplication and accumulation inside timing.
__global__ void scaled_partial(const float* raw, const float* a, const float* b, float* acc,
                               __nv_bfloat16* output, int rows, int tokens, int part, int parts,
                               bool block) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * tokens) return;
    const int r = idx % rows, t = idx / rows;
    const float sa  = block ? a[part * ((rows + 127) / 128) + r / 128] : a[r];
    const float sb  = b[part * tokens + t];
    const float sum = fmaf(raw[idx], sa * sb, part ? acc[idx] : 0.f);
    if (part + 1 == parts)
        output[idx] = __float2bfloat16_rn(sum);
    else
        acc[idx] = sum;
}
} // namespace

double measure_external(const DeviceContext& dev, const Tensor& x, const Weight& w, Tensor& y,
                        const MeasureConfig& cfg, const L2FlushContext& flush, bool prequantized) {
    const int m = w.n, k = w.k, n = x.ne[1];
    const auto stream = cuda_stream_of(dev.compute_view());
    const bool bf     = w.qtype == QType::BF16;
    const bool row    = w.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const bool block  = w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
                       w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16;
    const bool mx = w.qtype == QType::MXFP8;
    const bool nv = w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL;
    if (!bf && !row && !block && !mx && !nv)
        throw std::invalid_argument("no cuBLASLt format for this weight");
    const auto type = bf ? CUDA_R_16BF : nv ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    Matmul mm;
    LT_CHECK(cublasLtCreate(&mm.handle));
    LT_CHECK(cublasLtMatmulDescCreate(&mm.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    mm.set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    mm.set(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
    LT_CHECK(cublasLtMatrixLayoutCreate(&mm.a, type, k, m, k));
    LT_CHECK(cublasLtMatrixLayoutCreate(&mm.b, type, k, n, k));
    LT_CHECK(cublasLtMatrixLayoutCreate(&mm.out, CUDA_R_16BF, m, n, m));
    LT_CHECK(cublasLtMatmulPreferenceCreate(&mm.pref));
    constexpr std::size_t size = 32ULL << 20;
    DeviceBuffer scratch(dev.device_id(), size);
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(mm.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &size, sizeof(size)));
    const auto padded = [](int v) { return common::round_up(v, 128); };
    const int groups = k / (nv ? 16 : 32), pg = common::round_up(groups, 4);
    DeviceBuffer packed, sa, sb;
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    const void* b     = x.data;
    const void* as    = w.scales;
    const void* bs    = nullptr;
    float alpha = 1, beta = 0;
    auto tile = [&](const void* src, DeviceBuffer& dst, int rows) {
        tile_scales<<<(padded(rows) * pg + 255) / 256, 256, 0, stream>>>(
            static_cast<const uint8_t*>(src), reinterpret_cast<uint8_t*>(dst.data()), rows, groups,
            pg);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!bf) {
        const auto bytes = row     ? fp8_row::fp8_a8_packet_bytes(n, k)
                           : block ? fp8_block::fp8_block_a8_packet_bytes(n, k)
                           : mx    ? mxfp8::mxfp8_a8_packet_bytes(n, k)
                                   : nvfp4::nvfp4_a4_packet_bytes(n, k, nvfp4::Nvfp4ScaleLayout::RowMajor);
        packed = DeviceBuffer(dev.device_id(), bytes);
        b               = packed.data();
        const auto mode = row     ? CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
                          : block ? CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F
                          : mx    ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
                                  : CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        mm.set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, mode);
        mm.set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
               block ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F : mode);
        if (row || block) {
            const int rows    = block ? common::div_up(m, 128) : m;
            const int columns = block ? k / 128 : 1;
            sa                = DeviceBuffer(dev.device_id(), std::size_t(rows) * columns * 4);
            convert_scales<<<(rows * columns + 255) / 256, 256, 0, stream>>>(
                w.scales, reinterpret_cast<float*>(sa.data()), w.scale_dtype == DType::BF16, rows,
                columns);
            CUDA_CHECK(cudaGetLastError());
            as = sa.data();
            bs = row ? fp8_row::bind_fp8_a8_packet_storage(packed.span(), n, k).scales
                     : fp8_block::bind_fp8_block_a8_packet_storage(packed.span(), n, k).scales;
        } else {
            if (mx) {
                sa = DeviceBuffer(dev.device_id(), std::size_t(padded(m)) * pg);
                tile(w.scales, sa, m);
                as = sa.data();
            } else {
                alpha = (w.qtype == QType::NVFP4 ? 1.f / w.weight_scale : w.weight_scale) /
                        w.input_scale;
            }
            sb = DeviceBuffer(dev.device_id(), std::size_t(padded(n)) * pg);
            bs = sb.data();
        }
        mm.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, as);
        mm.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, bs);
    }
    auto quantize = [&] {
        if (row)
            fp8_row::launch_fp8_a8_quantize(
                input, n, k, fp8_row::bind_fp8_a8_packet_storage(packed.span(), n, k), stream);
        if (block)
            fp8_block::launch_fp8_block_a8_quantize(
                input, n, k, fp8_block::bind_fp8_block_a8_packet_storage(packed.span(), n, k),
                stream);
        if (mx) {
            const auto packet = mxfp8::bind_mxfp8_a8_packet_storage(packed.span(), n, k);
            mxfp8::launch_mxfp8_a8_quantize_bf16(input, k, n, packet, stream);
            tile(packet.scales, sb, n);
        }
        if (nv) {
            constexpr auto layout = nvfp4::Nvfp4ScaleLayout::RowMajor;
            const auto packet = nvfp4::bind_nvfp4_a4_packet_storage(packed.span(), n, k, layout);
            nvfp4::launch_nvfp4_a4_quantize(input, n, k, w.input_scale, packet, layout, stream);
            tile(packet.scales, sb, n);
        }
    };
    if (prequantized) quantize();
    auto select = [](Matmul& op) {
        int returned = 0;
        auto rc = cublasLtMatmulAlgoGetHeuristic(op.handle, op.desc, op.a, op.b, op.out, op.out,
                                                 op.pref, 1, &op.result, &returned);
        if (rc != CUBLAS_STATUS_SUCCESS) return rc;
        return returned ? op.result.state : CUBLAS_STATUS_NOT_SUPPORTED;
    };
    const auto status = select(mm);
    if ((row || block) && status == CUBLAS_STATUS_NOT_SUPPORTED) {
        const int parts = block ? k / 128 : 1;
        std::fprintf(stderr,
                     "[cuBLASLt] native %s scale mode unsupported (status %d), "
                     "timing %d FP8 matmul(s) with FP32 scale and reduction\n",
                     block ? "block" : "row", int(status), parts);
        Matmul core;
        LT_CHECK(cublasLtCreate(&core.handle));
        LT_CHECK(cublasLtMatmulDescCreate(&core.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        core.set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
        core.set(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
        LT_CHECK(cublasLtMatrixLayoutCreate(&core.a, type, k / parts, m, k));
        LT_CHECK(cublasLtMatrixLayoutCreate(&core.b, type, k / parts, n, k));
        LT_CHECK(cublasLtMatrixLayoutCreate(&core.out, CUDA_R_32F, m, n, m));
        LT_CHECK(cublasLtMatmulPreferenceCreate(&core.pref));
        LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
            core.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &size, sizeof(size)));
        LT_CHECK(select(core));
        const auto plane = std::size_t(m) * n * sizeof(float);
        DeviceBuffer temp(dev.device_id(), plane * (parts > 1 ? 2 : 1));
        auto* raw = reinterpret_cast<float*>(temp.data());
        return measure_op(dev, cfg, flush,
                          [&] {
                              if (!prequantized) quantize();
                              for (int part = 0; part < parts; ++part) {
                                  LT_CHECK(cublasLtMatmul(
                                      core.handle, core.desc, &alpha,
                                      static_cast<const uint8_t*>(w.qdata) + part * 128, core.a,
                                      static_cast<const uint8_t*>(b) + part * 128, core.b, &beta,
                                      raw, core.out, raw, core.out, &core.result.algo,
                                      scratch.data(), size, stream));
                                  scaled_partial<<<(m * n + 255) / 256, 256, 0, stream>>>(
                                      raw, static_cast<const float*>(as),
                                      static_cast<const float*>(bs), raw + std::size_t(m) * n,
                                      static_cast<__nv_bfloat16*>(y.data), m, n, part, parts,
                                      block);
                                  CUDA_CHECK(cudaGetLastError());
                              }
                          })
            .median_us;
    }
    LT_CHECK(status);
    return measure_op(dev, cfg, flush,
                      [&] {
                          if (!prequantized) quantize();
                          LT_CHECK(cublasLtMatmul(mm.handle, mm.desc, &alpha, w.qdata, mm.a, b,
                                                  mm.b, &beta, y.data, mm.out, y.data, mm.out,
                                                  &mm.result.algo, scratch.data(), size, stream));
                      })
        .median_us;
}
} // namespace ninfer::ops::bench
