#include "core/platform.h"
#include "ops/linear/swiglu/dispatch.h"
#include "ops/linear/swiglu/fp8_block/dispatch.h"
#include "ops/linear/swiglu/mxfp8/dispatch.h"
#include "ops/linear/swiglu/nvfp4_mul/dispatch.h"
#include <stdexcept>

namespace ninfer::ops::detail {
#if NINFER_TARGET_SPARK
LinearSwiGluLaunch select_q8_swiglu_spark_n12288_k2048(int tokens);
#endif
void validate_swiglu_geometry(QType type, int rows, int k, bool clamped) {
    if (type == QType::MXFP8) {
        (void)select_mxfp8_swiglu_route(rows, k, 1, LinearPolicy::A16Only);
        return;
    }
    if (type == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        (void)select_fp8_block_swiglu_launch(rows, k, 1, LinearPolicy::A16Only);
        return;
    }
    if (type == QType::NVFP4_MUL) {
        (void)select_nvfp4_mul_swiglu_launch(rows, k, LinearPolicy::A16Only);
        return;
    }
    if (clamped) {
#if NINFER_TARGET_SPARK
        if (type == QType::BF16 && rows == 20480 && k == 4096) return;
        if (type == QType::NVFP4 && rows == 12288 && k == 4096) return;
        if ((type == QType::BF16 || type == QType::Q8_G32_FP16) && rows == 2048 && k == 4096)
            return;
#endif
        throw std::invalid_argument("linear_swiglu: unsupported clamped geometry");
    }
#if NINFER_TARGET_RTX5090
    if (type == QType::BF16 && rows == 18432 && k == 2304) return;
    if (type == QType::NVFP4 && rows == 28672 && k == 5120) return;
#endif
#if NINFER_TARGET_SPARK
    if (type == QType::BF16 && rows == 20480 && k == 4096) return;
    if (type == QType::BF16 && rows == 12288 && k == 4096) return;
    if (type == QType::NVFP4 && rows == 12288 && k == 4096) return;
    if ((type == QType::BF16 || type == QType::Q8_G32_FP16) && rows == 2048 && k == 4096) return;
#endif
    if (type == QType::Q8_G32_FP16 && rows == 12288 && k == 2048) return;
    if (rows == 34816 && k == 5120 &&
        (type == QType::Q4_G64_FP16 || type == QType::Q8_G32_FP16 ||
         type == QType::FP8_E4M3FN_ROW_BF16 || type == QType::NVFP4))
        return;
    throw std::invalid_argument("linear_swiglu: unsupported weight geometry");
}

LinearSwiGluLaunch select_q8_linear_swiglu(int rows, int k, int tokens) {
    if (tokens > 0) {
#if NINFER_TARGET_SPARK
        if (rows == 12288 && k == 2048) return select_q8_swiglu_spark_n12288_k2048(tokens);
#else
        if (rows == 12288 && k == 2048) return select_q8_swiglu_n12288_k2048(tokens);
#endif
        if (rows == 34816 && k == 5120) return select_q8_swiglu_n34816_k5120(tokens);
    }
    throw std::invalid_argument("q8 linear_swiglu: unsupported shape or token extent");
}

void bf16_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out, float limit,
                                 bool clamped, cudaStream_t stream) {
#if NINFER_TARGET_RTX5090
    if (!clamped && weight.n == 18432 && weight.k == 2304)
        return launch_bf16_swiglu_n18432_k2304(x, weight, out, stream);
#endif
#if NINFER_TARGET_SPARK
    if (!clamped && weight.n == 12288 && weight.k == 4096)
        return launch_bf16_swiglu_n12288_k4096(x, weight, out, stream);
    if (weight.n == 2048 && weight.k == 4096)
        return launch_bf16_swiglu_n2048_k4096(x, weight, out, limit, clamped, stream);
    if (weight.n == 20480 && weight.k == 4096)
        return launch_bf16_swiglu_n20480_k4096(x, weight, out, limit, clamped, stream);
#endif
    throw std::invalid_argument("linear_swiglu: unsupported BF16 geometry");
}

void q8_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, float limit,
                               bool clamped, cudaStream_t stream) {
#if NINFER_TARGET_SPARK
    if (w.n == 2048 && w.k == 4096)
        return launch_q8_swiglu_n2048_k4096(x, w, out, limit, clamped, stream);
#endif
    if (clamped) throw std::invalid_argument("q8 linear_swiglu: unsupported clamped geometry");
    select_q8_linear_swiglu(w.n, w.k, x.ne[1])(x, w, out, stream);
}
} // namespace ninfer::ops::detail
