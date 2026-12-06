#include "ops/normalization/rmsnorm/launch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/normalization/rmsnorm/kernel/warp.cuh"
#include "ops/normalization/rmsnorm/kernel/cta.cuh"
#include "ops/normalization/rmsnorm/kernel/vector_cta.cuh"
#include "ops/normalization/rmsnorm/kernel/generic.cuh"
#include "ops/normalization/rmsnorm/kernel/vector.cuh"
#include "core/device.h"
#include "core/platform.h"

#include <stdexcept>

namespace ninfer::ops::detail::rmsnorm {
namespace {

template <Epilogue Kind, int Block, bool SaveInverse>
void launch_d128(const __nv_bfloat162* x, const __nv_bfloat162* weight, const __nv_bfloat162* gate,
                 __nv_bfloat162* out, std::int64_t rows, float eps, float* inverse,
                 cudaStream_t stream) {
    const auto blocks =
        static_cast<unsigned>((rows + Block / common::kWarpSize - 1) / (Block / common::kWarpSize));
    rmsnorm_d128_bf16x2_kernel<Kind, Block, SaveInverse>
        <<<blocks, Block, 0, stream>>>(x, weight, gate, out, rows, eps, inverse);
}

template <Epilogue Kind, bool SaveInverse = false>
void launch_instance(const Tensor& x, const Tensor& weight, const Tensor* gate, Tensor& out,
                     Tensor* inverse, Operands operands, float eps, Instance instance,
                     cudaStream_t stream) {
    const auto d    = operands.dimension;
    const auto rows = operands.rows;
    const auto* x2  = static_cast<const __nv_bfloat162*>(x.data);
    const auto* w2  = static_cast<const __nv_bfloat162*>(weight.data);
    const auto* g2  = gate ? static_cast<const __nv_bfloat162*>(gate->data) : nullptr;
    auto* out2      = static_cast<__nv_bfloat162*>(out.data);
    auto* saved     = SaveInverse ? static_cast<float*>(inverse->data) : nullptr;
    switch (instance) {
    case Instance::D1024Vector:
    case Instance::D4096Vector:
        if constexpr (Kind == Epilogue::Plain) {
            const auto* input = static_cast<const __nv_bfloat16*>(x.data);
            const auto* gain  = static_cast<const __nv_bfloat16*>(weight.data);
            auto* output      = static_cast<__nv_bfloat16*>(out.data);
            if (instance == Instance::D1024Vector)
                rmsnorm_vector_kernel<1024, 128, SaveInverse>
                    <<<static_cast<unsigned>(rows), 128, 0, stream>>>(input, gain, output, eps,
                                                                      saved);
            else
                rmsnorm_vector_kernel<4096, 256, SaveInverse>
                    <<<static_cast<unsigned>(rows), 256, 0, stream>>>(input, gain, output, eps,
                                                                      saved);
            return;
        }
        break;
    case Instance::D4096:
        if constexpr (Kind == Epilogue::Plain) {
            rmsnorm_cta_bf16x2_kernel<Kind, 512, 4, true, 4096, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, nullptr, out2, d, rows,
                                                                  eps, saved);
            return;
        }
        break;
    case Instance::D128Block128:
        if constexpr (is_gated<Kind> || Kind == Epilogue::Plain) {
            launch_d128<Kind, 128, SaveInverse>(x2, w2, g2, out2, rows, eps, saved, stream);
            return;
        }
        break;
    case Instance::D128Block256:
        if constexpr (is_gated<Kind>) {
            launch_d128<Kind, 256, SaveInverse>(x2, w2, g2, out2, rows, eps, saved, stream);
            return;
        }
        break;
    case Instance::D128Block512:
        if constexpr (is_gated<Kind>) {
            launch_d128<Kind, 512, SaveInverse>(x2, w2, g2, out2, rows, eps, saved, stream);
            return;
        }
        break;
    case Instance::D256:
        if constexpr (Kind == Epilogue::Offset) {
            rmsnorm_warp_bf16x2_kernel<Kind, 128, true, 256, SaveInverse>
                <<<static_cast<unsigned>((rows + 3) / 4), 128, 0, stream>>>(x2, w2, nullptr, out2,
                                                                            d, rows, eps, saved);
            return;
        }
        break;
    case Instance::D2048:
        if constexpr (Kind == Epilogue::Plain) {
            rmsnorm_d2048_bf16x2_kernel<Kind, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, g2, out2, rows, eps,
                                                                  saved);
            return;
        }
        break;
    case Instance::D5120:
        if constexpr (!is_gated<Kind>) {
            rmsnorm_cta_bf16x2_kernel<Kind, 256, 10, true, 5120, SaveInverse>
                <<<static_cast<unsigned>(rows), 256, 0, stream>>>(x2, w2, nullptr, out2, d, rows,
                                                                  eps, saved);
            return;
        }
        break;
    case Instance::D10240:
        if constexpr (Kind == Epilogue::Offset) {
            rmsnorm_cta_bf16x2_kernel<Kind, 512, 10, true, 10240, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, nullptr, out2, d, rows,
                                                                  eps, saved);
            return;
        }
        break;
    case Instance::D2048Vector:
    case Instance::D8192Vector:
    case Instance::D20480Block512:
    case Instance::D20480Block1024:
#if NINFER_TARGET_RTX5090
        if constexpr (!is_gated<Kind>) {
            const auto vector_cta = [&]<int D, int Block, int Words>() {
                rmsnorm_vector_cta_kernel<Kind, D, Block, Words, SaveInverse>
                    <<<static_cast<unsigned>(rows), Block, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const __nv_bfloat16*>(weight.data),
                        static_cast<__nv_bfloat16*>(out.data), eps, saved);
            };
            if (instance == Instance::D2048Vector)
                return vector_cta.template operator()<2048, 256, 4>();
            if (instance == Instance::D8192Vector)
                return vector_cta.template operator()<8192, 512, 4>();
            if (instance == Instance::D20480Block512)
                return vector_cta.template operator()<20480, 512, 4>();
            return vector_cta.template operator()<20480, 1024, 2>();
        }
#endif
        break;
    case Instance::Warp:
        if constexpr (is_gated<Kind>) {
            rmsnorm_warp_bf16x2_kernel<Kind, 512, false, 0, SaveInverse>
                <<<static_cast<unsigned>((rows + 15) / 16), 512, 0, stream>>>(x2, w2, g2, out2, d,
                                                                              rows, eps, saved);
            return;
        }
        break;
    case Instance::WarpPrefetch:
        rmsnorm_warp_bf16x2_kernel<Kind, 512, true, 0, SaveInverse>
            <<<static_cast<unsigned>((rows + 15) / 16), 512, 0, stream>>>(x2, w2, g2, out2, d, rows,
                                                                          eps, saved);
        return;
    case Instance::CtaMedium:
        rmsnorm_cta_bf16x2_kernel<Kind, 256, 6, true, 0, SaveInverse>
            <<<static_cast<unsigned>(rows), 256, 0, stream>>>(x2, w2, g2, out2, d, rows, eps,
                                                              saved);
        return;
    case Instance::CtaWide:
        if constexpr (is_gated<Kind>) {
            rmsnorm_cta_bf16x2_kernel<Kind, 512, 8, false, 0, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, g2, out2, d, rows, eps,
                                                                  saved);
            return;
        }
        break;
    case Instance::CtaWidePrefetch:
        rmsnorm_cta_bf16x2_kernel<Kind, 512, 8, true, 0, SaveInverse>
            <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, g2, out2, d, rows, eps,
                                                              saved);
        return;
    case Instance::Generic:
        rmsnorm_generic_kernel<Kind, SaveInverse><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr,
            static_cast<__nv_bfloat16*>(out.data), d, rows, eps, saved);
        return;
    }
    throw std::logic_error("rmsnorm: instance does not support selected epilogue");
}

} // namespace

void launch(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps, Epilogue kind,
            Tensor& out, Tensor* inverse, Operands operands, Instance instance,
            cudaStream_t stream) {
    switch (kind) {
    case Epilogue::Plain:
        if (inverse)
            launch_instance<Epilogue::Plain, true>(x, weight, gate, out, inverse, operands, eps,
                                                   instance, stream);
        else
            launch_instance<Epilogue::Plain>(x, weight, gate, out, nullptr, operands, eps, instance,
                                             stream);
        break;
    case Epilogue::Offset:
        if (inverse)
            launch_instance<Epilogue::Offset, true>(x, weight, gate, out, inverse, operands, eps,
                                                    instance, stream);
        else
            launch_instance<Epilogue::Offset>(x, weight, gate, out, nullptr, operands, eps,
                                              instance, stream);
        break;
    case Epilogue::SiluGated:
        launch_instance<Epilogue::SiluGated>(x, weight, gate, out, nullptr, operands, eps, instance,
                                             stream);
        break;
    case Epilogue::SigmoidGated:
        launch_instance<Epilogue::SigmoidGated>(x, weight, gate, out, nullptr, operands, eps,
                                                instance, stream);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::rmsnorm
