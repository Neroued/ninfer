#include "ninfer/ops/ple.h"
#include "ops/ple/conv_kernel.cuh"
#include "core/platform.h"

namespace ninfer::ops::detail::ple {
namespace {

inline ConvArguments conv_arguments(const Tensor& residual, const Tensor& gated,
                                    const Tensor& kernel, const PleBatchView& batch,
                                    const ConstPleConvStateView& before,
                                    const PleConvRecordWindowView& current, Tensor& updated,
                                    const Tensor* norm, float epsilon, Tensor* normalized) {
    return {static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(gated.data),
            static_cast<const __nv_bfloat16*>(kernel.data),
            common::operand::state_field_base<const __nv_bfloat16>(before.history),
            static_cast<const __nv_bfloat16*>(current.values.data),
            norm ? static_cast<const __nv_bfloat16*>(norm->data) : nullptr,
            static_cast<__nv_bfloat16*>(updated.data),
            normalized ? static_cast<__nv_bfloat16*>(normalized->data) : nullptr,
            static_cast<const std::int32_t*>(batch.valid_columns.data),
            static_cast<const std::int32_t*>(current.offsets.data),
            static_cast<const std::int64_t*>(before.history.records.byte_offsets.data),
            residual.ne[0] * kStreams,
            current.values.nb[1] / 2,
            current.values.nb[2] / 2,
            residual.ne[2],
            residual.ne[3],
            epsilon};
}

inline unsigned conv_grid(std::int64_t count) {
    return static_cast<unsigned>(count < 65535 ? count : 65535);
}

template <int Features, bool Ragged>
void launch_tiled_conv(const ConvArguments& a, cudaStream_t stream) {
    const auto tiles = (std::int64_t(a.tokens) + 7) / 8;
    conv_add_tiled_kernel<Features, 128, 2, 8, Ragged>
        <<<conv_grid(tiles * a.batch * (Features * kStreams / 256)), 128, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int Features, int Block, int Width, bool Ragged>
void launch_conv_add(const ConvArguments& a, cudaStream_t stream) {
    const auto columns = std::int64_t(a.tokens) * a.batch;
    conv_add_kernel<Features, Block, Width, Ragged>
        <<<conv_grid(columns * (Features * kStreams / 256)), Block, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int Features, int Block, int Width, bool Ragged>
void launch_conv_norm(const ConvArguments& a, cudaStream_t stream) {
    const auto groups = std::int64_t(a.tokens) * a.batch * kStreams;
    conv_norm_kernel<Features, Block, Width, Ragged><<<conv_grid(groups), Block, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

using ConvLaunch = void (*)(const ConvArguments&, cudaStream_t);

template <int Features, bool Ragged>
ConvLaunch select_conv(const ConvArguments& a, int width, int multiprocessors) {
    const auto columns = std::int64_t(a.tokens) * a.batch;
    if (a.normalized) {
        if (width == 1) return launch_conv_norm<Features, 256, 1, Ragged>;
#if NINFER_TARGET_SPARK
        if (columns * kStreams <= 2LL * multiprocessors)
            return launch_conv_norm<Features, 512, 2, Ragged>;
        if (columns >= 1024 && width >= 4) return launch_conv_norm<Features, 512, 4, Ragged>;
#else
        if constexpr (Features == kFeatures160)
            if (width >= 8) return launch_conv_norm<Features, 512, 8, Ragged>;
        if (width >= 4) return launch_conv_norm<Features, 512, 4, Ragged>;
        if (columns * kStreams <= 2LL * multiprocessors)
            return launch_conv_norm<Features, 512, 2, Ragged>;
#endif
        return launch_conv_norm<Features, 256, 2, Ragged>;
    }
    if (width >= 2 && a.tokens >= 128) return launch_tiled_conv<Features, Ragged>;
    return width >= 2 ? launch_conv_add<Features, 128, 2, Ragged>
                      : launch_conv_add<Features, 256, 1, Ragged>;
}

template <int Features>
ConvLaunch select_conv_width(const ConvArguments& args, int width, int sms) {
    return args.token_to_seq ? select_conv<Features, true>(args, width, sms)
                             : select_conv<Features, false>(args, width, sms);
}

void execute_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated,
                  const Tensor* norm_weight, float epsilon, Tensor* normalized,
                  CudaExecutionView execution, const RaggedSequenceView* ragged = nullptr) {
    validate_conv(residual, gated, kernel, batch, before, current, updated, norm_weight, epsilon,
                  normalized, execution, ragged);
    auto args          = conv_arguments(residual, gated, kernel, batch, before, current, updated,
                                        norm_weight, epsilon, normalized);
    const auto aligned = [&](int bytes) {
        return vector_aligned(kernel, bytes) && vector_aligned(current.values, bytes) &&
               field_aligned(before.history, bytes) &&
               (!norm_weight || vector_aligned(*norm_weight, bytes));
    };
    const int width = norm_weight && aligned(16)  ? 8
                      : norm_weight && aligned(8) ? 4
                      : aligned(4)                ? 2
                                                  : 1;
    if (ragged && ragged->num_seqs() > 1) {
        args.cu_seqlens   = static_cast<const std::int32_t*>(ragged->cu_seqlens.data);
        args.token_to_seq = static_cast<const std::int32_t*>(ragged->token_to_seq.data);
    }
    const int sms     = execution.multiprocessor_count();
    const auto launch = residual.ne[0] == kFeatures128
                            ? select_conv_width<kFeatures128>(args, width, sms)
                            : select_conv_width<kFeatures160>(args, width, sms);
    launch(args, execution.stream());
}
} // namespace
} // namespace ninfer::ops::detail::ple

namespace ninfer::ops {

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  CudaExecutionView execution) {
    detail::ple::execute_conv(residual, gated_value, kernel, batch, before, current,
                              updated_residual, nullptr, 0, nullptr, execution);
}

void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const PleConvRecordWindowView& current, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution) {
    detail::ple::execute_conv(residual, gated_value, kernel, batch, before, current,
                              updated_residual, &next_hc_norm_weight, next_hc_epsilon, &normalized,
                              execution);
}

namespace {
void ragged_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                 const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                 const Tensor& current, Tensor& updated, const Tensor* norm, float epsilon,
                 Tensor* normalized, CudaExecutionView execution) {
    common::operand::ragged_sequence(ragged, "ple_conv_add", execution.device());
    const auto offset = ragged.num_seqs() == 1 ? ragged.cu_seqlens.slice(0, 0, 1) : Tensor{};
    detail::ple::execute_conv(residual, gated, kernel, {ragged.seq_lengths}, before,
                              {current, offset}, updated, norm, epsilon, normalized, execution,
                              &ragged);
}
} // namespace

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                  const Tensor& current_values, Tensor& updated_residual,
                  CudaExecutionView execution) {
    ragged_conv(residual, gated_value, kernel, ragged, before, current_values, updated_residual,
                nullptr, 0, nullptr, execution);
}

void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                       const Tensor& current_values, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution) {
    ragged_conv(residual, gated_value, kernel, ragged, before, current_values, updated_residual,
                &next_hc_norm_weight, next_hc_epsilon, &normalized, execution);
}

} // namespace ninfer::ops
