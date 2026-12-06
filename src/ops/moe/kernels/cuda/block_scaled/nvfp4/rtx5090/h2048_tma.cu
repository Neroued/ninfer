#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_internal.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_activation.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

namespace contraction = block_scaled::nvfp4::tma;
constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;

template <bool Gate, int Columns, int Features, int Stages, int RowWarps, int TokenWarps,
          bool Persistent = false, int Step = 128, bool Coalesced = false>
using TmaShape = contraction::Shape<H, I, K, ExpertProduct, true, Gate, Columns, Features, Stages,
                                    RowWarps, TokenWarps, Persistent, Step, Coalesced>;

} // namespace

bool supports_h2048(const ExpertBankDeviceView& bank) {
    return contraction::affine(bank.gate_up, H, 2 * I) && contraction::affine(bank.down, I, H);
}

void contract_h2048(bool gate, int columns, const ExpertMatrixDeviceView& bank, float input_divisor,
                    float product_divisor, const grouped::Storage& storage,
                    const float* coefficients, int jobs, int tokens, CudaExecutionView execution) {
    const auto run = [&]<class S>() {
        constexpr auto promotion    = S::gate || !S::persistent ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                                : CU_TENSOR_MAP_L2_PROMOTION_NONE;
        constexpr int blocks_per_sm = S::gate && S::columns == 160 ? 1 : 2;
        contraction::launch<S, promotion, blocks_per_sm>(
            bank, {nullptr, input_divisor}, {nullptr, product_divisor}, {}, storage, coefficients,
            jobs, tokens, gate, execution);
    };
    if (columns == 160) {
        if (gate)
            run.template operator()<TmaShape<true, 160, 64, 2, 2, 5, true, 256>>();
        else
            run.template operator()<TmaShape<false, 160, 128, 2, 4, 2, true, 128, true>>();
    } else if (columns == 128) {
        if (gate)
            run.template operator()<TmaShape<true, 128, 64, 2, 2, 4, true, 256>>();
        else
            run.template operator()<TmaShape<false, 128, 128, 2, 4, 2, true, 256, true>>();
    } else if (columns == 32) {
        if (gate)
            run.template operator()<TmaShape<true, 32, 64, 2, 2, 1>>();
        else
            run.template operator()<TmaShape<false, 32, 128, 2, 4, 1>>();
    } else {
        if (gate)
            run.template operator()<TmaShape<true, 64, 64, 3, 2, 2, true>>();
        else
            run.template operator()<TmaShape<false, 64, 128, 2, 4, 2>>();
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
