#include "ops/moe/routed_swiglu/cuda/nvfp4/rtx5090/softcap_tma.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh"

namespace ninfer::ops::detail::moe_routed::softcap::tma {

namespace contraction = moe_cuda::block_scaled::nvfp4::tma;
using clamped::nvfp4::ActivationScale;
using moe_cuda::block_scaled::SoftcappedActivation;

template <bool Gate, int Columns, int Features, int Stages, int RowWarps, int TokenWarps,
          bool Persistent = false>
using Shape = contraction::Shape<hidden, intermediate, top_k, SoftcappedActivation, false, Gate,
                                 Columns, Features, Stages, RowWarps, TokenWarps, Persistent>;

static_assert(Shape<true, 64, 128, 3, 4, 2>::product_scale_stride == product_scale_stride);

bool supports(const ExpertBankDeviceView& bank) {
    return contraction::affine(bank.gate_up, hidden, 2 * intermediate) &&
           contraction::affine(bank.down, intermediate, hidden);
}

void contract(bool gate, Schedule schedule, const ExpertMatrixDeviceView& bank,
              ActivationScale input_scale, ActivationScale product_scale,
              SoftcappedActivation activation, const clamped::Storage& storage,
              const float* coefficients, int jobs, int tokens, bool broadcast,
              CudaExecutionView execution) {
    const auto run = [&]<class S>() {
        contraction::launch<S>(bank, input_scale, product_scale, activation, storage, coefficients,
                               jobs, tokens, gate && broadcast, execution);
    };
    if (schedule == Schedule::Sm120Tma64) {
        if (gate)
            run.template operator()<Shape<true, 64, 128, 3, 4, 2>>();
        else
            run.template operator()<Shape<false, 64, 128, 4, 4, 2>>();
    } else if (gate) {
        // Short prefills benefit from more CTAs on the few experts with work.
        constexpr int persistent_gate_tokens = 1024;
        if (tokens >= persistent_gate_tokens)
            run.template operator()<Shape<true, 128, 128, 3, 4, 4, true>>();
        else
            run.template operator()<Shape<true, 128, 96, 3, 3, 4>>();
    } else {
        run.template operator()<Shape<false, 128, 192, 3, 3, 4>>();
    }
}

} // namespace ninfer::ops::detail::moe_routed::softcap::tma
