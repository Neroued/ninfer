#pragma once
#include "fixture.cuh"

namespace ninfer::bench::ple {
struct GateConvFixture : GateFixture {
    bool update;
    DeviceBuffer scratch;
    MemoryArena workspace;
    DeviceBuffer kernel, weight, history, after, state_offsets, updated, normalized;
    std::unique_ptr<SavedBuffer> saved_residual, saved_history;

    GateConvFixture(const Options& o, int t)
        : GateFixture(o, t), update(o.op == "gate-conv-norm-update"),
          scratch(make_buffer(
              o.separate ? 0
                         : ops::ple_gate_conv_add_workspace_capacity_bytes(H, t, o.batch, update))),
          workspace(scratch.span()), kernel(make_bf16(4 * D, 107, -.25f, .25f)),
          weight(make_bf16(D, 109)), history(make_bf16(std::size_t(D) * 9 * o.batch, 113, -1, 1)),
          after(update && !o.inplace ? make_zeros(history.size()) : DeviceBuffer{}),
          state_offsets(make_state_offsets(o.batch, D)),
          updated(o.inplace ? DeviceBuffer{} : make_zeros(residual.size())),
          normalized(make_zeros(residual.size())) {
        if (o.inplace) saved_residual = std::make_unique<SavedBuffer>(residual);
        if (o.inplace && update) saved_history = std::make_unique<SavedBuffer>(history);
    }

    void restore(CudaExecutionView cuda) {
        if (saved_residual) saved_residual->restore(cuda);
        if (saved_history) saved_history->restore(cuda);
    }

    std::size_t logical_bytes() const {
        std::size_t bytes = normalized.size() * 2 + counts.size() * sizeof(int);
        bool active       = false;
        for (int n : counts) {
            active |= n > 0;
            bytes += std::size_t(n) * (4 * D + 2 * H);
            if (update)
                bytes += std::size_t(36) * D + 2 * sizeof(std::int64_t);
            else if (n)
                bytes += std::size_t(2) * D * (n + 3 * std::min(n, 3)) + sizeof(int) +
                         sizeof(std::int64_t);
        }
        return bytes + (active ? std::size_t(16) * D : 0);
    }

    void launch(CudaExecutionView cuda) {
        const int b = options.batch;
        auto h = activation(residual), y = activation(options.inplace ? residual : updated);
        const ops::PleBatchView batch{Tensor(valid.span(), DType::I32, {b})};
        const Tensor indices(state_offsets.span(), DType::I64, {b}),
            w(kernel.span(), DType::BF16, {D, 4});
        const ops::PleConvStateView before{history_view(history.span(), indices, D)};
        ops::PleConvNormOutput norm{Tensor(weight.span(), DType::BF16, {H, C}), 1e-6f,
                                    activation(normalized)};
        const auto state = [&] {
            return ops::PleConvStateView{
                history_view(options.inplace ? history.span() : after.span(), indices, D)};
        };
        if (options.separate) {
            auto u             = activation(gated);
            const auto records = window();
            ops::ple_gate(projection(), h, parameters(), batch, records, u, cuda);
            ops::ple_conv_add_norm(h, u, w, batch, before, records, norm.weight, norm.epsilon, y,
                                   norm.normalized, cuda);
            if (update)
                ops::ple_state_extract(before, {records.values, batch.valid_columns},
                                       batch.valid_columns, state(), {}, cuda);
        } else if (update) {
            ops::ple_gate_conv_add(projection(), h, parameters(), w, batch, before,
                                   ops::PleConvStateUpdate{state(), {}}, y, &norm, workspace, cuda);
        } else {
            ops::ple_gate_conv_add(projection(), h, parameters(), w, batch, before, window(), y,
                                   &norm, workspace, cuda);
        }
    }
};
} // namespace ninfer::bench::ple
