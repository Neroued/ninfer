#include "models/qwen4/execution/ple.h"
#include "models/qwen4/execution/workspace.h"

namespace ninfer::models::qwen4::execution {

void ple(const Tensor& embedding, const TextConfig& c, const PleParameters& p,
         const BatchView& batch, const ops::PleConvStateView& before,
         std::optional<ops::PleConvStateView> after, ops::PleConvRecordWindowView records,
         const HcParameters& next, Tensor& residual, Tensor& normalized, MemoryArena& arena,
         CudaExecutionView cuda, const PackedPrefillState* packed) {
    const auto h = dimension(c.hidden), streams = dimension(c.hc.streams);
    const auto channels = dimension(c.residual_width());
    auto scope          = arena.scope();
    const auto t = batch.tokens, b = batch.batch, m = t * b;
    auto buffers = workspace::ple(arena, c, m, packed != nullptr);
    {
        auto scratch = arena.scope();
        ops::linear(embedding.view({dimension(c.ple->embedding), m}), p.projection.weight,
                    buffers.projection, p.projection.policy, arena, cuda);
    }
    const auto parent = buffers.projection.view({dimension(c.residual_width() + c.hidden), t, b});
    Tensor key(parent.data, parent.device, DType::BF16, {h, streams, t, b});
    key.nb[2]            = parent.nb[1];
    key.nb[3]            = parent.nb[2];
    const auto value     = parent.slice(0, channels, h);
    auto residual_view   = residual.view({h, streams, t, b});
    auto normalized_view = normalized.view({h, streams, t, b});
    if (packed) {
        if (!records.values.data)
            records = {buffers.records.view({channels, t, b}), batch.record_offsets};
        auto gated = buffers.gated.view({h, streams, t, b});
        ops::ple_gate({key, value}, residual_view, p.gate, {batch.valid_columns}, records, gated,
                      cuda);
        const auto values = records.values.view({channels, m});
        ops::ple_conv_add_norm(residual_view, gated, p.convolution, packed->ragged, before, values,
                               next.norm, p.gate.rms_epsilon, residual_view, normalized_view, cuda);
        ops::ple_state_extract(before, values, packed->ragged, *after, cuda);
        return;
    }
    const ops::PleConvNormOutput norm{next.norm, p.gate.rms_epsilon, normalized_view};
    const std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate> destination =
        after ? std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{
                    ops::PleConvStateUpdate{*after, batch.live_rows}}
              : std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{records};
    ops::ple_gate_conv_add({key, value}, residual_view, p.gate, p.convolution,
                           {batch.valid_columns}, before, destination, residual_view, &norm, arena,
                           cuda);
}

} // namespace ninfer::models::qwen4::execution
