#include "deepseek_v41/execution/engram.h"

#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/residual/engram.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {

std::size_t engram_injection_workspace_bytes(const DeepSeekV41Config& cfg,
                                             const EngramLayerWeights& w, std::int32_t max_tokens,
                                             bool column_sharded) {
    if (!cfg.text.engram.present || !w.present || max_tokens <= 0) { return 0U; }
    const std::int32_t H    = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t S    = static_cast<std::int32_t>(cfg.text.mhc.streams);
    const std::int32_t cols = static_cast<std::int32_t>(cfg.text.engram.num_hash_cols());
    const std::int32_t dim  = static_cast<std::int32_t>(cfg.text.engram.head_dim);
    const std::int32_t rb   = static_cast<std::int32_t>(ops::kEngramMxfp8RowBytes);

    SizingArena a;
    if (column_sharded) {
        // stage_for_compute AllGather scratch + merged full-column output
        (void)a.alloc_tensor(DType::U8, {rb, cols, max_tokens});
        (void)a.alloc_tensor(DType::U8, {rb, cols, max_tokens});
    }
    (void)a.alloc_tensor(DType::BF16, {cols * dim, max_tokens}); // dequantized BF16
    (void)a.alloc_tensor(DType::BF16, {(S + 1) * H, max_tokens}); // kv_proj
    (void)a.alloc_bytes(ops::linear_workspace_capacity_bytes(
        w.wkv.weight.qtype, w.wkv.weight.layout, w.wkv.weight.n, w.wkv.weight.k, w.wkv.policy, 1,
        max_tokens));
    (void)a.alloc_tensor(DType::BF16, {S * H, max_tokens}); // key
    (void)a.alloc_tensor(DType::BF16, {H, max_tokens});     // value
    return a.peak_bytes();
}

void run_engram_injection_staged(const DeepSeekV41Config& cfg, const EngramLayerWeights& w,
                                 const Tensor& packed_rows, const Tensor& active_mask,
                                 Tensor& residual, WorkspaceArena& ws, const ExecutionView& exec) {
    if (!w.present) { return; }
    const std::int32_t H    = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t S    = static_cast<std::int32_t>(cfg.text.mhc.streams);
    const std::int32_t T    = residual.ne[2];
    const std::int32_t cols = static_cast<std::int32_t>(cfg.text.engram.num_hash_cols());
    const std::int32_t dim  = static_cast<std::int32_t>(cfg.text.engram.head_dim);
    if (T <= 0) { return; }

    auto scope = ws.scope();
    Tensor dequant_bf16 = ws.alloc_tensor(DType::BF16, {cols * dim, T});
    ops::engram_mxfp8_dequant(packed_rows, cols, dim, dequant_bf16, exec);

    Tensor kv_out = ws.alloc_tensor(DType::BF16, {(S + 1) * H, T});
    {
        auto lsc = ws.scope();
        ops::linear(dequant_bf16, w.wkv.weight, kv_out, w.wkv.policy, ws, exec);
    }

    Tensor key_flat = ws.alloc_tensor(DType::BF16, {S * H, T});
    Tensor value    = ws.alloc_tensor(DType::BF16, {H, T});
    const std::array<Tensor, 2> split_outs{key_flat, value};
    ops::split_features(kv_out, split_outs, exec);

    Tensor key_3d = key_flat.view({H, S, T});
    const ops::EngramGateParams gate_params{
        .norm_epsilon  = cfg.text.norm_epsilon,
        .dot_clamp_min = 1e-6F,
    };
    ops::engram_gated_residual(key_3d, value, w.qk_weight, residual, active_mask, gate_params,
                               residual, exec);
}

void run_engram_injection(const DeepSeekV41Config& cfg, const EngramLayerWeights& w,
                          const common::ngram::LayerView& layer_view, const Tensor& active_mask,
                          comm::CollectiveGroup* shard_group, Tensor& residual,
                          WorkspaceArena& ws, const ExecutionView& exec) {
    if (!w.present) { return; }
    const std::int32_t T    = residual.ne[2];
    const std::int32_t cols = static_cast<std::int32_t>(cfg.text.engram.num_hash_cols());
    const std::int32_t rb   = static_cast<std::int32_t>(ops::kEngramMxfp8RowBytes);
    if (T <= 0) { return; }

    auto scope = ws.scope();
    const bool col_sharded =
        static_cast<std::uint32_t>(layer_view.rows.ne[1]) != layer_view.columns;
    MemorySpan ag_scratch{};
    MemorySpan ag_merged{};
    if (col_sharded) {
        ag_scratch = ws.alloc_tensor(DType::U8, {rb, cols, T}).memory_span();
        ag_merged  = ws.alloc_tensor(DType::U8, {rb, cols, T}).memory_span();
    }
    const Tensor packed_rows =
        common::ngram::stage_for_compute(layer_view, exec, shard_group, ag_scratch, ag_merged);
    run_engram_injection_staged(cfg, w, packed_rows, active_mask, residual, ws, exec);
}

} // namespace ninfer::models::deepseek_v41
