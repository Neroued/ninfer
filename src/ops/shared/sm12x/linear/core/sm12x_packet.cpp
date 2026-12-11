#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/core/sm12x_route.h"

#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/operands.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "shared/sm12x/linear/q8/q8_pool.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"
#include "shared/sm12x/linear/q4/q4_pool.cuh"
#include "shared/sm12x/linear/q5/q5_pool.cuh"
#include "shared/sm12x/linear/q6/q6_pool.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x {

using namespace detail;
using common::encode_packet_tag;
using common::kPktTagBf16Alias;
using common::kPktTagBf16Copy;
using common::kPktTagFp8BlockA8;
using common::kPktTagFp8RowA8;
using common::kPktTagMxfp8A8;
using common::packet_tag_kind;
using common::packet_tag_scale;
using cuda_detail::kPktTagNvfp4Auto;
using cuda_detail::kPktTagNvfp4RowMajor;
using cuda_detail::kPktTagNvfp4Tiled128;
using cuda_detail::kPktTagNvfp4Tiled256;

ActivationPacketPlan sm12x_plan_activation_packet(const TargetLinearConfig& cfg,
                                                  std::span<const ActivationConsumerDesc> consumers,
                                                  std::int32_t min_tokens, std::int32_t max_tokens,
                                                  ActivationPacketPlanOptions opts) {
    common::validate_token_range(min_tokens, max_tokens, "plan_activation_packet");
    if (consumers.empty()) {
        throw std::invalid_argument("plan_activation_packet: consumers must not be empty");
    }
    const std::int32_t k = consumers[0].k;
    if (k <= 0) { throw std::invalid_argument("plan_activation_packet: consumer K must be > 0"); }

    enum class QuantKind : std::uint8_t { None, Nvfp4A4, Fp8RowA8, Mxfp8A8, Fp8BlockA8 };
    bool wants_nvfp4_a4     = false;
    bool wants_fp8_row_a8   = false;
    bool wants_mxfp8_a8     = false;
    bool wants_fp8_block_a8 = false;
    float nvfp4_act_scale   = 1.0F;
    bool all_same_quant     = true;
    QuantKind first_quant   = QuantKind::None;
    bool first_quant_set    = false;

    for (const auto& c : consumers) {
        if (c.k != k) {
            throw std::invalid_argument("plan_activation_packet: all consumers must share K");
        }
        if (c.n < 0) {
            throw std::invalid_argument("plan_activation_packet: consumer N must be >= 0");
        }
        (void)pool_for_qtype(cfg, c.weight_qtype, c.weight_layout);
        QuantKind qk = QuantKind::None;
        if ((c.weight_qtype == QType::NVFP4 || c.weight_qtype == QType::NVFP4_MUL) &&
            c.policy == ActivationPolicy::AllowA4 && (k % 64) == 0 && c.activation_scale > 0.0F) {
            wants_nvfp4_a4 = true;
            if (!first_quant_set) {
                nvfp4_act_scale = c.activation_scale;
            } else if (nvfp4_act_scale != c.activation_scale) {
                all_same_quant = false;
            }
            qk = QuantKind::Nvfp4A4;
        } else if (c.weight_qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 32) == 0) {
            wants_fp8_row_a8 = true;
            qk               = QuantKind::Fp8RowA8;
        } else if (c.weight_qtype == QType::MXFP8 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 32) == 0) {
            wants_mxfp8_a8 = true;
            qk             = QuantKind::Mxfp8A8;
        } else if ((c.weight_qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || c.weight_qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 128) == 0) {
            wants_fp8_block_a8 = true;
            qk                 = QuantKind::Fp8BlockA8;
        }
        if (!first_quant_set) {
            first_quant     = qk;
            first_quant_set = true;
        } else if (qk != first_quant) {
            all_same_quant = false;
        }
    }

    std::uint32_t chosen_nvfp4_tag = kPktTagNvfp4Auto;
    auto can_omit_bf16 = [&](QuantKind qk) -> bool {
        if (opts.require_bf16 || !all_same_quant || qk == QuantKind::None) { return false; }
        const std::int32_t fast_probes[] = {
            min_tokens, max_tokens, 1,   2,   4,   8,    9,    16,   17,   32,   33,
            64,         65,         96,  97,  128, 129,  192,  193,  256,  257,  384,
            385,        512,        513, 768, 769, 1024, 1025, 1536, 1537, 2048, 2049,
            4096};
        bool nvfp4_layout_set = false;
        nvfp4::Nvfp4ScaleLayout uniform_nvfp4_layout = nvfp4::Nvfp4ScaleLayout::RowMajor;
        for (const auto& c : consumers) {
            if (c.n <= 0) { return false; } // Unknown N cannot guarantee align_m or A4/A8 selection
            const auto pool = pool_for_qtype(cfg, c.weight_qtype, c.weight_layout);
            const auto eff_pol =
                effective_policy_for_weight(c.weight_qtype, c.policy, c.activation_scale);
            const bool amortized_quant = (consumers.size() > 1);
            auto check_t = [&](std::int32_t t) -> bool {
                const auto dec = resolve_route(cfg, c.weight_qtype,
                                               c.weight_layout, c.n, t, k, eff_pol, amortized_quant,
                                               true);
                const auto& d  = pool[dec.kernel_index];
                if (qk == QuantKind::Nvfp4A4) {
                    if (d.act_path != common::ActivationPath::A4) { return false; }
                    const auto req_layout = nvfp4::nvfp4_required_scale_layout(d.id);
                    if (!nvfp4_layout_set) {
                        uniform_nvfp4_layout = req_layout;
                        nvfp4_layout_set     = true;
                    } else if (req_layout != uniform_nvfp4_layout) {
                        return false;
                    }
                    return true;
                }
                return d.act_path == common::ActivationPath::A8;
            };
            for (const std::int32_t t : fast_probes) {
                if (t < min_tokens || t > max_tokens) { continue; }
                if (!check_t(t)) { return false; }
            }
            if (max_tokens - min_tokens <= 4096) {
                for (std::int32_t t = min_tokens + 1; t < max_tokens; ++t) {
                    if (!check_t(t)) { return false; }
                }
            } else {
                const std::int32_t head_end   = min_tokens + 512;
                const std::int32_t tail_begin = max_tokens - 512;
                for (std::int32_t t = min_tokens + 1; t <= head_end; ++t) {
                    if (!check_t(t)) { return false; }
                }
                for (std::int32_t t = head_end + 16; t < tail_begin; t += 16) {
                    if (!check_t(t)) { return false; }
                }
                for (std::int32_t t = tail_begin; t < max_tokens; ++t) {
                    if (!check_t(t)) { return false; }
                }
            }
        }
        if (qk == QuantKind::Nvfp4A4 && nvfp4_layout_set) {
            chosen_nvfp4_tag = (uniform_nvfp4_layout == nvfp4::Nvfp4ScaleLayout::Tiled256)
                                   ? kPktTagNvfp4Tiled256
                                   : (uniform_nvfp4_layout == nvfp4::Nvfp4ScaleLayout::Tiled128
                                          ? kPktTagNvfp4Tiled128
                                          : kPktTagNvfp4RowMajor);
        }
        return true;
    };

    ActivationPacketPlan plan{};
    plan.aliases_bf16 = opts.allow_alias_bf16;
    const std::size_t raw_bf16_bytes =
        opts.allow_alias_bf16
            ? 0ULL
            : common::align_up<256>(static_cast<std::size_t>(k) *
                                    static_cast<std::size_t>(max_tokens) * 2ULL);

    if (wants_nvfp4_a4) {
        plan.requires_bf16            = !can_omit_bf16(QuantKind::Nvfp4A4);
        plan.supports_direct_epilogue = true;
        const auto worst_layout =
            chosen_nvfp4_tag == kPktTagNvfp4RowMajor
                ? nvfp4::Nvfp4ScaleLayout::RowMajor
                : (chosen_nvfp4_tag == kPktTagNvfp4Tiled128
                       ? nvfp4::Nvfp4ScaleLayout::Tiled128
                       : ((k % 256 == 0) ? nvfp4::Nvfp4ScaleLayout::Tiled256
                                         : nvfp4::Nvfp4ScaleLayout::RowMajor));
        const std::size_t a4_bytes = nvfp4::nvfp4_a4_packet_bytes(max_tokens, k, worst_layout);
        plan.packet_bytes          = a4_bytes + (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag   = encode_packet_tag(chosen_nvfp4_tag, nvfp4_act_scale);
        return plan;
    }
    if (wants_fp8_row_a8) {
        plan.requires_bf16       = !can_omit_bf16(QuantKind::Fp8RowA8);
        plan.packet_bytes        = fp8_row::fp8_a8_packet_bytes(max_tokens, k) +
                                   (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagFp8RowA8);
        return plan;
    }
    if (wants_mxfp8_a8) {
        plan.requires_bf16            = !can_omit_bf16(QuantKind::Mxfp8A8);
        plan.supports_direct_epilogue = true;
        plan.packet_bytes             = mxfp8::mxfp8_a8_packet_bytes(max_tokens, k) +
                                        (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag      = encode_packet_tag(kPktTagMxfp8A8);
        return plan;
    }
    if (wants_fp8_block_a8) {
        plan.requires_bf16       = !can_omit_bf16(QuantKind::Fp8BlockA8);
        plan.packet_bytes        = fp8_block::fp8_block_a8_packet_bytes(max_tokens, k) +
                                   (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagFp8BlockA8);
        return plan;
    }

    plan.requires_bf16       = true;
    plan.packet_bytes        = raw_bf16_bytes;
    plan.opaque_encoding_tag = encode_packet_tag(opts.allow_alias_bf16 ? kPktTagBf16Alias : kPktTagBf16Copy);
    return plan;
}

void sm12x_prepare_activation_packet(const TargetLinearConfig&, const Tensor& x,
                                     const ActivationPacketPlan& plan, ActivationPacket& out,
                                     WorkspaceArena&, const ExecutionView& exec) {
    common::validate_bf16_matrix_2d(x, "x", "prepare_activation_packet");
    if (!exec.valid() || !is_device_memory(x.memory_kind) || x.device_id != exec.device_id()) {
        throw std::invalid_argument("prepare_activation_packet: invalid device or stream");
    }
    const std::int32_t k      = x.ne[0];
    const std::int32_t tokens = x.ne[1];
    out.k                     = k;
    out.tokens                = tokens;
    out.opaque_encoding_tag   = plan.opaque_encoding_tag;

    const auto kind = packet_tag_kind(plan.opaque_encoding_tag);
    if (cuda_detail::is_nvfp4_packet_kind(kind)) {
        const std::uint32_t actual_kind =
            cuda_detail::resolve_runtime_nvfp4_packet_kind(kind, tokens, k);
        const nvfp4::Nvfp4ScaleLayout layout =
            actual_kind == kPktTagNvfp4Tiled256
                ? nvfp4::Nvfp4ScaleLayout::Tiled256
                : (actual_kind == kPktTagNvfp4Tiled128 ? nvfp4::Nvfp4ScaleLayout::Tiled128
                                                       : nvfp4::Nvfp4ScaleLayout::RowMajor);
        const float scale          = packet_tag_scale(plan.opaque_encoding_tag);
        const std::size_t a4_bytes = nvfp4::nvfp4_a4_packet_bytes(tokens, k, layout);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a4_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient NVFP4 opaque_storage");
        }
        const auto a4_ws = nvfp4::bind_nvfp4_a4_packet_storage(out.opaque_storage, tokens, k, layout);
        nvfp4::launch_nvfp4_a4_quantize(static_cast<const __nv_bfloat16*>(x.data), tokens, k, scale,
                                        a4_ws, layout, cuda_stream_of(exec), false);
        out.opaque_encoding_tag = encode_packet_tag(actual_kind, scale);
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a4_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }
    if (kind == kPktTagFp8RowA8) {
        const std::size_t a8_bytes   = fp8_row::fp8_a8_packet_bytes(tokens, k);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a8_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient FP8_ROW opaque_storage");
        }
        const auto a8_ws = fp8_row::bind_fp8_a8_packet_storage(out.opaque_storage, tokens, k);
        fp8_row::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(x.data), tokens, k, a8_ws,
                                        cuda_stream_of(exec));
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a8_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }
    if (kind == kPktTagMxfp8A8) {
        const std::size_t a8_bytes   = mxfp8::mxfp8_a8_packet_bytes(tokens, k);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a8_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient MXFP8 opaque_storage");
        }
        const auto a8_ws = mxfp8::bind_mxfp8_a8_packet_storage(out.opaque_storage, tokens, k);
        mxfp8::launch_mxfp8_a8_quantize_bf16(static_cast<const __nv_bfloat16*>(x.data), k, tokens,
                                             a8_ws, cuda_stream_of(exec));
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a8_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }
    if (kind == kPktTagFp8BlockA8) {
        const std::size_t a8_bytes   = fp8_block::fp8_block_a8_packet_bytes(tokens, k);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a8_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient FP8_BLOCK opaque_storage");
        }
        const auto a8_ws = fp8_block::bind_fp8_block_a8_packet_storage(out.opaque_storage, tokens, k);
        fp8_block::launch_fp8_block_a8_quantize(static_cast<const __nv_bfloat16*>(x.data), tokens, k,
                                                a8_ws, cuda_stream_of(exec));
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a8_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }

    if (plan.aliases_bf16) {
        out.bf16_view = x;
        return;
    }
    const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) * 2ULL;
    if (!out.opaque_storage.data || out.opaque_storage.bytes < bytes) {
        throw std::invalid_argument("prepare_activation_packet: insufficient opaque_storage");
    }
    CUDA_CHECK(cudaMemcpyAsync(out.opaque_storage.data, x.data, bytes, cudaMemcpyDeviceToDevice,
                               cuda_stream_of(exec)));
    out.bf16_view = Tensor(out.opaque_storage.subspan(0, bytes), DType::BF16, {k, tokens});
}

} // namespace ninfer::ops::sm12x
