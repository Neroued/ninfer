#include "ops/moe/operands.h"
#include "core/platform.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
namespace operand = common::operand;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

struct MatrixBytes {
    std::size_t codes, high, scales;
};

MatrixBytes matrix_bytes(QType type, QuantLayout layout, int rows, int columns) {
    const auto geometry = weight_storage_geometry(
        type, layout, std::array<std::uint64_t, 2>{std::uint64_t(rows), std::uint64_t(columns)});
    return {geometry.code_bytes, geometry.high_bytes, geometry.scale_bytes};
}
} // namespace

void validate_route_profile(const RouteProfile& p) {
    require((p.hidden == 2048 && p.experts == 256 && p.top_k == 8) ||
                (p.hidden == 2560 && p.experts == 512 && p.top_k == 10),
            "topk softmax route: unsupported geometry");
}

void validate_expert_profile(const RoutedSwiGLUProfile& p) {
    const auto& f = p.ffn;
#if NINFER_TARGET_RTX5090
    if (f.hidden == 2304) {
        const bool nvfp4 = f.gate_up_type == QType::NVFP4_MUL &&
                           f.gate_up_layout == QuantLayout::BlockScaleK16M128x4;
        const bool mxfp8 =
            f.gate_up_type == QType::MXFP8 && f.gate_up_layout == QuantLayout::RowGroupScale;
        const auto policy = [&](LinearPolicy value) {
            return value == LinearPolicy::A16Only || (nvfp4 && value == LinearPolicy::AllowA4) ||
                   (mxfp8 && value == LinearPolicy::AllowA8);
        };
        require(f.intermediate == 1152 && p.experts == 128 && p.top_k == 8 && (nvfp4 || mxfp8) &&
                    f.down_type == f.gate_up_type && f.down_layout == f.gate_up_layout &&
                    policy(f.gate_up_policy) && policy(f.down_policy),
                "routed SwiGLU: unsupported softcap geometry, format, layout or policy");
        require(!f.clamp_limit && f.softcap && std::isfinite(f.softcap->gate_cap) &&
                    std::isfinite(f.softcap->up_cap) && f.softcap->gate_cap > 0 &&
                    f.softcap->up_cap > 0,
                "routed SwiGLU: softcap requires positive finite caps and no clamp limit");
        return;
    }
#endif
    require(!f.softcap, "routed SwiGLU: softcap is not registered for this profile");
    if (p.ffn.hidden == 4096) {
#if NINFER_TARGET_SPARK
        const bool nvfp4 = f.gate_up_type == QType::NVFP4 &&
                           f.gate_up_layout == QuantLayout::BlockScaleK16M128x4 &&
                           f.gate_up_policy == LinearPolicy::AllowA4;
        const bool fp8 = f.gate_up_type == QType::FP8_E4M3FN_BLOCK128X128_BF16 &&
                         f.gate_up_layout == QuantLayout::BlockScaleM128K128 &&
                         f.gate_up_policy == LinearPolicy::AllowA8;
        const bool native = f.gate_up_type == QType::NVFP4_MUL &&
                            (f.gate_up_layout == QuantLayout::Csf32 ||
                             f.gate_up_layout == QuantLayout::BlockScaleK16M128x4) &&
                            valid_linear_policy(f.gate_up_policy);
        require((f.intermediate == 2048 || f.intermediate == 1024) && p.experts == 288 &&
                    p.top_k == 8 && f.clamp_limit && std::isfinite(*f.clamp_limit) &&
                    *f.clamp_limit > 0 && (nvfp4 || fp8 || native) &&
                    f.down_type == f.gate_up_type && f.down_layout == f.gate_up_layout &&
                    f.down_policy == f.gate_up_policy,
                "routed SwiGLU: unsupported clamped block-scaled profile");
        return;
#else
        throw std::invalid_argument("routed SwiGLU: unregistered geometry on this target");
#endif
    }

    require(!p.ffn.clamp_limit, "routed SwiGLU: clamped profile is not registered");
    validate_route_profile({p.ffn.hidden, p.experts, p.top_k});
#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
    if (f.hidden == 2048 && f.gate_up_type == QType::NVFP4) {
        const auto policy = [](LinearPolicy value) {
            return value == LinearPolicy::A16Only || value == LinearPolicy::AllowA4;
        };
        require(f.intermediate == 512 && f.down_type == QType::NVFP4 &&
                    f.gate_up_layout == QuantLayout::BlockScaleK16M128x4 &&
                    f.down_layout == f.gate_up_layout && policy(f.gate_up_policy) &&
                    policy(f.down_policy),
                "routed SwiGLU: unsupported NVFP4 geometry, layout or policy");
        return;
    }
#endif
    if (f.hidden == 2560) {
        const bool nvfp4 = f.gate_up_type == QType::NVFP4 &&
                           f.gate_up_layout == QuantLayout::BlockScaleK16M128x4 &&
                           f.gate_up_policy == LinearPolicy::AllowA4;
        const bool fp8_128 = f.gate_up_type == QType::FP8_E4M3FN_BLOCK128X128_BF16 &&
                             f.gate_up_layout == QuantLayout::BlockScaleM128K128 &&
                             f.gate_up_policy == LinearPolicy::AllowA8;
        bool geometry = f.intermediate == 640 && (nvfp4 || fp8_128);
#if NINFER_TARGET_SPARK
        const bool fp8_64 = f.gate_up_type == QType::FP8_E4M3FN_BLOCK64X64_BF16 &&
                            f.gate_up_layout == QuantLayout::BlockScaleM64K64 &&
                            f.gate_up_policy == LinearPolicy::AllowA8;
        geometry |= f.intermediate == 320 && (nvfp4 || fp8_64);
#endif
        require(geometry && f.down_type == f.gate_up_type && f.down_layout == f.gate_up_layout &&
                    f.down_policy == f.gate_up_policy,
                "routed SwiGLU: unsupported block-scaled profile");
        return;
    }
    require(f.intermediate == 512 && f.gate_up_layout == QuantLayout::RowSplit &&
                f.down_layout == QuantLayout::RowSplit && valid_linear_policy(f.gate_up_policy) &&
                valid_linear_policy(f.down_policy),
            "routed SwiGLU: unsupported matrix geometry, layout or policy");
    require((f.gate_up_type == QType::Q4_G64_FP16 &&
             (f.down_type == QType::Q5_G64_FP16 || f.down_type == QType::Q6_G64_FP16)) ||
                (f.gate_up_type == QType::Q8_G32_FP16 && f.down_type == QType::Q8_G32_FP16),
            "routed SwiGLU: unsupported weight profile");
}

void validate_shared_profile(const SwiGLUProfile& p, int hidden) {
    require(!p.softcap, "shared SwiGLU: softcap is not registered");
    require(!p.clamp_limit, "shared SwiGLU: clamped profile is not registered");
#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
    if (hidden == 2048 && p.gate_up_type == QType::FP8_E4M3FN_ROW_BF16) {
        const auto policy = [](LinearPolicy value) {
            return value == LinearPolicy::A16Only || value == LinearPolicy::AllowA8;
        };
        require(p.hidden == hidden && p.intermediate == 512 && p.down_type == p.gate_up_type &&
                    p.gate_up_layout == QuantLayout::RowScale &&
                    p.down_layout == p.gate_up_layout && policy(p.gate_up_policy) &&
                    policy(p.down_policy),
                "shared SwiGLU: unsupported FP8 row-scaled geometry, layout or policy");
        return;
    }
#endif
    if (hidden == 2560) {
        require(p.hidden == hidden && (p.intermediate == 320 || p.intermediate == 640) &&
                    p.gate_up_type == QType::BF16 && p.down_type == QType::BF16 &&
                    p.gate_up_layout == QuantLayout::Contiguous &&
                    p.down_layout == QuantLayout::Contiguous &&
                    p.gate_up_policy == LinearPolicy::A16Only &&
                    p.down_policy == LinearPolicy::A16Only,
                "shared SwiGLU: unsupported BF16 profile");
        return;
    }
    require(p.hidden == hidden && p.intermediate == 512 && p.gate_up_type == QType::Q8_G32_FP16 &&
                p.down_type == QType::Q8_G32_FP16 && p.gate_up_layout == QuantLayout::RowSplit &&
                p.down_layout == QuantLayout::RowSplit && valid_linear_policy(p.gate_up_policy) &&
                valid_linear_policy(p.down_policy),
            "shared SwiGLU: unsupported matrix geometry, format or policy");
}

void validate_scaled_shared_profile(const SwiGLUProfile& shared,
                                    const RoutedSwiGLUProfile& routed) {
    validate_shared_profile(shared, routed.ffn.hidden);
    require(shared.gate_up_type != QType::FP8_E4M3FN_ROW_BF16 ||
                routed.ffn.gate_up_type == QType::NVFP4,
            "MoE: FP8 row-scaled shared weights require a registered NVFP4 expert profile");
    require(routed.ffn.gate_up_type != QType::NVFP4 || shared.gate_up_type != QType::Q8_G32_FP16,
            "MoE: Q8 shared weights are unsupported with NVFP4 routed experts");
}

void validate_moe_profile(const MoeProfile& p) {
    validate_expert_profile(p.routed);
    validate_scaled_shared_profile(p.shared, p.routed);
}

void validate_interval(int first, int last) {
    require(first > 0 && last >= first, "MoE workspace: invalid token interval");
}

void validate_subset_kind(ExpertSubsetKind kind) {
    require(kind == ExpertSubsetKind::All || kind == ExpertSubsetKind::None ||
                kind == ExpertSubsetKind::MaskOnes || kind == ExpertSubsetKind::MaskZeros,
            "routed SwiGLU: invalid expert subset");
}

void validate_output(DType type, MoeEpilogue mode) {
    require((type == DType::BF16 || type == DType::FP32) &&
                (mode == MoeEpilogue::Write || mode == MoeEpilogue::AddResidual) &&
                (type == DType::BF16 || mode == MoeEpilogue::Write),
            "MoE: output requires FP32 Write, BF16 Write or BF16 AddResidual");
}

MoeOperands::MoeOperands(const char* operation, CudaExecutionView execution)
    : op_(operation), device_(execution.device()) {
    require(device_.type() == DeviceType::CUDA && execution.multiprocessor_count() > 0,
            "MoE: invalid CUDA execution view");
}

void MoeOperands::read(const void* pointer, std::size_t bytes) {
    if (bytes) { reads_.at(read_count_++) = operand::range(pointer, bytes, op_); }
}

void MoeOperands::write(const Tensor& tensor) {
    writes_.at(write_count_++) = operand::range(tensor, op_);
}

int MoeOperands::input(const Tensor& x, int hidden) {
    require(x.ne[1] > 0, "MoE: T must be positive");
    operand::tensor(x, DType::BF16, {hidden, x.ne[1]}, 16, op_, "x", device_);
    read(x.data, x.bytes());
    return x.ne[1];
}

void MoeOperands::validity(const MoeTokenValidity& validity, int tokens) {
    if (!validity.valid_columns.data) return;
    require(validity.tokens_per_row > 0 && tokens % validity.tokens_per_row == 0,
            "MoE: token validity differs from flattened input");
    operand::tensor(validity.valid_columns, DType::I32, {tokens / validity.tokens_per_row}, 4, op_,
                    "valid columns", device_);
    read(validity.valid_columns.data, validity.valid_columns.bytes());
}

void MoeOperands::output(const Tensor& y, int hidden, int tokens, MoeEpilogue mode) {
    validate_output(y.dtype, mode);
    operand::tensor(y, y.dtype, {hidden, tokens}, 16, op_, "destination", device_);
    write(y);
}

void MoeOperands::control(const Weight& w, const RouteProfile& p) {
    operand::device(w.device, device_, op_, "control");
    require(w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.n == p.experts + 1 &&
                w.k == p.hidden && w.ndim == 2 && w.shape[0] == w.n && w.shape[1] == w.k &&
                w.shape[2] == 1 && w.shape[3] == 1 && w.padded_shape[0] == w.n &&
                w.padded_shape[1] == w.k && operand::aligned(w.qdata, 16) && !w.qhigh && !w.scales,
            "MoE: invalid control weight");
    const auto bytes = std::size_t(w.n) * w.k * 2;
    require(w.payload_bytes >= bytes, "MoE: truncated control weight");
    read(w.qdata, bytes);
}

void MoeOperands::sigmoid_control(const Weight& w, const RouteProfile& p) {
    require(w.group == 0 && w.group_size == 0 && w.high_plane_bytes == 0,
            "MoE: invalid sigmoid control metadata");
    matrix(w, p.experts, p.hidden, QType::BF16);
}

void MoeOperands::routes(const ExpertRoutes& r, int top_k, int tokens, bool writing) {
    operand::tensor(r.ids, DType::I32, {top_k, tokens}, 16, op_, "route IDs", device_);
    operand::tensor(r.coefficients, DType::FP32, {top_k, tokens}, 16, op_, "route coefficients",
                    device_);
    if (writing) {
        write(r.ids);
        write(r.coefficients);
    } else {
        read(r.ids.data, r.ids.bytes());
        read(r.coefficients.data, r.coefficients.bytes());
    }
}

void MoeOperands::coefficient(const Tensor& value, int tokens, bool writing) {
    operand::tensor(value, DType::FP32, {tokens}, 4, op_, "shared coefficients", device_);
    if (writing) {
        write(value);
    } else {
        read(value.data, value.bytes());
    }
}

void MoeOperands::subset(ExpertSubset subset, int experts) {
    validate_subset_kind(subset.kind);
    if (subset.kind == ExpertSubsetKind::MaskOnes || subset.kind == ExpertSubsetKind::MaskZeros) {
        operand::tensor(subset.mask, DType::I32, {experts}, 4, op_, "expert mask", device_);
        read(subset.mask.data, subset.mask.bytes());
    }
}

void MoeOperands::experts(const CudaSwiGLUExperts& w, const RoutedSwiGLUProfile& p) {
    operand::device(w.bank.device, device_, op_, "expert bank");
    require(w.bank.count == std::uint32_t(p.experts) &&
                bool(w.bank.gate_up.offsets) == bool(w.bank.down.offsets),
            "MoE: expert bank count or addressing differs");
    for (const auto& calibration :
         {w.activation_calibration.gate_up, w.activation_calibration.down}) {
        const auto values = calibration.values();
        if (values.size() == 1)
            require(std::isfinite(values.front()) && values.front() > 0,
                    "MoE: activation scale must be finite and positive");
    }
    if (p.ffn.gate_up_type == QType::NVFP4) {
        if (allows_a4(p.ffn.gate_up_policy))
            (void)w.activation_calibration.gate_up.scalar_divisor();
        if (allows_a4(p.ffn.down_policy)) (void)w.activation_calibration.down.scalar_divisor();
    } else if (p.ffn.gate_up_type == QType::NVFP4_MUL) {
        const auto validate = [&](const ActivationCalibrationView& calibration,
                                  LinearPolicy policy) {
            const auto count = calibration.values().size();
            require(count || !allows_a4(policy), "MoE: native A4 requires activation calibration");
            if (!count) return;
            require(calibration.operation == ActivationScaleOperation::Multiply &&
                        (count == 1 || count == std::size_t(p.experts)),
                    "MoE: native calibration differs from the logical expert domain");
            if (count > 1) {
                operand::device(calibration.device_values.device, device_, op_, "calibration");
                require(operand::aligned(calibration.device_values.data, alignof(float)) &&
                            calibration.device_values.bytes == count * sizeof(float),
                        "MoE: invalid device calibration table");
                read(calibration.device_values.data, calibration.device_values.bytes);
            }
        };
        validate(w.activation_calibration.gate_up, p.ffn.gate_up_policy);
        validate(w.activation_calibration.down, p.ffn.down_policy);
    } else if (p.ffn.gate_up_type == QType::MXFP8 ||
               p.ffn.gate_up_type == QType::FP8_E4M3FN_BLOCK128X128_BF16 ||
               p.ffn.gate_up_type == QType::FP8_E4M3FN_BLOCK64X64_BF16) {
        require(w.activation_calibration.gate_up.empty() && w.activation_calibration.down.empty(),
                "MoE: this FP8 format has no activation calibration");
    }
    const auto matrix = [&](const ExpertMatrixDeviceView& view, QType type, QuantLayout layout,
                            int n, int k) {
        if (type == QType::NVFP4_MUL) {
            const auto physical_layout = view.layout == QuantLayout::BatchedBlockScaleK16M128x4
                                             ? QuantLayout::BlockScaleK16M128x4
                                             : view.layout;
            require(view.format == type && physical_layout == layout && !view.high &&
                        !view.high_stride,
                    "MoE: native bank representation differs");
            const bool indexed = view.offsets != nullptr;
            const auto count   = indexed ? std::uint32_t(p.experts) : view.physical_count;
            require(count && count <= std::uint32_t(p.experts) &&
                        !(indexed && view.expert_indices) &&
                        (indexed || count == std::uint32_t(p.experts) || view.expert_indices),
                    "MoE: invalid native expert addressing");
            if (view.expert_indices) {
                require(operand::aligned(view.expert_indices, 4), "MoE: invalid expert index map");
                read(view.expert_indices, std::size_t(p.experts) * 4);
            }
            require(operand::aligned(view.matrix_scales, 4) &&
                        view.matrix_scale_stride <= (SIZE_MAX / 4 - 1) / std::max(1U, count - 1),
                    "MoE: invalid native matrix multipliers");
            read(view.matrix_scales, ((count - 1) * view.matrix_scale_stride + 1) * 4);
            const auto plane = [&](const void* data, std::size_t bytes, std::uint64_t stride,
                                   std::size_t alignment) {
                require(operand::aligned(data, alignment), "MoE: invalid native weight plane");
                if (indexed) {
                    const auto backing =
                        operand::range(view.indexed_storage.data, view.indexed_storage.bytes, op_);
                    const auto span = operand::range(data, bytes, op_);
                    require(span.begin >= backing.begin && span.end <= backing.end,
                            "MoE: native indexed plane exceeds backing");
                } else {
                    require(stride >= bytes && stride % alignment == 0 &&
                                stride <= (SIZE_MAX - bytes) / std::max(1U, count - 1),
                            "MoE: invalid native plane stride");
                    read(data, (count - 1) * stride + bytes);
                }
            };
            if (indexed) {
                require(layout == QuantLayout::BlockScaleK16M128x4 &&
                            operand::aligned(view.offsets, 8),
                        "MoE: invalid indexed native layout");
                read(view.offsets, std::size_t(p.experts) * 8);
                operand::device(view.indexed_storage.device, device_, op_, "native expert storage");
                require(view.indexed_storage.data && view.indexed_storage.bytes,
                        "MoE: missing native expert storage");
                read(view.indexed_storage.data, view.indexed_storage.bytes);
            }
            plane(view.codes, std::size_t(n) * k / 2, view.code_stride, 16);
            if (layout == QuantLayout::Csf32) {
                const auto& c = view.csf;
                require(!view.scales && !view.scale_stride && c.first.rows == std::uint64_t(n) &&
                            c.first.columns == std::uint64_t(k / 16) && !c.first.row_begin,
                        "MoE: compressed scale geometry differs");
                const auto g = weight_storage_geometry(
                    type, layout,
                    std::array<std::uint64_t, 3>{count, std::uint64_t(n), std::uint64_t(k)},
                    {.exception_count = c.first.exception_count});
                plane(c.first.bases, n, c.bases_stride, 16);
                plane(c.first.nibbles, g.csf.nibble_bytes_per_matrix, c.nibbles_stride, 16);
                plane(c.first.offsets, g.csf.offsets_per_matrix * 2, c.offsets_stride, 2);
                plane(c.first.page_bases, g.csf.pages_per_matrix * 4, c.page_bases_stride, 4);
                if (c.first.exception_count) {
                    require(operand::aligned(c.first.exceptions, 2), "MoE: invalid CSF exceptions");
                    read(c.first.exceptions, c.first.exception_count * 2);
                }
            } else {
                plane(view.scales, std::size_t(n) * k / 16, view.scale_stride, 16);
            }
            return;
        }
        const auto bytes        = matrix_bytes(type, layout, n, k);
        const bool divisor_bank = type == QType::NVFP4 && p.ffn.hidden == 2048;
        const bool mapped       = divisor_bank || type == QType::MXFP8;
        const auto count = mapped && !view.offsets ? view.physical_count : std::uint32_t(p.experts);
        if (mapped) {
            const auto physical_layout =
                divisor_bank && view.layout == QuantLayout::BatchedBlockScaleK16M128x4
                    ? QuantLayout::BlockScaleK16M128x4
                    : view.layout;
            require(view.format == type && physical_layout == layout && count &&
                        count <= std::uint32_t(p.experts) &&
                        !(view.offsets && view.expert_indices) &&
                        (view.expert_indices || count == std::uint32_t(p.experts)),
                    "MoE: invalid block-scaled bank representation or addressing");
            if (view.expert_indices) {
                require(operand::aligned(view.expert_indices, 4), "MoE: invalid expert index map");
                read(view.expert_indices, std::size_t(p.experts) * 4);
            }
        }
        if (type == QType::NVFP4) {
            require(operand::aligned(view.matrix_scales, alignof(float)) &&
                        view.matrix_scale_stride <=
                            (SIZE_MAX / sizeof(float) - 1) / std::max(1U, count - 1),
                    "MoE: invalid NVFP4 matrix divisors");
            read(view.matrix_scales, ((count - 1) * view.matrix_scale_stride + 1) * sizeof(float));
        } else {
            require(!view.matrix_scales && view.matrix_scale_stride == 0,
                    "MoE: this weight format has no matrix divisors");
        }
        if (view.offsets) {
            require(operand::aligned(view.offsets, 8), "MoE: unaligned expert offsets");
            read(view.offsets, std::size_t(p.experts) * 8);
            operand::device(view.indexed_storage.device, device_, op_, "indexed expert storage");
            require(view.indexed_storage.data && view.indexed_storage.bytes,
                    "MoE: missing indexed expert storage");
            read(view.indexed_storage.data, view.indexed_storage.bytes);
        }
        const auto plane = [&](const std::byte* base, std::size_t size, std::uint64_t stride,
                               std::size_t alignment = 16) {
            if (!size) {
                require(!base && !stride, "MoE: unexpected encoded plane");
                return;
            }
            require(operand::aligned(base, alignment), "MoE: missing or unaligned encoded plane");
            if (view.offsets) {
                const auto begin   = reinterpret_cast<std::uintptr_t>(view.indexed_storage.data);
                const auto address = reinterpret_cast<std::uintptr_t>(base);
                require(address >= begin && address - begin <= view.indexed_storage.bytes &&
                            size <= view.indexed_storage.bytes - (address - begin),
                        "MoE: indexed plane lies outside its storage");
            } else {
                require(stride >= size && stride % alignment == 0 &&
                            stride <= (SIZE_MAX - size) / std::max(1U, count - 1),
                        "MoE: invalid expert stride");
                read(base, (count - 1) * stride + size);
            }
        };
        plane(view.codes, bytes.codes, view.code_stride);
        plane(view.high, bytes.high, view.high_stride);
        plane(view.scales, bytes.scales, view.scale_stride,
              type == QType::FP8_E4M3FN_BLOCK128X128_BF16 ||
                      type == QType::FP8_E4M3FN_BLOCK64X64_BF16
                  ? 2
                  : 16);
    };
    matrix(w.bank.gate_up, p.ffn.gate_up_type, p.ffn.gate_up_layout, 2 * p.ffn.intermediate,
           p.ffn.hidden);
    matrix(w.bank.down, p.ffn.down_type, p.ffn.down_layout, p.ffn.hidden, p.ffn.intermediate);
}

void MoeOperands::matrix(const Weight& w, int rows, int columns, QType type) {
    operand::device(w.device, device_, op_, "shared weight");
    if (type == QType::FP8_E4M3FN_ROW_BF16) {
        require(w.n == rows && w.k == columns, "MoE: shared matrix shape differs");
        const auto geometry = common::validate_fp8_weight(w, op_);
        read(w.qdata, geometry.code_plane_bytes);
        read(w.scales, geometry.scale_plane_bytes);
        return;
    }
    if (type == QType::MXFP8 || type == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        require(w.n == rows && w.k == columns, "MoE: shared matrix shape differs");
        const auto geometry = type == QType::MXFP8 ? common::validate_mxfp8_weight(w, op_)
                                                   : common::validate_fp8_block_fp32_weight(w, op_);
        read(w.qdata, geometry.code_plane_bytes);
        read(w.scales, geometry.scale_plane_bytes);
        return;
    }
    require((type == QType::BF16 || type == QType::Q8_G32_FP16) && w.qtype == type && w.n == rows &&
                w.k == columns && w.ndim == 2 && w.shape[0] == rows && w.shape[1] == columns &&
                w.shape[2] == 1 && w.shape[3] == 1 && w.padded_shape[0] == rows &&
                w.padded_shape[1] == columns && !w.qhigh && !w.high_plane_bytes &&
                operand::aligned(w.qdata, 16),
            "MoE: invalid shared matrix");
    require(type == QType::BF16
                ? w.layout == QuantLayout::Contiguous && !w.scales
                : w.layout == QuantLayout::RowSplit && w.group_size == 32 && w.group == 32 &&
                      w.scale_dtype == DType::FP16 && operand::aligned(w.scales, 16),
            "MoE: invalid shared matrix encoding");
    const auto bytes = matrix_bytes(type, w.layout, rows, columns);
    require(w.payload_bytes >= bytes.codes + bytes.scales, "MoE: truncated shared matrix");
    read(w.qdata, bytes.codes);
    read(w.scales, bytes.scales);
}

void MoeOperands::shared(const SwiGLUWeights& weights, const SwiGLUProfile& profile) {
    validate_shared_profile(profile, profile.hidden);
    const auto actual = swiglu_profile(weights);
    require(actual.gate_up_policy == profile.gate_up_policy &&
                actual.down_policy == profile.down_policy,
            "MoE: shared weight policy differs from profile");
    matrix(weights.gate_up.weight, 2 * profile.intermediate, profile.hidden, profile.gate_up_type);
    matrix(weights.down.weight, profile.hidden, profile.intermediate, profile.down_type);
}

void MoeOperands::unscaled_shared(const SwiGLUWeights& weights, const SwiGLUProfile& p) {
    auto prepared        = swiglu_profile(weights);
    prepared.clamp_limit = p.clamp_limit;
    require(prepared == p, "MoE: unscaled shared weights differ from profile");
    for (const Weight* w : {&weights.gate_up.weight, &weights.down.weight})
        if (w->qtype == QType::BF16)
            require(w->group == 0 && w->group_size == 0 && w->high_plane_bytes == 0,
                    "MoE: invalid unscaled BF16 shared metadata");
    matrix(weights.gate_up.weight, 2 * p.intermediate, p.hidden, p.gate_up_type);
    matrix(weights.down.weight, p.hidden, p.intermediate, p.down_type);
}

void MoeOperands::workspace(ConstMemorySpan scratch) {
    operand::device(scratch.device, device_, op_, "workspace");
    if (scratch.bytes) {
        writes_.at(write_count_++) = operand::range(scratch.data, scratch.bytes, op_);
    }
}

void MoeOperands::finish() const {
    const auto writes = std::span(writes_).first(write_count_);
    operand::disjoint(writes, op_);
    for (const auto w : writes) {
        for (const auto r : std::span(reads_).first(read_count_)) { operand::disjoint(w, r, op_); }
    }
}
} // namespace ninfer::ops::detail
