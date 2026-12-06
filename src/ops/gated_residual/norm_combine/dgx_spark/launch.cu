#include "ops/gated_residual/norm_combine/launch.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
template <Form Kind>
Launch select_fused_norm(int columns) {
    return columns >= 1024 ? launch_norm_rows<2560, Kind, 320, 8> : launch_norm_rows<2560, Kind>;
}

Launch select_h2560(Form form, int columns) {
    switch (form) {
    case Form::ExpandNorm:
        return columns >= 2048 ? launch_norm_rows<2560, Form::ExpandNorm, 320, 8>
                               : launch_norm_rows<2560, Form::ExpandNorm>;
    case Form::GroupedNorm:
        return columns >= 2816 ? launch_norm_rows<2560, Form::GroupedNorm, 320, 8, true>
                               : launch_norm_rows<2560, Form::GroupedNorm>;
    case Form::Combine:
        return launch_combine<2560, Form::Combine>;
    case Form::CombineNorm:
        return select_fused_norm<Form::CombineNorm>(columns);
    case Form::AddNorm:
        return select_fused_norm<Form::AddNorm>(columns);
    }
    throw std::logic_error("gated residual: invalid form");
}
template <Form Kind>
Launch select_h2048_norm(int columns) {
    if (columns <= 16) return launch_norm_rows<2048, Kind, 256, 8>;
    return launch_norm_rows<2048, Kind, 128, 8, true>;
}

Launch select_h2048(Form form, int columns) {
    switch (form) {
    case Form::ExpandNorm:
        return select_h2048_norm<Form::ExpandNorm>(columns);
    case Form::GroupedNorm:
        return select_h2048_norm<Form::GroupedNorm>(columns);
    case Form::Combine:
        return launch_combine<2048, Form::Combine, 128>;
    case Form::CombineNorm:
        return select_h2048_norm<Form::CombineNorm>(columns);
    case Form::AddNorm:
        return select_h2048_norm<Form::AddNorm>(columns);
    }
    throw std::logic_error("gated residual: invalid form");
}
using Selector = Launch (*)(Form, int);

Selector selector_for_width(int width) {
    switch (width) {
    case 2048:
        return select_h2048;
    case 2560:
        return select_h2560;
    default:
        throw std::invalid_argument("gated residual: unsupported residual width");
    }
}
} // namespace

void validate_norm_combine_width(int width) { (void)selector_for_width(width); }

void launch_norm_combine(Form form, Operands operands, CudaExecutionView execution) {
    selector_for_width(operands.width)(form, operands.columns)(operands, execution);
}
} // namespace ninfer::ops::detail::hc
