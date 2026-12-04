#include "ops/gated_residual/norm_combine/launch.cuh"
#include "ops/gated_residual/norm_combine/rtx5090/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
template <Form Kind>
void launch_norm(Operands o, CudaExecutionView e) {
    if constexpr (Kind == Form::CombineNorm || Kind == Form::AddNorm) {
        if (o.columns <= 512) return launch_norm_rows<2048, Kind, 512>(o, e);
        if (o.columns >= 3072) return launch_norm_rows<2048, Kind, 128, 8, false, 2>(o, e);
        if (o.columns >= 1536) return launch_norm_rows<2048, Kind, 128, 8, true>(o, e);
    } else {
        if (o.columns <= 32) return launch_norm_rows<2048, Kind, 512>(o, e);
        if constexpr (Kind == Form::ExpandNorm) {
            if (o.columns >= 2048) return launch_norm_rows<2048, Kind, 32, 8, false, 4>(o, e);
        } else if (o.columns >= 3072) {
            return launch_norm_rows<2048, Kind, 128, 8, true>(o, e);
        }
    }
    launch_norm_rows<2048, Kind, 256>(o, e);
}
} // namespace

void launch_h2048(Form form, Operands o, CudaExecutionView e) {
    switch (form) {
    case Form::ExpandNorm:
        return launch_norm<Form::ExpandNorm>(o, e);
    case Form::GroupedNorm:
        return launch_norm<Form::GroupedNorm>(o, e);
    case Form::Combine:
        if (o.columns >= 2048) return launch_combine<2048, Form::Combine, 512>(o, e);
        return launch_combine<2048, Form::Combine, 128>(o, e);
    case Form::CombineNorm:
        return launch_norm<Form::CombineNorm>(o, e);
    case Form::AddNorm:
        return launch_norm<Form::AddNorm>(o, e);
    }
    throw std::logic_error("gated residual: invalid form");
}
} // namespace ninfer::ops::detail::hc
