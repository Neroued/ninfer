#pragma once
#include "common/residual/mhc_operands.h"
#include "ninfer/core/device.h"

namespace ninfer::ops::sm12x::residual::mhc {
using common::mhc::Dispatch;
using common::mhc::Form;
using common::mhc::Method;
using Operands = common::mhc::BoundOperands;
using common::mhc::Plan;
inline constexpr int kRows = 24;

void launch(Form form, const Dispatch& dispatch, const ExecutionView& exec);
} // namespace ninfer::ops::sm12x::residual::mhc
