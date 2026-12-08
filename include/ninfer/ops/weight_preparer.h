#pragma once

#include "ninfer/artifact/materializer.h"

#include <memory>

namespace ninfer::ops {

// Target-owned startup weight storage preparer covering all L1 op domains
// (linear, moe, attention, embedding, etc.). Dispatches by WeightParent::geometry
// (QType / QuantLayout / ndim) and performs in-place repack/swizzle if required by the target.
[[nodiscard]] std::unique_ptr<artifact::WeightStoragePreparer> make_weight_preparer();

} // namespace ninfer::ops
