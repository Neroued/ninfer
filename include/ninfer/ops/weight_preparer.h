#pragma once

#include "ninfer/artifact/materializer.h"
#include "ninfer/core/expert_cache.h"

#include <memory>

namespace ninfer::ops {

// Target-owned startup weight storage preparer covering all L1 op domains
// (linear, moe, attention, embedding, etc.). Dispatches by WeightParent::geometry
// (QType / QuantLayout / ndim) and performs in-place repack/swizzle if required by the target.
[[nodiscard]] std::unique_ptr<artifact::WeightStoragePreparer> make_weight_preparer();

// Adapts the target WeightStoragePreparer to the L0 ExpertCache upload-preparation contract.
[[nodiscard]] inline std::shared_ptr<ExpertMatrixPreparer> make_expert_matrix_preparer() {
    auto inner = make_weight_preparer();
    if (!inner) { return nullptr; }
    struct Adapter final : ExpertMatrixPreparer {
        std::unique_ptr<artifact::WeightStoragePreparer> preparer;
        explicit Adapter(std::unique_ptr<artifact::WeightStoragePreparer> p)
            : preparer(std::move(p)) {}
        ExpertMatrixPrepPlan plan(const WeightGeometry& g) const override {
            const auto p = preparer->plan_device_weight({g, WeightUsage::ExpertBank, 0U});
            return {p.total_bytes, p.scratch_bytes, p.meta};
        }
        void prepare(const WeightParent& parent, MemorySpan dst, MemorySpan scratch,
                     const ExecutionView& stream) const override {
            preparer->prepare_device_weight(
                parent, {parent.geometry, WeightUsage::ExpertBank, 0U}, dst, scratch, stream);
        }
    };
    return std::make_shared<Adapter>(std::move(inner));
}

} // namespace ninfer::ops
