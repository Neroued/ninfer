#include "ninfer/ops/weight_preparer.h"

namespace ninfer::ops {
namespace {

struct Sm12xWeightPreparer final : artifact::WeightStoragePreparer {
    void prepare_device_weight(const ninfer::WeightParent&, const artifact::WeightPrepRequest&,
                               MemorySpan, MemorySpan, const ExecutionView&) const override {}
};

} // namespace

std::unique_ptr<artifact::WeightStoragePreparer> make_weight_preparer() {
    return std::make_unique<Sm12xWeightPreparer>();
}

} // namespace ninfer::ops
