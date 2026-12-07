#include "ninfer/core/decode_graph.h"
#include "ninfer/core/device.h"

#include <stdexcept>

namespace ninfer {
namespace {

__global__ void idle_graph_kernel() {}

} // namespace

void DecodeGraphSection::set_enabled(const DecodeGraphExecutable& executable, bool enabled) {
    if (!executable.ready()) { throw std::logic_error("graph section has no executable"); }
    if (enabled == enabled_) { return; }
    for (const auto node : nodes_) {
        CUDA_CHECK(cudaGraphNodeSetEnabled(executable.exec_, node, enabled ? 1u : 0u));
    }

    // Disabling cooperative launches via cudaGraphNodeSetEnabled faults on GB10.
    // Preserve the cooperative node attribute and replace with an idle 1x1 kernel while disabled.
    cudaKernelNodeParams idle{};
    idle.func     = reinterpret_cast<void*>(idle_graph_kernel);
    idle.gridDim  = dim3(1);
    idle.blockDim = dim3(1);
    for (const auto& kernel : cooperative_) {
        CUDA_CHECK(cudaGraphExecKernelNodeSetParams(executable.exec_, kernel.node,
                                                    enabled ? &kernel.original : &idle));
    }
    enabled_ = enabled;
}

} // namespace ninfer
