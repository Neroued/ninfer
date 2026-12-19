#pragma once

#include "../common/bench_harness.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "common/linear/routing_types.h"

namespace ninfer::ops::bench {
unsigned loaded_clock_mhz();
void observe_kernel(const CapturedGraphRunner& runner, common::KernelMeta& meta, bool prequantized,
                    common::ScaleLayout layout);
int probe_hardware(DeviceContext& dev);
common::ScaleLayout packet_layout(const ActivationPacket* packet);
double measure_external(const DeviceContext& dev, const Tensor& x, const Weight& w, Tensor& y,
                        const MeasureConfig& cfg, const L2FlushContext& flush, bool prequantized);
#ifdef NINFER_BENCH_PAIR
struct PairSample {
    TimingStats stats;
    unsigned clock_mhz;
};
std::size_t pair_capacity(const Weight& weight, ActivationPolicy policy, int first, int last);
std::vector<PairSample> measure_pair(DeviceContext& dev, const Weight& weight, DeviceBuffer& input,
                                      DeviceBuffer& output, const std::vector<int>& tokens,
                                      ActivationPolicy policy, WorkspaceArena& ws,
                                      const MeasureConfig& cfg, L2FlushContext& flush);
#endif
} // namespace ninfer::ops::bench
