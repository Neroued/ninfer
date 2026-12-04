#include "models/qwen4/program/graph_preparation.h"
#include "models/qwen4/program/internal.h"
#include "core/startup.h"

namespace ninfer::models::qwen4 {

GraphPreparationPlan describe_graph_preparation(const EngineOptions& options,
                                                const BatchExecutionPlan& batches,
                                                const moe::Plan* plan,
                                                std::optional<ple::Placement> placement) {
    GraphPreparationPlan out;
    out.batches = batches.spec();
    if (!options.use_cuda_graph) return out;
    out.ple_placement      = placement;
    out.enabled            = true;
    out.offload            = plan != nullptr;
    out.max_context        = options.max_context;
    out.max_concurrency    = options.max_concurrency;
    out.draft_tokens       = options.speculative.draft_tokens;
    out.speculative        = options.speculative.backend;
    out.narrow_dflash      = narrow_dflash_targets(options);
    out.prefill_chunk      = options.prefill_chunk;
    out.kv_cache           = options.kv_cache;
    out.linear_state_dtype = options.linear_state_dtype;
    out.vision             = options.enable_vision;
    if (!plan) return out;
    for (const auto batch : batches.graph_rows())
        for (const auto& layer : plan->description().layers) {
            out.ordinary.push_back(
                plan->graph_plan(layer.bank, moe::decode_geometry(batches, batch, 1)));
            if (out.narrow_dflash)
                out.verify.push_back(
                    plan->graph_plan(layer.bank, moe::decode_geometry(batches, batch, 4)));
            if (options.speculative.draft_tokens)
                out.verify.push_back(plan->graph_plan(
                    layer.bank,
                    moe::decode_geometry(batches, batch, options.speculative.draft_tokens + 1)));
        }
    return out;
}

GraphCalibration calibrate_graphs(const execution::Parameters& parameters, DeviceContext& device,
                                  const EngineOptions& options,
                                  std::shared_ptr<const BatchExecutionPlan> batches,
                                  std::shared_ptr<const moe::Plan> moe) {
    GraphCalibration result;
    result.plan =
        describe_graph_preparation(options, *batches, moe.get(), parameters.profile->ple_placement);
    if (!options.use_cuda_graph) return result;
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaGraphCalibration);
    auto plan  = plan_graph_probe(parameters.profile, parameters.model.ple_disk_geometry(), options,
                                  batches, device, moe);
    auto probe = std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device);
    result.memory = begin_graph_calibration(
        device, [&](GraphPreparationMode mode) { return probe->initialize_graphs(mode); },
        [&] { probe->release_graphs(); });
    probe.reset();
    device.synchronize();
    plan  = plan_graph_probe(parameters.profile, parameters.model.ple_disk_geometry(), options,
                             batches, device, moe, GraphProbeBacking::StartupWorkingSet);
    probe = std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device);
    complete_graph_calibration(
        result.memory, device,
        [&](GraphPreparationMode mode) { return probe->initialize_graphs(mode); },
        [&] { probe->release_graphs(); });
    probe.reset();
    device.synchronize();
    phase.complete();
    return result;
}

} // namespace ninfer::models::qwen4
