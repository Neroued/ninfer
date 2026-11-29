#include "core/nvtx.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/kernels/cuda/block_scaled/workspace.h"
#include "ops/moe/kernels/cuda/groupwise_int/workspace.h"
#include "ops/moe/kernels/cuda/routing/launch.h"
#include "ops/moe/operands.h"
#include "ops/moe/routed_swiglu/cuda/dispatch.h"
#include "ops/moe/workspace.h"

namespace ninfer::ops {
namespace {
namespace kernel       = detail::moe_cuda;
namespace integer      = kernel::groupwise_int;
namespace block_scaled = kernel::block_scaled;
namespace routing      = kernel::routing;
namespace impl         = detail::moe_routed;

struct CallStorage {
    ExpertRoutes routes;
    Tensor shared;
    routing::RouteStorage route;
    integer::ExpertStorage experts;
    block_scaled::Storage block_scaled;
};

routing::RouterPlan select_router_plan(const impl::Plan& plan, int tokens,
                                       ExpertSubsetKind subset) {
    if (plan.implementation != impl::Implementation::GroupwiseInt) return {};
    return {.algorithm         = tokens == 1            ? routing::RouterAlgorithm::Vector
                                 : plan.integer.grouped ? routing::RouterAlgorithm::Mma
                                                        : routing::RouterAlgorithm::TokenTile,
            .programmatic      = !plan.integer.grouped,
            .count_assignments = plan.integer.grouped && subset == ExpertSubsetKind::All};
}

const impl::ShapePolicy& shape_dispatch(const MoeProfile& profile) {
    detail::validate_moe_profile(profile);
    return impl::shape_dispatch(profile.routed);
}

template <class Arena>
CallStorage allocate(Arena& arena, const impl::Plan& plan, const routing::RouterPlan& router,
                     int tokens, const MoeProfile& profile, ExpertSubsetKind subset) {
    CallStorage out;
    const auto& p     = profile.routed;
    const bool routed = subset != ExpertSubsetKind::None;
    if (routed) { out.routes = detail::allocate_routes(arena, p.top_k, tokens); }
    out.shared = arena.alloc(DType::FP32, {tokens});
    if (routed) {
        // Router scratch remains live during PDL overlap with expert activations.
        out.route = routing::allocate_route(arena, router, tokens, p.experts);
    }
    if (plan.implementation == impl::Implementation::BlockScaled) {
        out.block_scaled = block_scaled::allocate(arena, plan.block_scaled, tokens, routed,
                                                  profile.shared.intermediate);
        return out;
    }
    if (!routed) {
        out.experts = integer::allocate_shared(arena, tokens);
        return out;
    }
    out.experts = plan.integer.grouped
                      ? integer::allocate_grouped(arena, tokens, plan.integer.group, true,
                                                  p.ffn.gate_up_type == QType::Q8_G32_FP16)
                      : integer::allocate_token(arena, tokens, true);
    if (router.count_assignments) {
        out.route.local_ranks = out.experts.groups.local_ranks;
        out.route.tile_counts = out.experts.groups.tile_counts;
    }
    return out;
}
} // namespace

std::size_t topk_softmax_swiglu_moe_workspace_capacity_bytes(const MoeProfile& profile,
                                                             ExpertSubsetKind subset,
                                                             MoeEpilogue mode, int first,
                                                             int last) {
    const auto& shape = shape_dispatch(profile);
    detail::validate_output(DType::BF16, mode);
    detail::validate_interval(first, last);
    detail::validate_subset_kind(subset);
    return detail::interval_capacity(
        first, last, shape.allocation_boundaries, shape.slice_tokens(subset), [&](int tokens) {
            WorkspaceLayoutBuilder layout;
            const auto plan =
                shape.select(profile.routed.ffn, tokens, profile.shared.intermediate, true);
            const auto router = select_router_plan(plan, tokens, subset);
            (void)allocate(layout, plan, router, tokens, profile, subset);
            return layout.peak_bytes(1);
        });
}

void topk_softmax_swiglu_moe(const Tensor& x, const MoeProfile& profile, const MoeWeights& weights,
                             ExpertSubset subset, MoeEpilogue mode, Tensor& destination,
                             MoeTokenValidity validity, MemoryArena& workspace,
                             CudaExecutionView execution, const MoeExecutionHints& hints) {
    const auto& shape = shape_dispatch(profile);
    if (destination.dtype != DType::BF16) {
        throw std::invalid_argument("complete MoE requires BF16 destination");
    }
    detail::MoeOperands operands("topk_softmax_swiglu_moe", execution);
    const auto& p    = profile.routed;
    const int tokens = operands.input(x, p.ffn.hidden);
    operands.validity(validity, tokens);
    operands.output(destination, p.ffn.hidden, tokens, mode);
    operands.control(weights.control, {p.ffn.hidden, p.experts, p.top_k});
    operands.subset(subset, p.experts);
    if (subset.kind != ExpertSubsetKind::None) { operands.experts(weights.routed, p); }
    operands.shared(weights.shared, profile.shared);
    auto workspace_scope = workspace.scope();
    MemoryArena scratch(workspace.alloc_bytes(topk_softmax_swiglu_moe_workspace_capacity_bytes(
        profile, subset.kind, mode, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    nvtx::ScopedRange range(nvtx::Name::TopkSoftmaxSwiGLUMoe, nvtx::Category::Moe, tokens);
    const int slice = shape.slice_tokens(subset.kind);
    for (std::int64_t start = 0; start < tokens; start += slice) {
        const int offset          = static_cast<int>(start);
        const int count           = std::min(tokens - offset, slice);
        const auto plan           = shape.select(p.ffn, count, profile.shared.intermediate, true);
        const auto router         = select_router_plan(plan, count, subset.kind);
        const auto input          = x.slice(1, offset, count);
        auto output               = destination.slice(1, offset, count);
        auto scope                = scratch.scope();
        auto storage              = allocate(scratch, plan, router, count, profile, subset.kind);
        const auto token_validity = kernel::token_validity(validity, offset);
        storage.experts.token_validity      = token_validity;
        storage.block_scaled.token_validity = token_validity;
        const ScaledSwiGLUTerm shared{weights.shared, storage.shared};
        if (plan.implementation == impl::Implementation::BlockScaled) {
            block_scaled::launch_control_shared(
                input, weights, storage.routes, subset, storage.shared, storage.route.scores,
                storage.block_scaled, plan.block_scaled, token_validity, execution);
            block_scaled::launch(input, weights.routed, storage.routes, subset, &shared, mode,
                                 output, plan.block_scaled, storage.block_scaled, execution,
                                 {.shared_activation = true,
                                  .route_counts = storage.block_scaled.groups.counts != nullptr});
            continue;
        }
        if (subset.kind == ExpertSubsetKind::None) {
            routing::launch_shared_gate(input, weights.control, storage.shared, token_validity,
                                        execution);
            integer::launch_shared_swiglu(input, shared, mode, output, storage.experts,
                                          plan.integer.shared, execution);
            continue;
        }
        const MoeExecutionHints shared_prefetch{weights.shared.down.weight.qdata,
                                                std::size_t(p.ffn.hidden) *
                                                    profile.shared.intermediate};
        const MoeExecutionHints next_prefetch{
            hints.read_ahead, std::min(hints.read_ahead_bytes, std::size_t{8} << 20)};
        routing::launch_route(input, weights.control, storage.routes, storage.shared, router,
                              storage.route, count == 1 ? shared_prefetch : MoeExecutionHints{},
                              token_validity, execution);
        if (plan.integer.grouped) {
            if (!router.count_assignments) {
                integer::launch_group_count(storage.routes, subset, storage.experts.groups,
                                            execution);
            }
            integer::launch_group_scan(storage.routes, plan.integer.group, storage.experts.groups,
                                       execution);
            if (plan.integer.group.adaptive) {
                integer::launch_token_swiglu(input, p, weights.routed, storage.routes, subset,
                                             &shared, mode, output, plan.integer.token,
                                             storage.experts, {}, execution, true);
            }
            integer::launch_group_index(storage.routes, storage.experts.groups, execution);
            integer::launch_grouped_swiglu(input, p, weights.routed, storage.routes, &shared, mode,
                                           output, plan.integer.group, storage.experts, execution);
        } else {
            integer::launch_token_swiglu(input, p, weights.routed, storage.routes, subset, &shared,
                                         mode, output, plan.integer.token, storage.experts,
                                         count == 1 ? next_prefetch : MoeExecutionHints{},
                                         execution);
        }
    }
}
} // namespace ninfer::ops
