#include "models/glm5next/program/resources.h"

#include "core/transfer.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace ninfer::models::glm5next {
namespace {
ExecutionPlan checked(ExecutionPlan p) {
    if (!p.profile || !p.capacity.device_bytes ||
        p.capacity.runtime_reservation_bytes != p.reservation_bytes())
        throw std::invalid_argument("GLM5Next Resources require a finalized capacity plan");
    return p;
}
} // namespace

Resources::Resources(ExecutionPlan input, DeviceContext& device, ContextCommunication peer,
                     const distributed::Group* expert, const distributed::Group* vocab)
    : plan(checked(std::move(input))), device_(device),
      context_(device.device(), plan.capacity.device_bytes),
      fixed_(device.device(), plan.fixed_bytes), workspace_(device.device(), plan.workspace.bytes),
      ingress_(plan.frame.host_ingress.bytes), sampling_(plan.frame.sampling_ingress.bytes),
      egress_(plan.pinned_output_bytes), context_counts_(plan.pinned_context_counts_bytes()),
      workspace(workspace_.span().subspan(0, plan.workspace.general_bytes)),
      states(context_.span(), plan.state), main(context_.span(), fixed_.span(), plan.main) {
    if (plan.workspace.vision) vision.emplace(device, *plan.workspace.vision);
    if (plan.mtp) mtp = std::make_unique<CacheViews>(context_.span(), fixed_.span(), *plan.mtp);
    std::vector<context::ContextTableStorage> tables{{0, &main.tables()}};
    if (mtp) tables.push_back({1, &mtp->tables()});
    context = std::make_unique<context::ContextStorage>(context_.span(), MemorySpan{}, tables,
                                                        plan.profile->local.rank);
    const auto binding = [&](std::size_t slot) {
        return peer.group ? context::ContextPeerBinding{peer.group, peer.members,
                                                        plan.peer_staging[slot].bind(fixed_.span()),
                                                        plan.peer_staging[slot].bytes}
                          : context::ContextPeerBinding{};
    };
    compute_actions = std::make_unique<context::ContextMigration>(
        device, *context, device.execution_view(), plan.mapping_elements, 0, binding(0));
    context_actions = std::make_unique<context::ContextMigration>(
        device, *context, device.transfer_view(), plan.mapping_elements, 0, binding(1));
#if NINFER_ENABLE_DISTRIBUTED
    if (plan.distributed_moe) {
        if (!expert)
            throw std::logic_error("GLM5Next cross-replica EP requires its expert communicator");
        distributed_moe = moe::create_distributed_moe_backend(*plan.distributed_moe, *expert, device);
    }
    if (plan.coupled_vocab) {
        if (!vocab)
            throw std::logic_error(
                "GLM5Next cross-replica vocab_tp > tp requires its vocabulary communicator");
        coupled_vocab =
            std::make_unique<CoupledVocabExecutor>(*plan.coupled_vocab, *vocab, device);
    }
#else
    (void)expert;
    (void)vocab;
#endif
    if (plan.frame.kda_records) {
        const auto& layout = *plan.frame.kda_records;
        replay_.reserve(layout.spec.width - 1);
        for (int w = 2; w <= layout.spec.width; ++w) {
            KdaReplayRecords records(fixed_.span(), layout.with_width(w));
            replay_.push_back(
                {records, ops::KdaReplayFoldPlan(records, states.kda().all_layers_view())});
        }
    }
    if (plan.frame.dflash) {
        const auto count = plan.profile->draft->context.capacity;
        copy_bytes(plan.frame.dflash->window_count.region.bind(fixed_.span()),
                   {&count, sizeof(count), Device::cpu()}, device.execution_view());
    }
    std::memset(ingress_.data(), 0, ingress_.size());
    copy_bytes_async(plan.frame.host_ingress.bind(fixed_.span()), ingress_.span(),
                     device.execution_view());
    if (const auto& m = plan.frame.mtp) {
        std::vector<std::int64_t> offsets(plan.shape.max_concurrency);
        for (std::size_t slot = 0; slot < m->tail_offsets.size(); ++slot) {
            for (std::size_t row = 0; row < offsets.size(); ++row)
                offsets[row] = (slot * plan.shape.max_concurrency + row) * m->tail_keys.shape[0] *
                               m->tail_keys.shape[1] * sizeof(std::uint16_t);
            copy_bytes(m->tail_offsets[slot].region.bind(fixed_.span()),
                       {offsets.data(), offsets.size() * sizeof(offsets.front()), Device::cpu()},
                       device.execution_view());
        }
    }
    {
        const auto& r = plan.frame.attention.selection_rows;
        std::vector<std::int32_t> indices(r.shape[0]);
        std::iota(indices.begin(), indices.end(), 0);
        copy_bytes(r.region.bind(fixed_.span()), {indices.data(), r.region.bytes, Device::cpu()},
                   device.execution_view());
    }
    const auto clear = [&](const TensorRegion& r, int value) {
        const auto region = r.region.bind(fixed_.span());
        CUDA_CHECK(cudaMemsetAsync(region.data, value, region.bytes, device.stream()));
    };
    clear(plan.main.tables.page_offsets, 255);
    if (plan.mtp) clear(plan.mtp->tables.page_offsets, 255);
    if (plan.frame.token_counts) clear(*plan.frame.token_counts, 0);
    device.synchronize();
}

Resources::~Resources() {
    try {
        synchronize();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
    }
}

void Resources::synchronize() const {
    std::exception_ptr error;
    const auto attempt = [&](auto&& f) {
        try {
            f();
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    };
    if (compute_actions) attempt([&] { compute_actions->drain(); });
    if (context_actions) attempt([&] { context_actions->drain(); });
    attempt([&] { CUDA_CHECK(cudaStreamSynchronize(device_.transfer_stream())); });
    attempt([&] { device_.synchronize(); });
    if (error) std::rethrow_exception(error);
}

Tensor Resources::tensor(const TensorRegion& region) { return region.bind(fixed_.span()); }

Tensor Resources::packed(const TensorRegion& region, std::initializer_list<std::int32_t> shape) {
    std::uint64_t elements = 1;
    for (const auto n : shape) elements *= dimension(n);
    auto value = tensor(region);
    return value.view({dimension(value.numel())}).slice(0, 0, dimension(elements)).view(shape);
}

Tensor Resources::raw_record(const TensorRegion& plane, int width, int local_rows) {
    return packed(plane, {plane.shape[0], width, local_rows, plane.shape[3]});
}

ops::KpoolTailStateView Resources::mtp_tail(std::uint32_t slot, int rows) {
    const auto& m = plan.frame.mtp.value();
    if (slot >= m.tail_offsets.size() || rows < 1 ||
        rows > static_cast<int>(plan.shape.max_concurrency))
        throw std::out_of_range("GLM5Next provisional tail exceeds frame capacity");
    const auto offsets = tensor(m.tail_offsets[slot]).slice(0, 0, rows);
    const int d = m.tail_keys.shape[0], tail = m.tail_keys.shape[1];
    const TensorRegion field{
        {0, std::size_t(d) * tail * sizeof(std::uint16_t), 16}, DType::BF16, {d, tail, 1, 1}};
    return {{{m.tail_keys.region.bind(fixed_.span()), offsets}, {field, 1, 0}},
            {{m.tail_gates.region.bind(fixed_.span()), offsets}, {field, 1, 0}}};
}

RankMemoryUsage Resources::observe() const {
    RankMemoryUsage out;
    std::size_t coupled_vocab_bytes = 0;
#if NINFER_ENABLE_DISTRIBUTED
    if (coupled_vocab) coupled_vocab_bytes = coupled_vocab->device_bytes();
#endif
    out.allocations.persistent_device_bytes =
        fixed_.size() + (distributed_moe ? distributed_moe->memory().device_bytes : 0) +
        coupled_vocab_bytes;
    out.allocations.context_device_bytes    = context_.size();
    out.allocations.workspace_device_bytes  = workspace_.size();
    out.allocations.io_pinned_bytes         = ingress_.size() + sampling_.size() + egress_.size() +
                                      context_counts_.size() + compute_actions->pinned_bytes() +
                                      context_actions->pinned_bytes();
    const auto peak = std::max(workspace.peak_used(), vision ? vision->workspace_peak_bytes() : 0);
    out.workspace   = {workspace.used(), peak, peak};
    if (vision) {
        out.vision = vision->observe();
        out.allocations.persistent_device_bytes += vision->capacity().output_bytes;
        out.allocations.io_pinned_bytes += vision->capacity().encoder.host_staging_bytes;
    }
    return out;
}

} // namespace ninfer::models::glm5next
