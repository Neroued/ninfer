#include "models/qwen4_exp/program/resources.h"
#include "core/startup.h"
#include "core/transfer.h"
#include "ninfer/ops/sampling.h"

#include <cstring>

namespace ninfer::models::qwen4_exp {
namespace {
ExecutionPlan checked_plan(const execution::Parameters& p, ExecutionPlan plan) {
    if (plan.profile != p.profile ||
        plan.capacity.runtime_reservation_bytes != plan.device_reservation_bytes())
        throw std::invalid_argument("Qwen4Exp resources require the finalized parameter plan");
    return plan;
}
} // namespace

Resources::Resources(const execution::Parameters& p, ExecutionPlan input, DeviceContext& device,
                     const StartupObserver& observer, const distributed::Group* expert,
                     const distributed::Group* pp_prev, const distributed::Group* pp_next,
                     const distributed::Group* vocab)
    : plan(checked_plan(p, std::move(input))), device_(device), buffers_(plan.persistent.buffers),
      context_(device.device(), plan.capacity.device_bytes),
      persistent_(device.device(), plan.persistent.bytes),
      workspace_(device.device(), plan.workspace.bytes), ingress_(plan.pinned_io_bytes),
      egress_(plan.pinned_output_bytes), sampling_(plan.pinned_sampling_bytes),
      ple_handoff_(plan.pinned_ple_handoff_bytes), compute_aux_(plan.pinned_aux_bytes()),
      context_counts_(plan.pinned_context_counts_bytes()), ple_stream_(device),
      ple_transfer_(device.execution_view(ple_stream_.stream())),
      workspace(workspace_.span().subspan(0, plan.workspace.general_bytes)) {
    if (plan.host_context_bytes) {
        StartupPhaseScope phase(observer, StartupPhase::HostContextPin, StartupProgressUnit::Bytes,
                                plan.host_context_bytes);
        host_context_ = PinnedHostBuffer(plan.host_context_bytes);
        phase.complete(plan.host_context_bytes, plan.host_context_bytes);
    }
    if (plan.workspace.vision) vision.emplace(device, *plan.workspace.vision);
    const auto backing = persistent_.span();
    std::memset(ingress_.data(), 0, ingress_.size());
    copy_bytes_async(plan.persistent.buffers.host_region.bind(backing),
                     ingress_slot(0).subspan(0, plan.persistent.buffers.host_region.bytes),
                     device.execution_view());
    states = std::make_unique<StateViews>(context_.span(), plan.persistent.state);
    main   = std::make_unique<QsaCache>(context_.span(), backing, plan.persistent.main);
    if (plan.persistent.mtp)
        mtp = std::make_unique<QsaCache>(context_.span(), backing, *plan.persistent.mtp);
    std::vector<context::ContextTableStorage> pools;
    for (std::uint32_t i = 0; i < pool_count(); ++i) pools.push_back({i, &pool(i).tables()});
    context = std::make_unique<context::ContextStorage>(context_.span(), host_context_.span(),
                                                        pools, p.profile->local.rank);
    const auto compute_slots    = std::max<std::size_t>(1U, plan.compute_frame_slots);
    const auto mapping_elements = plan.pinned_context_bytes() / (compute_slots + 1U) / sizeof(std::int64_t);
    compute_actions_slots_.reserve(compute_slots);
    for (std::size_t s = 0; s < compute_slots; ++s) {
        compute_actions_slots_.push_back(std::make_unique<context::ContextMigration>(
            device, *context, device.execution_view(), mapping_elements));
    }
    compute_actions = compute_actions_slots_.front().get();
    context_actions =
        std::make_unique<context::ContextMigration>(device, *context, mapping_elements);
#if NINFER_ENABLE_DISTRIBUTED
    if (plan.distributed_moe) {
        if (!expert)
            throw std::logic_error("Qwen4Exp cross-replica EP requires its expert communicator");
        distributed_moe = moe::create_distributed_moe_backend(*plan.distributed_moe, *expert, device);
    }
    if (plan.coupled_vocab) {
        if (!vocab)
            throw std::logic_error(
                "Qwen4Exp cross-replica vocab_tp > tp requires its vocabulary communicator");
        coupled_vocab =
            std::make_unique<CoupledVocabExecutor>(*plan.coupled_vocab, *vocab, device);
    }
    if (pp_prev && plan.persistent.buffers.pp_recv_staging) {
        pp_recv = std::make_unique<distributed::PpStageLink>(
            *pp_prev, device, plan.persistent.buffers.pp_recv_staging->bind(backing));
    }
    if (pp_next && plan.persistent.buffers.pp_send_staging) {
        pp_send = std::make_unique<distributed::PpStageLink>(
            *pp_next, device, plan.persistent.buffers.pp_send_staging->bind(backing));
    }
#else
    (void)expert;
    (void)pp_prev;
    (void)pp_next;
    (void)vocab;
#endif
    if (plan.persistent.buffers.gdn_records) {
        const auto& layout = *plan.persistent.buffers.gdn_records;
        replay_widths_.reserve(layout.spec.width - 1);
        for (int w = 2; w <= layout.spec.width; ++w) {
            GdnReplayRecords records(backing, layout.with_width(w));
            replay_widths_.push_back(
                {records, ops::GdnReplayFoldPlan(records, states->gdn().all_layers_view({}))});
        }
    }
    if (plan.moe) {
        std::vector<const moe::Parameters*> layers;
        for (const auto& layer : p.text.layers) layers.push_back(&layer.moe);
        experts = plan.moe->create(layers, p.model.expert_banks(), device,
                                   plan.graph_probe ? moe::ResourcePurpose::GraphCalibration
                                                    : moe::ResourcePurpose::Execution);
    }
    if (p.profile->local.owns_ple) {
        if (const auto* table =
                std::get_if<std::shared_ptr<const ple::disk::Table>>(&p.model.ple_table());
            table && *table) {
            ple_upload  = std::make_unique<ple::UploadSlots>(device, plan.ple.max_positions, 2);
            ple_prepare = std::make_unique<ple::disk::PrepareService>(
                **table, p.profile->config.text.ple.eos, plan.ple, ple_upload->host_slots());
            if (ple_prepare->memory_bytes() != plan.ple_prepare_bytes ||
                ple_upload->memory().device_bytes != plan.ple_upload.device_bytes)
                throw std::logic_error("PLE allocated capacity differs from the execution plan");
        }
    }
    if (plan.persistent.buffers.mtp) {
        const auto& tail = *plan.persistent.buffers.mtp;
        const auto& qsa  = plan.profile->config.text.qsa;
        std::vector<std::int64_t> offsets(plan.shape.max_concurrency);
        const auto upload_offsets = [&](const TensorRegion& target, std::size_t stride) {
            for (std::size_t row = 0; row < offsets.size(); ++row) offsets[row] = row * stride;
            copy_bytes(target.region.bind(backing),
                       {offsets.data(), offsets.size() * sizeof(offsets.front()), Device::cpu()},
                       device.execution_view());
        };
        upload_offsets(tail.tail_key_offsets,
                       qsa.index_key_width() * (qsa.compression - 1) * sizeof(std::uint16_t));
        upload_offsets(tail.tail_coordinate_offsets, 3 * sizeof(std::int32_t));
    }
    if (const auto& counts = plan.persistent.buffers.token_counts)
        CUDA_CHECK(
            cudaMemsetAsync(counts->bind(backing).data, 0, counts->region.bytes, device.stream()));
    device.synchronize();
}

Resources::~Resources() {
    ple_prepare.reset();
    try {
        synchronize();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
    }
    ple_upload.reset();
}

void Resources::synchronize() const {
    std::exception_ptr failure;
    const auto attempt = [&](auto&& action) {
        try {
            action();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    };
    for (auto& slot : compute_actions_slots_)
        if (slot) attempt([&] { slot->drain(); });
    if (context_actions) attempt([&] { context_actions->drain(); });
#if NINFER_ENABLE_DISTRIBUTED
    if (pp_recv) attempt([&] { pp_recv->drain(); });
    if (pp_send) attempt([&] { pp_send->drain(); });
#endif
    if (experts) attempt([&] { experts->synchronize(); });
    const auto wait_stream = [](cudaStream_t stream) {
        const auto status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Qwen4Exp stream drain: ") +
                                     cudaGetErrorString(status));
    };
    attempt([&] { wait_stream(ple_transfer_.stream()); });
    attempt([&] { wait_stream(device_.transfer_stream()); });
    attempt([&] { wait_stream(device_.stream()); });
    if (failure) std::rethrow_exception(failure);
}

QsaCache& Resources::pool(std::uint32_t index) {
    if (index >= pool_count()) throw std::out_of_range("Qwen4Exp context pool");
    return index == 0 ? *main : *mtp;
}

const QsaCache& Resources::pool(std::uint32_t index) const {
    if (index >= pool_count()) throw std::out_of_range("Qwen4Exp context pool");
    return index == 0 ? *main : *mtp;
}

Tensor Resources::tensor(const TensorRegion& region) { return region.bind(persistent()); }

Tensor Resources::packed(const TensorRegion& region, std::initializer_list<std::int32_t> shape) {
    std::size_t bytes = dtype_size(region.dtype);
    for (const auto extent : shape) {
        if (extent < 1 || bytes > SIZE_MAX / std::size_t(extent))
            throw std::invalid_argument("Qwen4Exp packed tensor extent is invalid");
        bytes *= extent;
    }
    if (bytes > region.region.bytes)
        throw std::invalid_argument("Qwen4Exp packed tensor exceeds frame capacity");
    return Tensor(region.region.bind(persistent()).subspan(0, bytes), region.dtype, shape);
}

Resources::MainRecords Resources::main_records(std::int32_t width, std::int32_t batch) {
    const auto& qsa   = buffers_.main_qsa;
    const auto layers = dimension(qsa.layers);
    return {packed(qsa.keys, {qsa.keys.shape[0], width, batch, layers}),
            packed(qsa.coordinates, {3, width, batch, layers}),
            buffers_.ple_records.region.bytes
                ? packed(buffers_.ple_records, {buffers_.ple_records.shape[0], width, batch})
                : Tensor{}};
}

void Resources::select_batch(std::uint32_t rows) {
    if (selected_rows_ == rows) return;
    select_buffer_rows(buffers_, plan.persistent.buffers, rows);
    selected_rows_ = rows;
}

namespace {
template <class Layout>
execution::BatchView bind_batch(Resources& resources, const Layout& layout,
                                const TensorRegion& tables, const TensorRegion& ids,
                                std::int32_t tokens, std::int32_t batch, std::uint32_t visible) {
    const auto row = [&](const TensorRegion& r) { return resources.tensor(r).slice(0, 0, batch); };
    return {tokens,
            batch,
            resources.packed(ids, {tokens, batch}),
            resources.packed(layout.positions, {tokens, batch}),
            resources.packed(layout.rope_positions, {tokens, 3, batch}),
            row(layout.valid_columns),
            row(layout.source_offsets),
            row(layout.destination_offsets),
            row(tables),
            row(layout.base_positions),
            row(layout.record_offsets),
            visible,
            row(layout.live_rows)};
}
} // namespace

execution::BatchView Resources::main_batch(std::int32_t tokens, std::int32_t batch,
                                           std::uint32_t visible, bool sequence) {
    const auto& layout = sequence ? buffers_.batch : buffers_.decode;
    const auto& ids    = !sequence && tokens > 1 ? buffers_.mtp->verify_ids : layout.ids;
    return bind_batch(*this, layout, layout.main_tables, ids, tokens, batch, visible);
}

execution::BatchView Resources::mtp_batch(const MtpBatchLayout& layout, std::int32_t tokens,
                                          std::int32_t batch, std::uint32_t visible) {
    return bind_batch(*this, layout, layout.table_rows, layout.ids, tokens, batch, visible);
}

ops::QsaTailStateView Resources::mtp_working_tail(std::uint32_t slot, std::int32_t batch) {
    const auto& frame = *buffers_.mtp;
    const auto& qsa   = plan.profile->config.text.qsa;
    const auto width = dimension(qsa.index_key_width()), history = dimension(qsa.compression - 1);
    const auto keys        = packed(frame.tail_keys, {width, history, batch, 3}).slice(3, slot, 1);
    const auto coordinates = packed(frame.tail_coordinates, {3, batch, 3}).slice(2, slot, 1);
    const auto field       = [&](const Tensor& values, const TensorRegion& offsets,
                           std::array<std::int32_t, 4> shape, std::size_t bytes) {
        return StateFieldView{
                  {{values.data, values.bytes(), values.device}, tensor(offsets).slice(0, 0, batch)},
                  {{{0, bytes, dtype_size(values.dtype)}, values.dtype, shape}, 1, bytes}};
    };
    return {
        field(keys, frame.tail_key_offsets, {width, history, 1, 1},
              std::size_t(width) * history * sizeof(std::uint16_t)),
        field(coordinates, frame.tail_coordinate_offsets, {3, 1, 1, 1}, 3 * sizeof(std::int32_t))};
}
} // namespace ninfer::models::qwen4_exp
