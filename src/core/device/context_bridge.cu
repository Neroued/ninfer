#include "cuda_bridge.h"
#include "flat_map.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/log.h"
#include "ninfer/core/nvtx.h"
#include "ninfer/model/pd_transfer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer {
namespace {

__global__ void fill_u32_kernel(std::uint32_t* dst, std::size_t count, std::uint32_t value) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] = value;
    }
}

__global__ void zero_bytes_kernel(std::byte* dst, std::size_t bytes) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    // Fast 4-byte vectorized zero when aligned, scalar fallback for tail/unaligned bytes.
    const auto addr = reinterpret_cast<std::uintptr_t>(dst);
    if ((addr & 3u) == 0 && bytes >= 4) {
        const std::size_t words = bytes / 4;
        auto* wptr              = reinterpret_cast<std::uint32_t*>(dst);
        for (std::size_t i = idx; i < words; i += stride) {
            wptr[i] = 0u;
        }
        const std::size_t tail_start = words * 4;
        for (std::size_t i = tail_start + idx; i < bytes; i += stride) {
            dst[i] = std::byte{0};
        }
        return;
    }
    for (std::size_t i = idx; i < bytes; i += stride) {
        dst[i] = std::byte{0};
    }
}

__global__ void scatter_page_table_kernel(const DevicePageScatterEntry* entries,
                                          std::uint32_t count) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const auto entry                      = entries[idx];
        entry.page_table_base[entry.flat_index] = entry.raw_offset;
    }
}

MemorySpan resolve_arena_span(context::StorageTier tier, std::uint64_t offset, std::size_t bytes,
                              const ArenaBacking& device_arena, const ArenaBacking* host_arena) {
    if (tier == context::StorageTier::Device) {
        return const_cast<ArenaBacking&>(device_arena).span().subspan(
            static_cast<std::size_t>(offset), bytes);
    }
    if (host_arena == nullptr) {
        throw std::invalid_argument("ContextPatchApplier requires Host ArenaBacking for Host op");
    }
    return const_cast<ArenaBacking*>(host_arena)->span().subspan(
        static_cast<std::size_t>(offset), bytes);
}

} // namespace

void initialize_fixed_aux_page_tables(FixedAuxPool& aux_pool, ExecutionView stream) {
    const auto& plan = aux_pool.plan();
    DeviceScope scope(stream.device_id());
    for (std::uint32_t t = 0; t < plan.device_page_tables.size(); ++t) {
        if (!aux_pool.has_device_page_table(t)) { continue; }
        auto span               = aux_pool.device_page_table_span(t);
        const std::size_t count = span.bytes / sizeof(std::uint32_t);
        if (count == 0) { continue; }
        const unsigned threads = 256;
        const unsigned blocks  = static_cast<unsigned>(
            std::min<std::size_t>((count + threads - 1) / threads, 1024));
        fill_u32_kernel<<<blocks, threads, 0, cuda_stream_of(stream)>>>(
            reinterpret_cast<std::uint32_t*>(span.data), count,
            context::PageOffset256::kInvalidRaw);
        CUDA_CHECK(cudaGetLastError());
    }
    for (std::uint32_t t = 0; t < plan.host_page_tables.size(); ++t) {
        if (!aux_pool.has_host_page_table(t)) { continue; }
        auto table = aux_pool.host_page_table(t);
        std::fill(table.begin(), table.end(), context::kInvalidByteOffset);
    }
}

void zero_device_bytes_kernel_async(MemorySpan destination, ExecutionView stream) {
    validate_memory_span(destination);
    if (!is_device_memory(destination.kind) || destination.device_id != stream.device_id()) {
        throw std::invalid_argument(
            "zero_device_bytes_kernel_async requires Device memory on stream device");
    }
    if (destination.bytes == 0) { return; }
    DeviceScope scope(stream.device_id());
    const unsigned threads = 256;
    const std::size_t work = (destination.bytes + 3) / 4;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::size_t>((work + threads - 1) / threads, 1024));
    zero_bytes_kernel<<<blocks, threads, 0, cuda_stream_of(stream)>>>(destination.data, destination.bytes);
    CUDA_CHECK(cudaGetLastError());
}

struct ContextPatchApplier::ScatterIndex {
    FlatMap<std::uint64_t, std::size_t> positions;
};

ContextPatchApplier::FlightStaging::FlightStaging(const DeviceContext& ctx, std::size_t scatter_cap,
                                                  std::size_t relocate_cap)
    : host_scatter(scatter_cap * sizeof(DevicePageScatterEntry)),
      device_scatter(ctx.device_id(), scatter_cap * sizeof(DevicePageScatterEntry)),
      relocate_batch(ctx.device_id(), relocate_cap),
      scatter_flush_event(ctx),
      scatter_capacity(scatter_cap) {}

ContextPatchApplier::ContextPatchApplier(const DeviceContext& device_ctx,
                                         std::uint32_t max_flight_slots,
                                         std::size_t scatter_capacity_per_slot,
                                         std::size_t relocate_batch_capacity)
    : device_id_(device_ctx.device_id()), scatter_index_(std::make_unique<ScatterIndex>()) {
    if (max_flight_slots == 0 || scatter_capacity_per_slot == 0 || relocate_batch_capacity == 0) {
        throw std::invalid_argument("ContextPatchApplier requires positive slot and staging sizes");
    }
    scatter_index_->positions.reserve(scatter_capacity_per_slot);
    slots_.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        slots_.emplace_back(device_ctx, scatter_capacity_per_slot, relocate_batch_capacity);
    }
}

ContextPatchApplier::~ContextPatchApplier() = default;

void ContextPatchApplier::apply(const context::ContextStepPatch& patch, std::uint32_t flight_slot,
                                ExecutionView compute_stream, const ArenaBacking& device_arena,
                                const ArenaBacking* host_arena, FixedAuxPool& aux_pool,
                                std::size_t state_image_bytes,
                                std::vector<ResolvedStateBinding>& out_state_bindings) {
    nvtx::ScopedRange range(nvtx::Name::ContextPatchApply, nvtx::Category::Runtime);
    if (flight_slot >= slots_.size()) {
        throw std::out_of_range("ContextPatchApplier flight_slot exceeds configured slots");
    }
    if (compute_stream.device_id() != device_id_) {
        throw std::invalid_argument("ContextPatchApplier compute_stream device mismatch");
    }

    auto& slot = slots_[flight_slot];
    ++stats_.patches_applied;

    // 1. Execute record_ops in exact sequential order on compute_stream.
    //    CopyBatch detects read/write dependencies while allowing shared sources.
    auto flush_relocate_batch = [&]() {
        if (slot.relocate_batch.size() > 0) {
            slot.relocate_batch.submit(compute_stream);
            slot.relocate_batch.clear();
        }
    };
    slot.relocate_batch.clear();
    for (const auto& op : patch.record_ops) {
        if (op.bytes == 0) { continue; }
        if (op.kind == context::RecordOp::Kind::RelocatePage) {
            auto src_span = resolve_arena_span(op.src_tier, op.src_byte_offset, op.bytes,
                                               device_arena, host_arena);
            auto dst_span = resolve_arena_span(op.dst_tier, op.dst_byte_offset, op.bytes,
                                               device_arena, host_arena);
            if (!is_device_memory(src_span.kind) && !is_device_memory(dst_span.kind)) {
                flush_relocate_batch();
                copy_bytes(dst_span, src_span);
            } else if (!slot.relocate_batch.try_append(dst_span, src_span)) {
                flush_relocate_batch();
                if (!slot.relocate_batch.try_append(dst_span, src_span)) {
                    copy_bytes_async(dst_span, src_span, compute_stream);
                }
            }
            ++stats_.relocate_ops;
        } else if (op.kind == context::RecordOp::Kind::PromoteH2D) {
            flush_relocate_batch();
            auto src_span = resolve_arena_span(op.src_tier, op.src_byte_offset, op.bytes,
                                               device_arena, host_arena);
            auto dst_span = resolve_arena_span(op.dst_tier, op.dst_byte_offset, op.bytes,
                                               device_arena, host_arena);
            if (is_device_memory(src_span.kind) || is_device_memory(dst_span.kind)) {
                copy_bytes_async(dst_span, src_span, compute_stream);
            } else {
                copy_bytes(dst_span, src_span);
            }
            ++stats_.promote_ops;
        } else if (op.kind == context::RecordOp::Kind::ClearState) {
            flush_relocate_batch();
            auto dst_span = resolve_arena_span(op.dst_tier, op.dst_byte_offset, op.bytes,
                                               device_arena, host_arena);
            if (is_device_memory(dst_span.kind)) {
                zero_device_bytes_kernel_async(dst_span, compute_stream);
            } else {
                std::memset(dst_span.data, 0, dst_span.bytes);
            }
            ++stats_.clear_state_ops;
        } else if (op.kind == context::RecordOp::Kind::CopyState) {
            flush_relocate_batch();
            auto src_span = resolve_arena_span(op.src_tier, op.src_byte_offset, op.bytes,
                                               device_arena, host_arena);
            auto dst_span = resolve_arena_span(op.dst_tier, op.dst_byte_offset, op.bytes,
                                               device_arena, host_arena);
            if (is_device_memory(src_span.kind) || is_device_memory(dst_span.kind)) {
                copy_bytes_async(dst_span, src_span, compute_stream);
            } else {
                copy_bytes(dst_span, src_span);
            }
            ++stats_.copy_state_ops;
        }
    }
    flush_relocate_batch();

    // 2. Batched DevicePageTable scatter with deterministic last-write-wins coalescing on CPU
    //    so parallel GPU threads NEVER race writing two offsets to the same table slot.
    if (!patch.device_page_writes.empty()) {
        const std::size_t raw_count = patch.device_page_writes.size();
        auto* host_entries            = reinterpret_cast<DevicePageScatterEntry*>(slot.host_scatter.data());
        const std::uint32_t row_pages = aux_pool.max_logical_pages();
        auto& positions = scatter_index_->positions;
        positions.clear();
        std::size_t unique_count = 0;
        const std::uint32_t cp_div = std::max(1U, aux_pool.plan().cp_size);
        auto flush_scatter = [&](bool reuse_host) {
            const auto bytes = unique_count * sizeof(DevicePageScatterEntry);
            copy_bytes_async(slot.device_scatter.span().subspan(0, bytes),
                             slot.host_scatter.span().subspan(0, bytes), compute_stream);
            // Fence only the host read. FIFO order protects the device buffer and later writes.
            if (reuse_host) { slot.scatter_flush_event.record(compute_stream); }
            DeviceScope scope(device_id_);
            constexpr unsigned threads = 256;
            const auto blocks = static_cast<unsigned>((unique_count + threads - 1) / threads);
            scatter_page_table_kernel<<<blocks, threads, 0, cuda_stream_of(compute_stream)>>>(
                reinterpret_cast<const DevicePageScatterEntry*>(slot.device_scatter.data()),
                static_cast<std::uint32_t>(unique_count));
            CUDA_CHECK(cudaGetLastError());
            if (reuse_host) { slot.scatter_flush_event.synchronize(); }
        };
        for (const auto& w : patch.device_page_writes) {
            auto tbl_span = aux_pool.device_page_table_span(w.track_id);
            std::uint32_t local_p = (cp_div > 1U) ? (w.logical_page / cp_div) : w.logical_page;
            const std::uint32_t swa_b = (w.track_id < aux_pool.plan().track_swa_blocks.size())
                                            ? aux_pool.plan().track_swa_blocks[w.track_id]
                                            : 0U;
            if (swa_b > 0U) { local_p %= swa_b; }
            if (w.table_row >= aux_pool.max_active_seqs() || local_p >= row_pages) {
                throw std::out_of_range("DevicePageTable write out of bounds");
            }
            const std::uint32_t flat_idx = w.table_row * row_pages + local_p;
            const std::uint64_t key =
                (static_cast<std::uint64_t>(w.track_id) << 32) | static_cast<std::uint64_t>(flat_idx);
            const DevicePageScatterEntry entry{
                reinterpret_cast<std::uint32_t*>(tbl_span.data),
                flat_idx,
                w.offset.raw,
            };
            if (unique_count == slot.scatter_capacity) {
                if (auto it = positions.find(key); it != positions.end()) {
                    host_entries[it->second] = entry;
                    continue;
                }
                flush_scatter(true);
                positions.clear();
                unique_count = 0;
            }
            auto [it, inserted] = positions.try_emplace(key, unique_count);
            host_entries[it->second] = entry;
            if (inserted) { ++unique_count; }
        }
        flush_scatter(false);
        stats_.device_page_writes += raw_count;
    }

    // 3. HostDirect page table writes (CPU-side table).
    const std::uint32_t h_cp_div = std::max(1U, aux_pool.plan().cp_size);
    for (const auto& hw : patch.host_page_writes) {
        auto row_span = aux_pool.host_page_table_row(hw.track_id, hw.table_row);
        std::uint32_t local_p = (h_cp_div > 1U) ? (hw.logical_page / h_cp_div) : hw.logical_page;
        const std::uint32_t swa_b = (hw.track_id < aux_pool.plan().track_swa_blocks.size())
                                        ? aux_pool.plan().track_swa_blocks[hw.track_id]
                                        : 0U;
        if (swa_b > 0U) { local_p %= swa_b; }
        if (local_p >= row_span.size()) {
            throw std::out_of_range("HostPageTable write out of bounds");
        }
        row_span[local_p] = hw.host_byte_offset;
        ++stats_.host_page_writes;
    }

    // 5. Resolve StateBindings into direct GPU pointers.
    out_state_bindings.clear();
    out_state_bindings.reserve(patch.state_bindings.size());
    for (const auto& sb : patch.state_bindings) {
        ResolvedStateBinding resolved;
        resolved.seq_id        = sb.seq_id;
        resolved.table_row     = sb.table_row;
        resolved.state_bytes   = state_image_bytes;
        resolved.zero_init_src = sb.zero_init_src;
        if (sb.src_byte_offset != context::kInvalidByteOffset && state_image_bytes > 0) {
            resolved.src_ptr = device_arena.data() + sb.src_byte_offset;
        }
        if (sb.dst_byte_offset != context::kInvalidByteOffset && state_image_bytes > 0) {
            resolved.dst_ptr = const_cast<ArenaBacking&>(device_arena).data() + sb.dst_byte_offset;
        }
        out_state_bindings.push_back(resolved);
    }
}

GpuExecutionBackend::FlightState::FlightState(const DeviceContext& ctx, std::size_t output_bytes)
    : tokens_event(ctx),
      retire_event(ctx),
      timing_start_event(ctx, /*enable_timing=*/true),
      timing_end_event(ctx, /*enable_timing=*/true),
      timing_resume_start_event(ctx, /*enable_timing=*/true),
      timing_resume_end_event(ctx, /*enable_timing=*/true),
      output_staging(output_bytes) {}

GpuExecutionBackend::GpuExecutionBackend(DeviceContext& device_ctx,
                                         const ArenaBacking& device_arena,
                                         const ArenaBacking* host_arena, FixedAuxPool& aux_pool,
                                         WorkspaceArena& workspace, GpuStepExecutor& executor,
                                         GpuExecutionBackendConfig config)
    : device_ctx_(device_ctx),
      device_arena_(device_arena),
      host_arena_(host_arena),
      aux_pool_(aux_pool),
      workspace_(workspace),
      executor_(executor),
      config_(config),
      step_timing_enabled_(config.enable_step_timing),
      patch_applier_(device_ctx, config.max_flight_slots, config.scatter_capacity_per_slot),
      arena_copy_batch_(device_ctx.device_id(), 512) {
    if (config_.max_flight_slots == 0 || config_.output_staging_bytes == 0) {
        throw std::invalid_argument("GpuExecutionBackend requires positive flight slots and staging");
    }
    free_transfer_events_.reserve(kMaxInFlightTransferEvents);
    completed_arena_transfers_.reserve(kMaxInFlightTransferEvents);
    for (std::size_t i = 0; i < kMaxInFlightTransferEvents; ++i) {
        free_transfer_events_.emplace_back(device_ctx_);
    }
    flights_.reserve(config_.max_flight_slots);
    active_indices_.reserve(config_.max_flight_slots);
    for (std::uint32_t i = 0; i < config_.max_flight_slots; ++i) {
        flights_.emplace_back(device_ctx_, config_.output_staging_bytes);
    }
}

void GpuExecutionBackend::cancel_dispatched_flights() noexcept {
    for (const auto& f : flights_) {
        if (!f.active || f.pending_submit) { continue; }
        executor_.on_cancel_step(f.command.flight_slot);
    }
}

namespace {

std::string describe_failure(const GpuStepFailure& failure) {
    const auto prefix = failure.flight_slot == UINT32_MAX
                            ? "Unrecoverable collective failure: "
                            : "Unrecoverable GPU reader failure in flight slot " +
                                  std::to_string(failure.flight_slot) + ": ";
    try {
        std::rethrow_exception(failure.cause);
    } catch (const std::exception& ex) {
        return prefix + ex.what();
    } catch (...) {
        return prefix + "unknown exception";
    }
}

} // namespace

GpuExecutionBackend::~GpuExecutionBackend() {
    bool any_active = false;
    for (const auto& f : flights_) {
        if (f.active) { any_active = true; }
    }
    cancel_dispatched_flights();

    // Open submissions have no retire event. Drain both streams before waiting on host readers.
    if (any_active) {
        try {
            device_ctx_.synchronize(StreamDomain::Compute);
        } catch (...) {}
    }
    {
        std::lock_guard lk(arena_transfer_mu_);
        if (any_active || !pending_arena_transfers_.empty()) {
            try {
                device_ctx_.synchronize(StreamDomain::Transfer);
            } catch (...) {}
            pending_arena_transfers_.clear();
        }
    }
    if (!any_active) { return; }

    // Async flight storage must remain live until every executor-owned reader has exited.
    using Clock     = std::chrono::steady_clock;
    auto next_warn  = Clock::now() + std::chrono::seconds(5);
    for (unsigned attempt = 0; ; ++attempt) {
        bool drained = true;
        for (auto& f : flights_) {
            if (!f.active || f.pending_submit) { continue; }
            if (executor_.is_step_retired(f.command.flight_slot)) {
                f.active = false;
            } else {
                drained = false;
            }
        }
        if (drained) { break; }
        // A collective abort wakes GPU work but does not retire independent host readers.
        if (const auto* failure = executor_.unrecoverable_error();
            failure && failure->flight_slot != UINT32_MAX) {
            try {
                log::error("gpu", describe_failure(*failure) +
                                      ". Stopping teardown wait with unretired readers.");
            } catch (...) {}
            break;
        }
        const auto now = Clock::now();
        if (now >= next_warn) {
            try {
                log::warn("gpu", "Still waiting for cancelled step readers to exit during teardown");
            } catch (...) {}
            next_warn = now + std::chrono::seconds(5);
        }
        if (attempt < 64) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void GpuExecutionBackend::on_execution_thread_start() {
    device_ctx_.bind_to_current_thread();
}

void GpuExecutionBackend::set_step_timing_enabled(bool enabled) {
    config_.enable_step_timing = enabled;
    step_timing_enabled_.store(enabled, std::memory_order_relaxed);
}

bool GpuExecutionBackend::step_timing_enabled() const noexcept {
    return step_timing_enabled_.load(std::memory_order_relaxed);
}

void GpuExecutionBackend::reset_epoch_watermark() {
    for (const auto& f : flights_) {
        if (f.active) {
            throw std::logic_error(
                "GpuExecutionBackend::reset_epoch_watermark called with active flight slots");
        }
    }
    last_retired_compute_epoch_ = 0U;
}

void GpuExecutionBackend::submit_envelope(const model::CollectiveEnvelope& envelope) {
    if (const auto* failure = executor_.unrecoverable_error()) {
        throw std::runtime_error(describe_failure(*failure));
    }
    if (envelope.replica_commands.empty()) {
        throw std::invalid_argument("GpuExecutionBackend expects at least 1 replica_command");
    }
    const model::StepCommand* cmd_ptr = nullptr;
    for (const auto& rc : envelope.replica_commands) {
        if (rc.replica_id == config_.local_replica_id) {
            cmd_ptr = &rc;
            break;
        }
    }
    if (cmd_ptr == nullptr) { cmd_ptr = &envelope.replica_commands[0]; }
    const auto& cmd = *cmd_ptr;
    if (cmd.flight_slot >= flights_.size()) {
        throw std::out_of_range("StepCommand flight_slot exceeds GpuExecutionBackend capacity");
    }
    auto& flight = flights_[cmd.flight_slot];
    if (flight.active) {
        throw std::logic_error("StepCommand reuses an in-flight slot before device retirement");
    }

    if (!fatal_error_.empty()) {
        throw std::runtime_error("GpuExecutionBackend is in fatal state: " + fatal_error_);
    }
    flight.command           = cmd;
    flight.envelope          = envelope;
    flight.eplb_ack          = {};
    flight.queued_decisions.clear();
    flight.submit_seq          = next_submit_seq_++;
    flight.stage_launch_ns     = 0;
    flight.active              = true;
    flight.pending_submit      = false;
    flight.in_progress         = false;
    flight.awaiting_decision   = false;
    flight.tokens_emitted      = false;
    flight.retired_emitted     = false;
    flight.decision_emitted    = false;
    flight.timing_active          = false;
    flight.timing_end_recorded    = false;
    flight.timing_resume_recorded = false;
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);
    flight.is_empty_step =
        (cmd.mode == model::StepMode::Idle ||
         (is_zero_src && !config_.execute_zero_source) ||
         (!is_zero_src && cmd.work.empty()));
    ++stats_.envelopes_submitted;

    // Even a page-table patch must follow every earlier suffix on the compute stream.
    // EPLB observation readbacks are double-buffered across two host slots, so a single
    // in-flight readback overlaps cleanly with the next step without draining the pipeline.
    std::uint32_t pending_readbacks = 0;
    for (const auto& f : flights_) {
        if (f.active && f.submit_seq < flight.submit_seq) {
            if (f.submission_open()) {
                flight.pending_submit = true;
                return;
            }
            if (f.pending_readback && ++pending_readbacks >= 2U) {
                flight.pending_submit = true;
                return;
            }
        }
    }
    dispatch_flight(flight);
}

void GpuExecutionBackend::dispatch_flight(FlightState& flight) {
    const auto& cmd         = flight.command;
    const auto compute_view = device_ctx_.compute_view();

    const bool timing    = step_timing_enabled_.load(std::memory_order_relaxed);
    flight.timing_active = timing;
    std::chrono::steady_clock::time_point launch_t0{};
    if (timing) {
        launch_t0 = std::chrono::steady_clock::now();
        flight.timing_start_event.record(compute_view);
    }

    const context::ContextStepPatch& active_patch =
        (config_.local_cp_rank < cmd.cp_context_patches.size())
            ? cmd.cp_context_patches[config_.local_cp_rank]
            : cmd.context_patch;
    // Always apply active_patch (even on ZeroSource if waterline RelocatePage is present).
    if (std::any_of(active_patch.record_ops.begin(), active_patch.record_ops.end(),
                    [](const context::RecordOp& op) {
                        return op.kind == context::RecordOp::Kind::ClearState ||
                               op.kind == context::RecordOp::Kind::CopyState;
                    })) {
        executor_.sync_background_state_work(compute_view);
    }
    patch_applier_.apply(active_patch, cmd.flight_slot, compute_view, device_arena_,
                         host_arena_, aux_pool_, config_.state_image_bytes,
                         flight.resolved_states);

    if (cmd.mode == model::StepMode::ZeroSource) { ++stats_.zero_source_steps; }
    if (flight.is_empty_step) {
        handle_submit_status(flight, StepSubmitStatus::Completed);
        if (timing) {
            const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - launch_t0)
                                .count();
            if (dt > 0) { flight.stage_launch_ns += static_cast<std::uint64_t>(dt); }
        }
        return;
    }

    {
        auto ws_scope = workspace_.scope();
        if (config_.lifecycle)
            config_.lifecycle->on_step_begin(cmd.step_id, flight.envelope, compute_view);
        handle_submit_status(flight, executor_.execute_step(step_context(flight)));
    }
    if (timing) {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - launch_t0)
                            .count();
        if (dt > 0) { flight.stage_launch_ns += static_cast<std::uint64_t>(dt); }
    }
    drain_queued_decisions(flight);
}

GpuStepContext GpuExecutionBackend::step_context(FlightState& flight) {
    return {
        flight.command,
        flight.command.flight_slot,
        device_ctx_.compute_view(),
        device_arena_,
        host_arena_,
        aux_pool_,
        workspace_,
        flight.resolved_states,
        flight.output_staging.span(),
        &flight.tokens_event,
        &flight.envelope,
        &flight.eplb_ack,
    };
}

void GpuExecutionBackend::handle_submit_status(FlightState& flight, StepSubmitStatus status) {
    const bool was_awaiting  = flight.awaiting_decision;
    flight.in_progress       = status == StepSubmitStatus::InProgress;
    flight.awaiting_decision = status == StepSubmitStatus::AwaitingDecision;
    if (flight.in_progress) { return; }
    const auto compute_view = device_ctx_.compute_view();
    if (flight.awaiting_decision) {
        if (flight.timing_active && !flight.timing_end_recorded) {
            flight.timing_end_event.record(compute_view);
            flight.timing_end_recorded = true;
        }
        // Partial peer replies keep this same decision open. Only the local
        // replica can request its own grammar work from the engine.
        if (!was_awaiting) flight.decision_emitted = !flight.command.needs_local_decision();
        return;
    }

    if (status == StepSubmitStatus::Completed) { flight.tokens_event.record(compute_view); }
    if (config_.lifecycle && !flight.is_empty_step) {
        flight.pending_readback = config_.lifecycle->on_step_end(
            flight.command.step_id, compute_view, &flight.eplb_ack);
    }
    if (flight.timing_active) {
        if (!flight.timing_end_recorded) {
            flight.timing_end_event.record(compute_view);
            flight.timing_end_recorded = true;
        } else {
            flight.timing_resume_end_event.record(compute_view);
            flight.timing_resume_recorded = true;
        }
    }
    flight.retire_event.record(compute_view);
}

void GpuExecutionBackend::apply_decision(FlightState& flight, const model::DecisionBatch& batch) {
    // A sibling rank can supply our local reply before this rank even polls.
    if (batch.replica_id == flight.command.replica_id) flight.decision_emitted = true;
    const bool timing       = flight.timing_active;
    const auto compute_view = device_ctx_.compute_view();
    std::chrono::steady_clock::time_point dec_t0{};
    if (timing) {
        dec_t0 = std::chrono::steady_clock::now();
        if (flight.timing_end_recorded) { flight.timing_resume_start_event.record(compute_view); }
    }
    auto ws_scope = workspace_.scope();
    GpuDecisionContext dctx{
        batch,
        flight.command,
        flight.command.flight_slot,
        compute_view,
        device_arena_,
        host_arena_,
        aux_pool_,
        workspace_,
        flight.output_staging.span(),
        &flight.tokens_event,
        &flight.envelope,
        &flight.eplb_ack,
    };
    handle_submit_status(flight, executor_.on_decision_batch(dctx));
    if (timing) {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - dec_t0)
                            .count();
        if (dt > 0) { flight.stage_launch_ns += static_cast<std::uint64_t>(dt); }
    }
}

void GpuExecutionBackend::drain_queued_decisions(FlightState& flight) {
    while (flight.awaiting_decision && !flight.queued_decisions.empty()) {
        model::DecisionBatch next = std::move(flight.queued_decisions.front());
        flight.queued_decisions.pop_front();
        apply_decision(flight, next);
    }
}

std::vector<model::DecisionNeeded> GpuExecutionBackend::poll_decisions(std::uint64_t now_ns) {
    std::vector<model::DecisionNeeded> out;
    if (!fatal_error_.empty()) { return out; }
    for (auto& flight : flights_) {
        if (!flight.active || flight.is_empty_step || !flight.awaiting_decision ||
            flight.decision_emitted) {
            continue;
        }
        if (auto dec = executor_.poll_decision(flight.command, now_ns)) {
            if (executor_.unrecoverable_error()) { return {}; }
            flight.decision_emitted = true;
            out.push_back(std::move(*dec));
        }
    }
    return out;
}

void GpuExecutionBackend::submit_decisions(const model::DecisionBatch& batch) {
    if (const auto* failure = executor_.unrecoverable_error()) {
        throw std::runtime_error(describe_failure(*failure));
    }
    if (!fatal_error_.empty() || !config_.is_served_replica(batch.replica_id)) { return; }
    FlightState* target = nullptr;
    for (auto& f : flights_) {
        if (f.active && f.command.step_id == batch.step_id) {
            target = &f;
            break;
        }
    }
    if (target == nullptr || target->is_empty_step) { return; }
    if (batch.flight_slot != target->command.flight_slot) {
        throw std::invalid_argument("DecisionBatch flight_slot does not match active flight");
    }
    if (target->pending_submit || target->in_progress) {
        target->queued_decisions.push_back(batch);
        return;
    }
    if (!target->awaiting_decision) { return; }

    apply_decision(*target, batch);
    drain_queued_decisions(*target);
}

std::vector<model::StepOutcome> GpuExecutionBackend::poll_outcomes(std::uint64_t now_ns) {
    // Poll active flights in strict submission order so compute_epoch advances monotonically.
    active_indices_.clear();
    for (std::size_t i = 0; i < flights_.size(); ++i) {
        if (flights_[i].active) { active_indices_.push_back(i); }
    }
    std::sort(active_indices_.begin(), active_indices_.end(), [&](std::size_t a, std::size_t b) {
        return flights_[a].submit_seq < flights_[b].submit_seq;
    });

    std::vector<model::StepOutcome> outcomes;
    if (!fatal_error_.empty()) { return outcomes; }
    const auto report_error = [&](const FlightState& flight, std::string error) {
        fatal_error_ = std::move(error);
        cancel_dispatched_flights();
        model::StepOutcome err_out;
        err_out.step_id        = flight.command.step_id;
        err_out.flight_slot    = flight.command.flight_slot;
        err_out.replica_id     = flight.command.replica_id;
        err_out.completed_ns   = now_ns;
        err_out.tokens_ready   = false;
        err_out.device_retired = false;
        err_out.error          = fatal_error_;
        outcomes.push_back(std::move(err_out));
    };
    const auto reader_failed = [&] {
        const auto* failure = executor_.unrecoverable_error();
        if (!failure) { return false; }
        // Transport errors affect every flight. Report on the oldest active step. With
        // no flights the latched error will reject the next submission directly.
        if (failure->flight_slot == UINT32_MAX) {
            for (const auto idx : active_indices_) {
                if (!flights_[idx].active) { continue; }
                report_error(flights_[idx], describe_failure(*failure));
                break;
            }
        } else {
            report_error(flights_.at(failure->flight_slot), describe_failure(*failure));
        }
        return true;
    };
    if (reader_failed()) { return outcomes; }
    // Submission order protects stream dependencies. Retirement order protects resource reuse.
    bool earlier_stream_open        = false;
    bool prefix_retired             = true;
    std::uint32_t pending_readbacks = 0;
    for (std::size_t idx : active_indices_) {
        auto& flight = flights_[idx];
        try {
            if (flight.pending_submit && !earlier_stream_open) {
                flight.pending_submit = false;
                dispatch_flight(flight);
            } else if (flight.in_progress) {
                const bool timing = flight.timing_active;
                std::chrono::steady_clock::time_point prog_t0{};
                if (timing) { prog_t0 = std::chrono::steady_clock::now(); }
                {
                    auto ws_scope = workspace_.scope();
                    handle_submit_status(flight, executor_.poll_step_progress(step_context(flight)));
                }
                if (timing) {
                    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - prog_t0)
                                        .count();
                    if (dt > 0) { flight.stage_launch_ns += static_cast<std::uint64_t>(dt); }
                }
                drain_queued_decisions(flight);
            }
        } catch (const std::exception& ex) {
            if (!reader_failed()) { report_error(flight, ex.what()); }
            return outcomes;
        }
        if (flight.submission_open()) {
            earlier_stream_open = true;
            prefix_retired      = false;
            continue;
        }

        // EPLB readback buffers are double-buffered (2 slots), so a single in-flight window
        // readback never stalls the overlapped next step; only a second concurrent readback waits.
        if (flight.pending_readback && ++pending_readbacks >= 2U) earlier_stream_open = true;
        // Stage 1: tokens_ready (host-visible output_staging ready for SSE & Overlap=1 next launch).
        if (!flight.tokens_emitted) {
            if (!flight.tokens_event.ready()) {
                prefix_retired = false;
                continue;
            }
            // A transport can publish a failure and release a blocked graph between
            // the initial check and event readiness. Never decode such a graph's output.
            if (reader_failed()) { return outcomes; }
            model::StepOutcome tok_out;
            tok_out.step_id        = flight.command.step_id;
            tok_out.flight_slot    = flight.command.flight_slot;
            tok_out.replica_id     = flight.command.replica_id;
            tok_out.completed_ns   = now_ns;
            tok_out.tokens_ready   = true;
            tok_out.device_retired = false;
            if (!flight.is_empty_step) {
                tok_out.outputs =
                    executor_.decode_outputs(flight.command, flight.output_staging.span());
            }
            flight.tokens_emitted = true;
            ++stats_.token_outcomes_sent;
            outcomes.push_back(std::move(tok_out));
        }

        // Stage 2: device_retired (in strict submit order so compute_epoch never skips an earlier flight).
        if (flight.tokens_emitted && !flight.retired_emitted) {
            if (!prefix_retired || !flight.retire_event.ready() ||
                !executor_.is_step_retired(flight.command.flight_slot)) {
                if (reader_failed()) { return outcomes; }
                prefix_retired = false;
                continue;
            }
            if (flight.pending_readback) {
                try {
                    config_.lifecycle->finish_readback(flight.eplb_ack);
                    flight.pending_readback = false;
                } catch (const std::exception& ex) {
                    report_error(flight, ex.what());
                    return outcomes;
                }
            }
            last_retired_compute_epoch_ =
                std::max(last_retired_compute_epoch_, flight.command.step_id);
            model::StepOutcome ret_out;
            ret_out.step_id                        = flight.command.step_id;
            ret_out.flight_slot                    = flight.command.flight_slot;
            ret_out.replica_id                     = flight.command.replica_id;
            ret_out.completed_ns                   = now_ns;
            ret_out.tokens_ready                   = false;
            ret_out.device_retired                 = true;
            ret_out.eplb_ack                       = std::move(flight.eplb_ack);
            ret_out.completed_epochs.compute_epoch = last_retired_compute_epoch_;
            if (flight.timing_active) {
                ret_out.timing.present         = true;
                ret_out.timing.stage_launch_ns = flight.stage_launch_ns;
                std::uint64_t gpu_ns           = 0ULL;
                if (flight.timing_end_recorded) {
                    gpu_ns += CompletionEvent::elapsed_ns(flight.timing_start_event,
                                                          flight.timing_end_event);
                }
                if (flight.timing_resume_recorded) {
                    gpu_ns += CompletionEvent::elapsed_ns(flight.timing_resume_start_event,
                                                          flight.timing_resume_end_event);
                }
                ret_out.timing.gpu_active_ns = gpu_ns;
            }
            flight.retired_emitted                 = true;
            flight.active                          = false;
            ++stats_.retire_outcomes_sent;
            outcomes.push_back(std::move(ret_out));
        }
    }
    return outcomes;
}

void GpuExecutionBackend::on_refit_weights(std::uint64_t new_weight_epoch) {
    ++stats_.refit_calls;
    executor_.on_refit_weights(new_weight_epoch);
}

void GpuExecutionBackend::on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) {
    ++stats_.sequences_released;
    executor_.on_release_sequence(replica_id, seq_id);
}

bool GpuExecutionBackend::submit_arena_transfer(std::uint64_t transfer_id,
                                                std::span<const context::TransferCopy> copies,
                                                std::uint32_t replica_id) {
    if (replica_id != config_.local_replica_id) { return false; }
    std::lock_guard lk(arena_transfer_mu_);
    for (const auto& c : copies) {
        if (c.bytes == 0U) { continue; }
        if ((c.src_tier == context::StorageTier::Host || c.dst_tier == context::StorageTier::Host) &&
            host_arena_ == nullptr) {
            return false;
        }
    }
    const auto tx_view = device_ctx_.transfer_view();
    arena_copy_batch_.clear();
    for (const auto& c : copies) {
        if (c.bytes == 0U) { continue; }
        const auto src_span =
            resolve_arena_span(c.src_tier, c.src_offset, c.bytes, device_arena_, host_arena_);
        const auto dst_span =
            resolve_arena_span(c.dst_tier, c.dst_offset, c.bytes, device_arena_, host_arena_);
        if (!arena_copy_batch_.try_append(dst_span, src_span)) {
            arena_copy_batch_.submit(tx_view);
            arena_copy_batch_.clear();
            if (!arena_copy_batch_.try_append(dst_span, src_span)) {
                copy_bytes_async(dst_span, src_span, tx_view);
            }
        }
    }
    if (arena_copy_batch_.size() > 0U) {
        arena_copy_batch_.submit(tx_view);
        arena_copy_batch_.clear();
    }
    if (free_transfer_events_.empty()) {
        reclaim_arena_transfers(completed_arena_transfers_, true);
    }
    auto ev = std::move(free_transfer_events_.back());
    free_transfer_events_.pop_back();
    ev.record(tx_view);
    pending_arena_transfers_.push_back(PendingArenaTransfer{transfer_id, std::move(ev)});
    return true;
}

void GpuExecutionBackend::reclaim_arena_transfers(std::vector<std::uint64_t>& done,
                                                   bool need_event) {
    while (!pending_arena_transfers_.empty()) {
        auto& entry = pending_arena_transfers_.front();
        if (!entry.event.ready()) {
            if (!need_event || !free_transfer_events_.empty()) { break; }
            entry.event.synchronize();
        }
        done.push_back(entry.id);
        free_transfer_events_.push_back(std::move(entry.event));
        pending_arena_transfers_.pop_front();
    }
}

std::vector<std::uint64_t> GpuExecutionBackend::poll_arena_transfers() {
    std::lock_guard lk(arena_transfer_mu_);
    auto done = completed_arena_transfers_;
    completed_arena_transfers_.clear();
    reclaim_arena_transfers(done, false);
    return done;
}

void GpuExecutionBackend::attach_pd_port(model::PdTransferPort* port,
                                         model::ExecutionTopology topology,
                                         model::PdEndpointLayout rank_layout) {
    std::lock_guard lk(pd_mu_);
    pd_port_ = port;
    if (port != nullptr) {
        model::PdInstanceLayout inst{};
        inst.topology         = std::move(topology);
        inst.logical_abi_hash = rank_layout.logical_abi_hash;
        inst.draft_abi_hash   = rank_layout.draft_abi_hash;
        inst.block_tokens     = rank_layout.block_tokens;
        inst.rank_layouts.push_back(std::move(rank_layout));
        pd_single_layout_ = std::move(inst);
    } else {
        pd_single_layout_.reset();
    }
}

std::optional<model::PdInstanceLayout> GpuExecutionBackend::pd_instance_layout() const {
    std::lock_guard lk(pd_mu_);
    return pd_single_layout_;
}

std::vector<std::byte> GpuExecutionBackend::pd_transport_caps() const {
    return pd_port_ ? pd_port_->export_transport_caps() : std::vector<std::byte>{};
}

std::string GpuExecutionBackend::pd_select_preferred_backend(
    context::StorageTier tier, std::span<const std::byte> caps,
    std::span<const std::string> exclude) const {
    if (!pd_port_) throw std::runtime_error("PD port not attached");
    return pd_port_->select_preferred_backend(tier, caps, exclude);
}

void GpuExecutionBackend::pd_abort_pending_offer(std::uint32_t, const model::PdPeerHandle& remote,
                                                  context::StorageTier tier) {
    if (pd_port_) pd_port_->abort_pending_offer(remote, tier);
}

std::vector<std::byte> GpuExecutionBackend::pd_prepare_connect_offer(
    std::uint32_t /*local_rank*/, const model::PdPeerHandle& local_peer,
    const model::PdPeerHandle& remote_peer, context::StorageTier tier, std::string_view filter) {
    model::PdTransferPort* port = nullptr;
    {
        std::lock_guard lk(pd_mu_);
        port = pd_port_;
    }
    if (port == nullptr) { throw std::runtime_error("GpuExecutionBackend: PD port not attached"); }
    return port->prepare_connect_offer(local_peer, remote_peer, tier, filter);
}

std::vector<std::byte> GpuExecutionBackend::pd_accept_peer(
    std::uint32_t /*local_rank*/, const model::PdPeerHandle& local_peer,
    const model::PdPeerHandle& remote_peer, context::StorageTier tier,
    std::span<const std::byte> client_offer) {
    model::PdTransferPort* port = nullptr;
    {
        std::lock_guard lk(pd_mu_);
        port = pd_port_;
    }
    if (port == nullptr) { throw std::runtime_error("GpuExecutionBackend: PD port not attached"); }
    return port->accept_peer(local_peer, remote_peer, tier, client_offer);
}

std::string GpuExecutionBackend::pd_connect_peer(
    std::uint32_t /*local_rank*/, const model::PdPeerHandle& local_peer,
    const model::PdPeerHandle& remote_peer, context::StorageTier tier,
    std::span<const std::byte> server_answer) {
    model::PdTransferPort* port = nullptr;
    {
        std::lock_guard lk(pd_mu_);
        port = pd_port_;
    }
    if (port == nullptr) { throw std::runtime_error("GpuExecutionBackend: PD port not attached"); }
    return port->connect_peer(local_peer, remote_peer, tier, server_answer);
}

bool GpuExecutionBackend::pd_is_peer_connected(std::uint32_t /*local_rank*/,
                                               const model::PdPeerHandle& remote_peer,
                                               context::StorageTier tier) const {
    model::PdTransferPort* port = nullptr;
    {
        std::lock_guard lk(pd_mu_);
        port = pd_port_;
    }
    if (port == nullptr) { return false; }
    return port->is_peer_connected(remote_peer, tier);
}

bool GpuExecutionBackend::submit_pd_transfer(std::uint64_t transfer_id,
                                             std::span<const model::PdRankTransferJob> jobs) {
    std::lock_guard lk(pd_mu_);
    if (pd_port_ == nullptr) { return false; }
    if (jobs.empty()) {
        pd_immediate_done_.push_back(
            model::PdTransferResult{transfer_id, true, true, 0U, 0.0, "noop", {}});
        return true;
    }
    PendingPdTx pt{};
    std::vector<std::uint64_t> submitted;
    submitted.reserve(jobs.size());
    try {
        for (const auto& j : jobs) {
            if (j.ops.empty()) { continue; }
            const std::uint64_t tk = pd_port_->submit_pull(j.remote_peer, j.tier, j.ops);
            submitted.push_back(tk);
        }
    } catch (const std::exception& ex) {
        pd_immediate_done_.push_back(
            model::PdTransferResult{transfer_id, false, false, 0U, 0.0, {}, ex.what()});
        return true;
    }
    if (submitted.empty()) {
        pd_immediate_done_.push_back(
            model::PdTransferResult{transfer_id, true, true, 0U, 0.0, "noop", {}});
        return true;
    }
    pt.remaining = submitted.size();
    for (std::uint64_t tk : submitted) { pd_ticket_to_tid_[tk] = transfer_id; }
    pd_pending_txs_[transfer_id] = std::move(pt);
    return true;
}

std::vector<model::PdTransferResult> GpuExecutionBackend::poll_pd_transfers() {
    std::lock_guard lk(pd_mu_);
    std::vector<model::PdTransferResult> out;
    if (!pd_immediate_done_.empty()) {
        out.swap(pd_immediate_done_);
    }
    if (pd_port_ == nullptr) { return out; }
    std::vector<model::PdTransferResult> raw;
    pd_port_->poll_completions(raw);
    for (auto& c : raw) {
        auto it = pd_ticket_to_tid_.find(c.transfer_id);
        if (it == pd_ticket_to_tid_.end()) { continue; }
        const std::uint64_t tid = it->second;
        pd_ticket_to_tid_.erase(it);
        auto pit = pd_pending_txs_.find(tid);
        if (pit == pd_pending_txs_.end()) { continue; }
        auto& pt = pit->second;
        if (!c.ok) {
            pt.all_ok = false;
            if (pt.error.empty()) { pt.error = c.error; }
        }
        if (!c.remote_retired) { pt.all_retired = false; }
        pt.bytes += c.bytes;
        if (c.duration_ms > pt.max_ms) { pt.max_ms = c.duration_ms; }
        if (pt.backend.empty() && !c.backend.empty()) { pt.backend = c.backend; }
        if (pt.remaining > 0U) { --pt.remaining; }
        if (pt.remaining == 0U) {
            out.push_back(model::PdTransferResult{tid, pt.all_ok, pt.all_retired, pt.bytes,
                                                  pt.max_ms, std::move(pt.backend),
                                                  std::move(pt.error)});
            pd_pending_txs_.erase(pit);
        }
    }
    return out;
}

void GpuExecutionBackend::pd_disconnect_peer(const model::PdPeerHandle& remote_peer,
                                             std::uint32_t deadline_ms) {
    model::PdTransferPort* port = nullptr;
    {
        std::lock_guard lk(pd_mu_);
        port = pd_port_;
    }
    if (port != nullptr) { port->disconnect_peer(remote_peer, deadline_ms); }
}

model::InboundDrainStatus
GpuExecutionBackend::pd_disconnect_inbound(std::uint64_t instance_id,
                                           std::uint64_t incarnation_epoch) {
    model::PdTransferPort* port = nullptr;
    {
        std::lock_guard lk(pd_mu_);
        port = pd_port_;
    }
    if (port != nullptr) { return port->disconnect_inbound(instance_id, incarnation_epoch); }
    return model::InboundDrainStatus::Drained;
}

} // namespace ninfer
