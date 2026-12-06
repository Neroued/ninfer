#include "models/qwen4/program/ple_pipeline.h"
#include "models/qwen4/execution_shape.h"
#include "core/nvtx.h"
#include "core/transfer.h"

#include <algorithm>
#include <string>
#include <thread>

namespace ninfer::models::qwen4 {
namespace {
void synchronize(cudaStream_t stream) {
    const auto status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("PLE stream synchronization failed: ") +
                                 cudaGetErrorString(status));
}
} // namespace

PlePipeline::PlePipeline(const ExecutionShape& shape, const DeviceContext& device,
                         CudaExecutionView transfer, MemorySpan handoff, ple::UploadSlots* upload,
                         std::unique_ptr<ple::PrepareService>& prepare)
    : shape_(shape), transfer_(transfer), handoff_(handoff), upload_(upload), prepare_(prepare),
      cuda_(device.execution_view()) {
    const auto appends = 2 * appends_per_slot();
    appends_.reserve(appends);
    for (std::uint32_t i = 0; i < appends; ++i)
        appends_.emplace_back(device, shape_.max_concurrency);
    if (!prepare_) return; // Calibration only captures the proposal append events.
    additions_.resize(shape_.max_concurrency);
    for (auto& window : windows_) window.valid.resize(shape_.max_concurrency);
}

PlePipeline::~PlePipeline() {
    try {
        drain();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
        // drain has already stopped every Host producer and attempted all CUDA consumers.
    }
}

void PlePipeline::Window::reset() {
    allocated = false;
    owner.reset();
    prefixes       = {};
    seal_requested = sealed = ragged = uploaded = acquired = consumed = cancelled = false;
    append_count = next_append = block_steps = 0;
    error                      = {};
}

bool PlePipeline::matches(const Window& w, std::uint32_t tokens, std::uint32_t physical_rows,
                          std::span<const ple::InputRow> rows) const {
    if (w.ragged || w.cancelled || w.acquired || w.tokens != tokens ||
        w.physical_rows != physical_rows || w.prefixes.identities.size() != rows.size())
        return false;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        if (w.prefixes.identities[b] != rows[b].identity ||
            !std::ranges::equal(rows[b].ids, w.prefixes.row(b)))
            return false;
    }
    return true;
}

std::optional<ple::Ticket> PlePipeline::prepare(std::uint32_t tokens, std::uint32_t physical_rows,
                                                std::span<const ple::InputRow> rows,
                                                std::optional<runtime::ExecutionTicket> owner,
                                                bool complete) {
    if (drained_) throw std::logic_error("PLE pipeline is shut down");
    nvtx::ScopedRange prepare(nvtx::Name::PlePrepare, nvtx::Category::Runtime,
                              tokens * rows.size());
    for (auto& w : windows_) {
        if (!w.allocated || w.owner || w.sealed != complete ||
            !matches(w, tokens, physical_rows, rows))
            continue;
        if (owner) {
            if (w.error) std::rethrow_exception(w.error);
            try {
                prepare_->prioritize(w.ticket);
            } catch (...) {
                const auto status = prepare_->poll(w.ticket);
                if (status.error) std::rethrow_exception(status.error);
                throw;
            }
            w.owner = owner;
        }
        return w.ticket;
    }
    auto ticket = complete
                      ? prepare_->prepare_complete(tokens, physical_rows, rows, owner.has_value())
                      : prepare_->prepare(tokens, physical_rows, rows, owner.has_value());
    if (!ticket) {
        if (owner)
            for (auto& w : windows_)
                if (w.allocated && !w.owner) cancel(w);
        return {};
    }
    auto& w = windows_.at(ticket->slot);
    if (w.allocated) throw std::logic_error("PLE producer reused a live window");
    w.reset();
    w.allocated     = true;
    w.owner         = owner;
    w.tokens        = tokens;
    w.physical_rows = physical_rows;
    w.ticket        = *ticket;
    w.prefixes      = prepare_->prefixes(*ticket);
    w.sealed = w.seal_requested = complete;
    return ticket;
}

std::optional<ple::Ticket> PlePipeline::try_begin(runtime::ExecutionTicket owner,
                                                  std::uint32_t tokens, std::uint32_t physical_rows,
                                                  std::span<const ple::InputRow> rows) {
    return prepare(tokens, physical_rows, rows, owner, false);
}

std::optional<ple::Ticket> PlePipeline::try_require(runtime::ExecutionTicket owner,
                                                    std::uint32_t tokens,
                                                    std::uint32_t physical_rows,
                                                    std::span<const ple::InputRow> rows) {
    return prepare(tokens, physical_rows, rows, owner, true);
}

std::optional<ple::Ticket> PlePipeline::try_require_ragged(runtime::ExecutionTicket owner,
                                                           std::uint32_t tokens,
                                                           std::span<const ple::InputRow> rows) {
    // A single packed segment can claim the existing single-row next-window prefetch.
    if (rows.size() == 1 && rows.front().ids.size() == tokens)
        return try_require(owner, tokens, 1, rows);
    if (drained_) throw std::logic_error("PLE pipeline is shut down");
    nvtx::ScopedRange prepare(nvtx::Name::PlePrepare, nvtx::Category::Runtime, tokens);
    progress();
    const auto ticket = prepare_->prepare_ragged(tokens, rows);
    if (!ticket) {
        for (auto& w : windows_)
            if (w.allocated && !w.owner) cancel(w);
        return {};
    }
    auto& w = windows_.at(ticket->slot);
    if (w.allocated) throw std::logic_error("PLE producer reused a live window");
    w.reset();
    w.allocated = w.ragged = w.seal_requested = w.sealed = true;
    w.owner                                              = owner;
    w.tokens                                             = tokens;
    w.physical_rows                                      = 1;
    w.ticket                                             = *ticket;
    w.prefixes                                           = prepare_->prefixes(*ticket);
    return ticket;
}

void PlePipeline::append_device(ple::Ticket ticket, const Tensor& ids,
                                std::span<const std::uint32_t> extents, std::uint32_t step) {
    auto& w      = window(ticket);
    const auto k = shape_.draft_tokens;
    if (w.ragged || step >= k || extents.size() != w.prefixes.identities.size() ||
        ids.numel() != static_cast<std::int64_t>(w.physical_rows) || ids.dtype != DType::I32 ||
        !ids.is_contiguous())
        throw std::logic_error("invalid PLE draft handoff");
    auto& transfer = appends_.at(ticket.slot * appends_per_slot() + step);
    append_submitted(ticket, extents, step);
    submit_append(w, transfer, ids, append_destination(ticket.slot, step, w.physical_rows));
}

void PlePipeline::submit_append(Window& w, DeviceAppend& transfer, const Tensor& ids,
                                MemorySpan destination) {
    const auto upload = transfer_;
    try {
        transfer.produced.record(cuda_.stream());
        transfer.produced.wait(upload.stream());
        copy_bytes_async(destination, {ids.data, ids.bytes(), cuda_.device()}, upload);
        transfer.copied.record(upload.stream());
    } catch (...) {
        // A failed event record can follow successful DMA submission. Drain that transfer
        // before releasing its pinned destination; ordinary execution never waits here.
        w.error = std::current_exception();
        try {
            synchronize(upload.stream());
        } catch (...) { std::rethrow_exception(w.error); }
        transfer.pending = false;
        --w.append_count;
        std::rethrow_exception(w.error);
    }
}

std::uint32_t PlePipeline::appends_per_slot() const noexcept {
    return shape_.speculative == SpeculativeBackend::DFlash2 ? 1 : shape_.draft_tokens;
}

MemorySpan PlePipeline::append_destination(std::uint32_t slot, std::uint32_t step,
                                           std::uint32_t batch) {
    const auto index  = slot * shape_.draft_tokens + step;
    const auto offset = index * shape_.max_concurrency * sizeof(std::int32_t);
    return handoff_.subspan(offset, batch * sizeof(std::int32_t));
}

void PlePipeline::capture_append(std::uint32_t slot, const Tensor& ids, std::uint32_t step,
                                 CudaExecutionView cuda) {
    auto& transfer = appends_.at(slot * appends_per_slot() + step);
    copy_bytes_async(append_destination(slot, step, ids.numel()),
                     {ids.data, ids.bytes(), cuda.device()}, cuda);
    transfer.copied.record_external(cuda.stream());
}

void PlePipeline::append_submitted(ple::Ticket ticket, std::span<const std::uint32_t> extents,
                                   std::uint32_t step) {
    auto& w      = window(ticket);
    const auto k = shape_.draft_tokens;
    if (step >= k || extents.size() != w.prefixes.identities.size() || w.seal_requested ||
        w.cancelled || w.block_steps || !w.owner || step != w.next_append + w.append_count)
        throw std::logic_error("invalid PLE draft handoff");
    if (w.error) std::rethrow_exception(w.error);
    for (const auto extent : extents)
        if (extent > k) throw std::logic_error("invalid PLE draft extent");
    auto& transfer = appends_.at(ticket.slot * appends_per_slot() + step);
    if (transfer.pending) throw std::logic_error("PLE draft handoff is still live");
    for (std::size_t b = 0; b < extents.size(); ++b) transfer.lengths[b] = step < extents[b];
    transfer.pending = true;
    ++w.append_count;
}

void PlePipeline::append_device_block(ple::Ticket ticket, const Tensor& ids,
                                      std::span<const std::uint32_t> extents) {
    auto& w = window(ticket);
    if (ids.ne[1] != int(w.physical_rows) || ids.ne[2] != 1 || ids.ne[3] != 1 ||
        ids.dtype != DType::I32 || !ids.is_contiguous())
        throw std::logic_error("invalid PLE draft block tensor");
    append_block_submitted(ticket, extents, ids.ne[0]);
    auto& transfer = appends_.at(ticket.slot * appends_per_slot());
    submit_append(w, transfer, ids, append_destination(ticket.slot, 0, ids.numel()));
}

void PlePipeline::capture_append_block(std::uint32_t slot, const Tensor& ids,
                                       CudaExecutionView cuda) {
    capture_append(slot, ids, 0, cuda);
}

void PlePipeline::append_block_submitted(ple::Ticket ticket, std::span<const std::uint32_t> extents,
                                         std::uint32_t steps) {
    auto& w = window(ticket);
    if (!steps || steps > shape_.draft_tokens || w.ragged || w.next_append || w.append_count ||
        w.block_steps || w.seal_requested || w.cancelled || !w.owner ||
        extents.size() != w.prefixes.identities.size())
        throw std::logic_error("invalid PLE draft block handoff");
    if (w.error) std::rethrow_exception(w.error);
    auto& transfer = appends_.at(ticket.slot * appends_per_slot());
    if (transfer.pending) throw std::logic_error("PLE draft block handoff is still live");
    for (std::size_t b = 0; b < extents.size(); ++b) {
        if (extents[b] > steps) throw std::logic_error("invalid PLE draft block extent");
        transfer.lengths[b] = extents[b];
    }
    transfer.pending = true;
    w.block_steps    = steps;
    ++w.append_count;
}

void PlePipeline::seal(ple::Ticket ticket, std::span<const std::uint32_t> valid) {
    auto& w = window(ticket);
    if (w.seal_requested || w.cancelled || valid.size() != w.prefixes.identities.size())
        throw std::logic_error("invalid PLE seal");
    if (w.error) std::rethrow_exception(w.error);
    for (const auto length : valid)
        if (length > w.tokens) throw std::logic_error("PLE seal exceeds its window");
    std::copy(valid.begin(), valid.end(), w.valid.begin());
    w.seal_requested = true;
}

bool PlePipeline::input_ready(ple::Ticket ticket) {
    const auto& w = window(ticket);
    if (w.error) std::rethrow_exception(w.error);
    return w.sealed && !w.cancelled;
}

std::span<const std::int32_t> PlePipeline::input(ple::Ticket ticket, std::uint32_t row) {
    const auto& w = window(ticket);
    if (w.error) std::rethrow_exception(w.error);
    if (!w.sealed || w.cancelled || row >= w.prefixes.identities.size())
        throw std::logic_error("PLE IDs are not complete");
    return w.prefixes.row(row).first(w.prefixes.valid[row]);
}

void PlePipeline::prefetch(std::uint32_t tokens, std::span<const ple::InputRow> rows) {
    if (prepare(tokens, rows.size(), rows, {}, true)) progress();
}

PlePipeline::Window& PlePipeline::window(ple::Ticket ticket) {
    auto& w = windows_.at(ticket.slot);
    if (!w.allocated || w.ticket != ticket) throw std::logic_error("stale Program PLE ticket");
    return w;
}

void PlePipeline::collect_appends(Window& w) {
    while (w.append_count) {
        auto& transfer = appends_[w.ticket.slot * appends_per_slot() + w.next_append];
        if (!transfer.copied.ready()) return;
        if (!w.cancelled && !w.error) {
            try {
                const auto batch  = w.prefixes.identities.size();
                const auto size   = w.block_steps ? w.block_steps * w.physical_rows : batch;
                const auto source = append_destination(w.ticket.slot, w.next_append, size);
                const auto* ids   = static_cast<const std::int32_t*>(source.data);
                std::size_t count = 0;
                for (std::uint32_t b = 0; b < batch; ++b)
                    if (transfer.lengths[b]) {
                        const auto stride   = w.block_steps ? w.block_steps : 1;
                        additions_[count++] = {b, {ids + b * stride, transfer.lengths[b]}};
                    }
                if (count) prepare_->append(w.ticket, std::span(additions_).first(count));
            } catch (...) {
                const auto status = prepare_->poll(w.ticket);
                w.error           = status.error ? status.error : std::current_exception();
            }
        }
        --w.append_count;
        ++w.next_append;
        transfer.pending = false;
    }
}

void PlePipeline::progress() {
    if (drained_) return;
    for (auto& w : windows_) {
        if (!w.allocated) continue;
        collect_appends(w);
        if (w.seal_requested && !w.sealed && !w.append_count && !w.cancelled && !w.error) {
            try {
                prepare_->seal(w.ticket, {w.valid.data(), w.prefixes.identities.size()});
                w.sealed = true;
            } catch (...) {
                const auto status = prepare_->poll(w.ticket);
                w.error           = status.error ? status.error : std::current_exception();
            }
        }
        if (w.cancelled || w.consumed) {
            if (!w.append_count && upload_->try_release(w.ticket) &&
                prepare_->poll(w.ticket).drained) {
                prepare_->release(w.ticket);
                w.reset();
            }
            continue;
        }
        if (w.uploaded || w.error) continue;
        ple::HostEmbedding embedding{};
        const auto status = prepare_->poll(w.ticket, &embedding);
        if (status.error) w.error = status.error;
        if (status.status == ple::PrepareStatus::HostReady) {
            try {
                upload_->upload(embedding, transfer_);
                w.uploaded = true;
            } catch (...) {
                const auto failed = prepare_->poll(w.ticket);
                w.error           = failed.error ? failed.error : std::current_exception();
            }
        }
    }
}

std::optional<ple::DeviceEmbedding> PlePipeline::try_consume(ple::Ticket ticket) {
    auto& w = window(ticket);
    if (!w.uploaded) progress();
    if (w.error) std::rethrow_exception(w.error);
    if (w.cancelled || w.acquired || !w.owner)
        throw std::logic_error("invalid PLE window consumption");
    if (!w.uploaded) return {};
    auto value = upload_->acquire(ticket, cuda_);
    w.acquired = true;
    return value;
}

void PlePipeline::consumer_submitted(ple::Ticket ticket) {
    auto& w = window(ticket);
    upload_->consumer_submitted(ticket, cuda_);
    w.consumed = true;
}

void PlePipeline::abandon_consumer(Window& w) {
    if (!w.acquired || w.consumed) return;
    auto input = upload_->binding(w.ticket.slot, w.tokens, w.physical_rows);
    input.consumed.record(cuda_.stream());
    consumer_submitted(w.ticket);
}

void PlePipeline::cancel(Window& w) {
    if (w.cancelled) return;
    abandon_consumer(w);
    prepare_->cancel(w.ticket);
    w.cancelled = true;
}

void PlePipeline::cancel(runtime::ExecutionTicket owner) {
    for (auto& w : windows_)
        if (w.allocated && w.owner == owner) cancel(w);
    progress();
}

void PlePipeline::cancel_sequence(std::uint64_t sequence) {
    for (auto& w : windows_) {
        if (w.allocated && !w.owner &&
            std::ranges::any_of(w.prefixes.identities,
                                [&](const auto& row) { return row.sequence == sequence; }))
            cancel(w);
    }
    progress();
}

bool PlePipeline::retired(runtime::ExecutionTicket owner) const {
    return std::none_of(windows_.begin(), windows_.end(),
                        [&](const auto& w) { return w.allocated && w.owner == owner; });
}

bool PlePipeline::idle() const {
    return std::none_of(windows_.begin(), windows_.end(),
                        [](const auto& w) { return w.allocated; });
}

void PlePipeline::drain() {
    if (drained_) return;
    std::exception_ptr failure;
    const auto attempt = [&](auto&& action) {
        try {
            action();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    };
    for (auto& w : windows_) {
        if (!w.allocated) continue;
        attempt([&] { abandon_consumer(w); });
        // A failed CUDA completion record must not prevent cancellation of the CPU writer.
        if (prepare_) attempt([&] { prepare_->cancel(w.ticket); });
        w.cancelled = true;
    }
    if (prepare_) {
        while (!failure && !idle()) {
            attempt([&] { progress(); });
            if (!failure && !idle()) std::this_thread::yield();
        }
    }
    // Joins the producer even if CUDA events can no longer be queried. UploadSlots retains
    // every borrowed Host output until its own consumers have been drained below.
    prepare_.reset();
    for (auto& append : appends_)
        if (append.pending) attempt([&] { append.copied.synchronize(); });
    attempt([&] { synchronize(transfer_.stream()); });
    attempt([&] { synchronize(cuda_.stream()); });
    for (auto& w : windows_) {
        if (!w.allocated) continue;
        attempt([&] { (void)upload_->try_release(w.ticket); });
        w.reset();
    }
    for (auto& append : appends_) append.pending = false;
    drained_ = true;
    if (failure) std::rethrow_exception(failure);
}

} // namespace ninfer::models::qwen4
