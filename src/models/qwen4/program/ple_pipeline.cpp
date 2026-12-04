#include "models/qwen4/program/ple_pipeline.h"
#include "models/qwen4/execution_shape.h"
#include "core/nvtx.h"
#include "core/transfer.h"

#include <algorithm>
#include <numeric>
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
                         CudaExecutionView transfer, std::uint32_t max_positions,
                         MemorySpan handoff, ple::UploadSlots* upload,
                         std::unique_ptr<ple::PrepareService>& prepare)
    : shape_(shape), transfer_(transfer), max_positions_(max_positions), handoff_(handoff),
      upload_(upload), prepare_(prepare), cuda_(device.execution_view()) {
    appends_.reserve(2 * shape_.draft_tokens);
    for (std::uint32_t i = 0; i < 2 * shape_.draft_tokens; ++i)
        appends_.emplace_back(device, shape_.max_concurrency);
    if (!prepare_) return; // Calibration only captures the proposal append events.
    additions_.resize(shape_.max_concurrency);
    for (auto& window : windows_) {
        window.ids.resize(max_positions_);
        window.rows.reserve(shape_.max_concurrency);
        window.known.resize(shape_.max_concurrency);
        window.valid.resize(shape_.max_concurrency);
    }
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
    rows.clear();
    seal_requested = sealed = ragged = uploaded = acquired = consumed = cancelled = false;
    append_count = next_append = 0;
    error                      = {};
}

bool PlePipeline::matches(const Window& w, std::uint32_t tokens, std::uint32_t physical_rows,
                          std::span<const ple::InputRow> rows) const {
    if (w.ragged || w.cancelled || w.acquired || w.tokens != tokens ||
        w.physical_rows != physical_rows || w.rows.size() != rows.size())
        return false;
    std::size_t offset = 0;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& a = w.rows[b];
        const auto& c = rows[b].identity;
        if (a.sequence != c.sequence || a.epoch != c.epoch || a.frontier != c.frontier ||
            a.raw_tail != c.raw_tail || w.known[b] != rows[b].ids.size() ||
            !std::equal(rows[b].ids.begin(), rows[b].ids.end(), w.ids.begin() + offset) ||
            (w.seal_requested && w.valid[b] != rows[b].ids.size()))
            return false;
        offset += tokens;
    }
    return true;
}

std::optional<ple::Ticket> PlePipeline::prepare(std::uint32_t tokens, std::uint32_t physical_rows,
                                                std::span<const ple::InputRow> rows,
                                                std::optional<runtime::ExecutionTicket> owner) {
    if (drained_) throw std::logic_error("PLE pipeline is shut down");
    if (!tokens || rows.empty() || rows.size() > physical_rows ||
        physical_rows > shape_.max_concurrency ||
        std::uint64_t(tokens) * physical_rows > max_positions_)
        throw std::invalid_argument("invalid PLE input shape");
    for (const auto& row : rows)
        if (row.ids.size() > tokens) throw std::invalid_argument("invalid PLE input prefix");
    nvtx::ScopedRange prepare(nvtx::Name::PlePrepare, nvtx::Category::Runtime,
                              tokens * rows.size());
    progress();
    for (auto& w : windows_) {
        if (!w.allocated || !matches(w, tokens, physical_rows, rows) ||
            (owner && w.owner && w.owner != owner))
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
    auto ticket = prepare_->prepare(tokens, physical_rows, rows, owner.has_value());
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
    for (std::size_t b = 0; b < rows.size(); ++b) {
        w.rows.push_back(rows[b].identity);
        std::copy(rows[b].ids.begin(), rows[b].ids.end(), w.ids.begin() + b * tokens);
        w.known[b] = rows[b].ids.size();
        w.valid[b] = 0;
    }
    return ticket;
}

std::optional<ple::Ticket> PlePipeline::try_begin(runtime::ExecutionTicket owner,
                                                  std::uint32_t tokens, std::uint32_t physical_rows,
                                                  std::span<const ple::InputRow> rows) {
    return prepare(tokens, physical_rows, rows, owner);
}

std::optional<ple::Ticket> PlePipeline::try_require(runtime::ExecutionTicket owner,
                                                    std::uint32_t tokens,
                                                    std::uint32_t physical_rows,
                                                    std::span<const ple::InputRow> rows) {
    const auto ticket = try_begin(owner, tokens, physical_rows, rows);
    if (ticket && !window(*ticket).seal_requested) {
        auto& valid = window(*ticket).valid;
        for (std::size_t b = 0; b < rows.size(); ++b) valid[b] = rows[b].ids.size();
        seal(*ticket, {valid.data(), rows.size()});
    }
    return ticket;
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
    std::size_t offset                                   = 0;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        w.rows.push_back(rows[b].identity);
        w.known[b] = w.valid[b] = rows[b].ids.size();
        std::copy(rows[b].ids.begin(), rows[b].ids.end(), w.ids.begin() + offset);
        offset += w.known[b];
    }
    return ticket;
}

void PlePipeline::append_device(ple::Ticket ticket, const Tensor& ids,
                                std::span<const std::uint32_t> extents, std::uint32_t step) {
    auto& w      = window(ticket);
    const auto k = shape_.draft_tokens;
    if (w.ragged || step >= k || extents.size() != w.rows.size() ||
        ids.numel() != static_cast<std::int64_t>(w.physical_rows) || ids.dtype != DType::I32 ||
        !ids.is_contiguous())
        throw std::logic_error("invalid PLE draft handoff");
    auto& transfer = appends_.at(ticket.slot * k + step);
    append_submitted(ticket, extents, step);
    const auto upload = transfer_;
    try {
        transfer.produced.record(cuda_.stream());
        transfer.produced.wait(upload.stream());
        copy_bytes_async(append_destination(ticket.slot, step, w.physical_rows),
                         {ids.data, ids.bytes(), cuda_.device()}, upload);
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

MemorySpan PlePipeline::append_destination(std::uint32_t slot, std::uint32_t step,
                                           std::uint32_t batch) {
    const auto index  = slot * shape_.draft_tokens + step;
    const auto offset = index * shape_.max_concurrency * sizeof(std::int32_t);
    return handoff_.subspan(offset, batch * sizeof(std::int32_t));
}

void PlePipeline::capture_append(std::uint32_t slot, const Tensor& ids, std::uint32_t step,
                                 CudaExecutionView cuda) {
    auto& transfer = appends_.at(slot * shape_.draft_tokens + step);
    copy_bytes_async(append_destination(slot, step, ids.numel()),
                     {ids.data, ids.bytes(), cuda.device()}, cuda);
    transfer.copied.record_external(cuda.stream());
}

void PlePipeline::append_submitted(ple::Ticket ticket, std::span<const std::uint32_t> extents,
                                   std::uint32_t step) {
    auto& w      = window(ticket);
    const auto k = shape_.draft_tokens;
    if (step >= k || extents.size() != w.rows.size() || w.seal_requested || w.cancelled ||
        !w.owner || step != w.next_append + w.append_count)
        throw std::logic_error("invalid PLE draft handoff");
    if (w.error) std::rethrow_exception(w.error);
    for (const auto extent : extents)
        if (extent > k) throw std::logic_error("invalid PLE draft extent");
    auto& transfer = appends_.at(ticket.slot * k + step);
    if (transfer.pending) throw std::logic_error("PLE draft handoff is still live");
    transfer.ticket = ticket;
    transfer.batch  = extents.size();
    for (std::size_t b = 0; b < extents.size(); ++b) transfer.active[b] = step < extents[b];
    transfer.pending = true;
    ++w.append_count;
}

void PlePipeline::seal(ple::Ticket ticket, std::span<const std::uint32_t> valid) {
    auto& w = window(ticket);
    if (w.seal_requested || w.cancelled || valid.size() != w.rows.size())
        throw std::logic_error("invalid PLE seal");
    if (w.error) std::rethrow_exception(w.error);
    for (const auto length : valid)
        if (length > w.tokens) throw std::logic_error("PLE seal exceeds its window");
    std::copy(valid.begin(), valid.end(), w.valid.begin());
    w.seal_requested = true;
    progress();
}

bool PlePipeline::input_ready(ple::Ticket ticket) {
    const auto& w = window(ticket);
    if (w.error) std::rethrow_exception(w.error);
    return w.sealed && !w.cancelled;
}

std::span<const std::int32_t> PlePipeline::input(ple::Ticket ticket, std::uint32_t row) {
    const auto& w = window(ticket);
    if (w.error) std::rethrow_exception(w.error);
    if (!w.sealed || w.cancelled || row >= w.rows.size())
        throw std::logic_error("PLE IDs are not complete");
    const auto offset =
        w.ragged ? std::accumulate(w.valid.begin(), w.valid.begin() + row, 0U) : row * w.tokens;
    return std::span<const std::int32_t>(w.ids).subspan(offset, w.valid[row]);
}

void PlePipeline::prefetch(std::uint32_t tokens, std::span<const ple::InputRow> rows) {
    if (auto ticket = prepare(tokens, rows.size(), rows, {});
        ticket && !window(*ticket).owner && !window(*ticket).seal_requested) {
        auto& valid = window(*ticket).valid;
        for (std::size_t b = 0; b < rows.size(); ++b) valid[b] = rows[b].ids.size();
        seal(*ticket, {valid.data(), rows.size()});
    }
}

PlePipeline::Window& PlePipeline::window(ple::Ticket ticket) {
    auto& w = windows_.at(ticket.slot);
    if (!w.allocated || w.ticket != ticket) throw std::logic_error("stale Program PLE ticket");
    return w;
}

void PlePipeline::progress() {
    if (drained_) return;
    for (auto& w : windows_) {
        if (!w.allocated) continue;
        const auto status = prepare_->poll(w.ticket);
        if (status.error) w.error = status.error;
    }
    for (std::size_t i = 0; i < appends_.size(); ++i) {
        auto& transfer = appends_[i];
        if (!transfer.pending || !transfer.copied.ready()) continue;
        auto& w = window(transfer.ticket);
        if (i % shape_.draft_tokens != w.next_append) continue;
        if (!w.cancelled && !w.error) {
            try {
                const auto offset = i * shape_.max_concurrency * sizeof(std::int32_t);
                const auto* ids   = reinterpret_cast<const std::int32_t*>(
                    handoff_.subspan(offset, transfer.batch * sizeof(std::int32_t)).data);
                auto& additions   = additions_;
                std::size_t count = 0;
                for (std::uint32_t b = 0; b < transfer.batch; ++b)
                    if (transfer.active[b]) {
                        if (w.known[b] >= w.tokens)
                            throw std::logic_error("PLE draft exceeds its window");
                        w.ids[b * w.tokens + w.known[b]++] = ids[b];
                        additions[count++]                 = {b, {ids + b, 1}};
                    }
                if (count) prepare_->append(w.ticket, {additions.data(), count});
            } catch (...) {
                const auto status = prepare_->poll(w.ticket);
                w.error           = status.error ? status.error : std::current_exception();
            }
        }
        --w.append_count;
        ++w.next_append;
        transfer.pending = false;
    }
    for (auto& entry : windows_) {
        if (!entry.allocated) continue;
        auto& w = entry;
        if (w.seal_requested && !w.sealed && !w.append_count && !w.cancelled && !w.error) {
            try {
                prepare_->seal(w.ticket, {w.valid.data(), w.rows.size()});
                w.sealed = true;
            } catch (...) {
                const auto status = prepare_->poll(w.ticket);
                w.error           = status.error ? status.error : std::current_exception();
            }
        }
        const auto status = prepare_->poll(w.ticket);
        if (status.error) w.error = status.error;
        if (!w.cancelled && !w.error && !w.uploaded &&
            status.status == ple::PrepareStatus::HostReady) {
            try {
                upload_->upload(prepare_->embedding(w.ticket), transfer_);
                w.uploaded = true;
            } catch (...) {
                const auto failed = prepare_->poll(w.ticket);
                w.error           = failed.error ? failed.error : std::current_exception();
            }
        }
        if ((w.consumed || w.cancelled) && !w.append_count && status.drained &&
            upload_->try_release(w.ticket)) {
            prepare_->release(w.ticket);
            entry.reset();
        }
    }
}

std::optional<ple::DeviceEmbedding> PlePipeline::try_consume(ple::Ticket ticket) {
    progress();
    auto& w = window(ticket);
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
            std::any_of(w.rows.begin(), w.rows.end(),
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
