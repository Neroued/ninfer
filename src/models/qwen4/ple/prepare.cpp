#include "models/qwen4/ple/prepare.h"

#include "models/qwen4/ple/hash.h"
#include "models/qwen4/ple/host/row_decoder.h"

#include "ninfer/types.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::qwen4::ple {
namespace {

PrepareOptions checked_options(PrepareOptions options, std::span<const MemorySpan> outputs,
                               std::int32_t eos, RowGeometry row) {
    if (!options.max_positions || !options.max_rows || options.max_rows > options.max_positions ||
        options.max_positions > UINT32_MAX / kHeads || outputs.empty() ||
        outputs.size() > UINT32_MAX || eos < 0)
        throw std::invalid_argument("invalid PLE preparation capacity");
    const auto bytes = std::size_t(options.max_positions) * row.embedding_bytes();
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto output = outputs[i];
        validate_memory(output);
        if (output.device != Device::cpu() || output.bytes < bytes ||
            reinterpret_cast<std::uintptr_t>(output.data) % alignof(std::uint16_t))
            throw std::invalid_argument("invalid PLE Host output buffer");
        const auto begin = reinterpret_cast<std::uintptr_t>(output.data);
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(outputs[j].data);
            if (begin < other + bytes && other < begin + bytes)
                throw std::invalid_argument("PLE Host outputs overlap");
        }
    }
    return options;
}

void check_ids(std::span<const std::int32_t> ids) {
    for (auto id : ids)
        if (id < 0) throw std::invalid_argument("negative PLE token ID");
}

} // namespace

struct PrepareService::Impl {
    struct Window {
        MemorySpan output;
        std::vector<std::int32_t> ids;
        std::vector<SequenceIdentity> identities;
        std::vector<std::uint32_t> known, planned, valid, offsets;
        std::vector<std::uint8_t> seen;
        std::uint64_t generation = 0;
        std::uint32_t tokens = 0, batch = 0, logical_rows = 0;
        PrepareStatus status = PrepareStatus::Preparing;
        std::exception_ptr error;
        bool allocated = false, released = false, bound = false, required = true, promoted = false;
        bool sealed = false, seal_applied = false, cancelled = false, cancel_applied = false;
        bool ragged  = false;
        bool drained = true;
    };

    const RowGeometry row;
    const TokenHasher hasher;
    const std::int32_t eos;
    const PrepareOptions options;
    mutable std::mutex mutex;
    std::vector<Window> windows;
    std::optional<disk::RowReader> disk_reader;
    std::optional<host::RowDecoder> host_reader;
    std::vector<std::thread> workers;
    std::exception_ptr fatal;
    bool stopping = false, host_pending = false;

    Impl(RowGeometry row, const HashControls& hash, std::int32_t eos, PrepareOptions options,
         std::span<const MemorySpan> outputs)
        : row(row), hasher(hash), eos(eos),
          options(checked_options(std::move(options), outputs, eos, row)), windows(outputs.size()) {
        for (std::size_t i = 0; i < windows.size(); ++i) {
            windows[i].output = outputs[i];
            windows[i].ids.resize(this->options.max_positions);
            windows[i].identities.resize(this->options.max_rows);
            windows[i].known.resize(this->options.max_rows);
            windows[i].planned.resize(this->options.max_rows);
            windows[i].valid.resize(this->options.max_rows);
            windows[i].offsets.resize(this->options.max_rows);
            windows[i].seen.resize(this->options.max_rows);
        }
    }

    Impl(const host::Table& table, std::int32_t eos, PrepareOptions options,
         std::span<const MemorySpan> outputs)
        : Impl(table.row_geometry(), table.hash(), eos, std::move(options), outputs) {
        host_reader.emplace(table, outputs.size(), this->options.max_positions * kHeads,
                            this->options.affinity);
    }

    Impl(const disk::Table& table, std::int32_t eos, PrepareOptions options,
         std::span<const MemorySpan> outputs)
        : Impl(table.parameters().row, table.parameters().hash, eos, std::move(options), outputs) {
        disk_reader.emplace(table, outputs.size(), this->options.max_positions * kHeads,
                            this->options.io_depth, this->options.cache_bytes);
        std::optional<CpuTopology> topology;
        if (!this->options.affinity.empty()) {
            topology.emplace();
            validate_cpu_affinity(topology->info(), this->options.affinity);
        }
        workers = cpu_detail::start_workers(
            1,
            [&](std::uint32_t) {
                if (topology) bind_current_thread(*topology, this->options.affinity);
            },
            [](void* self, std::uint32_t) noexcept { static_cast<Impl*>(self)->run(); }, this);
    }

    ~Impl() {
        if (!disk_reader) return;
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        disk_reader->wake();
        cpu_detail::join_workers(workers);
    }

    Window& get(Ticket ticket) {
        if (ticket.slot >= windows.size()) throw std::invalid_argument("invalid PLE ticket slot");
        auto& w = windows[ticket.slot];
        if (!w.allocated || w.released || w.generation != ticket.generation)
            throw std::invalid_argument("stale PLE ticket");
        return w;
    }

    // Resident workers only access RowDecoder work and disjoint outputs. The disk I/O
    // thread also advances these windows and therefore shares the control lock.
    auto control_lock() const {
        std::unique_lock lock(mutex, std::defer_lock);
        if (disk_reader) lock.lock();
        return lock;
    }

    HostEmbedding embedding(Ticket ticket, const Window& w) const {
        return {ticket,
                w.output.subspan(0, std::size_t(w.tokens) * w.batch * row.embedding_bytes()),
                {w.tokens, w.batch,
                 w.ragged ? std::span(&w.tokens, 1) : std::span(w.valid).first(w.batch),
                 std::span(w.identities).first(w.logical_rows),
                 w.ragged ? std::span(w.offsets).first(w.logical_rows)
                          : std::span<const std::uint32_t>{}}};
    }

    static WindowSnapshot snapshot(const Window& w) { return {w.status, w.drained, w.error}; }

    std::optional<Ticket> prepare(std::uint32_t tokens, std::uint32_t physical_rows,
                                  std::span<const InputRow> rows, bool required, bool ragged,
                                  bool complete);

    template <class Reader>
    bool tick(Reader& reader) {
        constexpr bool on_host = std::is_same_v<Reader, host::RowDecoder>;
        // Disk writes only under the control mutex. Host pool writes disjoint rows and
        // must retire before the control thread can trim or reuse their slot.
        for (std::uint32_t i = 0; i < windows.size(); ++i) {
            auto& w = windows[i];
            if (!w.allocated) continue;
            if (w.released) {
                if (w.bound) reader.release(i);
                w.bound = w.allocated = false;
                continue;
            }
            if (stopping) w.cancelled = true;
            if (!w.bound && !w.cancelled) {
                reader.begin(i,
                             {static_cast<std::uint16_t*>(w.output.data),
                              std::size_t(w.tokens) * w.batch * row.embedding_elements()},
                             w.required);
                w.bound    = true;
                w.promoted = w.required;
            }
            if (w.cancelled && !w.cancel_applied) {
                if (w.bound) reader.cancel(i, 0, w.tokens * w.batch * kHeads);
                w.cancel_applied = true;
                w.status         = w.error ? PrepareStatus::Failed : PrepareStatus::Cancelled;
            }
            if (w.cancelled) continue;
            if (w.required && !w.promoted) {
                reader.prioritize(i);
                w.promoted = true;
            }
            if (w.sealed && !w.seal_applied && (!on_host || reader.drained(i))) {
                for (std::uint32_t b = 0; b < w.batch; ++b) {
                    const auto first = b * w.tokens + w.valid[b];
                    const auto end   = (b + 1) * w.tokens;
                    reader.cancel(i, first * kHeads, end * kHeads);
                    auto* output = static_cast<std::uint16_t*>(w.output.data);
                    std::fill(output + std::size_t(first) * row.embedding_elements(),
                              output + std::size_t(end) * row.embedding_elements(), 0);
                }
                w.seal_applied = true;
            }
        }
        reader.pump();
        std::size_t budget = on_host ? SIZE_MAX : 32;
        for (bool required : {true, false}) {
            for (std::uint32_t i = 0; i < windows.size() && budget; ++i) {
                auto& w = windows[i];
                if (!w.allocated || w.released || w.cancelled || w.required != required) continue;
                if constexpr (on_host) {
                    if (!reader.drained(i) || reader.error(i)) continue;
                }
                const auto segments = w.ragged ? w.logical_rows : w.batch;
                for (std::uint32_t b = 0; b < segments && budget; ++b) {
                    const auto end = w.sealed ? w.valid[b] : w.known[b];
                    while (budget && w.planned[b] < end) {
                        const auto start = w.planned[b];
                        const auto count =
                            std::min({budget, std::size_t(end - start), std::size_t(32)});
                        const auto offset = w.ragged ? w.offsets[b] : b * w.tokens;
                        const auto* ids   = w.ids.data() + offset;
                        const std::array tail{start >= 2
                                                  ? ids[start - 2]
                                                  : (start == 1 ? w.identities[b].raw_tail[1]
                                                                : w.identities[b].raw_tail[0]),
                                              start ? ids[start - 1] : w.identities[b].raw_tail[1]};
                        std::array<std::uint32_t, 32 * kHeads> rows;
                        hasher.hash({ids + start, count}, tail, eos,
                                    std::span(rows).first(count * kHeads));
                        for (std::size_t r = 0; r < count * kHeads; ++r)
                            reader.request(i, (offset + start) * kHeads + r, rows[r]);
                        w.planned[b] += count;
                        budget -= count;
                    }
                }
            }
        }
        reader.pump();
        bool more = false;
        for (std::uint32_t i = 0; i < windows.size(); ++i) {
            auto& w = windows[i];
            if (!w.allocated) continue;
            const bool drained = !w.bound || reader.drained(i);
            if (auto error = w.bound && !w.cancelled && !w.error && (!on_host || drained)
                                 ? reader.error(i)
                                 : std::exception_ptr{}) {
                w.error     = std::move(error);
                w.status    = PrepareStatus::Failed;
                w.cancelled = true;
                if constexpr (on_host) w.cancel_applied = true;
                more = true;
            }
            w.drained           = (!w.cancelled || w.cancel_applied) && drained;
            bool planned        = true;
            const auto segments = w.ragged ? w.logical_rows : w.batch;
            for (std::uint32_t b = 0; b < segments; ++b)
                planned &= w.planned[b] >= (w.sealed ? w.valid[b] : w.known[b]);
            if (!w.cancelled && w.seal_applied && planned &&
                (on_host ? drained : !reader.pending(i)))
                w.status = PrepareStatus::HostReady;
            if (!w.cancelled && !planned) more = true;
            if constexpr (on_host)
                more |= !w.drained || (!w.cancelled && w.sealed && !w.seal_applied);
            if (stopping && w.drained) {
                if (w.bound) reader.release(i);
                w.bound = w.allocated = false;
            }
        }
        return more || reader.runnable();
    }

    void signal() {
        if (disk_reader)
            disk_reader->wake();
        else
            host_pending = true;
    }

    void notify() {
        if (disk_reader)
            disk_reader->wake();
        else
            host_pending = tick(*host_reader);
    }

    void run() noexcept {
        try {
            for (;;) {
                bool more;
                {
                    std::lock_guard lock(mutex);
                    more = tick(*disk_reader);
                    if (stopping && std::none_of(windows.begin(), windows.end(),
                                                 [](const auto& w) { return w.allocated; }))
                        return;
                }
                if (!more) disk_reader->wait();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            fatal = std::current_exception();
            for (auto& w : windows) {
                if (!w.allocated) continue;
                w.error  = fatal;
                w.status = PrepareStatus::Failed;
                // The worker exits here. Outstanding kernel reads only target reader-owned slabs.
                w.drained = true;
            }
        }
    }
};

PrepareService::PrepareService(const disk::Table& table, std::int32_t eos, PrepareOptions options,
                               std::span<const MemorySpan> outputs)
    : impl_(std::make_unique<Impl>(table, eos, std::move(options), outputs)) {}

PrepareService::PrepareService(const host::Table& table, std::int32_t eos, PrepareOptions options,
                               std::span<const MemorySpan> outputs)
    : impl_(std::make_unique<Impl>(table, eos, std::move(options), outputs)) {}

PrepareService::~PrepareService() = default;

std::optional<Ticket> PrepareService::prepare(std::uint32_t tokens, std::uint32_t physical_rows,
                                              std::span<const InputRow> rows, bool required) {
    return impl_->prepare(tokens, physical_rows, rows, required, false, false);
}

std::optional<Ticket> PrepareService::prepare_complete(std::uint32_t tokens,
                                                       std::uint32_t physical_rows,
                                                       std::span<const InputRow> rows,
                                                       bool required) {
    return impl_->prepare(tokens, physical_rows, rows, required, false, true);
}

InputPrefixes PrepareService::prefixes(Ticket ticket) const {
    // Arrays are sized once. Only control calls mutate IDs, lengths, offsets and identities.
    const auto lock = impl_->control_lock();
    const auto& w   = impl_->get(ticket);
    return {std::span(w.identities).first(w.logical_rows), w.offsets, w.known, w.valid, w.ids};
}

std::optional<Ticket> PrepareService::prepare_ragged(std::uint32_t tokens,
                                                     std::span<const InputRow> rows,
                                                     bool required) {
    return impl_->prepare(tokens, 1, rows, required, true, true);
}

std::optional<Ticket> PrepareService::Impl::prepare(std::uint32_t tokens,
                                                    std::uint32_t physical_rows,
                                                    std::span<const InputRow> rows, bool required,
                                                    bool ragged, bool complete) {
    const auto lock = control_lock();
    if (fatal) std::rethrow_exception(fatal);
    if (!tokens || rows.empty() || rows.size() > (ragged ? options.max_rows : physical_rows) ||
        physical_rows > options.max_rows ||
        std::uint64_t(tokens) * physical_rows > options.max_positions)
        throw std::invalid_argument("invalid PLE window shape");
    std::size_t total = 0;
    for (const auto& row : rows) {
        if (row.ids.size() > tokens || (ragged && row.ids.empty()) ||
            row.identity.raw_tail[0] < 0 || row.identity.raw_tail[1] < 0)
            throw std::invalid_argument("invalid PLE input prefix");
        total += row.ids.size();
        check_ids(row.ids);
    }
    if (ragged && total != tokens)
        throw std::invalid_argument("PLE segment lengths differ from their packed window");
    std::size_t free  = 0;
    bool has_required = false;
    for (const auto& w : windows) {
        free += !w.allocated;
        has_required |= w.allocated && !w.released && !w.cancelled && w.required;
    }
    if (!free || (!required && !has_required && free < 2)) return {};
    for (std::uint32_t slot = 0; slot < windows.size(); ++slot) {
        auto& w = windows[slot];
        if (w.allocated) continue;
        ++w.generation;
        w.tokens       = tokens;
        w.batch        = physical_rows;
        w.logical_rows = rows.size();
        w.allocated    = true;
        w.released = w.bound = w.promoted = false;
        w.ragged = w.seal_applied = ragged;
        w.sealed                  = complete;
        w.cancelled = w.cancel_applied = false;
        w.required                     = required;
        w.drained                      = false;
        w.status                       = PrepareStatus::Preparing;
        w.error                        = {};
        const auto segments            = ragged ? w.logical_rows : w.batch;
        std::fill_n(w.known.begin(), segments, 0);
        std::fill_n(w.planned.begin(), segments, 0);
        std::fill_n(w.valid.begin(), segments, 0);
        std::uint32_t offset = 0;
        for (std::size_t b = 0; b < rows.size(); ++b) {
            w.identities[b] = rows[b].identity;
            w.known[b]      = rows[b].ids.size();
            w.offsets[b]    = offset;
            std::copy(rows[b].ids.begin(), rows[b].ids.end(), w.ids.begin() + offset);
            if (complete) w.valid[b] = w.known[b];
            offset += ragged ? w.known[b] : tokens;
        }
        if (complete)
            notify();
        else
            signal();
        return Ticket{slot, w.generation};
    }
    throw std::logic_error("PLE free slot disappeared");
}

void PrepareService::prioritize(Ticket ticket) {
    auto& p = *impl_;
    const auto lock = p.control_lock();
    auto& w = p.get(ticket);
    if (w.cancelled || w.status == PrepareStatus::Failed)
        throw std::invalid_argument("terminal PLE window cannot be prioritized");
    w.required = true;
    p.notify();
}

void PrepareService::append(Ticket ticket, std::span<const Append> rows) {
    auto& p = *impl_;
    const auto lock = p.control_lock();
    auto& w = p.get(ticket);
    if (w.sealed || w.cancelled || w.status != PrepareStatus::Preparing)
        throw std::invalid_argument("PLE window is closed to append");
    std::fill_n(w.seen.begin(), w.logical_rows, 0);
    for (const auto& row : rows) {
        if (row.batch_row >= w.logical_rows || w.seen[row.batch_row] ||
            row.ids.size() > w.tokens - w.known[row.batch_row])
            throw std::invalid_argument("invalid PLE appended prefix");
        w.seen[row.batch_row] = true;
        check_ids(row.ids);
    }
    for (const auto& row : rows) {
        const auto b = row.batch_row;
        std::copy(row.ids.begin(), row.ids.end(), w.ids.begin() + b * w.tokens + w.known[b]);
        w.known[b] += row.ids.size();
    }
    // The Program polls once after processing all completed D2Hs and the seal.
    p.signal();
}

void PrepareService::seal(Ticket ticket, std::span<const std::uint32_t> valid) {
    auto& p = *impl_;
    const auto lock = p.control_lock();
    auto& w = p.get(ticket);
    if (w.sealed || w.cancelled || w.status != PrepareStatus::Preparing ||
        valid.size() != w.logical_rows)
        throw std::invalid_argument("invalid PLE seal");
    for (std::size_t b = 0; b < valid.size(); ++b)
        if (valid[b] > w.known[b]) throw std::invalid_argument("PLE seal exceeds known IDs");
    std::copy(valid.begin(), valid.end(), w.valid.begin());
    w.sealed = true;
    p.signal();
}

void PrepareService::cancel(Ticket ticket) {
    auto& p = *impl_;
    const auto lock = p.control_lock();
    auto& w = p.get(ticket);
    if (w.cancelled) return;
    w.cancelled      = true;
    w.status         = w.error ? PrepareStatus::Failed : PrepareStatus::Cancelled;
    w.cancel_applied = bool(p.fatal);
    w.drained        = bool(p.fatal);
    p.notify();
}

WindowSnapshot PrepareService::poll(Ticket ticket, HostEmbedding* ready) const {
    const auto lock = impl_->control_lock();
    const auto& w   = impl_->get(ticket);
    if (impl_->host_pending) impl_->host_pending = impl_->tick(*impl_->host_reader);
    if (ready && w.status == PrepareStatus::HostReady) *ready = impl_->embedding(ticket, w);
    return Impl::snapshot(w);
}

HostEmbedding PrepareService::embedding(Ticket ticket) const {
    const auto lock = impl_->control_lock();
    const auto& w = impl_->get(ticket);
    if (w.cancelled || w.status != PrepareStatus::HostReady)
        throw std::logic_error("PLE embedding is not HostReady");
    return impl_->embedding(ticket, w);
}

void PrepareService::release(Ticket ticket) {
    auto& p = *impl_;
    const auto lock = p.control_lock();
    auto& w = p.get(ticket);
    if (w.status == PrepareStatus::Preparing || !w.drained ||
        (w.cancelled && !w.cancel_applied && !p.fatal))
        throw std::logic_error("PLE window still has Host work");
    if (p.host_reader) {
        if (w.bound) p.host_reader->release(ticket.slot);
        w.bound = w.allocated = false;
        return;
    }
    w.released = true;
    if (p.fatal) w.allocated = false;
    p.notify();
}

disk::ReadStats PrepareService::stats() const {
    const auto lock = impl_->control_lock();
    return impl_->disk_reader ? impl_->disk_reader->stats()
                              : disk::ReadStats{.rows = impl_->host_reader->requested_rows()};
}

namespace {

void check_capacity(const PrepareOptions& options, std::uint32_t slots) {
    if (!options.max_positions || !options.max_rows || options.max_rows > options.max_positions ||
        options.max_positions > UINT32_MAX / kHeads || !slots)
        throw std::invalid_argument("invalid PLE preparation capacity");
}

std::size_t window_arrays(const PrepareOptions& options, std::uint32_t slots) noexcept {
    return std::size_t(slots) *
           (std::size_t(options.max_positions) * sizeof(std::int32_t) +
            std::size_t(options.max_rows) *
                (sizeof(SequenceIdentity) + 4 * sizeof(std::uint32_t) + sizeof(std::uint8_t)));
}

} // namespace

std::size_t PrepareService::memory_bytes() const noexcept {
    const auto& p    = *impl_;
    const auto slots = static_cast<std::uint32_t>(p.windows.size());
    const auto reader_bytes =
        p.host_reader ? host::RowDecoder::dynamic_bytes(slots, p.options.max_positions * kHeads)
                      : p.disk_reader->memory_bytes();
    return sizeof(Impl) + slots * sizeof(Impl::Window) + window_arrays(p.options, slots) +
           reader_bytes;
}

std::size_t PrepareService::memory_bytes(disk::TableGeometry table, const PrepareOptions& options,
                                         std::uint32_t slots) {
    check_capacity(options, slots);
    return sizeof(Impl) + slots * sizeof(Impl::Window) + window_arrays(options, slots) +
           disk::RowReader::memory_bytes(table, slots, options.max_positions * kHeads,
                                         options.io_depth, options.cache_bytes);
}

std::size_t PrepareService::host_memory_bytes(const PrepareOptions& options, std::uint32_t slots) {
    check_capacity(options, slots);
    return sizeof(Impl) + slots * sizeof(Impl::Window) + window_arrays(options, slots) +
           host::RowDecoder::dynamic_bytes(slots, options.max_positions * kHeads);
}

} // namespace ninfer::models::qwen4::ple
