#include "common/ngram/driver.h"

#include "ninfer/core/task_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>

namespace ninfer::models::common::ngram {
namespace {

enum class State { Idle, Appending, Preparing, Failed, Retiring };

struct Flight {
    std::uint32_t slot = 0, key = 0;
    std::optional<std::uint32_t> predicted_offset;
    FlightBuffers storage{};
    State state        = State::Idle;
    std::uint32_t rows = 0, width = 0, filled = 0;
    std::size_t tokens = 0;
    bool copying = false, consumed = false, borrowed = false;
    std::vector<TokenId> history;
    std::vector<std::uint32_t> offsets, valid;
    std::vector<std::uint8_t> mask, acquired;
    std::size_t uploaded = 0;
    std::exception_ptr error;

    // Worker publishes each disjoint staging slice independently. The final
    // done release also hands back the token buffers and any worker error.
    LookupBatch batch;
    std::stop_source stop{std::nostopstate};
    std::atomic<std::size_t> prepared{0};
    std::atomic<bool> done{true};
    std::exception_ptr worker_error;

    std::span<TokenId> ids() { return {reinterpret_cast<TokenId*>(storage.inputs.data), tokens}; }

    void hash(const NgramHasher& h) {
        batch.tokens = tokens;
        batch.rows.clear();
        batch.active_mask.clear();
        h.hash({ids(), history, offsets, valid, mask, rows}, batch);
        if (batch.tokens != tokens ||
            (!batch.active_mask.empty() && batch.active_mask.size() != tokens))
            throw std::invalid_argument("ngram hash token count mismatch");
        if (valid.empty() && mask.empty()) return;
        if (batch.active_mask.empty()) batch.active_mask.assign(tokens, 1);
        for (std::size_t t = 0; t < tokens; ++t)
            if ((!mask.empty() && !mask[t]) || (!valid.empty() && t % width >= valid[t / width]))
                batch.active_mask[t] = 0;
    }
};

bool completed(const Event& event, bool blocking) {
    if (!blocking) return event.ready();
    event.synchronize();
    return true;
}
} // namespace

struct NgramDriver::Impl {
    RowTable& table;
    Staging& staging;
    std::uint32_t capacity;
    std::array<Flight, kFlightSlots> flights;
    TaskPool worker{{1, kFlightSlots, {}, {}}};
    bool drained = false;
    std::exception_ptr fatal;

    Impl(RowTable& t, Staging& s, std::uint32_t max_tokens)
        : table(t), staging(s), capacity(max_tokens) {
        const auto layers = table.hasher().layer_count();
        if (!capacity || capacity > INT32_MAX / table.column_shard_count())
            throw std::invalid_argument("invalid ngram flight capacity");
        for (std::uint32_t i = 0; i < flights.size(); ++i) {
            auto& f       = flights[i];
            f.slot        = i;
            f.storage     = staging.buffers(i);
            const auto& b = f.storage;
            if (!b.inputs.data || !b.staging.data || !b.output.data || !b.copied || !b.consumed ||
                b.inputs.bytes < capacity * sizeof(TokenId) ||
                b.staging.bytes < layers * table.staging_bytes(capacity) ||
                b.output.bytes < layers * table.layer_bytes(capacity) ||
                b.ready_event.size() != layers ||
                std::ranges::find(b.ready_event, nullptr) != b.ready_event.end())
                throw std::invalid_argument("incomplete ngram flight storage");
            f.acquired.resize(layers);
        }
    }

    Flight* find(std::uint32_t key) {
        for (auto& f : flights)
            if (f.state != State::Idle && !f.predicted_offset && f.key == key) return &f;
        return nullptr;
    }

    Flight* prediction() {
        for (auto& f : flights)
            if (f.predicted_offset && f.state != State::Retiring) return &f;
        return nullptr;
    }

    void fail_transfer(Flight& f) noexcept {
        f.error = std::current_exception();
        f.state = State::Failed;
        f.stop.request_stop();
        try {
            staging.synchronize();
            f.copying = false;
        } catch (...) {
            if (!fatal) fatal = std::current_exception();
        }
    }

    void retire(Flight& f, bool blocking = false) noexcept {
        if (!f.done.load(std::memory_order_acquire)) return;
        try {
            if (f.copying && !completed(*f.storage.copied, blocking)) return;
            for (std::size_t l = 0; l < f.uploaded; ++l)
                if (!completed(*f.storage.ready_event[l], blocking)) return;
            if (f.consumed && !completed(*f.storage.consumed, blocking)) return;
        } catch (...) {
            if (!fatal) fatal = std::current_exception();
            try {
                staging.synchronize();
            } catch (...) { return; }
        }
        f.predicted_offset.reset();
        f.error = f.worker_error = nullptr;
        f.copying = f.borrowed = f.consumed = false;
        f.uploaded                          = 0;
        f.state                             = State::Idle;
    }

    void cancel(Flight& f) noexcept {
        if (f.state == State::Idle || f.state == State::Retiring) return;
        f.stop.request_stop();
        if (f.borrowed && !f.consumed) {
            try {
                staging.mark_consumed(f.slot, {});
                f.consumed = true;
            } catch (...) {
                fail_transfer(f);
                if (!fatal) fatal = f.error;
            }
        }
        f.state = State::Retiring;
        retire(f);
    }

    Flight* begin(std::uint32_t key, std::uint32_t rows, std::uint32_t width, std::size_t tokens,
                  std::span<const TokenId> history, std::span<const std::uint32_t> offsets,
                  std::span<const std::uint32_t> valid, std::span<const std::uint8_t> mask,
                  std::optional<std::uint32_t> prediction_offset = {}) {
        if (drained) throw std::logic_error("ngram driver already drained");
        if (fatal) std::rethrow_exception(fatal);
        if (!rows || !tokens || tokens > capacity ||
            history.size() != std::size_t{rows} * table.hasher().history_tokens() ||
            (!mask.empty() && mask.size() != tokens))
            throw std::invalid_argument("invalid ngram input, history or mask extent");
        if (!prediction_offset) {
            if (auto* previous = find(key)) {
                if (previous->state == State::Retiring) retire(*previous);
                if (previous->state != State::Idle) return nullptr;
            }
        }
        if (auto* p = prediction()) {
            if (prediction_offset) return nullptr;
            cancel(*p);
        }
        for (auto& f : flights) {
            if (f.state == State::Retiring) retire(f);
            if (f.state != State::Idle) continue;
            f.key    = key;
            f.rows   = rows;
            f.tokens = tokens;
            f.width  = width;
            f.filled = 0;
            f.history.assign(history.begin(), history.end());
            f.offsets.assign(offsets.begin(), offsets.end());
            f.valid.assign(valid.begin(), valid.end());
            f.mask.assign(mask.begin(), mask.end());
            std::ranges::fill(f.acquired, 0);
            f.stop = std::stop_source{};
            f.prepared.store(0, std::memory_order_relaxed);
            f.predicted_offset = prediction_offset;
            f.state            = State::Appending;
            return &f;
        }
        return nullptr;
    }

    void submit(Flight& f) noexcept {
        f.state = State::Preparing;
        f.done.store(false, std::memory_order_relaxed);
        try {
            worker.enqueue([this, &f] {
                try {
                    const auto stop = f.stop.get_token();
                    if (!stop.stop_requested()) f.hash(table.hasher());
                    const auto size = table.staging_bytes(f.tokens);
                    for (std::size_t l = 0; l < f.acquired.size() && !stop.stop_requested(); ++l) {
                        auto* dst = f.storage.staging.data + l * size;
                        if (!table.prepare_layer(f.batch, l, {dst, size}, stop)) {
                            if (!stop.stop_requested())
                                throw std::runtime_error("ngram gather interrupted");
                            break;
                        }
                        f.prepared.store(l + 1, std::memory_order_release);
                    }
                } catch (...) { f.worker_error = std::current_exception(); }
                f.done.store(true, std::memory_order_release);
            });
        } catch (...) {
            f.done.store(true, std::memory_order_release);
            f.error = std::current_exception();
            f.state = State::Failed;
        }
    }

    Tensor output(Flight& f, std::size_t layer) const {
        const auto bytes = table.layer_bytes(f.tokens);
        return Tensor(f.storage.output.subspan(layer * bytes, bytes), DType::U8,
                      {static_cast<int>(table.hasher().row_bytes()),
                       static_cast<int>(table.column_shard_count()), static_cast<int>(f.tokens)});
    }

    void advance(Flight& f) noexcept {
        if (f.state == State::Retiring) return retire(f);
        try {
            if (f.state == State::Appending && f.filled == f.width) {
                if (f.copying && !f.storage.copied->ready()) return;
                f.copying = false;
                submit(f);
            }
            if (f.state != State::Preparing) return;
            if (f.done.load(std::memory_order_acquire) && f.worker_error) {
                f.error = f.worker_error;
                f.state = State::Failed;
                return;
            }
            const auto prepared = f.prepared.load(std::memory_order_acquire);
            const auto size     = table.staging_bytes(f.tokens);
            while (f.uploaded < prepared) {
                const auto l = f.uploaded;
                staging.upload(f.slot, l, f.storage.staging.subspan(l * size, size),
                               table.device_shard(l), output(f, l));
                ++f.uploaded;
            }
        } catch (...) { fail_transfer(f); }
    }
};

NgramDriver::NgramDriver(RowTable& table, Staging& staging, std::uint32_t max_tokens)
    : impl_(std::make_unique<Impl>(table, staging, max_tokens)) {}

NgramDriver::~NgramDriver() { drain(); }

bool NgramDriver::begin_batched(std::uint32_t key, std::uint32_t rows, std::uint32_t width,
                                std::span<const TokenId> history, std::span<const TokenId> initial,
                                bool append, std::span<const std::uint32_t> valid,
                                std::span<const std::uint8_t> mask) {
    if (!rows || initial.size() % rows || initial.size() / rows > width ||
        append != (initial.size() / rows < width) ||
        (!valid.empty() && (valid.size() != rows || std::ranges::max(valid) > width)))
        throw std::invalid_argument("invalid ngram batched prefix");
    auto* f = impl_->begin(key, rows, width, std::size_t{rows} * width, history, {}, valid, mask);
    if (!f) return false;
    f->filled = static_cast<std::uint32_t>(initial.size() / rows);
    if (!append) {
        std::ranges::copy(initial, f->ids().begin());
        impl_->submit(*f);
    } else if (f->filled) {
        for (std::size_t r = 0; r < rows; ++r)
            std::copy_n(initial.data() + r * f->filled, f->filled, f->ids().data() + r * width);
    }
    return true;
}

bool NgramDriver::begin_ragged(std::uint32_t key, std::uint32_t tokens,
                               std::span<const std::uint32_t> offsets,
                               std::span<const TokenId> history, std::span<const TokenId> ids,
                               std::span<const std::uint8_t> mask) {
    if (tokens != ids.size() || offsets.size() < 2 || offsets.front() != 0 ||
        offsets.back() != tokens || !std::ranges::is_sorted(offsets))
        throw std::invalid_argument("invalid ngram ragged offsets");
    auto* f = impl_->begin(key, static_cast<std::uint32_t>(offsets.size() - 1), tokens, tokens,
                           history, offsets, {}, mask);
    if (!f) return false;
    std::ranges::copy(ids, f->ids().begin());
    impl_->submit(*f);
    return true;
}

void NgramDriver::append_device_tokens(std::uint32_t key, const Tensor& source, std::uint32_t count,
                                       ExecutionView compute) {
    auto* f = impl_->find(key);
    if (!f || f->state != State::Appending) throw std::logic_error("no pending ngram append");
    const bool vector = count == 1 && source.ne[1] == 1;
    if (!count || count > f->width - f->filled || source.dtype != DType::I32 ||
        source.nb[0] != sizeof(TokenId) ||
        (vector
             ? source.ne[0] < static_cast<int>(f->rows)
             : source.ne[0] < static_cast<int>(count) || source.ne[1] < static_cast<int>(f->rows)))
        throw std::invalid_argument("invalid ngram token append");
    const auto bytes  = count * sizeof(TokenId);
    const auto pitch  = vector ? bytes : static_cast<std::size_t>(source.nb[1]);
    const auto offset = f->filled * sizeof(TokenId);
    const ConstMemorySpan src{static_cast<const std::byte*>(source.data),
                              pitch * (f->rows - 1) + bytes, source.memory_kind, source.device_id};
    try {
        const auto dst = f->storage.inputs.subspan(offset, f->tokens * sizeof(TokenId) - offset);
        impl_->staging.append(f->slot, dst, f->width * sizeof(TokenId), src, pitch, bytes, f->rows,
                              compute);
        f->filled += count;
        f->copying = true;
    } catch (...) {
        impl_->fail_transfer(*f);
        throw;
    }
}

bool NgramDriver::prefetch(std::uint32_t origin, const model::NgramLookaheadRange& hint,
                           std::span<const std::uint8_t> mask) {
    if (!hint.token_count) return false;
    const auto h                       = impl_->table.hasher().history_tokens();
    const std::span<const TokenId> ids = hint.token_ids;
    if (ids.size() != std::size_t{h} + hint.token_count)
        throw std::invalid_argument("invalid ngram lookahead extent");
    auto* f = impl_->begin(origin, 1, hint.token_count, hint.token_count, ids.first(h), {}, {},
                           mask, hint.token_offset);
    if (!f) return false;
    std::ranges::copy(ids.subspan(h), f->ids().begin());
    impl_->submit(*f);
    return true;
}

bool NgramDriver::try_claim(std::uint32_t key, const model::SequenceStepWork& row,
                            std::span<const std::uint8_t> mask) {
    auto* f = impl_->prediction();
    if (!f) return false;
    if (row.kind != model::SequenceWorkKind::Prefill || row.token_offset != f->predicted_offset ||
        row.token_count != f->tokens || row.ngram_history_ids != f->history ||
        !std::ranges::equal(mask, f->mask) || !std::ranges::equal(row.input_tokens, f->ids())) {
        impl_->cancel(*f);
        return false;
    }
    if (impl_->find(key)) return false;
    f->key = key;
    f->predicted_offset.reset();
    return true;
}

void NgramDriver::progress() noexcept {
    for (auto& f : impl_->flights) impl_->advance(f);
}

std::optional<LayerView> NgramDriver::try_consume_layer(std::uint32_t key, std::size_t layer) {
    auto* f = impl_->find(key);
    if (!f) return std::nullopt;
    impl_->advance(*f);
    if (f->state == State::Failed) {
        auto error = f->error;
        impl_->cancel(*f);
        std::rethrow_exception(error);
    }
    if (f->state != State::Preparing || f->acquired.at(layer) || layer >= f->uploaded)
        return std::nullopt;
    f->borrowed        = true;
    f->acquired[layer] = 1;
    return LayerView{impl_->output(*f, layer), f->storage.ready_event[layer],
                     impl_->table.column_shard_begin(), impl_->table.hasher().columns(),
                     impl_->table.device_shard(layer)};
}

void NgramDriver::mark_consumed(std::uint32_t key, ExecutionView compute) {
    auto* f = impl_->find(key);
    if (!f || !f->borrowed || f->state == State::Retiring)
        throw std::logic_error("ngram flight has no borrowed layers");
    try {
        impl_->staging.mark_consumed(f->slot, compute);
        f->consumed = true;
    } catch (...) {
        impl_->fail_transfer(*f);
        throw;
    }
    impl_->cancel(*f);
    if (auto* next = impl_->prediction()) impl_->advance(*next);
}

void NgramDriver::cancel(std::uint32_t key) noexcept {
    for (auto& f : impl_->flights)
        if (f.key == key) impl_->cancel(f);
}

void NgramDriver::cancel_all() noexcept {
    for (auto& f : impl_->flights) impl_->cancel(f);
}

bool NgramDriver::is_retired(std::uint32_t key) const noexcept {
    auto* f = impl_->find(key);
    if (!f) return true;
    if (f->state == State::Retiring) impl_->retire(*f);
    return f->state == State::Idle;
}

std::exception_ptr NgramDriver::unrecoverable_error() const noexcept { return impl_->fatal; }

void NgramDriver::drain() noexcept {
    if (impl_->drained) return;
    cancel_all();
    impl_->worker.shutdown();
    for (auto& f : impl_->flights)
        if (f.state == State::Retiring) impl_->retire(f, true);
    impl_->drained = true;
}
} // namespace ninfer::models::common::ngram
