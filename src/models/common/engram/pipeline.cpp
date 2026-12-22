#include "common/engram/pipeline.h"

#include "ninfer/core/task_pool.h"
#include "ninfer/model/contract.h"

#include <chrono>
#include <future>
#include <stdexcept>
#include <utility>

namespace ninfer::models::common::engram {

struct Pipeline::Impl {
    struct Slot {
        std::uint64_t generation = 0; // zero = free
        std::size_t bytes        = 0;
        std::stop_source stop{std::nostopstate};
        std::future<bool> gathered;
    };

    RowTable& table;
    Staging staging;
    std::array<Slot, 2> slots;
    std::uint64_t next_id = 1;
    TaskPool worker{{1, 2, {}, {}}};

    Impl(RowTable& table, PinnedSlots buffers, Upload& upload)
        : table(table), staging(buffers, upload) {}

    ~Impl() {
        for (auto& s : slots) s.stop.request_stop();
        worker.shutdown();
        // Staging subsequently fences all outstanding uploads.
    }

    Slot& lookup(Ticket ticket) {
        auto& s = slots.at(ticket.slot);
        if (!s.generation || s.generation != ticket.generation)
            throw std::logic_error("expired Engram ticket");
        return s;
    }

    std::optional<std::size_t> available() const {
        for (std::size_t i = 0; i < slots.size(); ++i)
            if (!slots[i].generation) return i;
        return std::nullopt;
    }
};

Pipeline::Pipeline(RowTable& table, PinnedSlots buffers, Upload& upload)
    : impl_(std::make_unique<Impl>(table, buffers, upload)) {}

Pipeline::~Pipeline() = default;

std::optional<Ticket> Pipeline::try_submit(LookupBatch&& batch) {
    const auto index = impl_->available();
    if (!index) return std::nullopt;
    if (!batch.tokens) throw std::invalid_argument("empty Engram upload");
    const auto output = impl_->staging.writable(*index, batch.bytes());
    auto& s           = impl_->slots[*index];
    s.stop            = std::stop_source{};
    std::packaged_task<bool()> task(
        [table = &impl_->table, output, stop = s.stop.get_token(), batch = std::move(batch)] {
            return !stop.stop_requested() && table->gather(batch, output, stop);
        });
    auto done = task.get_future();
    impl_->worker.enqueue(std::move(task));
    s.gathered   = std::move(done);
    s.bytes      = output.size();
    s.generation = impl_->next_id++;
    return Ticket{*index, s.generation};
}

std::optional<Ticket> Pipeline::prefetch(const HashPlan& plan,
                                         const model::NgramLookaheadRange& hint,
                                         std::span<const std::uint8_t> active_mask) {
    if (!hint.token_count || !impl_->available()) return std::nullopt;
    return try_submit(plan.lookahead(hint, active_mask));
}

bool Pipeline::prepared(Ticket ticket) const {
    auto& s = impl_->lookup(ticket);
    return !s.gathered.valid() ||
           s.gathered.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

void Pipeline::upload(Ticket ticket) {
    auto& s = impl_->lookup(ticket);
    if (!s.gathered.valid()) throw std::logic_error("Engram upload already submitted");
    try {
        if (!s.gathered.get()) throw std::runtime_error("Engram gather cancelled");
        impl_->staging.upload(ticket.slot, s.bytes);
    } catch (...) {
        impl_->staging.wait(ticket.slot);
        s.generation = 0;
        throw;
    }
}

void Pipeline::wait(Ticket ticket) {
    auto& s = impl_->lookup(ticket);
    if (s.gathered.valid()) upload(ticket);
    impl_->staging.wait(ticket.slot);
    s.generation = 0;
}

void Pipeline::cancel(Ticket ticket) {
    auto& s = impl_->lookup(ticket);
    if (s.gathered.valid()) {
        s.stop.request_stop();
        s.gathered.wait();
        s.gathered = {};
    }
    impl_->staging.wait(ticket.slot);
    s.generation = 0;
}

} // namespace ninfer::models::common::engram
