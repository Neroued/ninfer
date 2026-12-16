#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::comm {
// All updates are serialized with CQ polling. Unsignaled errors can also produce
// CQEs, so reserve room for a full flush in addition to tracking signaled CQEs.
class RdmaReadCredits {
public:
    struct Rail {
        explicit Rail(std::uint32_t entries) : cq(entries), flush(entries) {}

        std::uint32_t cq, flush;
    };

    struct Batch {
        std::size_t qp;
        std::uint32_t wr_count, cqe_count;
    };

    explicit RdmaReadCredits(std::uint32_t cqe = 0)
        : RdmaReadCredits(
              std::make_shared<Rail>(cqe),
              std::make_shared<std::uint32_t>(std::numeric_limits<std::uint32_t>::max())) {}

    RdmaReadCredits(std::shared_ptr<Rail> rail, std::shared_ptr<std::uint32_t> peer)
        : rail_(std::move(rail)), peer_(std::move(peer)) {}

    void add_qp(std::uint32_t number, std::uint32_t depth) { queues_.push_back({number, depth}); }

    std::optional<Batch> acquire_batch(std::uint32_t want, std::uint32_t interval = 16) noexcept {
        for (std::size_t i = 0; i < queues_.size(); ++i) {
            auto slot = next_;
            next_     = (next_ + 1) % queues_.size();
            auto& q   = queues_[slot];
            auto wr   = std::min({want, q.free, *peer_, rail_->flush});
            if (!wr) continue;
            auto cq = (wr - 1) / interval + 1;
            q.free -= wr;
            *peer_ -= wr;
            rail_->flush -= wr;
            rail_->cq -= cq;
            q.wrs += wr;
            q.cqes += cq;
            return Batch{slot, wr, cq};
        }
        return {};
    }

    std::optional<std::size_t> acquire() noexcept {
        if (auto b = acquire_batch(1)) return b->qp;
        return {};
    }

    void release_batch(std::uint32_t number, std::uint32_t wr, std::uint32_t cq) noexcept {
        for (auto& q : queues_)
            if (q.number == number) {
                q.free += wr;
                *peer_ += wr;
                rail_->flush += wr;
                rail_->cq += cq;
                q.wrs -= wr;
                q.cqes -= cq;
                return;
            }
    }

    void release(std::uint32_t number) noexcept { release_batch(number, 1, 1); }

    void release_fenced() noexcept {
        for (auto& q : queues_) release_batch(q.number, q.wrs, q.cqes);
    }
private:
    struct Queue {
        std::uint32_t number, free, wrs = 0, cqes = 0;
    };

    std::vector<Queue> queues_;
    std::size_t next_ = 0;
    std::shared_ptr<Rail> rail_;
    std::shared_ptr<std::uint32_t> peer_;
};
} // namespace ninfer::comm
