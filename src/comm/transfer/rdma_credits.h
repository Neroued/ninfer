#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::comm {

// One signaled READ consumes a send slot on its QP and a completion slot on
// the shared rail CQ. All tickets on the connection draw from the same pool.
class RdmaReadCredits {
public:
    explicit RdmaReadCredits(std::uint32_t cqe = 0) : cq_free_(cqe) {}

    void add_qp(std::uint32_t number, std::uint32_t max_send_wr) {
        queues_.push_back({number, max_send_wr});
    }

    [[nodiscard]] std::optional<std::size_t> acquire() noexcept {
        if (!cq_free_) { return {}; }
        for (std::size_t i = 0; i < queues_.size(); ++i) {
            const auto q = next_;
            next_ = (next_ + 1) % queues_.size();
            if (queues_[q].free) {
                --queues_[q].free;
                --cq_free_;
                return q;
            }
        }
        return {};
    }

    // Used both on completion (including flushed work) and on rejected posts.
    void release(std::uint32_t qp_num) noexcept {
        for (auto& queue : queues_) {
            if (queue.number == qp_num) {
                ++queue.free;
                ++cq_free_;
                return;
            }
        }
    }

private:
    struct Queue {
        std::uint32_t number;
        std::uint32_t free;
    };
    std::vector<Queue> queues_;
    std::size_t next_ = 0;
    std::uint32_t cq_free_;
};

} // namespace ninfer::comm
