#pragma once

#include "ninfer/error.h"
#include "ninfer/hash.h"

#include <mutex>
#include <unordered_map>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::media {

struct MediaAcquirePolicy {
    std::size_t max_bytes       = std::size_t{64} << 20;
    int connect_timeout_ms      = 5000;
    int timeout_ms              = 30000;
    int max_redirects           = 5;
    bool allow_local_files      = true;
    bool allow_private_networks = false;
    std::chrono::steady_clock::time_point deadline{};
    std::function<bool()> is_cancelled{};
};

[[nodiscard]] std::string sanitize_media_uri_for_error(std::string_view uri);
[[nodiscard]] std::vector<std::uint8_t> acquire_media(std::string_view uri,
                                                      const MediaAcquirePolicy& policy = {});

struct CompressedMedia {
    std::vector<std::uint8_t> bytes;
    Hash128 content_hash;
};

// Snapshots shared by overlapping registrations are charged once per budget.
// Coordinates belong to a single request. Both charges end with its registration.
class VisionHostBudget {
    struct State {
        std::mutex mutex;
        std::unordered_map<Hash128, std::size_t> references;
        std::size_t limit, used = 0;

        explicit State(std::size_t bytes) : limit(bytes) {}
    };

    std::shared_ptr<State> state_;

public:
    explicit VisionHostBudget(std::size_t bytes) : state_(std::make_shared<State>(bytes)) {}

    [[nodiscard]] std::size_t used_bytes() const {
        std::lock_guard lock(state_->mutex);
        return state_->used;
    }

    class Lease {
        std::shared_ptr<State> state_;
        std::size_t charged_ = 0;
        std::unordered_map<Hash128, std::size_t> snapshots_;

        void check(std::size_t bytes) const {
            if (state_->limit && bytes > state_->limit - state_->used)
                throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                   "aggregate host vision byte budget exceeded");
        }
    public:
        explicit Lease(const VisionHostBudget& budget) : state_(budget.state_) {}

        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;

        ~Lease() {
            std::lock_guard lock(state_->mutex);
            state_->used -= charged_;
            for (const auto& [key, bytes] : snapshots_) {
                auto it = state_->references.find(key);
                if (!--it->second) {
                    state_->references.erase(it);
                    state_->used -= bytes;
                }
            }
        }

        void charge(std::size_t bytes) {
            std::lock_guard lock(state_->mutex);
            check(bytes);
            charged_ += bytes;
            state_->used += bytes;
        }

        void charge(const CompressedMedia& media) {
            const auto key = media.content_hash;
            if (snapshots_.contains(key)) return;
            std::lock_guard lock(state_->mutex);
            auto& refs       = state_->references;
            const auto bytes = media.bytes.size();
            if (!refs.contains(key)) check(bytes);
            auto [it, _] = refs.try_emplace(key, 0);
            snapshots_.emplace(key, bytes);
            if (!it->second++) state_->used += bytes;
        }
    };
};

class VisionPreparation {
    inline static thread_local VisionPreparation* current_ = nullptr;
    VisionPreparation* previous_                           = current_;

    struct Registration {
        std::shared_ptr<VisionHostBudget::Lease> lease;
        std::shared_ptr<void> model_guard;
    };
public:
    MediaAcquirePolicy policy;
    std::size_t max_context;
    std::shared_ptr<VisionHostBudget::Lease> lease;
    bool count_only;

    std::shared_ptr<void> bind(std::shared_ptr<void> model_guard) {
        return std::make_shared<Registration>(lease, std::move(model_guard));
    }

    VisionPreparation(const VisionHostBudget& budget, std::size_t context,
                      MediaAcquirePolicy acquire, bool count = false)
        : policy(std::move(acquire)), max_context(context),
          lease(count ? nullptr : std::make_shared<VisionHostBudget::Lease>(budget)),
          count_only(count) {
        current_ = this;
    }

    ~VisionPreparation() { current_ = previous_; }

    VisionPreparation(const VisionPreparation&)            = delete;
    VisionPreparation& operator=(const VisionPreparation&) = delete;

    static VisionPreparation* current() noexcept { return current_; }
};

} // namespace ninfer::media
