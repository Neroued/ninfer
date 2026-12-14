#pragma once

#include "ninfer/error.h"

#include <atomic>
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

// The shared counter outlives any outstanding model-store registrations.
class VisionHostBudget {
    struct State {
        std::size_t limit;
        std::atomic<std::size_t> used{0};

        explicit State(std::size_t bytes) : limit(bytes) {}
    };

    std::shared_ptr<State> state_;

public:
    explicit VisionHostBudget(std::size_t bytes) : state_(std::make_shared<State>(bytes)) {}

    class Lease {
        std::shared_ptr<State> state_;
        std::size_t charged_ = 0;

    public:
        explicit Lease(const VisionHostBudget& budget) : state_(budget.state_) {}

        Lease(Lease&& other) noexcept
            : state_(other.state_), charged_(std::exchange(other.charged_, 0)) {}

        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;

        ~Lease() { state_->used.fetch_sub(charged_, std::memory_order_relaxed); }

        void charge(std::size_t bytes) {
            auto used = state_->used.load(std::memory_order_relaxed);
            do {
                if (state_->limit && bytes > state_->limit - used)
                    throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                       "aggregate host vision byte budget exceeded");
            } while (
                !state_->used.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
            charged_ += bytes;
        }
    };
};

// The synchronous model expansion interface is shared with local CLI callers. Bind the
// worker's policy only for the dynamic extent of expand(), including nested calls.
class VisionPreparation {
    inline static thread_local VisionPreparation* current_ = nullptr;
    VisionPreparation* previous_                           = current_;

public:
    MediaAcquirePolicy policy;
    std::size_t max_context;
    std::shared_ptr<VisionHostBudget::Lease> lease;

    void charge(std::size_t bytes, bool cached) {
        if (cached)
            lease->charge(bytes);
        else
            uncached_.charge(bytes);
    }

    // Keep the erased RequestSpec guard usable with arbitrary model hooks. The
    // registration carries two lifetimes, staging until KV commit and replay
    // through completion. Uncached inputs stay charged for the replay lifetime.
    std::shared_ptr<void> bind(std::shared_ptr<void> model_guard) {
        auto replay = std::make_shared<Replay>(std::move(uncached_), std::move(model_guard));
        return std::shared_ptr<void>(lease.get(), Registration{std::move(replay), lease});
    }

    static std::shared_ptr<void> finish_staging(std::shared_ptr<void> guard) {
        if (auto* registration = std::get_deleter<Registration>(guard)) return registration->replay;
        // A single, opaque model registration cannot be split safely.
        return guard;
    }

    VisionPreparation(const VisionHostBudget& budget, std::size_t context,
                      MediaAcquirePolicy acquire)
        : policy(std::move(acquire)), max_context(context),
          lease(std::make_shared<VisionHostBudget::Lease>(budget)), uncached_(budget) {
        current_ = this;
    }

    ~VisionPreparation() { current_ = previous_; }

    VisionPreparation(const VisionPreparation&)            = delete;
    VisionPreparation& operator=(const VisionPreparation&) = delete;

    static VisionPreparation* current() noexcept { return current_; }

private:
    VisionHostBudget::Lease uncached_;

    struct Replay {
        VisionHostBudget::Lease storage;
        std::shared_ptr<void> model_guard;
    };

    struct Registration {
        std::shared_ptr<Replay> replay;
        std::shared_ptr<VisionHostBudget::Lease> staging;

        void operator()(void*) {
            replay.reset();
            staging.reset();
        }
    };
};

} // namespace ninfer::media
