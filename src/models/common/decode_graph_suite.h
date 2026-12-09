#pragma once

#include "ninfer/core/graph.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::common {

// Pure (batch_bucket, verify_width, split_head_decision) graph key.
// Because Wave 2.1 attention is stateless persistent, ZERO ContextBucket hot-patching is needed!
struct DecodeGraphKey {
    std::uint32_t batch_bucket = 1;
    std::uint32_t verify_width = 1;
    bool split_head_decision   = false;

    friend bool operator==(const DecodeGraphKey&, const DecodeGraphKey&) noexcept = default;
};

struct DecodeGraphKeyHash {
    std::size_t operator()(const DecodeGraphKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.batch_bucket);
        h             = (h * 1315423911ULL) ^ static_cast<std::size_t>(k.verify_width);
        h             = (h * 2654435761ULL) ^ static_cast<std::size_t>(k.split_head_decision ? 1U : 0U);
        return h;
    }
};

// Manages BodyGraph + optional HeadDecisionGraph (for XGrammar mask separation without Eager fallback).
class DecodeGraphSuite {
public:
    DecodeGraphSuite() = default;

    // Launches cached BodyGraph (or captures + launches on miss).
    // When key.split_head_decision == true, head_fn is captured/launched as a separate HeadDecisionGraph
    // so host/transfer streams can update XGrammar masks between Body and Head with zero Eager fallback.
    void run_or_capture(const DecodeGraphKey& key, const ExecutionView& exec,
                        const std::function<void()>& body_fn,
                        const std::function<void()>& head_fn = {});

    // Runs only the BodyGraph phase (caller updates grammar mask on host/transfer before run_head()).
    void run_body(const DecodeGraphKey& key, const ExecutionView& exec,
                  const std::function<void()>& body_fn);

    // Runs only the HeadDecisionGraph phase after mask update.
    void run_head(const DecodeGraphKey& key, const ExecutionView& exec,
                  const std::function<void()>& head_fn);

    void invalidate_all() noexcept;

    [[nodiscard]] std::size_t cached_entries() const noexcept { return entries_.size(); }
    [[nodiscard]] std::uint64_t body_hits() const noexcept { return body_hits_; }
    [[nodiscard]] std::uint64_t body_misses() const noexcept { return body_misses_; }
    [[nodiscard]] std::uint64_t head_hits() const noexcept { return head_hits_; }
    [[nodiscard]] std::uint64_t head_misses() const noexcept { return head_misses_; }

private:
    struct Entry {
        ExecutionGraph body;
        ExecutionGraph head;
    };

    std::unordered_map<DecodeGraphKey, Entry, DecodeGraphKeyHash> entries_;
    std::uint64_t body_hits_   = 0;
    std::uint64_t body_misses_ = 0;
    std::uint64_t head_hits_   = 0;
    std::uint64_t head_misses_ = 0;
};

} // namespace ninfer::models::common
