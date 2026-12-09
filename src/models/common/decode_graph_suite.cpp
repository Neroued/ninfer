#include "models/common/decode_graph_suite.h"

namespace ninfer::models::common {

void DecodeGraphSuite::run_body(const DecodeGraphKey& key, const ExecutionView& exec,
                                const std::function<void()>& body_fn) {
    auto& entry = entries_[key];
    if (!entry.body.ready()) {
        entry.body.capture(exec, body_fn);
        ++body_misses_;
    } else {
        ++body_hits_;
    }
    entry.body.launch(exec);
}

void DecodeGraphSuite::run_head(const DecodeGraphKey& key, const ExecutionView& exec,
                                const std::function<void()>& head_fn) {
    auto& entry = entries_[key];
    if (!entry.head.ready()) {
        entry.head.capture(exec, head_fn);
        ++head_misses_;
    } else {
        ++head_hits_;
    }
    entry.head.launch(exec);
}

void DecodeGraphSuite::run_or_capture(const DecodeGraphKey& key, const ExecutionView& exec,
                                      const std::function<void()>& body_fn,
                                      const std::function<void()>& head_fn) {
    if (!key.split_head_decision || !head_fn) {
        run_body(key, exec, [&]() {
            body_fn();
            if (head_fn) { head_fn(); }
        });
        return;
    }
    run_body(key, exec, body_fn);
    run_head(key, exec, head_fn);
}

void DecodeGraphSuite::invalidate_all() noexcept { entries_.clear(); }

} // namespace ninfer::models::common
