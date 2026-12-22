#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ninfer::ops::common {

[[nodiscard]] inline std::size_t test_reference_thread_limit() noexcept {
    static const std::size_t kLimit = []() noexcept -> std::size_t {
        if (const char* env = std::getenv("NINFER_TEST_THREADS")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1 && v <= 64) { return static_cast<std::size_t>(v); }
        }
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw <= 1U) { return 1U; }
        return std::min<std::size_t>(static_cast<std::size_t>(hw), 16U);
    }();
    return kLimit;
}

// Deterministic chunked parallel range loop [0, count) for CPU FP64 test references.
// fn(begin, end) is invoked on disjoint half-open subranges. Falls back to inline execution
// when total estimated scalar operations < min_work or only 1 thread is available.
template <class Fn>
inline void parallel_for_range(std::size_t count, std::size_t work_estimate, Fn&& fn,
                               std::size_t min_work = 500000ULL) {
    if (count == 0U) { return; }
    const std::size_t max_threads = test_reference_thread_limit();
    if (max_threads <= 1U || count <= 1U || work_estimate < min_work) {
        fn(std::size_t{0}, count);
        return;
    }
    const std::size_t num_threads = std::min(max_threads, count);
    std::vector<std::thread> workers;
    workers.reserve(num_threads - 1U);
    std::exception_ptr first_error;
    std::mutex error_mutex;

    auto run_chunk = [&](std::size_t tid) {
        const std::size_t begin = (count * tid) / num_threads;
        const std::size_t end   = (count * (tid + 1U)) / num_threads;
        if (begin >= end) { return; }
        try {
            fn(begin, end);
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!first_error) { first_error = std::current_exception(); }
        }
    };

    for (std::size_t t = 1U; t < num_threads; ++t) { workers.emplace_back(run_chunk, t); }
    run_chunk(0U);
    for (auto& w : workers) { w.join(); }
    if (first_error) { std::rethrow_exception(first_error); }
}

} // namespace ninfer::ops::common
