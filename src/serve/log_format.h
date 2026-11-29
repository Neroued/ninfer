#pragma once

#include "ninfer/kv_cache_format.h"
#include "ninfer/observability/snapshot.h"

#include <cstdint>

namespace ninfer::serve::detail {

template <class T>
[[nodiscard]] inline T monotonic_delta(T previous, T current) noexcept {
    return current >= previous ? current - previous : T{};
}

[[nodiscard]] inline const char* kv_cache_name(ninfer::KvCacheStorage storage) {
    return ninfer::kv_cache_profile_info(storage).name;
}

[[nodiscard]] inline const char* prefix_reuse_path_name(ninfer::PrefixReusePath path) noexcept {
    switch (path) {
    case ninfer::PrefixReusePath::Root:
        return "root";
    case ninfer::PrefixReusePath::Checkpoint:
        return "checkpoint";
    }
    return "unknown";
}

[[nodiscard]] inline std::uint64_t host_active_ns(const ninfer::RuntimeHostWorkStats& timing) noexcept {
    return timing.engine_boundary_ns + timing.session_call_ns + timing.executor_poll_ns +
           timing.engine_commit_output_ns + timing.engine_maintenance_ns + timing.executor_flush_ns;
}

[[nodiscard]] inline std::uint64_t host_active_delta_ns(const ninfer::RuntimeHostWorkStats& previous,
                                                        const ninfer::RuntimeHostWorkStats& current) noexcept {
    return monotonic_delta(previous.engine_boundary_ns, current.engine_boundary_ns) +
           monotonic_delta(previous.session_call_ns, current.session_call_ns) +
           monotonic_delta(previous.executor_poll_ns, current.executor_poll_ns) +
           monotonic_delta(previous.engine_commit_output_ns, current.engine_commit_output_ns) +
           monotonic_delta(previous.engine_maintenance_ns, current.engine_maintenance_ns) +
           monotonic_delta(previous.executor_flush_ns, current.executor_flush_ns);
}

} // namespace ninfer::serve::detail
