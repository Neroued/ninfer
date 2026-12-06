#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::cpu_detail {

// All initializers must succeed before any worker body starts.
using WorkerBody = void (*)(void*, std::uint32_t) noexcept;
[[nodiscard]] std::vector<std::thread> start_workers(std::uint32_t count,
                                                     std::function<void(std::uint32_t)> initialize,
                                                     WorkerBody body, void* argument);
void join_workers(std::span<std::thread>) noexcept;

} // namespace ninfer::cpu_detail
