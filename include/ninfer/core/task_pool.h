#pragma once

#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/function.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace ninfer {

struct TaskPoolOptions {
    std::uint32_t threads      = 0;
    std::size_t queue_capacity = 0;
    CpuAffinity affinity;         // Shared affinity for all workers when worker_cpus is empty.
    CpuAffinity worker_cpus;      // Optional 1-CPU-per-worker rank pinning (from CpuTeamPlan).
};

enum class EnqueueResult { Accepted, Full, Closed };

// Independent tasks with bounded FIFO admission, plus low-latency SPMD worker-team dispatch.
// Tasks own their results and exceptions; their bodies must not let an exception escape.
class TaskPool {
public:
    using Task      = MoveOnlyFunction<void(), 64>;
    using WaitCheck = MoveOnlyFunction<void(), 48>;
    using TeamFn    = void (*)(void* arg, std::uint32_t rank, std::uint32_t team_size) noexcept;

    struct Snapshot {
        std::uint32_t threads;
        std::size_t queued;
        std::size_t active;
    };

    explicit TaskPool(TaskPoolOptions);
    ~TaskPool();
    TaskPool(const TaskPool&)            = delete;
    TaskPool& operator=(const TaskPool&) = delete;

    // Only Accepted consumes task. Queue capacity excludes active tasks.
    [[nodiscard]] EnqueueResult try_enqueue(Task& task);
    // Checks before admission and while waiting, outside the queue lock. A thrown check
    // leaves the task unsubmitted. Blocking admission must not depend on this pool's workers.
    void enqueue(Task task, WaitCheck check = {});
    // Low-latency SPMD team execution across up to `workers` threads (caller runs rank 0,
    // up to min(workers - 1, pool_threads) pool workers run ranks 1..team_size-1).
    void run_team(std::uint32_t workers, TeamFn fn, void* arg) noexcept;
    [[nodiscard]] Snapshot snapshot() const;
    // Owner-only, idempotent: close admission, drain accepted tasks, join. Not called by a task.
    // Callers must end their enqueue/snapshot/run_team calls before destroying the pool.
    void shutdown() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
