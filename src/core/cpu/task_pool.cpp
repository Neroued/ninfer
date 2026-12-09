#include "ninfer/core/task_pool.h"
#include "ninfer/core/log.h"
#include "workers.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ninfer {
namespace {

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#endif
}

constexpr std::uint32_t kTeamIdleSpin = 32768U;

} // namespace

struct TaskPool::Impl {
    explicit Impl(TaskPoolOptions options) : options(std::move(options)) {
        if (this->options.threads == 0 || this->options.queue_capacity == 0)
            throw std::invalid_argument("task pool requires nonzero threads and queue capacity");
        queue.resize(this->options.queue_capacity);
        team_slots = std::make_unique<WorkerTeamSlot[]>(this->options.threads);
        if (!this->options.worker_cpus.empty() &&
            this->options.worker_cpus.size() != this->options.threads) {
            throw std::invalid_argument("task pool worker_cpus size must match threads");
        }
        std::optional<CpuTopology> topology;
        if (!this->options.worker_cpus.empty()) {
            topology.emplace();
            validate_cpu_affinity(topology->info(), this->options.worker_cpus);
        } else if (!this->options.affinity.empty()) {
            topology.emplace();
            validate_cpu_affinity(topology->info(), this->options.affinity);
        }
        workers = cpu_detail::start_workers(
            this->options.threads,
            [&](std::uint32_t rank) {
                if (!topology) return;
                if (!this->options.worker_cpus.empty()) {
                    const std::uint32_t cpu = this->options.worker_cpus[rank];
                    bind_current_thread(*topology, std::span<const std::uint32_t>(&cpu, 1));
                } else {
                    bind_current_thread(*topology, this->options.affinity);
                }
            },
            [](void* self, std::uint32_t rank) noexcept {
                static_cast<Impl*>(self)->worker_loop(rank);
            },
            this);
    }

    ~Impl() { shutdown(); }

    void shutdown() noexcept {
        closed_flag.store(true, std::memory_order_release);
        {
            std::lock_guard lock(mutex);
            closed = true;
        }
        available.notify_all();
        space.notify_all();
        cpu_detail::join_workers(workers);
    }

    void push(Task& task) {
        queue[(head + queued) % queue.size()] = std::exchange(task, {});
        ++queued;
        queued_hint.store(queued, std::memory_order_release);
    }

    void run_team(std::uint32_t req_workers, TeamFn fn, void* arg) noexcept {
        if (!fn) { return; }
        const std::uint32_t max_team = options.threads + 1U;
        const std::uint32_t nworkers = std::min(std::max(req_workers, 1U), max_team);
        if (nworkers <= 1U || closed_flag.load(std::memory_order_acquire)) {
            fn(arg, 0U, 1U);
            return;
        }
        std::lock_guard team_lock(team_call_mu);
        if (closed_flag.load(std::memory_order_acquire)) {
            fn(arg, 0U, 1U);
            return;
        }
        const std::uint32_t pool_participants = nworkers - 1U;
        team_fn                               = fn;
        team_arg                              = arg;
        team_size                             = nworkers;
        team_done.store(0U, std::memory_order_relaxed);
        // Signal ONLY participating ranks [0, pool_participants). Non-participating workers never
        // observe this epoch or read team_fn/team_arg/team_size, eliminating cross-call races.
        for (std::uint32_t i = 0U; i < pool_participants; ++i) {
            team_slots[i].epoch.fetch_add(1U, std::memory_order_seq_cst);
        }
        if (sleeping.load(std::memory_order_seq_cst) > 0U) {
            {
                std::lock_guard lk(mutex);
            }
            available.notify_all();
        }
        fn(arg, 0U, nworkers);
        while (team_done.load(std::memory_order_acquire) < pool_participants) { cpu_pause(); }
    }

    void worker_loop(std::uint32_t rank) noexcept {
        std::uint64_t seen_epoch = 0U;
        auto& slot               = team_slots[rank];
        for (;;) {
            // 1. Check for pending SPMD team work without taking mutex.
            const std::uint64_t ep = slot.epoch.load(std::memory_order_acquire);
            if (ep != seen_epoch) {
                seen_epoch              = ep;
                const TeamFn fn         = team_fn;
                void* const arg         = team_arg;
                const std::uint32_t tsz = team_size;
                fn(arg, rank + 1U, tsz);
                team_done.fetch_add(1U, std::memory_order_release);
                // Brief spin-wait for back-to-back team bursts before parking on CV.
                for (std::uint32_t s = 0U; s < kTeamIdleSpin; ++s) {
                    if (slot.epoch.load(std::memory_order_acquire) != seen_epoch ||
                        queued_hint.load(std::memory_order_acquire) != 0U ||
                        closed_flag.load(std::memory_order_acquire)) {
                        break;
                    }
                    cpu_pause();
                }
                continue;
            }

            Task task;
            {
                std::unique_lock lock(mutex);
                if (queued == 0U && !closed &&
                    slot.epoch.load(std::memory_order_acquire) == seen_epoch) {
                    sleeping.fetch_add(1U, std::memory_order_seq_cst);
                    available.wait(lock, [&] {
                        return closed || queued != 0U ||
                               slot.epoch.load(std::memory_order_seq_cst) != seen_epoch;
                    });
                    sleeping.fetch_sub(1U, std::memory_order_seq_cst);
                }
                if (slot.epoch.load(std::memory_order_acquire) != seen_epoch) { continue; }
                if (queued == 0U) {
                    if (closed) { return; }
                    continue;
                }
                task = std::exchange(queue[head], {});
                head = (head + 1U) % queue.size();
                --queued;
                queued_hint.store(queued, std::memory_order_release);
                active.fetch_add(1U, std::memory_order_acq_rel);
            }
            space.notify_one();
            try {
                task();
            } catch (const std::exception& e) {
                log::error("task_pool", std::string("uncaught task exception: ") + e.what());
            } catch (...) {
                log::error("task_pool", "uncaught unknown task exception");
            }
            active.fetch_sub(1U, std::memory_order_acq_rel);
        }
    }

    TaskPoolOptions options;
    mutable std::mutex mutex;
    std::condition_variable available, space;
    std::vector<Task> queue;
    std::size_t head = 0, queued = 0;
    std::atomic<std::size_t> queued_hint{0};
    std::atomic<std::size_t> active{0};
    bool closed = false;
    std::atomic<bool> closed_flag{false};

    struct alignas(64) WorkerTeamSlot {
        std::atomic<std::uint64_t> epoch{0U};
    };

    std::mutex team_call_mu;
    std::unique_ptr<WorkerTeamSlot[]> team_slots;
    TeamFn team_fn          = nullptr;
    void* team_arg          = nullptr;
    std::uint32_t team_size = 0U;
    alignas(64) std::atomic<std::uint32_t> team_done{0};
    alignas(64) std::atomic<std::uint32_t> sleeping{0};

    std::vector<std::thread> workers;
};

TaskPool::TaskPool(TaskPoolOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}

TaskPool::~TaskPool() = default;

EnqueueResult TaskPool::try_enqueue(Task& task) {
    if (!task) throw std::invalid_argument("task must not be empty");
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->closed) return EnqueueResult::Closed;
        if (impl_->queued == impl_->queue.size()) return EnqueueResult::Full;
        impl_->push(task);
    }
    impl_->available.notify_one();
    return EnqueueResult::Accepted;
}

void TaskPool::enqueue(Task task, WaitCheck check) {
    if (!task) throw std::invalid_argument("task must not be empty");
    for (;;) {
        if (check) check();
        std::unique_lock lock(impl_->mutex);
        if (impl_->closed) throw std::runtime_error("task pool is closed");
        if (impl_->queued != impl_->queue.size()) {
            impl_->push(task);
            lock.unlock();
            impl_->available.notify_one();
            return;
        }
        const auto ready = [&] { return impl_->closed || impl_->queued < impl_->queue.size(); };
        if (check)
            impl_->space.wait_for(lock, std::chrono::milliseconds(10), ready);
        else
            impl_->space.wait(lock, ready);
    }
}

void TaskPool::run_team(std::uint32_t workers, TeamFn fn, void* arg) noexcept {
    impl_->run_team(workers, fn, arg);
}

TaskPool::Snapshot TaskPool::snapshot() const {
    std::lock_guard lock(impl_->mutex);
    return {impl_->options.threads, impl_->queued, impl_->active.load(std::memory_order_acquire)};
}

void TaskPool::shutdown() noexcept { impl_->shutdown(); }

} // namespace ninfer
