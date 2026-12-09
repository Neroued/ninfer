#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/file.h"
#include "ninfer/core/read_queue.h"
#include "ninfer/core/task_pool.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <latch>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <thread>

#include <unistd.h>

using namespace ninfer;
using namespace ninfer::io;

namespace {

class FixtureFile {
public:
    FixtureFile() : content(128 * 1024 + 13, '\0') {
        for (std::size_t i = 0; i < content.size(); ++i)
            content[i] = static_cast<char>('A' + (i + i / 4096) % 26);
        auto name    = (std::filesystem::temp_directory_path() / "ninfer-read-XXXXXX").string();
        const int fd = ::mkstemp(name.data());
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create read fixture");
        ::close(fd);
        path = std::move(name);
        try {
            std::ofstream output;
            output.exceptions(std::ios::badbit | std::ios::failbit);
            output.open(path, std::ios::binary);
            output.write(content.data(), static_cast<std::streamsize>(content.size()));
            output.close();
        } catch (...) {
            ::unlink(path.c_str());
            throw;
        }
    }

    ~FixtureFile() { ::unlink(path.c_str()); }

    std::string content;
    std::filesystem::path path;
};

void check_read_queue(ReadQueueBackend backend) {
    FixtureFile fixture;
    const ReadOnlyFile file(fixture.path, ReadMode::Direct);
    const auto view      = file.view();
    const auto window    = direct_read_window(view, file.bytes() - 7, 7);
    const auto alignment = std::max(view.memory_alignment, sizeof(void*));
    const auto size      = ((window.bytes + alignment - 1) / alignment) * alignment;
    const auto allocate  = [&] {
        return std::unique_ptr<void, decltype(&std::free)>(std::aligned_alloc(alignment, size),
                                                            &std::free);
    };
    const auto first = allocate();
    const auto last  = allocate();
    REQUIRE(first);
    REQUIRE(last);
    const std::array files{view};
    const std::array buffers{MemorySpan{static_cast<std::byte*>(first.get()), window.bytes},
                             MemorySpan{static_cast<std::byte*>(last.get()), window.bytes}};
    std::unique_ptr<DirectReadQueue> queue;
    try {
        queue = std::make_unique<DirectReadQueue>(files, buffers, 2, backend);
    } catch (const std::system_error& error) {
        if (backend != ReadQueueBackend::IoUring ||
            (error.code().value() != EPERM && error.code().value() != ENOSYS))
            throw;
        MESSAGE("io_uring unavailable (errno ", error.code().value(), ")");
        return;
    }

    const DirectRead first_read{0, 0, 0, static_cast<std::uint32_t>(view.offset_alignment), 0};
    const DirectRead last_read{0, 1, window.offset, static_cast<std::uint32_t>(window.bytes), 9};
    CHECK(queue->try_enqueue(first_read) == ReadAdmission::Accepted);
    CHECK_THROWS_AS((void)queue->try_enqueue(first_read), std::invalid_argument);
    CHECK(queue->try_enqueue(last_read) == ReadAdmission::Accepted);
    CHECK(queue->outstanding() == 2);
    CHECK(queue->try_enqueue(last_read) == ReadAdmission::Full);
    std::array<ReadCompletion, 1> result;
    CHECK(queue->poll(result) == 0);
    queue->submit();
    std::array<bool, 2> seen{};
    while (queue->outstanding()) {
        CHECK(queue->wait() == ReadWake::Completion);
        REQUIRE(queue->poll(result) == 1);
        const auto [tag, index, bytes, error] = result.front();
        REQUIRE(index < buffers.size());
        CHECK_FALSE(seen[index]);
        seen[index] = true;
        REQUIRE(error == 0);
        CHECK(tag == (index == 0 ? first_read.tag : last_read.tag));
        REQUIRE(bytes == (index == 0 ? first_read.bytes : window.required));
        const auto offset = index == 0 ? 0 : window.offset;
        CHECK(std::string_view(reinterpret_cast<const char*>(buffers[index].data), bytes) ==
              std::string_view(fixture.content).substr(offset, bytes));
    }
    CHECK(seen[0]);
    CHECK(seen[1]);

    {
        std::jthread wake_thread([&] { queue->wake(); });
        CHECK(queue->wait() == ReadWake::Signalled);
    }

    REQUIRE(queue->try_enqueue(last_read) == ReadAdmission::Accepted);
    queue->close();
    CHECK(queue->try_enqueue(first_read) == ReadAdmission::Closed);
    queue->drain();
    CHECK(queue->outstanding() == 0);
    CHECK(queue->poll(result) == 0);
    queue->close();
}

} // namespace

TEST_CASE("CPU topology discovers available CPUs and binds only the calling thread") {
    CpuTopology topology;
    const auto available = current_thread_affinity(topology);
    REQUIRE_FALSE(available.empty());
    const auto plan = plan_cpu_team(topology.info(), 1);
    REQUIRE(plan.worker_cpus.size() == 1);
    CHECK(std::ranges::find(available, plan.worker_cpus.front()) != available.end());

    CpuAffinity actual;
    std::exception_ptr error;
    {
        std::jthread worker([&] {
            try {
                bind_current_thread(topology, plan.worker_cpus);
                actual = current_thread_affinity(topology);
            } catch (...) { error = std::current_exception(); }
        });
    }
    if (error) std::rethrow_exception(error);
    CHECK(actual == plan.worker_cpus);
    CHECK(current_thread_affinity(topology) == available);
}

TEST_CASE("Task pool bounds admission and drains accepted tasks after a failed wait check") {
    std::size_t tasks_run = 0;
    std::latch started(1), release(1);
    TaskPool pool({1, 1, {}, {}});

    struct Unblock {
        std::latch& latch;

        ~Unblock() {
            if (!latch.try_wait()) latch.count_down();
        }
    } unblock{release};

    pool.enqueue([&] {
        started.count_down();
        release.wait();
        ++tasks_run;
    });
    started.wait();
    TaskPool::Task accepted = [&] { ++tasks_run; };
    REQUIRE(pool.try_enqueue(accepted) == EnqueueResult::Accepted);
    CHECK_FALSE(accepted);
    TaskPool::Task pending = [&] { ++tasks_run; };
    CHECK(pool.try_enqueue(pending) == EnqueueResult::Full);
    CHECK(pending);

    unsigned checks        = 0;
    const auto cancel_wait = [&] {
        CHECK(pool.snapshot().queued == 1);
        if (++checks == 2) throw std::runtime_error("stop waiting");
    };
    CHECK_THROWS_WITH_AS(pool.enqueue([&] { ++tasks_run; }, cancel_wait), "stop waiting", std::runtime_error);
    CHECK(checks == 2);

    release.count_down();
    pool.shutdown();
    CHECK(pool.try_enqueue(pending) == EnqueueResult::Closed);
    CHECK(tasks_run == 2);
    CHECK(pool.snapshot().active == 0);
}

TEST_CASE("Read-only file serves exact buffered ranges and encloses the direct EOF window") {
    FixtureFile fixture;
    const ReadOnlyFile buffered(fixture.path);
    CHECK(buffered.bytes() == fixture.content.size());
    std::array<std::byte, 25> data;
    buffered.read_exact(5, data);
    CHECK(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()) ==
          std::string_view(fixture.content).substr(5, data.size()));
    CHECK_THROWS_AS(buffered.read_exact(buffered.bytes() - 1, data), std::system_error);

    const ReadOnlyFile direct(fixture.path, ReadMode::Direct);
    const auto offset = direct.bytes() - data.size();
    const auto window = direct_read_window(direct.view(), offset, data.size());
    CHECK(window.offset % direct.view().offset_alignment == 0);
    CHECK(window.bytes % direct.view().offset_alignment == 0);
    CHECK(window.offset + window.prefix == offset);
    CHECK(window.offset + window.required == direct.bytes());
    CHECK(window.bytes >= window.required);
    CHECK_THROWS_AS((void)direct_read_window(direct.view(), offset + 1, data.size()),
                    std::invalid_argument);
}

TEST_CASE(
    "Direct reads exercise explicit pread, explicit io_uring and automatic backend selection") {
    SUBCASE("pread") { check_read_queue(ReadQueueBackend::Pread); }
    SUBCASE("io_uring") { check_read_queue(ReadQueueBackend::IoUring); }
    SUBCASE("auto") { check_read_queue(ReadQueueBackend::Auto); }
}

TEST_CASE("Memory subspans retain locality and reject out-of-bounds ranges") {
    std::array<std::byte, 8> storage{};
    const MemorySpan source{storage.data(), storage.size(), MemoryKind::HostPinned, 7};
    const ConstMemorySpan part = source.subspan(3, 5);
    CHECK(part.data == storage.data() + 3);
    CHECK(part.bytes == 5);
    CHECK(part.kind == source.kind);
    CHECK(part.device_id == source.device_id);
    CHECK(part.subspan(5, 0).empty());
    CHECK(MemorySpan{}.subspan(0, 0).empty());
    CHECK_THROWS_AS((void)part.subspan(6, 0), std::out_of_range);
    CHECK_THROWS_AS((void)source.subspan(1, std::numeric_limits<std::size_t>::max()),
                    std::out_of_range);
}


TEST_CASE("TaskPool::run_team handles rapid variable worker counts without double-exec or races") {
    TaskPoolOptions opts{};
    opts.threads        = 8;
    opts.queue_capacity = 16;
    TaskPool pool(opts);
    constexpr std::uint32_t kPattern[] = {2U, 8U, 3U, 9U, 1U, 5U, 8U, 2U, 7U, 4U, 9U, 2U};
    for (int iter = 0; iter < 200; ++iter) {
        const std::uint32_t req = kPattern[iter % (sizeof(kPattern) / sizeof(kPattern[0]))];
        struct State {
            std::atomic<std::uint32_t> mask{0U};
            std::atomic<std::uint32_t> calls{0U};
            std::uint32_t expected_size = 0U;
        } st;
        st.expected_size = req;
        pool.run_team(
            req,
            [](void* raw, std::uint32_t rank, std::uint32_t team_size) noexcept {
                auto& state = *static_cast<State*>(raw);
                if (team_size == state.expected_size && rank < 32U) {
                    state.mask.fetch_or(1U << rank, std::memory_order_relaxed);
                }
                state.calls.fetch_add(1U, std::memory_order_relaxed);
            },
            &st);
        CHECK(st.calls.load(std::memory_order_acquire) == req);
        CHECK(st.mask.load(std::memory_order_acquire) == ((1U << req) - 1U));
    }
    pool.shutdown();
}
