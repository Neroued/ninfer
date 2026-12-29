#include "ninfer/core/read_queue.h"

#if NINFER_HAS_LIBURING
#    include <liburing.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

namespace ninfer::io {
namespace {

void check(int result, const char* operation) {
    if (result < 0) throw std::system_error(-result, std::generic_category(), operation);
}

class Notification {
public:
    Notification() : fd_(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
        if (fd_ < 0) check(-errno, "create read queue notification");
    }

    ~Notification() { ::close(fd_); }

    Notification(const Notification&)            = delete;
    Notification& operator=(const Notification&) = delete;

    [[nodiscard]] int fd() const noexcept { return fd_; }

    void signal() {
        int result;
        do { result = ::eventfd_write(fd_, 1); } while (result < 0 && errno == EINTR);
        // A saturated counter is already readable.
        if (result < 0 && errno != EAGAIN) check(-errno, "signal read queue notification");
    }

    void consume() {
        eventfd_t value;
        int result;
        do { result = ::eventfd_read(fd_, &value); } while (result < 0 && errno == EINTR);
        if (result < 0 && errno != EAGAIN) check(-errno, "consume read queue notification");
    }

private:
    int fd_;
};

// Admission caps the total number of reads across staging, execution and completion.
template <class T>
class BoundedFifo {
public:
    explicit BoundedFifo(std::size_t capacity) : entries_(capacity) {}

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    void push(T item) noexcept {
        entries_[(head_ + size_) % entries_.size()] = item;
        ++size_;
    }

    T pop() noexcept {
        const auto item = entries_[head_];
        head_           = (head_ + 1) % entries_.size();
        --size_;
        return item;
    }

private:
    std::vector<T> entries_;
    std::size_t head_ = 0, size_ = 0;
};

class PreadReads {
    struct Work {
        DirectRead read;
        int fd;
        std::byte* data;
    };

    struct Completion {
        std::uint32_t index;
        int result;
    };

public:
    explicit PreadReads(std::uint32_t capacity) : work_(capacity), completions_(capacity) {
        staged_.reserve(capacity);
        const std::uint32_t n_workers = std::clamp<std::uint32_t>(capacity / 2U, 2U, 4U);
        workers_.reserve(n_workers);
        for (std::uint32_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this] { run(); });
        }
    }

    ~PreadReads() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        available_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void stage(DirectRead read, FileView file, MemorySpan buffer) {
        staged_.push_back({read, file.descriptor, buffer.data});
    }

    void submit() {
        if (staged_.empty()) return;
        {
            std::lock_guard lock(mutex_);
            for (auto read : staged_) work_.push(read);
        }
        staged_.clear();
        available_.notify_all();
    }

    template <class Complete>
    void poll(std::size_t limit, Complete complete) {
        if (limit == 0) return;
        std::lock_guard lock(mutex_);
        const bool was_ready = !completions_.empty();
        while (limit && !completions_.empty()) {
            const auto item = completions_.pop();
            complete(item.index, item.result);
            --limit;
        }
        if (was_ready && completions_.empty()) ready_.consume();
    }

    [[nodiscard]] int fd() const noexcept { return ready_.fd(); }

private:
    void run() noexcept {
        for (;;) {
            Work work;
            {
                std::unique_lock lock(mutex_);
                available_.wait(lock, [&] { return stop_ || !work_.empty(); });
                if (work_.empty()) return;
                work = work_.pop();
            }

            ssize_t read;
            do {
                read = ::pread(work.fd, work.data, work.read.bytes,
                               static_cast<off_t>(work.read.file_offset));
            } while (read < 0 && errno == EINTR);
            const auto result = read < 0 ? -errno : static_cast<int>(read);

            {
                std::lock_guard lock(mutex_);
                const bool notify = completions_.empty();
                completions_.push({work.read.buffer_index, result});
                if (notify) ready_.signal();
            }
        }
    }

    Notification ready_;
    std::mutex mutex_;
    std::condition_variable available_;
    bool stop_ = false;
    std::vector<Work> staged_;
    BoundedFifo<Work> work_;
    BoundedFifo<Completion> completions_;
    std::vector<std::thread> workers_;
};

#if NINFER_HAS_LIBURING
class UringReads {
public:
    ~UringReads() {
        if (initialized_) io_uring_queue_exit(&ring_);
    }

    bool open(std::span<const FileView> files, std::span<const MemorySpan> buffers,
              std::uint32_t capacity, ReadQueueBackend backend) {
        io_uring_params params{};
#ifdef IORING_SETUP_COOP_TASKRUN
        params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
        int result = io_uring_queue_init_params(capacity, &ring_, &params);
        if (result == -EINVAL && params.flags != 0U) {
            params = {};
            result = io_uring_queue_init_params(capacity, &ring_, &params);
        }
        if (backend == ReadQueueBackend::Auto && (result == -EPERM || result == -ENOSYS))
            return false;
        check(result, "initialize io_uring direct read queue");
        initialized_ = true;

        if (files.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            buffers.size() > std::numeric_limits<unsigned short>::max())
            throw std::invalid_argument("too many files or buffers for io_uring");
        std::vector<int> descriptors;
        descriptors.reserve(files.size());
        for (const auto file : files) descriptors.push_back(file.descriptor);
        std::vector<iovec> vectors;
        vectors.reserve(buffers.size());
        for (const auto buffer : buffers) vectors.push_back({buffer.data, buffer.bytes});
        check(io_uring_register_files(&ring_, descriptors.data(), descriptors.size()),
              "register read files");
        const int reg_buf_rc =
            io_uring_register_buffers(&ring_, vectors.data(), vectors.size());
        if (reg_buf_rc == 0) {
            registered_buffers_ = true;
        } else if (reg_buf_rc == -ENOMEM || reg_buf_rc == -EPERM) {
            registered_buffers_ = false;
        } else {
            check(reg_buf_rc, "register read buffers");
        }
        return true;
    }

    bool stage(DirectRead read, MemorySpan buffer) noexcept {
        auto* sqe = io_uring_get_sqe(&ring_);
        if (!sqe) return false;
        if (registered_buffers_) {
            io_uring_prep_read_fixed(sqe, static_cast<int>(read.file_index), buffer.data,
                                     read.bytes, read.file_offset,
                                     static_cast<int>(read.buffer_index));
        } else {
            io_uring_prep_read(sqe, static_cast<int>(read.file_index), buffer.data, read.bytes,
                               read.file_offset);
        }
        sqe->flags |= IOSQE_FIXED_FILE;
        sqe->user_data = read.buffer_index;
        return true;
    }

    void submit() {
        while (io_uring_sq_ready(&ring_)) {
            const auto result = io_uring_submit(&ring_);
            if (result == -EINTR) continue;
            check(result, "submit direct reads");
            if (result == 0 && io_uring_sq_ready(&ring_))
                throw std::runtime_error("direct read submission made no progress");
        }
    }

    template <class Complete>
    void poll(std::size_t limit, Complete complete) {
        std::array<io_uring_cqe*, 128> batch{};
        while (limit > 0) {
            const unsigned want = static_cast<unsigned>(std::min<std::size_t>(limit, batch.size()));
            const unsigned got  = io_uring_peek_batch_cqe(&ring_, batch.data(), want);
            if (got == 0) return;
            for (unsigned i = 0; i < got; ++i) {
                complete(batch[i]->user_data, batch[i]->res);
            }
            io_uring_cq_advance(&ring_, got);
            limit -= got;
            if (got < want) return;
        }
    }

    [[nodiscard]] int fd() const noexcept { return ring_.ring_fd; }

private:
    io_uring ring_{};
    bool initialized_        = false;
    bool registered_buffers_ = false;
};
#endif

constexpr std::size_t kMaxSingleReadBytes = 0x7ffff000ULL;

void validate_queue_file_read(FileView file, std::uint64_t offset, std::span<std::byte> dst) {
    if (file.descriptor < 0 || dst.size() > kMaxSingleReadBytes) {
        throw std::invalid_argument("invalid read queue file or >2GiB read size");
    }
    if (file.mode == ReadMode::Direct) {
        validate_direct_read(file, offset, dst);
    } else if (!dst.empty() && !dst.data()) {
        throw std::invalid_argument("buffered read buffer pointer is null");
    }
}

void validate_storage(std::span<const FileView> files, std::span<const MemorySpan> buffers) {
    auto alignment  = files.front();
    bool any_direct = false;
    for (const auto file : files) {
        validate_queue_file_read(file, 0, {});
        if (file.mode == ReadMode::Direct) {
            any_direct                 = true;
            alignment.mode             = ReadMode::Direct;
            alignment.memory_alignment = std::max(alignment.memory_alignment, file.memory_alignment);
            alignment.offset_alignment = std::max(alignment.offset_alignment, file.offset_alignment);
        }
    }
    auto sorted = std::vector<MemorySpan>(buffers.begin(), buffers.end());
    for (const auto buffer : sorted) {
        if ((buffer.kind != MemoryKind::Cpu && buffer.kind != MemoryKind::HostPinned) ||
            !buffer.data || buffer.empty() || buffer.bytes > kMaxSingleReadBytes)
            throw std::invalid_argument("read queue requires nonempty host buffers <= 2 GiB");
        if (any_direct) validate_direct_read(alignment, 0, {buffer.data, buffer.bytes});
    }
    auto address = [](MemorySpan buffer) { return reinterpret_cast<std::uintptr_t>(buffer.data); };
    std::ranges::sort(sorted, {}, address);
    for (std::size_t i = 1; i < sorted.size(); ++i)
        if (address(sorted[i]) - address(sorted[i - 1]) < sorted[i - 1].bytes)
            throw std::invalid_argument("read queue buffers overlap");
}

} // namespace

struct DirectReadQueue::Impl {
    Notification wake;
#if NINFER_HAS_LIBURING
    UringReads uring;
#endif
    std::unique_ptr<PreadReads> pread;
    bool closed            = false;
    std::uint32_t capacity = 0;
    std::size_t pending    = 0;
    std::vector<FileView> files;
    std::vector<MemorySpan> buffers;
    std::vector<std::optional<std::uint64_t>> tags;
};

DirectReadQueue::DirectReadQueue(std::span<const FileView> files,
                                 std::span<const MemorySpan> buffers, std::uint32_t capacity,
                                 ReadQueueBackend backend)
    : impl_(std::make_unique<Impl>()) {
    if (!capacity || capacity > buffers.size() || files.empty() ||
        files.size() > std::numeric_limits<std::uint32_t>::max() ||
        buffers.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("invalid direct read queue capacity");
    validate_storage(files, buffers);
    auto& p    = *impl_;
    p.capacity = capacity;
    p.files.assign(files.begin(), files.end());
    p.buffers.assign(buffers.begin(), buffers.end());
    p.tags.resize(buffers.size());
    switch (backend) {
    case ReadQueueBackend::Auto:
    case ReadQueueBackend::IoUring:
#if NINFER_HAS_LIBURING
        if (p.uring.open(files, buffers, capacity, backend)) return;
#else
        if (backend == ReadQueueBackend::IoUring) check(-ENOSYS, "io_uring support is unavailable");
#endif
        [[fallthrough]];
    case ReadQueueBackend::Pread:
        p.pread = std::make_unique<PreadReads>(capacity);
        return;
    }
    throw std::invalid_argument("invalid direct read queue backend");
}

DirectReadQueue::~DirectReadQueue() {
    try {
        close();
        drain();
    } catch (...) {
        // Borrowed storage must stay alive until its writers are known to be finished.
        std::terminate();
    }
}

ReadAdmission DirectReadQueue::try_enqueue(DirectRead request) {
    auto& p = *impl_;
    if (p.closed) return ReadAdmission::Closed;
    if (p.pending == p.capacity) return ReadAdmission::Full;
    if (request.file_index >= p.files.size() || request.buffer_index >= p.buffers.size() ||
        !request.bytes)
        throw std::invalid_argument("invalid direct read request");
    auto& tag         = p.tags[request.buffer_index];
    const auto buffer = p.buffers[request.buffer_index];
    if (tag || request.bytes > buffer.bytes)
        throw std::invalid_argument("direct read buffer is busy or too small");
    const auto file = p.files[request.file_index];
    validate_queue_file_read(file, request.file_offset, {buffer.data, request.bytes});
#if NINFER_HAS_LIBURING
    if (!p.pread) {
        if (!p.uring.stage(request, buffer)) return ReadAdmission::Full;
    } else
#endif
    {
        p.pread->stage(request, file, buffer);
    }
    tag = request.tag;
    ++p.pending;
    return ReadAdmission::Accepted;
}

void DirectReadQueue::submit() {
    auto& p = *impl_;
#if NINFER_HAS_LIBURING
    if (!p.pread) {
        p.uring.submit();
        return;
    }
#endif
    p.pread->submit();
}

std::size_t DirectReadQueue::poll(std::span<ReadCompletion> output) {
    auto& p           = *impl_;
    std::size_t count = 0;
    auto complete     = [&](std::uint64_t index, int result) {
        if (index >= p.tags.size() || !p.tags[index])
            throw std::logic_error("unmatched direct read completion");
        auto& tag       = p.tags[index];
        output[count++] = {*tag, static_cast<std::uint32_t>(index),
                           result >= 0 ? static_cast<std::uint32_t>(result) : 0,
                           result < 0 ? -result : 0};
        tag.reset();
        --p.pending;
    };
#if NINFER_HAS_LIBURING
    if (!p.pread) {
        p.uring.poll(output.size(), complete);
        return count;
    }
#endif
    p.pread->poll(output.size(), complete);
    return count;
}

ReadWake DirectReadQueue::wait() {
    auto& p = *impl_;
    const auto completion_fd =
#if NINFER_HAS_LIBURING
        p.pread ? p.pread->fd() : p.uring.fd();
#else
        p.pread->fd();
#endif
    std::array<pollfd, 2> descriptors{{{completion_fd, POLLIN, 0}, {p.wake.fd(), POLLIN, 0}}};
    int result;
    do {
        result = ::poll(descriptors.data(), descriptors.size(), -1);
    } while (result < 0 && errno == EINTR);
    if (result < 0) check(-errno, "wait for direct reads");
    for (const auto& descriptor : descriptors)
        if (descriptor.revents & (POLLERR | POLLHUP | POLLNVAL))
            throw std::runtime_error("direct read wait descriptor failed");
    if (descriptors[1].revents & POLLIN) {
        p.wake.consume();
        return ReadWake::Signalled;
    }
    return ReadWake::Completion;
}

void DirectReadQueue::wake() { impl_->wake.signal(); }

void DirectReadQueue::close() {
    impl_->closed = true;
    submit();
}

void DirectReadQueue::drain() {
    submit();
    std::array<ReadCompletion, 128> completions;
    while (impl_->pending)
        if (!poll(completions)) (void)wait();
}

std::size_t DirectReadQueue::outstanding() const noexcept { return impl_->pending; }

} // namespace ninfer::io
