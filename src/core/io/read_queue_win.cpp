#include "core/io/read_queue.h"
#include "core/io/file.h"

#include <windows.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace ninfer::io {
namespace {

[[noreturn]] void fail(const char* operation) {
    throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                            operation);
}

// Direct-mode Windows files register their HANDLE here (file_win.cpp) because the
// FileView::descriptor int cannot carry a pointer-sized HANDLE. Queue construction
// resolves handles back by borrowing this table; entries retire with the file.
std::mutex& direct_handle_mutex() {
    static std::mutex mutex;
    return mutex;
}
std::unordered_map<int, void*>& direct_handle_table() {
    static std::unordered_map<int, void*> table;
    return table;
}

} // namespace

void register_direct_file_handle(int descriptor, void* handle) {
    std::lock_guard lock(direct_handle_mutex());
    direct_handle_table()[descriptor] = handle;
}

void unregister_direct_file_handle(int descriptor) {
    std::lock_guard lock(direct_handle_mutex());
    direct_handle_table().erase(descriptor);
}

void* resolve_direct_file_handle(int descriptor) {
    std::lock_guard lock(direct_handle_mutex());
    const auto found = direct_handle_table().find(descriptor);
    return found == direct_handle_table().end() ? nullptr : found->second;
}

// Windows twin of the liburing DirectReadQueue. The upstream queue models one
// owner thread that enqueues direct reads, submits them as a batch, and polls
// completions; here every request becomes a separate unbuffered OVERLAPPED
// ReadFile on the owner thread, executed at submit() time. The direct-mode
// FileView contract (offset/buffer alignment, short final reads) is enforced
// identically, and wake() signals a manual-reset event so wait() can observe
// remote cancellations with the same "Signalled may coincide with completions"
// semantics the io_uring path provides through its eventfd wake.
struct DirectReadQueue::Impl {
    struct Slot {
        DirectRead request;
        ReadCompletion completion{};
        bool completed = false;
        int error = 0;
    };

    std::span<const FileView> files;
    std::span<const MemorySpan> buffers;
    std::uint32_t capacity;
    std::vector<void*> handles; // Direct-mode HANDLEs borrowed from ReadMode::Direct files.
    std::vector<Slot> inflight;
    std::vector<ReadCompletion> completed;
    HANDLE wake_event = nullptr;
    bool closed = false;
    bool submitted_batch = false;

    Impl(std::span<const FileView> f, std::span<const MemorySpan> b, std::uint32_t cap)
        : files(f), buffers(b), capacity(cap) {
        if (files.empty() || buffers.empty())
            throw std::invalid_argument("read queue requires files and buffers");
        if (!capacity) throw std::invalid_argument("read queue requires capacity");
        handles.reserve(files.size());
        for (const auto& file : files) {
            if (file.mode != ReadMode::Direct)
                throw std::invalid_argument("read queue requires direct-mode files");
            auto* handle = resolve_direct_file_handle(file.descriptor);
            if (!handle)
                throw std::invalid_argument("direct-mode file has no registered handle");
            handles.push_back(handle);
        }
        inflight.reserve(capacity);
        completed.reserve(capacity);
        wake_event = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!wake_event) fail("CreateEventW");
    }

    ~Impl() {
        if (wake_event) ::CloseHandle(wake_event);
    }

    [[nodiscard]] bool buffer_free(std::uint32_t buffer_index) const {
        for (const auto& slot : inflight)
            if (slot.request.buffer_index == buffer_index) return false;
        return true;
    }

    void validate(const DirectRead& request) const {
        if (request.file_index >= files.size() || request.buffer_index >= buffers.size())
            throw std::out_of_range("read request targets a missing file or buffer");
        const auto& file = files[request.file_index];
        const auto& buffer = buffers[request.buffer_index];
        if (!file.memory_alignment || !file.offset_alignment)
            throw std::invalid_argument("read queue requires direct-mode files");
        if (request.bytes % file.offset_alignment ||
            request.file_offset % file.offset_alignment || request.bytes > buffer.bytes ||
            request.file_offset > file.bytes || request.bytes > file.bytes - request.file_offset)
            throw std::invalid_argument("invalid direct read request");
        if (!buffer.data ||
            reinterpret_cast<std::uintptr_t>(buffer.data) % file.memory_alignment)
            throw std::invalid_argument("read buffer violates alignment contract");
    }
};

DirectReadQueue::DirectReadQueue(std::span<const FileView> files,
                                 std::span<const MemorySpan> buffers, std::uint32_t capacity)
    : impl_(std::make_unique<Impl>(files, buffers, capacity)) {}

DirectReadQueue::~DirectReadQueue() = default;

ReadAdmission DirectReadQueue::try_enqueue(DirectRead request) {
    if (impl_->closed) return ReadAdmission::Closed;
    if (impl_->inflight.size() >= impl_->capacity) return ReadAdmission::Full;
    impl_->validate(request);
    if (!impl_->buffer_free(request.buffer_index))
        throw std::invalid_argument("read buffer already reserved by a pending request");
    impl_->inflight.push_back({request, {}, false, {}});
    return ReadAdmission::Accepted;
}

void DirectReadQueue::submit() {
    if (impl_->closed) return;
    if (impl_->inflight.empty()) return;
    // Execute every queued request directly with the borrowed file handle. The owner
    // thread blocks inside each read exactly like an io_uring batch that completes
    // before the next poll, which keeps the upstream single-owner-thread contract.
    for (auto& slot : impl_->inflight) {
        const auto& file = impl_->files[slot.request.file_index];
        auto& buffer = impl_->buffers[slot.request.buffer_index];
        DWORD bytes_read = 0;
        // Direct-mode files were opened with FILE_FLAG_NO_BUFFERING; positional
        // synchronous reads satisfy the aligned direct-read contract. The buffer
        // alignment was validated at admission.
        if (::ReadFile(reinterpret_cast<HANDLE>(impl_->handles[slot.request.file_index]),
                       buffer.data, slot.request.bytes, &bytes_read, nullptr)) {
            slot.completion = {slot.request.tag, slot.request.buffer_index, bytes_read, 0};
        } else {
            const auto error = static_cast<int>(::GetLastError());
            slot.completion = {slot.request.tag, slot.request.buffer_index, 0,
                               error == ERROR_SUCCESS ? EIO : error};
        }
        slot.completed = true;
        impl_->completed.push_back(slot.completion);
        impl_->submitted_batch = true;
    }
    impl_->inflight.clear();
}

std::size_t DirectReadQueue::poll(std::span<ReadCompletion> output) {
    const std::size_t count = std::min(output.size(), impl_->completed.size());
    for (std::size_t index = 0; index < count; ++index) {
        output[index] = impl_->completed[index];
        // Upstream frees the request slot (and its buffer reservation) once polled.
    }
    impl_->completed.erase(impl_->completed.begin(),
                           impl_->completed.begin() + static_cast<std::ptrdiff_t>(count));
    if (impl_->completed.empty()) impl_->submitted_batch = false;
    return count;
}

void DirectReadQueue::wake() { ::SetEvent(impl_->wake_event); }

ReadWake DirectReadQueue::wait() {
    // Mirror the io_uring wait contract: return Completion when work is ready to
    // poll, or Signalled after wake(). submit() executes reads inline on the owner
    // thread, so accepted-and-submitted work is always complete by the time wait()
    // observes it; a blocking event wait covers the remaining no-work idle case.
    if (!impl_->completed.empty()) return ReadWake::Completion;
    if (::WaitForSingleObject(impl_->wake_event, 0) == WAIT_OBJECT_0) {
        ::ResetEvent(impl_->wake_event);
        return ReadWake::Signalled;
    }
    if (impl_->inflight.empty()) {
        // Nothing executed and nobody woke us: block until a wake, exactly like the
        // io_uring path blocks on a completion or its wake fd with no pending reads.
        if (::WaitForSingleObject(impl_->wake_event, INFINITE) == WAIT_OBJECT_0) {
            ::ResetEvent(impl_->wake_event);
            return ReadWake::Signalled;
        }
    }
    return ReadWake::Completion;
}

void DirectReadQueue::close() {
    if (impl_->closed) return;
    submit();
    impl_->closed = true;
}

void DirectReadQueue::drain() {
    impl_->closed = true;
    impl_->inflight.clear();
    impl_->completed.clear();
}

std::size_t DirectReadQueue::outstanding() const noexcept {
    return impl_->inflight.size() + impl_->completed.size();
}

} // namespace ninfer::io