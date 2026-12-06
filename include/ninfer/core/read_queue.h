#pragma once

#include "ninfer/core/file.h"
#include "ninfer/types.h"

#include <memory>

namespace ninfer::io {

struct DirectRead {
    std::uint32_t file_index;
    std::uint32_t buffer_index;
    std::uint64_t file_offset;
    std::uint32_t bytes;
    std::uint64_t tag;
};

struct ReadCompletion {
    std::uint64_t tag;
    std::uint32_t buffer_index;
    std::uint32_t bytes;
    int error; // Positive errno or zero. Successful reads may be short, including zero bytes.
};

enum class ReadAdmission { Accepted, Full, Closed };
enum class ReadWake { Completion, Signalled };
enum class ReadQueueBackend : std::uint8_t { Auto, IoUring, Pread };

// A single owner drives the queue. Only wake() can be called concurrently. Files and
// nonoverlapping host buffers are borrowed until destruction. Each admitted read reserves
// its buffer until poll() delivers the completion. Consume those bytes before reusing it.
class DirectReadQueue {
public:
    DirectReadQueue(std::span<const FileView> files, std::span<const MemorySpan> buffers,
                    std::uint32_t capacity, ReadQueueBackend backend = ReadQueueBackend::Auto);
    ~DirectReadQueue();
    DirectReadQueue(const DirectReadQueue&)            = delete;
    DirectReadQueue& operator=(const DirectReadQueue&) = delete;

    // Accepted stages a read for submit(). Invalid requests throw.
    [[nodiscard]] ReadAdmission try_enqueue(DirectRead request);
    void submit();
    [[nodiscard]] std::size_t poll(std::span<ReadCompletion> output);
    // Signalled can coincide with completions. Inspect both commands and reads after waking.
    [[nodiscard]] ReadWake wait();
    void wake();

    // Close submits accepted work and stops admission. Drain waits for writers and discards
    // their completions. Destruction closes and drains.
    void close();
    void drain();
    [[nodiscard]] std::size_t outstanding() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::io
