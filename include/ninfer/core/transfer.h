#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer {

class ExecutionView;

inline constexpr std::size_t kMaxInFlightTransferEvents = 64;

// Exact byte copies between equally sized spans. Host-to-host copies allow overlapping
// ranges via memmove. Device copies reject partial overlap.
void copy_bytes(MemorySpan destination, ConstMemorySpan source);
void copy_bytes(MemorySpan destination, ConstMemorySpan source, ExecutionView execution);

// Async device transfer: Host endpoints must be HostPinned; Device endpoints must belong
// to execution.device_id(). The caller keeps both spans alive until stream/event retirement.
void copy_bytes_async(MemorySpan destination, ConstMemorySpan source, ExecutionView execution);

// Startup/non-graph async byte fill for device memory (never call inside a switchable DecodeGraphSection).
void fill_bytes_async(MemorySpan destination, int byte_value, ExecutionView execution);

// Copies unchanged rows between disjoint spans. Pitches include row gaps; both spans cover
// every addressed row.
void copy_rows_async(MemorySpan destination, std::size_t destination_pitch, ConstMemorySpan source,
                     std::size_t source_pitch, std::size_t width, std::size_t rows,
                     ExecutionView execution);

// Copies pitched rows from a registered/pinned host view into device memory.
void copy_host_2d_async(MemorySpan destination, std::size_t destination_pitch,
                        MappedHostView source, std::size_t source_pitch, std::size_t width,
                        std::size_t rows, ExecutionView execution);

// Bounded async copy batch between Device and HostPinned spans. Adjacent source/destination
// runs are coalesced automatically. try_append returns false on capacity exhaustion or an
// ordering dependency (RAW/WAR/WAW overlap with an already queued entry); submit and clear
// before appending that copy.
class CopyBatch {
public:
    CopyBatch(std::int32_t device_id, std::size_t capacity);

    void clear() noexcept { count_ = 0; }

    [[nodiscard]] bool try_append(MemorySpan destination, ConstMemorySpan source);
    void submit(ExecutionView execution) const;

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return sources_.size(); }

private:
    std::int32_t device_id_ = -1;
    std::vector<ConstMemorySpan> source_spans_;
    std::vector<MemorySpan> destination_spans_;
    std::vector<const void*> sources_;
    std::vector<void*> destinations_;
    std::vector<std::size_t> sizes_;
    std::size_t count_ = 0;
};

// Preallocated descriptors for independent H2D copies from MappedHostView sources.
class HostCopyBatch {
public:
    HostCopyBatch(std::int32_t device_id, std::size_t capacity);

    void clear() noexcept { count_ = 0; }

    void append(MemorySpan destination, MappedHostView source);
    void submit(ExecutionView execution) const;

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return sources_.size(); }

private:
    std::int32_t device_id_ = -1;
    std::vector<const void*> sources_;
    std::vector<void*> destinations_;
    std::vector<std::size_t> sizes_;
    std::size_t count_ = 0;
};

} // namespace ninfer
