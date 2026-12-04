#pragma once

#include "models/qwen4/ple/input.h"
#include "models/qwen4/ple/disk/row_reader.h"
#include "core/cpu/system.h"

#include <optional>

namespace ninfer::models::qwen4::ple {

namespace host {
class Table;
}

struct PrepareOptions {
    std::uint32_t max_positions = 0; // Maximum T*B, not max(T)*max(B).
    std::uint32_t max_rows      = 0;
    std::uint32_t io_depth      = 128;
    std::size_t cache_bytes     = 64ULL * 1024 * 1024;
    CpuAffinity affinity;
};

enum class PrepareStatus { Preparing, HostReady, Cancelled, Failed };

// Borrows the producer's fixed arrays until release. Only the Program thread appends IDs.
struct InputPrefixes {
    std::span<const SequenceIdentity> identities;
    std::span<const std::uint32_t> offsets, lengths, valid;
    std::span<const std::int32_t> ids;

    [[nodiscard]] std::span<const std::int32_t> row(std::size_t index) const {
        return ids.subspan(offsets[index], lengths[index]);
    }
};

struct WindowSnapshot {
    PrepareStatus status;
    bool drained;
    std::exception_ptr error;
};

// Program-owned preparation service. Borrows the table and disjoint CPU outputs through
// destruction. Each slot holds max_positions * row.embedding_elements() BF16 words.
// Control calls come from one Program thread. IDs and identities are copied before returning.
// Disk uses an I/O worker. Host decodes inline or dispatches large batches to its CPU pool.
// The caller owns transfer/consumer ordering for borrowed outputs.
class PrepareService {
public:
    PrepareService(const disk::Table&, std::int32_t eos, PrepareOptions,
                   std::span<const MemorySpan> outputs);
    PrepareService(const host::Table&, std::int32_t eos, PrepareOptions,
                   std::span<const MemorySpan> outputs);
    ~PrepareService();
    PrepareService(const PrepareService&)            = delete;
    PrepareService& operator=(const PrepareService&) = delete;

    // Logical identities are rows.size(); physical_rows includes trailing inactive rows.
    // No free slot returns nullopt. Optional prefetch leaves
    // room for a required window; prioritize promotes it when it becomes the current input.
    [[nodiscard]] std::optional<Ticket> prepare(std::uint32_t tokens, std::uint32_t physical_rows,
                                                std::span<const InputRow> rows,
                                                bool required = true);
    // Finalize all supplied prefixes at admission, including trailing inactive physical rows.
    [[nodiscard]] std::optional<Ticket> prepare_complete(std::uint32_t tokens,
                                                         std::uint32_t physical_rows,
                                                         std::span<const InputRow> rows,
                                                         bool required);
    [[nodiscard]] InputPrefixes prefixes(Ticket) const;
    // Complete positive-length segments packed into one physical row. Already sealed.
    [[nodiscard]] std::optional<Ticket> prepare_ragged(std::uint32_t total_tokens,
                                                       std::span<const InputRow> rows,
                                                       bool required = true);
    void prioritize(Ticket);
    void append(Ticket, std::span<const Append>);
    // Final lengths do not exceed known prefixes. Sealing truncates candidates for this
    // input window; it does not commit model state. Inactive E columns become exact +0.
    void seal(Ticket, std::span<const std::uint32_t> valid_columns);
    void cancel(Ticket);
    [[nodiscard]] WindowSnapshot poll(Ticket, HostEmbedding* ready = nullptr) const;
    [[nodiscard]] HostEmbedding embedding(Ticket) const;
    // Requires a terminal, Host-drained window and no external users of its output.
    // Invalidates the handle immediately; worker reclamation makes its slot available again.
    // Preparing must first be cancelled, including when all currently known rows are ready.
    void release(Ticket);

    [[nodiscard]] disk::ReadStats stats() const;
    // Owned Host array capacities, excluding borrowed outputs and allocator/system overhead.
    [[nodiscard]] std::size_t memory_bytes() const noexcept;
    [[nodiscard]] static std::size_t memory_bytes(disk::TableGeometry, const PrepareOptions&,
                                                  std::uint32_t slots);

    [[nodiscard]] static std::size_t host_memory_bytes(const PrepareOptions&, std::uint32_t slots);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen4::ple
