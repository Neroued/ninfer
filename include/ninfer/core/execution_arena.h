#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/types.h"
#include "ninfer/core/layout.h"
#include "ninfer/core/tensor.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer {

// Zero-allocation dry-run counterpart to WorkspaceArena.
// Callers run identical nested Scope allocation sequences against SizingArena at startup
// to size Zone 2 workspace memory deterministically with zero runtime heap or GPU allocs.
class SizingArena {
public:
    class Scope {
    public:
        ~Scope() noexcept;
        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&&) = delete;

    private:
        friend class SizingArena;
        explicit Scope(SizingArena& arena) noexcept;
        SizingArena* arena_       = nullptr;
        std::size_t saved_cursor_ = 0;
    };

    [[nodiscard]] Tensor alloc_tensor(DType dtype, std::initializer_list<std::int32_t> shape,
                                      std::size_t alignment = 256);
    [[nodiscard]] MemorySpan alloc_bytes(std::size_t bytes, std::size_t alignment = 256);
    [[nodiscard]] Scope scope() noexcept;
    [[nodiscard]] std::size_t used_bytes() const noexcept { return cursor_; }
    [[nodiscard]] std::size_t peak_bytes(std::size_t alignment = 256) const;

private:
    std::size_t cursor_ = 0;
    std::size_t peak_   = 0;
};

// Runtime non-owning bump allocator bound to a backing MemorySpan (Zone 2 WorkspaceArena).
// Zero locks, zero dynamic allocation; supports nested RAII Scope rewind and disjoint
// sub-arena carving for concurrent CUDA Graph capture buckets.
class WorkspaceArena {
public:
    class Scope {
    public:
        ~Scope() noexcept;
        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&&) = delete;

    private:
        friend class WorkspaceArena;
        explicit Scope(WorkspaceArena& arena) noexcept;
        WorkspaceArena* arena_    = nullptr;
        std::size_t saved_cursor_ = 0;
    };

    WorkspaceArena() noexcept = default;
    explicit WorkspaceArena(MemorySpan backing);

    [[nodiscard]] MemorySpan alloc_bytes(std::size_t bytes, std::size_t alignment = 256);
    [[nodiscard]] Tensor alloc_tensor(DType dtype, std::initializer_list<std::int32_t> shape,
                                      std::size_t alignment = 256);
    // Carve an isolated child WorkspaceArena from this arena (e.g. per-bucket graph workspace).
    [[nodiscard]] WorkspaceArena sub_arena(std::size_t bytes, std::size_t alignment = 256);

    [[nodiscard]] Scope scope() noexcept;
    void reset() noexcept { cursor_ = 0; }

    [[nodiscard]] MemorySpan backing() const noexcept { return backing_; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return backing_.bytes; }
    [[nodiscard]] std::size_t used_bytes() const noexcept { return cursor_; }
    [[nodiscard]] std::size_t remaining_bytes() const noexcept { return backing_.bytes - cursor_; }
    [[nodiscard]] std::size_t peak_bytes() const noexcept { return peak_; }

private:
    MemorySpan backing_{};
    std::size_t cursor_ = 0;
    std::size_t peak_   = 0;
};

// Per-row fixed auxiliary buffer specification (bound statically to TableRow in Zone 2 FixedAuxPool).
struct RowAuxSlotSpec {
    std::string name;
    std::size_t bytes_per_row = 0;
    std::size_t alignment     = 256;
    bool host_resident        = false; // false -> Device FixedAuxPool, true -> Host FixedAuxPool
};

// Global fixed auxiliary buffer specification in Zone 2 FixedAuxPool.
struct GlobalAuxSlotSpec {
    std::string name;
    std::size_t bytes     = 0;
    std::size_t alignment = 256;
    bool host_resident    = false;
};

struct FixedAuxPoolSpec {
    context::CompiledContextSchema schema;
    std::uint32_t max_active_seqs   = 0;
    std::uint32_t max_logical_pages = 0;
    std::uint32_t cp_size           = 1;
    std::vector<RowAuxSlotSpec> row_slots;
    std::vector<GlobalAuxSlotSpec> global_slots;
};

struct PlannedRowAuxSlot {
    std::string name;
    LayoutRegion region;
    std::size_t row_stride = 0;
    std::size_t alignment  = 256;
    bool host_resident     = false;
};

struct PlannedGlobalAuxSlot {
    std::string name;
    LayoutRegion region;
    bool host_resident = false;
};

struct FixedAuxPoolPlan {
    std::uint32_t max_active_seqs   = 0;
    std::uint32_t max_logical_pages = 0;
    std::uint32_t cp_size           = 1;
    std::size_t device_bytes        = 0;
    std::vector<std::uint32_t> track_swa_blocks;
    std::size_t host_bytes          = 0;
    // Indexed by track_id. Empty region (bytes==0) when track resides on the opposite tier.
    std::vector<LayoutRegion> device_page_tables;
    std::vector<LayoutRegion> host_page_tables;
    std::vector<PlannedRowAuxSlot> row_slots;
    std::vector<PlannedGlobalAuxSlot> global_slots;
};

[[nodiscard]] FixedAuxPoolPlan plan_fixed_aux_pool(const FixedAuxPoolSpec& spec);

// Bound Zone 2 FixedAuxPool holding deterministic DevicePageTable, HostPageTable,
// and named per-row / global fixed auxiliary slots (DFlash2/DSpark/Lookahead/Sampling).
class FixedAuxPool {
public:
    FixedAuxPool() = default;
    FixedAuxPool(FixedAuxPoolPlan plan, MemorySpan device_backing, MemorySpan host_backing = {});

    [[nodiscard]] const FixedAuxPoolPlan& plan() const noexcept { return plan_; }
    [[nodiscard]] std::uint32_t max_active_seqs() const noexcept { return plan_.max_active_seqs; }
    [[nodiscard]] std::uint32_t max_logical_pages() const noexcept {
        return plan_.max_logical_pages;
    }

    // Device page table for a DeviceResident track: PageOffset256[max_active_seqs * max_logical_pages].
    [[nodiscard]] bool has_device_page_table(std::uint32_t track_id) const noexcept;
    [[nodiscard]] MemorySpan device_page_table_span(std::uint32_t track_id) const;
    [[nodiscard]] MemorySpan device_page_table_row(std::uint32_t track_id,
                                                   context::TableRow row) const;

    // Host page table for a HostDirect track: uint64_t[max_active_seqs * max_logical_pages].
    [[nodiscard]] bool has_host_page_table(std::uint32_t track_id) const noexcept;
    [[nodiscard]] std::span<std::uint64_t> host_page_table(std::uint32_t track_id) const;
    [[nodiscard]] std::span<std::uint64_t> host_page_table_row(std::uint32_t track_id,
                                                               context::TableRow row) const;

    // Named fixed auxiliary slots.
    [[nodiscard]] MemorySpan row_aux_span(std::string_view name) const;
    [[nodiscard]] MemorySpan row_aux_slice(std::string_view name, context::TableRow row) const;
    [[nodiscard]] MemorySpan global_aux_span(std::string_view name) const;

private:
    struct SlotNameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view name) const noexcept {
            return std::hash<std::string_view>{}(name);
        }
    };
    struct RowSlot {
        MemorySpan span;
        std::size_t stride;
    };
    [[nodiscard]] const RowSlot& row_slot(std::string_view name) const;

    FixedAuxPoolPlan plan_;
    std::vector<MemorySpan> device_tables_;
    std::vector<MemorySpan> host_tables_;
    std::unordered_map<std::string, RowSlot, SlotNameHash, std::equal_to<>> row_slots_;
    std::unordered_map<std::string, MemorySpan, SlotNameHash, std::equal_to<>> global_slots_;
};

} // namespace ninfer
