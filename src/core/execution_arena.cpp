#include "ninfer/core/execution_arena.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer {
namespace {

bool is_pow2(std::size_t value) noexcept { return value != 0 && (value & (value - 1)) == 0; }

std::size_t checked_add(std::size_t a, std::size_t b, std::string_view label) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error(std::string(label) + " size overflow");
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error(std::string(label) + " size overflow");
    return a * b;
}

std::size_t align_up(std::size_t value, std::size_t alignment, std::string_view label) {
    if (!is_pow2(alignment))
        throw std::invalid_argument(std::string(label) + " alignment must be a power of two");
    const std::size_t mask = alignment - 1;
    return checked_add(value, mask, label) & ~mask;
}

} // namespace

SizingArena::Scope::Scope(SizingArena& arena) noexcept
    : arena_(&arena), saved_cursor_(arena.cursor_) {}

SizingArena::Scope::~Scope() noexcept {
    if (arena_ != nullptr) arena_->cursor_ = saved_cursor_;
}

SizingArena::Scope::Scope(Scope&& other) noexcept
    : arena_(other.arena_), saved_cursor_(other.saved_cursor_) {
    other.arena_ = nullptr;
}

Tensor SizingArena::alloc_tensor(DType dtype, std::initializer_list<std::int32_t> shape,
                                 std::size_t alignment) {
    const auto tensor = Tensor::metadata(dtype, shape);
    const auto offset = align_up(cursor_, alignment, "sizing arena");
    cursor_           = checked_add(offset, tensor.bytes(), "sizing arena");
    if (cursor_ > peak_) peak_ = cursor_;
    return tensor;
}

MemorySpan SizingArena::alloc_bytes(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) return {};
    const auto offset = align_up(cursor_, alignment, "sizing arena");
    cursor_           = checked_add(offset, bytes, "sizing arena");
    if (cursor_ > peak_) peak_ = cursor_;
    return MemorySpan{nullptr, bytes, MemoryKind::Cpu, -1};
}

SizingArena::Scope SizingArena::scope() noexcept { return Scope(*this); }

std::size_t SizingArena::peak_bytes(std::size_t alignment) const {
    return align_up(peak_, alignment, "sizing arena");
}

WorkspaceArena::Scope::Scope(WorkspaceArena& arena) noexcept
    : arena_(&arena), saved_cursor_(arena.cursor_) {}

WorkspaceArena::Scope::~Scope() noexcept {
    if (arena_ != nullptr) arena_->cursor_ = saved_cursor_;
}

WorkspaceArena::Scope::Scope(Scope&& other) noexcept
    : arena_(other.arena_), saved_cursor_(other.saved_cursor_) {
    other.arena_ = nullptr;
}

WorkspaceArena::WorkspaceArena(MemorySpan backing) : backing_(backing) {
    validate_memory_span(backing);
}

MemorySpan WorkspaceArena::alloc_bytes(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) return {nullptr, 0, backing_.kind, backing_.device_id};
    if (!is_pow2(alignment))
        throw std::invalid_argument("workspace arena alignment must be a power of two");
    if (backing_.data == nullptr)
        throw std::invalid_argument("workspace arena has no backing memory");

    const auto base_addr = reinterpret_cast<std::uintptr_t>(backing_.data);
    const auto curr_addr = base_addr + cursor_;
    const auto pad       = -curr_addr & (alignment - 1);
    const auto offset    = checked_add(cursor_, pad, "workspace arena");
    const auto next      = checked_add(offset, bytes, "workspace arena");
    if (next > backing_.bytes)
        throw std::out_of_range("workspace arena exhausted capacity");
    cursor_ = next;
    if (cursor_ > peak_) peak_ = cursor_;
    return backing_.subspan(offset, bytes);
}

Tensor WorkspaceArena::alloc_tensor(DType dtype, std::initializer_list<std::int32_t> shape,
                                    std::size_t alignment) {
    auto tensor        = Tensor::metadata(dtype, shape);
    const auto span    = alloc_bytes(tensor.bytes(), alignment);
    tensor.data        = span.data;
    tensor.memory_kind = span.kind;
    tensor.device_id   = span.device_id;
    return tensor;
}

WorkspaceArena WorkspaceArena::sub_arena(std::size_t bytes, std::size_t alignment) {
    return WorkspaceArena(alloc_bytes(bytes, alignment));
}

WorkspaceArena::Scope WorkspaceArena::scope() noexcept { return Scope(*this); }

FixedAuxPoolPlan plan_fixed_aux_pool(const FixedAuxPoolSpec& spec) {
    if (spec.max_active_seqs == 0)
        throw std::invalid_argument("FixedAuxPool requires max_active_seqs > 0");
    if (!spec.schema.paged_tracks.empty() && spec.max_logical_pages == 0)
        throw std::invalid_argument("FixedAuxPool requires max_logical_pages > 0 for paged tracks");

    FixedAuxPoolPlan plan;
    plan.max_active_seqs   = spec.max_active_seqs;
    plan.max_logical_pages = spec.max_logical_pages;
    plan.cp_size           = std::max(1U, spec.cp_size);

    LayoutBuilder dev_builder;
    LayoutBuilder host_builder;
    bool has_dev  = false;
    bool has_host = false;

    const std::size_t num_tracks = spec.schema.paged_tracks.size();
    plan.device_page_tables.resize(num_tracks);
    plan.host_page_tables.resize(num_tracks);
    plan.track_swa_blocks.resize(num_tracks, 0U);

    const std::size_t entries_per_table =
        checked_mul(spec.max_active_seqs, spec.max_logical_pages, "page table entries");
    for (std::size_t i = 0; i < num_tracks; ++i) {
        const auto& track = spec.schema.paged_tracks[i];
        plan.track_swa_blocks[i] = track.spec.sliding_window_blocks;
        if (track.spec.residency == context::TrackResidency::DeviceResident) {
            const std::size_t bytes =
                checked_mul(entries_per_table, sizeof(context::PageOffset256), "device page table");
            plan.device_page_tables[i] = dev_builder.add(bytes, 256, "device_page_table");
            has_dev                    = true;
        } else {
            const std::size_t bytes =
                checked_mul(entries_per_table, sizeof(std::uint64_t), "host page table");
            plan.host_page_tables[i] = host_builder.add(bytes, 64, "host_page_table");
            has_host                 = true;
        }
    }

    auto check_unique_name = [](const auto& vec, std::string_view name, const char* kind) {
        if (name.empty()) throw std::invalid_argument(std::string(kind) + " name must not be empty");
        for (const auto& entry : vec) {
            if (entry.name == name)
                throw std::invalid_argument(std::string("duplicate ") + kind + " slot: " +
                                            std::string(name));
        }
    };

    plan.row_slots.reserve(spec.row_slots.size());
    for (const auto& slot : spec.row_slots) {
        check_unique_name(plan.row_slots, slot.name, "row aux");
        if (slot.bytes_per_row == 0)
            throw std::invalid_argument("row aux slot bytes_per_row must be > 0: " + slot.name);
        const std::size_t stride = align_up(slot.bytes_per_row, slot.alignment, slot.name);
        const std::size_t total  = checked_mul(stride, spec.max_active_seqs, slot.name);
        LayoutRegion reg         = slot.host_resident
                                       ? host_builder.add(total, slot.alignment, slot.name)
                                       : dev_builder.add(total, slot.alignment, slot.name);
        if (slot.host_resident)
            has_host = true;
        else
            has_dev = true;
        plan.row_slots.push_back({slot.name, reg, stride, slot.alignment, slot.host_resident});
    }

    plan.global_slots.reserve(spec.global_slots.size());
    for (const auto& slot : spec.global_slots) {
        check_unique_name(plan.global_slots, slot.name, "global aux");
        if (slot.bytes == 0)
            throw std::invalid_argument("global aux slot bytes must be > 0: " + slot.name);
        LayoutRegion reg = slot.host_resident
                               ? host_builder.add(slot.bytes, slot.alignment, slot.name)
                               : dev_builder.add(slot.bytes, slot.alignment, slot.name);
        if (slot.host_resident)
            has_host = true;
        else
            has_dev = true;
        plan.global_slots.push_back({slot.name, reg, slot.host_resident});
    }

    plan.device_bytes = has_dev ? dev_builder.finish(256, "fixed aux device pool") : 0;
    plan.host_bytes   = has_host ? host_builder.finish(64, "fixed aux host pool") : 0;
    return plan;
}

FixedAuxPool::FixedAuxPool(FixedAuxPoolPlan plan, MemorySpan device_backing,
                           MemorySpan host_backing)
    : plan_(std::move(plan)) {
    validate_memory_span(device_backing);
    validate_memory_span(host_backing);
    if (plan_.device_bytes > 0) {
        if (device_backing.bytes < plan_.device_bytes || device_backing.data == nullptr)
            throw std::invalid_argument("FixedAuxPool device backing is too small or null");
    }
    if (plan_.host_bytes > 0) {
        if (host_backing.bytes < plan_.host_bytes || host_backing.data == nullptr ||
            !is_host_accessible(host_backing.kind))
            throw std::invalid_argument("FixedAuxPool host backing is invalid or too small");
    }
    const auto bind_tables = [](const auto& regions, MemorySpan backing, auto& tables) {
        tables.resize(regions.size());
        for (std::size_t i = 0; i < regions.size(); ++i) {
            if (regions[i].bytes) tables[i] = regions[i].bind(backing);
        }
    };
    bind_tables(plan_.device_page_tables, device_backing, device_tables_);
    bind_tables(plan_.host_page_tables, host_backing, host_tables_);
    row_slots_.reserve(plan_.row_slots.size());
    for (const auto& slot : plan_.row_slots) {
        const auto span = slot.region.bind(slot.host_resident ? host_backing : device_backing);
        row_slots_.emplace(slot.name, RowSlot{span, slot.row_stride});
    }
    global_slots_.reserve(plan_.global_slots.size());
    for (const auto& slot : plan_.global_slots) {
        global_slots_.emplace(slot.name,
                              slot.region.bind(slot.host_resident ? host_backing : device_backing));
    }
}

bool FixedAuxPool::has_device_page_table(std::uint32_t track_id) const noexcept {
    return track_id < device_tables_.size() && device_tables_[track_id].bytes > 0;
}

MemorySpan FixedAuxPool::device_page_table_span(std::uint32_t track_id) const {
    if (!has_device_page_table(track_id))
        throw std::out_of_range("track has no device page table in FixedAuxPool");
    return device_tables_[track_id];
}

MemorySpan FixedAuxPool::device_page_table_row(std::uint32_t track_id,
                                               context::TableRow row) const {
    if (row >= plan_.max_active_seqs)
        throw std::out_of_range("table_row exceeds FixedAuxPool max_active_seqs");
    const auto full      = device_page_table_span(track_id);
    const auto row_bytes = static_cast<std::size_t>(plan_.max_logical_pages) *
                           sizeof(context::PageOffset256);
    return full.subspan(static_cast<std::size_t>(row) * row_bytes, row_bytes);
}

bool FixedAuxPool::has_host_page_table(std::uint32_t track_id) const noexcept {
    return track_id < host_tables_.size() && host_tables_[track_id].bytes > 0;
}

std::span<std::uint64_t> FixedAuxPool::host_page_table(std::uint32_t track_id) const {
    if (!has_host_page_table(track_id))
        throw std::out_of_range("track has no host page table in FixedAuxPool");
    const auto span = host_tables_[track_id];
    return {reinterpret_cast<std::uint64_t*>(span.data), span.bytes / sizeof(std::uint64_t)};
}

std::span<std::uint64_t> FixedAuxPool::host_page_table_row(std::uint32_t track_id,
                                                           context::TableRow row) const {
    if (row >= plan_.max_active_seqs)
        throw std::out_of_range("table_row exceeds FixedAuxPool max_active_seqs");
    const auto full = host_page_table(track_id);
    const auto step = static_cast<std::size_t>(plan_.max_logical_pages);
    return full.subspan(static_cast<std::size_t>(row) * step, step);
}

const FixedAuxPool::RowSlot& FixedAuxPool::row_slot(std::string_view name) const {
    const auto it = row_slots_.find(name);
    if (it == row_slots_.end())
        throw std::out_of_range("unknown FixedAuxPool row slot: " + std::string(name));
    return it->second;
}

MemorySpan FixedAuxPool::row_aux_span(std::string_view name) const { return row_slot(name).span; }

MemorySpan FixedAuxPool::row_aux_slice(std::string_view name, context::TableRow row) const {
    if (row >= plan_.max_active_seqs)
        throw std::out_of_range("table_row exceeds FixedAuxPool max_active_seqs");
    const auto& slot = row_slot(name);
    return slot.span.subspan(static_cast<std::size_t>(row) * slot.stride, slot.stride);
}

MemorySpan FixedAuxPool::global_aux_span(std::string_view name) const {
    const auto it = global_slots_.find(name);
    if (it == global_slots_.end())
        throw std::out_of_range("unknown FixedAuxPool global slot: " + std::string(name));
    return it->second;
}

} // namespace ninfer
