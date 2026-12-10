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
    const auto rem       = curr_addr % alignment;
    const auto pad       = rem == 0 ? 0 : (alignment - rem);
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
    const auto meta = Tensor::metadata(dtype, shape);
    const auto span = alloc_bytes(meta.bytes(), alignment);
    return Tensor(span, dtype, shape);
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
    : plan_(std::move(plan)), device_backing_(device_backing), host_backing_(host_backing) {
    validate_memory_span(device_backing_);
    validate_memory_span(host_backing_);
    if (plan_.device_bytes > 0) {
        if (device_backing_.bytes < plan_.device_bytes || device_backing_.data == nullptr)
            throw std::invalid_argument("FixedAuxPool device backing is too small or null");
    }
    if (plan_.host_bytes > 0) {
        if (host_backing_.bytes < plan_.host_bytes || host_backing_.data == nullptr ||
            !is_host_accessible(host_backing_.kind))
            throw std::invalid_argument("FixedAuxPool host backing is invalid or too small");
    }
}

bool FixedAuxPool::has_device_page_table(std::uint32_t track_id) const noexcept {
    return track_id < plan_.device_page_tables.size() &&
           plan_.device_page_tables[track_id].bytes > 0;
}

MemorySpan FixedAuxPool::device_page_table_span(std::uint32_t track_id) const {
    if (!has_device_page_table(track_id))
        throw std::out_of_range("track has no device page table in FixedAuxPool");
    return plan_.device_page_tables[track_id].bind(device_backing_);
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
    return track_id < plan_.host_page_tables.size() && plan_.host_page_tables[track_id].bytes > 0;
}

std::span<std::uint64_t> FixedAuxPool::host_page_table(std::uint32_t track_id) const {
    if (!has_host_page_table(track_id))
        throw std::out_of_range("track has no host page table in FixedAuxPool");
    const auto span = plan_.host_page_tables[track_id].bind(host_backing_);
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

MemorySpan FixedAuxPool::row_aux_span(std::string_view name) const {
    for (const auto& slot : plan_.row_slots) {
        if (slot.name == name)
            return slot.region.bind(slot.host_resident ? host_backing_ : device_backing_);
    }
    throw std::out_of_range("unknown FixedAuxPool row slot: " + std::string(name));
}

MemorySpan FixedAuxPool::row_aux_slice(std::string_view name, context::TableRow row) const {
    if (row >= plan_.max_active_seqs)
        throw std::out_of_range("table_row exceeds FixedAuxPool max_active_seqs");
    for (const auto& slot : plan_.row_slots) {
        if (slot.name == name) {
            const auto full =
                slot.region.bind(slot.host_resident ? host_backing_ : device_backing_);
            return full.subspan(static_cast<std::size_t>(row) * slot.row_stride, slot.row_stride);
        }
    }
    throw std::out_of_range("unknown FixedAuxPool row slot: " + std::string(name));
}

MemorySpan FixedAuxPool::global_aux_span(std::string_view name) const {
    for (const auto& slot : plan_.global_slots) {
        if (slot.name == name)
            return slot.region.bind(slot.host_resident ? host_backing_ : device_backing_);
    }
    throw std::out_of_range("unknown FixedAuxPool global slot: " + std::string(name));
}

ThreeZoneMemoryBudget plan_three_zone_memory(const MemoryBudgetInputs& inputs) {
    std::size_t effective = inputs.total_usable_bytes;
    if (inputs.shared_physical_memory) {
        if (inputs.shared_os_cpu_reserve >= effective)
            throw std::runtime_error(
                "shared-memory OS/CPU reservation exceeds total usable physical memory");
        effective -= inputs.shared_os_cpu_reserve;
    }

    const std::size_t z2_workspace =
        align_up(inputs.zone2_workspace_bytes, 256, "zone2 workspace");
    const std::size_t z2_aux = align_up(inputs.zone2_fixed_aux_bytes, 256, "zone2 fixed aux");
    const std::size_t z2_vis =
        align_up(inputs.zone2_vision_output_bytes, 256, "zone2 vision output");
    const std::size_t z2_total =
        checked_add(checked_add(z2_workspace, z2_aux, "zone2 ws+aux"), z2_vis, "zone2 total");
    const std::size_t reserve_total =
        checked_add(inputs.safety_margin_bytes, inputs.graph_driver_reserve_bytes,
                    "safety+graph reserve");
    const std::size_t fixed_required =
        checked_add(checked_add(inputs.zone1_weight_bytes, z2_total, "zone1+zone2"),
                    reserve_total, "fixed memory budget");

    if (fixed_required > effective)
        throw std::runtime_error("Zone 1 weights + Zone 2 ExecutionArena + safety/graph reserve exceed "
                                 "effective usable GPU memory");

    const std::size_t raw_zone3 = effective - fixed_required;
    const std::size_t capped_zone3 =
        inputs.max_zone3_device_bytes > 0 ? std::min(raw_zone3, inputs.max_zone3_device_bytes)
                                          : raw_zone3;
    const std::size_t aligned_zone3 =
        (capped_zone3 / context::kChunkBytes) * context::kChunkBytes;

    ThreeZoneMemoryBudget out;
    out.effective_usable_bytes     = effective;
    out.zone1_weight_bytes         = inputs.zone1_weight_bytes;
    out.zone2_workspace_bytes      = z2_workspace;
    out.zone2_fixed_aux_bytes      = z2_aux;
    out.zone2_vision_output_bytes  = z2_vis;
    out.graph_driver_reserve_bytes = inputs.graph_driver_reserve_bytes;
    out.zone2_total_bytes          = z2_total;
    out.zone3_device_bytes         = aligned_zone3;
    out.unallocated_tail_bytes     = raw_zone3 - aligned_zone3;
    return out;
}

} // namespace ninfer
