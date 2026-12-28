#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/csf_selection.h"
#include "ninfer/artifact/framing.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

namespace ninfer::artifact {

struct MaterializedArtifact::DeviceState {
#if NINFER_HAS_GPU
    HostRegistration host_registration;
    DeviceBuffer device_storage;
#endif
};

namespace {

constexpr std::size_t kReadBlockBytes   = 64ULL * 1024 * 1024;
constexpr std::size_t kMaximumSlotCount = 4;

void populate_host_pages(MemorySpan storage) {
    if (storage.bytes < kReadBlockBytes) { return; }
    const CpuTopology topology;
    const auto worker_order = cpu_worker_order(topology.info());
    const auto workers      = static_cast<std::uint32_t>(std::min<std::size_t>(16, worker_order.size()));
    if (workers <= 1) {
        const auto count = (storage.bytes + kPayloadAlignment - 1) / kPayloadAlignment;
        for (std::size_t page = 0; page < count; ++page) {
            storage.data[page * kPayloadAlignment] = std::byte{};
        }
        return;
    }
    const auto plan  = plan_cpu_team(topology.info(), workers);
    const auto count = (storage.bytes + kPayloadAlignment - 1) / kPayloadAlignment;
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (std::uint32_t rank = 0; rank < workers; ++rank) {
        threads.emplace_back([&, rank]() {
            try {
                bind_current_thread(topology, std::span(&plan.worker_cpus[rank], 1));
            } catch (...) {}
            const auto width = count / workers;
            const auto tail  = count % workers;
            const auto begin = rank * width + std::min<std::size_t>(rank, tail);
            const auto end   = begin + width + (rank < tail ? 1u : 0u);
            for (auto page = begin; page < end; ++page) {
                storage.data[page * kPayloadAlignment] = std::byte{};
            }
        });
    }
    for (auto& t : threads) {
        if (t.joinable()) { t.join(); }
    }
}

class Slot {
public:
    static std::size_t allocation_bytes(std::size_t bytes, std::size_t alignment, bool use_gpu) {
        return use_gpu ? checked_add(bytes, alignment - 1, "aligned weight staging") : bytes;
    }

    Slot(std::size_t bytes, std::size_t alignment, bool use_gpu,
         [[maybe_unused]] const ExecutionView* execution)
        : bytes_(bytes) {
#if NINFER_HAS_GPU
        if (use_gpu) {
            pinned_            = PinnedHostBuffer(allocation_bytes(bytes, alignment, true));
            const auto address = reinterpret_cast<std::uintptr_t>(pinned_.data());
            const auto padding = (alignment - address % alignment) % alignment;
            data_              = pinned_.data() + padding;
            pinned_backing_    = true;
            try {
                event_ = CompletionEvent(execution->device_id(), /*enable_timing=*/false);
            } catch (const std::exception& e) {
                throw ArtifactError(std::string("create weight staging event: ") + e.what());
            }
            return;
        }
#else
        (void)use_gpu;
#endif
        host_ = HostBuffer(bytes, alignment);
        data_ = host_.data();
    }

    ~Slot() {
#if NINFER_HAS_GPU
        if (pending_ && event_) {
            try {
                event_.synchronize();
            } catch (...) {}
        }
#endif
    }

    void wait() {
#if NINFER_HAS_GPU
        if (pending_ && event_) {
            try {
                event_.synchronize();
            } catch (const std::exception& e) {
                throw ArtifactError(std::string("wait for weight staging transfer: ") + e.what());
            }
            pending_ = false;
        }
#endif
    }

    void record([[maybe_unused]] const ExecutionView& execution) {
#if NINFER_HAS_GPU
        try {
            event_.record(execution);
        } catch (const std::exception& e) {
            throw ArtifactError(std::string("record weight staging completion: ") + e.what());
        }
        pending_ = true;
#endif
    }

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] MemoryKind memory_kind() const noexcept {
        return pinned_backing_ ? MemoryKind::HostPinned : MemoryKind::Cpu;
    }

private:
    HostBuffer host_;
#if NINFER_HAS_GPU
    PinnedHostBuffer pinned_;
    CompletionEvent event_;
    bool pending_ = false;
#endif
    std::byte* data_     = nullptr;
    std::size_t bytes_   = 0;
    bool pinned_backing_ = false;
};

#if NINFER_HAS_GPU
struct TransferCompletion {
    ExecutionView execution{};
    bool pending = false;

    ~TransferCompletion() {
        if (pending && execution.valid()) {
            try {
                synchronize_execution(execution);
            } catch (...) {}
        }
    }

    void finish() {
        if (!pending || !execution.valid()) { return; }
        try {
            synchronize_execution(execution);
        } catch (const std::exception& e) {
            throw ArtifactError(std::string("complete weight upload: ") + e.what());
        }
        pending = false;
    }
};
#endif

struct CopyRange {
    std::size_t file                  = 0;
    std::uint64_t begin               = 0;
    std::uint64_t end                 = 0;
    std::byte* host                   = nullptr;
    std::byte* device                 = nullptr;
    std::uint64_t object_offset       = 0;
    std::uint64_t matrix_scale_offset = 0;
    std::span<std::byte> matrix_scales;
    std::uint64_t pattern_offset     = 0;
    std::uint64_t row_bytes          = 0;
    std::uint64_t rows               = 1;
    std::uint64_t source_stride      = 0;
    std::uint64_t destination_stride = 0;
};

struct ReadSpan {
    std::size_t file = 0;
    io::DirectReadWindow window{};
    std::byte* host_destination = nullptr;

    std::size_t block_bytes(io::FileView source) const {
        const auto alignment = host_destination
                                   ? std::max(source.offset_alignment, source.memory_alignment)
                                   : source.offset_alignment;
        return std::min(window.bytes, static_cast<std::size_t>(align_up(kReadBlockBytes, alignment,
                                                                        "weight read block")));
    }
};

std::vector<ReadSpan> plan_reads(std::span<const CopyRange> ranges,
                                 std::span<const io::FileView> files) {
    std::vector<ReadSpan> spans;
    bool overlaps          = false;
    std::uint64_t furthest = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        if (!i || ranges[i - 1].file != range.file) { furthest = 0; }
        overlaps |= range.begin < furthest;
        furthest = std::max(furthest, range.end);
        const auto window =
            io::read_window(files[range.file], range.begin, range.end - range.begin);
        if (spans.empty() || spans.back().file != range.file ||
            window.offset > spans.back().window.offset + spans.back().window.bytes) {
            spans.push_back({range.file, window, nullptr});
        } else {
            auto& previous   = spans.back().window;
            const auto begin = previous.offset + previous.prefix;
            const auto end   = std::max(previous.offset + previous.required, range.end);
            previous         = io::read_window(files[range.file], begin, end - begin);
        }
    }
    if (overlaps) { return spans; }
    std::vector<ReadSpan> reads;
    std::size_t next_range = 0;
    for (const auto& span : spans) {
        const auto file         = files[span.file];
        const auto required_end = span.window.offset + span.window.required;
        auto cursor             = span.window.offset;
        while (next_range < ranges.size() && ranges[next_range].file == span.file &&
               ranges[next_range].begin < required_end) {
            const auto& range = ranges[next_range++];
            if (!range.host || range.device || range.rows != 1) { continue; }
            auto begin     = align_up(range.begin, file.offset_alignment, "Host read range");
            const auto end = range.end / file.offset_alignment * file.offset_alignment;
            if (begin >= end) { continue; }
            auto* destination  = range.host + range.pattern_offset + begin - range.begin;
            const auto address = reinterpret_cast<std::uintptr_t>(destination);
            const auto padding =
                (file.memory_alignment - address % file.memory_alignment) % file.memory_alignment;
            if (padding % file.offset_alignment || padding >= end - begin) { continue; }
            begin += padding;
            destination += padding;
            if (cursor < begin) {
                reads.push_back({span.file, io::read_window(file, cursor, begin - cursor), nullptr});
            }
            reads.push_back(
                {span.file, io::read_window(file, begin, end - begin), destination});
            cursor = end;
        }
        if (cursor < required_end) {
            reads.push_back(
                {span.file, io::read_window(file, cursor, required_end - cursor), nullptr});
        }
    }
    return reads;
}

void validate_matrix_scales(std::span<float> values, const std::string& name) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto* word = reinterpret_cast<const std::byte*>(values.data() + i);
        values[i]        = std::bit_cast<float>(read_u32_le(word));
        if (!std::isfinite(values[i]) || values[i] <= 0.0f) {
            throw ArtifactError(name + ": invalid weight matrix scale");
        }
    }
}

#if NINFER_HAS_GPU
// Upload and prepare only the primary matrices. In the same allocation, expand each
// plane from the back so that no write can destroy a later plane's source. Usually
// only the small scale plane moves. Each individual DMA has disjoint ranges.
void expand_bank(MemorySpan storage, const WeightParent& primary, const WeightGeometry& full,
                 const PreparedWeightMeta& prepared, ConstMemorySpan ones, ExecutionView exec) {
    const auto& g     = primary.geometry;
    const auto count  = g.shape.front();
    const auto extra  = full.shape.front() - count;
    const auto expand = [&](std::size_t src, std::size_t dst, std::size_t stride) {
        if (!stride) return;
        if (dst < src) throw ArtifactError("expert plane moved backwards during expansion");
        const auto bytes = count * stride;
        if (dst != src) {
            for (auto end = bytes; end != 0;) {
                const auto n = std::min(end, dst - src);
                end -= n;
                copy_bytes_async(storage.subspan(dst + end, n), storage.subspan(src + end, n),
                                 exec);
            }
        }
        fill_bytes_async(storage.subspan(dst + bytes, extra * stride), 0, exec);
    };
    if (g.matrix_scale_count) {
        expand(g.matrix_scale_offset, full.matrix_scale_offset, sizeof(float));
        const auto n = extra * sizeof(float);
        copy_bytes_async(storage.subspan(full.matrix_scale_offset + count * sizeof(float), n),
                         ones.subspan(0, n), exec);
    }
    if (prepared.storage_tag) {
        const auto& old = primary.prepared;
        if (old.storage_tag != prepared.storage_tag || old.code_stride != prepared.code_stride ||
            old.scale_stride != prepared.scale_stride || !prepared.code_stride ||
            (prepared.scale_bytes && !prepared.scale_stride)) {
            throw ArtifactError("prepared expert bank has no constant per-matrix stride");
        }
        expand(old.scale_offset, prepared.scale_offset, prepared.scale_stride);
        expand(old.code_offset, prepared.code_offset, prepared.code_stride);
    } else {
        expand(g.scale_offset, full.scale_offset, g.scale_bytes / count);
        expand(g.high_offset, full.high_offset, g.high_bytes / count);
        expand(0, 0, g.code_bytes / count);
    }
}
#endif

} // namespace

io::ReadMode resolve_weight_read_mode(std::uint64_t file_bytes,
                                      std::optional<io::ReadMode> override_mode,
                                      bool shared_physical_memory) {
    if (override_mode) { return *override_mode; }
    const auto* value           = std::getenv("NINFER_WEIGHT_IO");
    const std::string_view mode = value ? value : "auto";
    if (mode == "buffered") { return io::ReadMode::Buffered; }
    if (mode == "direct") { return io::ReadMode::Direct; }
    if (mode != "auto") {
        throw ArtifactError("NINFER_WEIGHT_IO must be auto, buffered, or direct");
    }
    if (shared_physical_memory) { return io::ReadMode::Direct; }
    return io::page_cache_can_fit(file_bytes) ? io::ReadMode::Buffered : io::ReadMode::Direct;
}

MaterializedArtifact::MaterializedArtifact()
    : device_state_(std::make_unique<DeviceState>()) {}

MaterializedArtifact::~MaterializedArtifact() {
    // Destroy host registration before host_storage_ is freed.
    device_state_.reset();
}

MaterializedArtifact::MaterializedArtifact(MaterializedArtifact&&) noexcept = default;

MaterializedArtifact& MaterializedArtifact::operator=(MaterializedArtifact&& other) noexcept {
    if (this != &other) {
        device_state_.reset();
        resources_.clear();
        tensors_.clear();
        host_storage_   = std::move(other.host_storage_);
        device_state_   = std::move(other.device_state_);
        resources_      = std::move(other.resources_);
        tensors_        = std::move(other.tensors_);
        object_storage_ = std::move(other.object_storage_);
        stats_          = other.stats_;
    }
    return *this;
}

MappedHostView MaterializedArtifact::host_transfer_view(StorageId id) const {
#if NINFER_HAS_GPU
    const auto& p         = parent(id, MemoryKind::Cpu, -1);
    const auto registered = device_state_ ? device_state_->host_registration.view() : MappedHostView{};
    if (!registered.host.bytes) { return {}; }
    const auto offset = static_cast<std::size_t>(p.data - registered.host.data);
    if (offset >= registered.host.bytes) { return {}; }
    return registered.subspan(offset, static_cast<std::size_t>(p.geometry.bytes));
#else
    (void)id;
    return {};
#endif
}

MappedHostView MaterializedArtifact::host_transfer_view(ObjectHandle handle) const {
    if (handle.index >= object_storage_.size() || !object_storage_[handle.index]) {
        throw ArtifactError("object has no Host weight backing");
    }
    return host_transfer_view(*object_storage_[handle.index]);
}

MemorySpan MaterializedArtifact::mutable_device_span(StorageId id) {
    auto& tensor = tensors_.at(id.index);
    if (!tensor.device) throw ArtifactError("tensor has no device storage");
    return tensor.device_bytes;
}

MemorySpan MaterializedArtifact::mutable_device_matrix_scales_span(StorageId id) {
    const auto bytes = mutable_device_span(id);
    const auto& g    = tensors_[id.index].device->geometry;
    return bytes.subspan(g.matrix_scale_offset, g.matrix_scale_count * sizeof(float));
}

const WeightParent& MaterializedArtifact::device_parent(ObjectHandle handle) const {
    if (!has_device(handle)) { throw ArtifactError("object has no device weight backing"); }
    return *tensors_[object_storage_[handle.index]->index].device;
}

const WeightParent& MaterializedArtifact::parent(StorageId id, MemoryKind memory_kind,
                                                 std::int32_t device_id) const {
    const auto& tensor = tensors_.at(id.index);
    const auto& value  = (memory_kind == MemoryKind::Cpu) ? tensor.host : tensor.device;
    if (!value || value->memory_kind != memory_kind || value->device_id != device_id) {
        throw ArtifactError("tensor has no backing on requested memory location");
    }
    return *value;
}

const WeightParent& MaterializedArtifact::host_parent(ObjectHandle handle) const {
    if (handle.index >= object_storage_.size() || !object_storage_[handle.index]) {
        throw ArtifactError("object has no Host weight backing");
    }
    return parent(*object_storage_[handle.index], MemoryKind::Cpu, -1);
}

std::span<const std::byte> MaterializedArtifact::host_bytes(ObjectHandle handle) const {
    if (handle.index >= resources_.size()) { throw ArtifactError("object has no Host backing"); }
    const auto& bytes = resources_[handle.index];
    if (object_storage_[handle.index]) {
        const auto& tensor = tensors_[object_storage_[handle.index]->index];
        if (tensor.host) {
            return {tensor.host->data, static_cast<std::size_t>(tensor.host->geometry.bytes)};
        }
    }
    if (!bytes.empty()) { return bytes; }
    throw ArtifactError("object has no retained Host bytes");
}

bool MaterializedArtifact::has_device(ObjectHandle handle) const noexcept {
    return handle.index < object_storage_.size() && object_storage_[handle.index] &&
           tensors_[object_storage_[handle.index]->index].device.has_value();
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 const ExecutionView* execution,
                                 const MaterializeOptions& options) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    const bool use_gpu = !plan.device_objects.empty();
#if !NINFER_HAS_GPU
    if (use_gpu || plan.registered_host_bytes != 0) {
        throw ArtifactError("GPU weight materialization is unavailable in cpu-only builds");
    }
#else
    if (plan.registered_host_bytes != 0 && execution == nullptr) {
        throw ArtifactError("registered Host weights require an ExecutionView");
    }
    if (use_gpu && (execution == nullptr || execution->device_id() != plan.device_id)) {
        throw ArtifactError("device materialization requires its GPU ExecutionView");
    }
    std::optional<DeviceScope> device_scope;
    if (use_gpu) { device_scope.emplace(plan.device_id); }
#endif

    std::uint64_t total = 0;
    for (const auto* placements :
         {&plan.device_objects, &plan.ordinary_host_objects, &plan.registered_host_objects}) {
        for (const auto& placement : *placements) {
            const auto& tensor = plan.tensors.at(placement.storage.index);
            for (const auto& copy : tensor.copies) {
                total = checked_add(total, checked_mul(copy.bytes, copy.count, "copy payload"),
                                    "materialized payload bytes");
            }
            if (!tensor.csf_slices.empty()) {
                total = checked_add(total, csf_repack_bytes(tensor.geometry), "CSF payload bytes");
            }
        }
    }

    MaterializedArtifact out;
    out.resources_.resize(plan.object_count);
    out.tensors_.resize(plan.tensors.size());
    out.object_storage_   = plan.objects;
    out.stats_.file_bytes = reader.file_bytes();
    out.stats_.read_bytes = checked_add(plan.resources.read_bytes, plan.preparation_read_bytes,
                                        "prepared payload reads");
    out.stats_.owned_value_bytes     = plan.resources.owned_value_bytes;
    out.stats_.device_capacity_bytes = plan.device_capacity_bytes;
    out.stats_.host_capacity_bytes   = plan.host_capacity_bytes;
    out.stats_.device_object_count   = plan.device_objects.size();
    out.stats_.host_object_count     = plan.ordinary_host_objects.size() +
                                   plan.registered_host_objects.size() +
                                   plan.resources.objects.size();

    out.host_storage_ = HostBuffer(plan.host_capacity_bytes, plan.host_alignment);
#if NINFER_HAS_GPU
    if (use_gpu) {
        out.device_state_->device_storage = DeviceBuffer(plan.device_id, plan.device_capacity_bytes);
    }
#endif
    populate_host_pages(out.host_storage_.span());
#if NINFER_HAS_GPU
    if (plan.registered_host_bytes != 0) {
        const auto reg_start = std::chrono::steady_clock::now();
        out.device_state_->host_registration = HostRegistration(
            out.host_storage_.span().subspan(0, plan.registered_host_bytes), execution->device_id());
        out.stats_.registered_host_bytes = plan.registered_host_bytes;
        out.stats_.host_registration_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_start).count();
    }
#endif

    for (auto& resource : plan.resources.objects) {
        reader.validate_object(resource.object);
        const auto& object = reader.directory().object(resource.object);
        auto& storage      = out.resources_.at(resource.object.index);
        if (std::holds_alternative<TensorObject>(object) || !storage.empty() ||
            resource.data.size() != object_bytes(object)) {
            throw ArtifactError("invalid prepared resource");
        }
        out.stats_.retained_host_bytes += resource.data.size();
        storage = std::move(resource.data);
    }

    // Declare staging buffers and transient scratch before the drain guard so
    // exception unwind always drains the GPU stream before freeing any buffer.
    std::vector<std::unique_ptr<Slot>> slots;
#if NINFER_HAS_GPU
    PinnedHostBuffer ones;
    DeviceBuffer prep_scratch;
    TransferCompletion completion{use_gpu ? *execution : ExecutionView{}, false};
#endif

    const auto place = [&](const std::vector<TensorPlacement>& placements, MemorySpan backing,
                           bool on_device, std::size_t alignment = 1) {
        LayoutBuilder layout;
        for (const auto& placement : placements) {
            const auto& tensor  = plan.tensors.at(placement.storage.index);
            const auto& g       = tensor.geometry;
            const auto expected =
                on_device
                    ? layout.add(std::max<std::uint64_t>(g.bytes, placement.prep.total_bytes),
                                 std::max<std::uint64_t>(g.alignment, placement.prep.alignment),
                                 "weight placement")
                    : (tensor.whole_object
                           ? plan_host_tensor_region(layout, reader, *tensor.whole_object)
                           : layout.add(g.bytes, g.alignment, "weight placement"));
            const auto& region = placement.region;
            if (region.offset != expected.offset || region.bytes != expected.bytes ||
                region.alignment != expected.alignment) {
                throw ArtifactError("weight placement differs from its encoded geometry");
            }
            auto& object = out.tensors_.at(placement.storage.index);
            auto& parent = on_device ? object.device : object.host;
            if (parent) { throw ArtifactError("duplicate tensor placement"); }
            const auto bytes = region.bind(backing);
            parent           = WeightParent{g, bytes.kind, bytes.device_id, bytes.data, {}};
            if (on_device) {
                object.device_bytes = bytes;
            } else {
                out.stats_.retained_host_bytes += g.bytes;
            }
            if (!tensor.whole_object) {
                if (on_device) {
#if NINFER_HAS_GPU
                    fill_bytes_async(bytes, 0, *execution);
#endif
                } else {
                    std::memset(bytes.data, 0, bytes.bytes);
                }
            }
        }
        if (layout.finish(alignment) != backing.bytes) {
            throw ArtifactError("weight backing capacity differs from placements");
        }
    };

    place(plan.registered_host_objects,
          out.host_storage_.span().subspan(0, plan.registered_host_bytes), false,
          plan.host_alignment);
    place(plan.ordinary_host_objects,
          out.host_storage_.span().subspan(plan.registered_host_bytes,
                                           out.host_storage_.size() - plan.registered_host_bytes),
          false);
#if NINFER_HAS_GPU
    if (use_gpu) {
        completion.pending = true;
        auto device_backing = out.device_state_->device_storage.span();
        if (plan.device_alignment > 256) {
            const auto align = plan.device_alignment;
            if ((align & (align - 1)) != 0 || plan.device_capacity_bytes < align - 1) {
                throw ArtifactError("invalid device weight alignment");
            }
            const auto addr    = reinterpret_cast<std::uintptr_t>(device_backing.data);
            const auto padding = (align - addr % align) % align;
            device_backing =
                device_backing.subspan(padding, plan.device_capacity_bytes - (align - 1));
        }
        place(plan.device_objects, device_backing, true);
    }
#endif

    std::vector<CopyRange> ranges;
    for (std::size_t i = 0; i < out.tensors_.size(); ++i) {
        auto& object       = out.tensors_[i];
        const auto& tensor = plan.tensors[i];
        object.matrix_scales.resize(tensor.geometry.matrix_scale_count);
        const auto matrix_scales = std::as_writable_bytes(std::span(object.matrix_scales));
        for (const auto& copy : tensor.copies) {
            const auto& source = reader.directory().tensor(copy.object);
            if (!copy.count || !copy.bytes) { throw ArtifactError("empty encoded copy"); }
            const auto extent =
                checked_add(checked_mul(copy.count - 1, copy.source_stride, "encoded copy extent"),
                            copy.bytes, "encoded copy extent");
            if (copy.source > source.bytes || extent > source.bytes - copy.source ||
                copy.destination > tensor.geometry.bytes ||
                checked_add(checked_mul(copy.count - 1, copy.destination_stride, "copy extent"),
                            copy.bytes, "copy extent") > tensor.geometry.bytes - copy.destination) {
                throw ArtifactError("encoded copy exceeds backing");
            }
            for (const auto& segment : reader.segments(source.offset + copy.source, extent)) {
                const auto address = [&](const std::optional<WeightParent>& parent) -> std::byte* {
                    return parent ? const_cast<std::byte*>(parent->data) + copy.destination
                                  : nullptr;
                };
                ranges.push_back(
                    {segment.file_index, segment.file_offset, segment.file_offset + segment.bytes,
                     address(object.host), address(object.device), copy.destination,
                     tensor.geometry.matrix_scale_offset, matrix_scales, segment.destination_offset,
                     copy.bytes, copy.count, copy.source_stride, copy.destination_stride});
            }
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return std::tie(a.file, a.begin) < std::tie(b.file, b.begin);
    });

    bool shared_physical_memory = false;
#if NINFER_HAS_GPU
    if (execution != nullptr && execution->valid()) {
        shared_physical_memory =
            probe_device_memory_profile(execution->device_id()).shared_physical_memory;
    }
#endif
    const auto* weight_io_env = std::getenv("NINFER_WEIGHT_IO");
    const bool auto_read_mode =
        !options.read_mode_override.has_value() &&
        (weight_io_env == nullptr || std::string_view(weight_io_env) == "auto");
    auto mode = resolve_weight_read_mode(reader.file_bytes(), options.read_mode_override,
                                         shared_physical_memory);

    const auto open_all_files = [&](io::ReadMode open_mode) {
        std::vector<std::unique_ptr<io::ReadOnlyFile>> opened(reader.directory().files.size());
        std::vector<io::FileView> views(opened.size());
        for (const auto& range : ranges) {
            if (opened[range.file]) { continue; }
            opened[range.file] =
                std::make_unique<io::ReadOnlyFile>(reader.open_file(range.file, open_mode));
            opened[range.file]->advise_sequential();
            views[range.file] = opened[range.file]->view();
        }
        return std::pair{std::move(opened), std::move(views)};
    };

    std::vector<std::unique_ptr<io::ReadOnlyFile>> files;
    std::vector<io::FileView> file_views;
    try {
        std::tie(files, file_views) = open_all_files(mode);
    } catch (const ArtifactError& err) {
        if (!auto_read_mode || mode != io::ReadMode::Direct) { throw; }
        log::warn("artifact", std::string("auto O_DIRECT weight open failed (") + err.what() +
                                  "); falling back to buffered I/O");
        mode                        = io::ReadMode::Buffered;
        std::tie(files, file_views) = open_all_files(mode);
    }
    out.stats_.read_mode = mode;

    const auto spans           = plan_reads(ranges, file_views);
    std::uint64_t staged_bytes = 0;
    std::size_t slot_bytes     = 0;
    std::size_t slot_alignment = 1;
    for (const auto& span : spans) {
        if (span.host_destination) { continue; }
        const auto file = file_views[span.file];
        staged_bytes    = checked_add(staged_bytes, span.window.bytes, "staging bytes");
        slot_bytes      = std::max(slot_bytes, span.block_bytes(file));
        slot_alignment  = std::max(slot_alignment, file.memory_alignment);
    }
    std::size_t slot_count = slot_bytes ? 1 : 0;
    if (use_gpu && slot_bytes) {
        slot_count = static_cast<std::size_t>(
            std::min<std::uint64_t>(kMaximumSlotCount, 1 + (staged_bytes - 1) / slot_bytes));
    }
    out.stats_.peak_staging_bytes = checked_mul(
        Slot::allocation_bytes(slot_bytes, slot_alignment, use_gpu), slot_count, "staging backing");
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<Slot>(slot_bytes, slot_alignment, use_gpu, execution));
    }

#if NINFER_HAS_GPU
    std::size_t max_extra_scales = 0;
    for (const auto& placement : plan.device_objects) {
        if (const auto& full = placement.reserved_geometry) {
            const auto count = plan.tensors[placement.storage.index].geometry.matrix_scale_count;
            max_extra_scales = std::max(max_extra_scales, full->matrix_scale_count - count);
        }
    }
    if (max_extra_scales) {
        ones = PinnedHostBuffer(max_extra_scales * sizeof(float));
        std::fill_n(reinterpret_cast<float*>(ones.data()), max_extra_scales, 1.0F);
        out.stats_.peak_staging_bytes += ones.size();
    }
#endif

    std::size_t next_slot        = 0;
    std::size_t next_range       = 0;
    std::uint64_t copied         = 0;
    std::uint64_t uploaded_bytes = 0;
    const auto start             = std::chrono::steady_clock::now();

    for (const auto& span : spans) {
        const auto block_bytes = span.block_bytes(file_views[span.file]);
        for (std::size_t offset = 0; offset < span.window.bytes; offset += block_bytes) {
            const auto source = span.window.offset + offset;
            Slot* slot        = nullptr;
            auto* destination = span.host_destination ? span.host_destination + offset : nullptr;
            if (!destination) {
                slot = slots[next_slot++ % slot_count].get();
                slot->wait();
                destination = slot->data();
            }
            const auto request   = std::min(block_bytes, span.window.bytes - offset);
            std::size_t received = 0;
            try {
                if (mode == io::ReadMode::Buffered) {
                    files[span.file]->read_exact(source, {destination, request});
                    received = request;
                } else {
                    received = files[span.file]->read_direct(source, {destination, request});
                }
            } catch (const std::system_error& e) {
                throw ArtifactError(e.what());
            }
            const auto chunk_end = checked_add(source, received, "read block end");
            if (received < request && chunk_end < span.window.offset + span.window.required) {
                throw ArtifactError("direct read ended before the required payload");
            }
            out.stats_.read_bytes = checked_add(out.stats_.read_bytes, received, "read bytes");
            bool uploaded         = false;
            while (next_range < ranges.size() &&
                   (ranges[next_range].file < span.file ||
                    (ranges[next_range].file == span.file && ranges[next_range].end <= source))) {
                ++next_range;
            }
            for (auto index = next_range;
                 index < ranges.size() && ranges[index].file == span.file &&
                 ranges[index].begin < chunk_end;
                 ++index) {
                const auto& range = ranges[index];
                const auto begin  = std::max(source, range.begin);
                const auto end    = std::min(chunk_end, range.end);
                if (begin >= end) { continue; }
                const auto first_byte = range.pattern_offset + begin - range.begin;
                const auto last_byte  = range.pattern_offset + end - range.begin;
                auto row              = range.rows == 1 ? 0 : first_byte / range.source_stride;
                while (row < range.rows) {
                    const auto row_begin = row * range.source_stride;
                    if (row_begin >= last_byte) { break; }
                    const auto first = std::max(first_byte, row_begin);
                    const auto last  = std::min(last_byte, row_begin + range.row_bytes);
                    if (first >= last) {
                        ++row;
                        continue;
                    }
                    auto count = std::uint64_t{1};
                    if (range.rows > 1 && first == row_begin && last == row_begin + range.row_bytes) {
                        count = std::min(
                            range.rows - row,
                            1 + (last_byte - row_begin - range.row_bytes) / range.source_stride);
                    }
                    const auto dst_offset = row * range.destination_stride + first - row_begin;
                    const auto* bytes     = destination + (begin - source) + (first - first_byte);
                    const auto width      = last - first;
                    if (!range.matrix_scales.empty()) {
                        for (std::uint64_t n = 0; n < count; ++n) {
                            const auto object_begin =
                                range.object_offset + dst_offset + n * range.destination_stride;
                            const auto a = std::max(object_begin, range.matrix_scale_offset);
                            const auto b =
                                std::min(object_begin + width,
                                         range.matrix_scale_offset + range.matrix_scales.size());
                            if (a < b) {
                                std::memcpy(
                                    range.matrix_scales.data() + (a - range.matrix_scale_offset),
                                    bytes + n * range.source_stride + (a - object_begin),
                                    static_cast<std::size_t>(b - a));
                            }
                        }
                    }
                    if (range.host) {
                        for (std::uint64_t n = 0; n < count; ++n) {
                            auto* target      = range.host + dst_offset + n * range.destination_stride;
                            const auto* input = bytes + n * range.source_stride;
                            if (target != input) {
                                std::memcpy(target, input, static_cast<std::size_t>(width));
                            }
                        }
                        copied += width * count;
                    }
#if NINFER_HAS_GPU
                    if (range.device) {
                        if (count == 1) {
                            copy_bytes_async(
                                MemorySpan{range.device + dst_offset, static_cast<std::size_t>(width),
                                           MemoryKind::Device, plan.device_id},
                                ConstMemorySpan{bytes, static_cast<std::size_t>(width),
                                                slot->memory_kind(), -1},
                                *execution);
                        } else {
                            const auto dst_span_bytes = static_cast<std::size_t>(
                                (count - 1) * range.destination_stride + width);
                            const auto src_span_bytes = static_cast<std::size_t>(
                                (count - 1) * range.source_stride + width);
                            copy_rows_async(
                                MemorySpan{range.device + dst_offset, dst_span_bytes,
                                           MemoryKind::Device, plan.device_id},
                                static_cast<std::size_t>(range.destination_stride),
                                ConstMemorySpan{bytes, src_span_bytes, slot->memory_kind(), -1},
                                static_cast<std::size_t>(range.source_stride),
                                static_cast<std::size_t>(width), static_cast<std::size_t>(count),
                                *execution);
                        }
                        uploaded = true;
                        copied += width * count;
                        uploaded_bytes += width * count;
                    }
#endif
                    row += count;
                }
            }
            if (uploaded && slot != nullptr) { slot->record(*execution); }
            if (options.progress_callback) { options.progress_callback(copied, total); }
        }
    }

    const auto metadata_read_begin = reader.payload_read_bytes();
    for (std::size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& tensor = plan.tensors[i];
        if (tensor.csf_slices.empty()) { continue; }
        const auto& object = out.tensors_[i];
        if (!object.host && !object.device) { continue; }
        out.stats_.peak_staging_bytes = std::max(
            out.stats_.peak_staging_bytes,
            checked_add(checked_mul(Slot::allocation_bytes(slot_bytes, slot_alignment, use_gpu),
                                    slot_count, "weight staging"),
                        kCsfRepackScratchBytes, "CSF staging"));
        repack_csf_scales(
            reader, tensor, [&](std::uint64_t csf_off, std::span<const std::byte> bytes) {
                if (csf_off > tensor.geometry.bytes ||
                    bytes.size() > tensor.geometry.bytes - csf_off) {
                    throw ArtifactError("CSF repack exceeds destination backing");
                }
                if (object.host) {
                    std::memcpy(const_cast<std::byte*>(object.host->data) + csf_off, bytes.data(),
                                bytes.size());
                    copied += bytes.size();
                }
#if NINFER_HAS_GPU
                if (object.device) {
                    for (std::size_t begin = 0; begin < bytes.size();) {
                        auto& slot = *slots[next_slot++ % slot_count];
                        slot.wait();
                        const auto count = std::min(slot_bytes, bytes.size() - begin);
                        std::memcpy(slot.data(), bytes.data() + begin, count);
                        copy_bytes_async(
                            MemorySpan{const_cast<std::byte*>(object.device->data) + csf_off + begin,
                                       count, MemoryKind::Device, plan.device_id},
                            ConstMemorySpan{slot.data(), count, slot.memory_kind(), -1},
                            *execution);
                        slot.record(*execution);
                        copied += count;
                        uploaded_bytes += count;
                        begin += count;
                    }
                }
#endif
                if (options.progress_callback) { options.progress_callback(copied, total); }
            });
    }
    out.stats_.read_bytes += reader.payload_read_bytes() - metadata_read_begin;

    for (std::size_t i = 0; i < out.tensors_.size(); ++i) {
        auto& object = out.tensors_[i];
        if (!object.host && !object.device) { continue; }
        validate_matrix_scales(object.matrix_scales, "materialized tensor " + std::to_string(i));
        if (object.host) { object.host->matrix_scales = object.matrix_scales; }
        if (object.device) { object.device->matrix_scales = object.matrix_scales; }
    }

#if NINFER_HAS_GPU
    if (use_gpu) {
        if (plan.max_prep_scratch_bytes > 0U) {
            prep_scratch = DeviceBuffer(plan.device_id, plan.max_prep_scratch_bytes);
        }
        for (const auto& placement : plan.device_objects) {
            auto& object = out.tensors_.at(placement.storage.index);
            auto& parent       = *object.device;
            const auto& full   = placement.reserved_geometry;
            const auto storage = object.device_bytes;
            if (const auto* preparer = options.storage_preparer) {
                const WeightPrepRequest alloc_req{full ? *full : parent.geometry, placement.usage,
                                                  placement.row_slice_alignment};
                const WeightPrepRequest primary_req{parent.geometry, placement.usage,
                                                    placement.row_slice_alignment};
                const auto allocated = preparer->plan_device_weight(alloc_req);
                const auto primary   = full ? preparer->plan_device_weight(primary_req) : allocated;
                if (allocated.total_bytes > storage.bytes ||
                    allocated.meta != placement.prep.meta || primary.total_bytes > storage.bytes ||
                    primary.scratch_bytes > prep_scratch.size() ||
                    primary.meta.storage_tag != allocated.meta.storage_tag ||
                    primary.meta.slice_kind != allocated.meta.slice_kind) {
                    throw ArtifactError(
                        "materialize: storage_preparer plan differs from MaterializationPlan");
                }
                const auto scratch       = primary.scratch_bytes
                                               ? prep_scratch.span().subspan(0, primary.scratch_bytes)
                                               : MemorySpan{};
                const auto primary_bytes = std::max(primary.total_bytes, parent.geometry.bytes);
                preparer->prepare_device_weight(parent, primary_req,
                                                storage.subspan(0, primary_bytes), scratch,
                                                *execution);
                parent.prepared = primary.meta;
            } else if (placement.prep.meta.storage_tag) {
                throw ArtifactError(
                    "materialize: MaterializationPlan requires a matching storage_preparer");
            }
            if (full) {
                expand_bank(storage, parent, *full, placement.prep.meta, ones.span(), *execution);
                object.matrix_scales.resize(full->matrix_scale_count, 1.0F);
                parent.matrix_scales = object.matrix_scales;
                parent.geometry      = *full;
                parent.prepared      = placement.prep.meta;
            }
        }
        completion.finish();
    }
#endif

    if (copied != total) { throw ArtifactError("incomplete tensor materialization"); }
    out.stats_.h2d_bytes = uploaded_bytes;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}

} // namespace ninfer::artifact
