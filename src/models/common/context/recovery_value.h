#pragma once

#include "models/common/context/recovery.h"
#include "models/common/context/directory.h"
#include "runtime/contract/recovery.h"
#include "models/common/context/prefix.h"
#include "models/common/vision/window.h"

namespace ninfer::models::context {

inline std::vector<runtime::ContextTransferRequirement>
maintenance_work(const ContextAssessment& assessment) {
    std::vector<runtime::ContextTransferRequirement> result;
    for (const auto& domain : assessment.placement.domains) {
        if (!domain.placement.move_count) continue;
        runtime::ContextTransferRequirement work;
        work.direction = domain.domain.memory == ContextMemory::Device
                             ? runtime::ContextTransferDirection::DeviceToDevice
                             : runtime::ContextTransferDirection::HostToHost;
        work.rank      = domain.domain.rank;
        work.work = {domain.placement.move_bytes, static_cast<std::uint32_t>(std::min<std::size_t>(
                                                      UINT32_MAX, domain.placement.move_count))};
        result.push_back(work);
    }
    return result;
}

inline std::vector<runtime::ContextTransferRequirement>
demotion_work(const ContextDirectory& directory, const ContextReleaseSet& released,
              bool restore = false) {
    if (released.records.empty()) return {};
    ContextReleaseSet unique;
    unique.records.reserve(released.records.size());
    for (const auto& record : released.records)
        if (record.domain.memory == ContextMemory::Device) unique.records.push_back(record);
    if (unique.records.empty()) return {};
    unique.normalize();
    const auto direction = restore ? runtime::ContextTransferDirection::HostToDevice
                                   : runtime::ContextTransferDirection::DeviceToHost;
    std::vector<runtime::ContextTransferRequirement> result;
    const auto add = [&](std::uint32_t rank, runtime::ContextTransferResource resource,
                         std::size_t bytes, bool is_state) {
        auto found = std::find_if(result.begin(), result.end(), [&](const auto& entry) {
            return entry.rank == rank && entry.resource == resource;
        });
        if (found == result.end()) {
            runtime::ContextTransferRequirement entry;
            entry.resource  = resource;
            entry.direction = direction;
            entry.rank      = rank;
            result.push_back(entry);
            found = std::prev(result.end());
        }
        if (is_state)
            ++found->image_count;
        else
            ++found->page_groups;
        found->work.payload_bytes += bytes;
        ++found->work.copy_operations;
    };
    for (const auto& record : unique.records) {
        const auto rank = record.domain.rank;
        if (const auto page = directory.page_for_allocation(record.allocation)) {
            const auto& pages = directory.pool(page->pool_id).pages();
            if (restore || !pages.host_covers(*page, rank, pages.committed_columns(*page)))
                add(rank, {runtime::KvPoolId{static_cast<std::uint16_t>(page->pool_id)}},
                    pages.physical(*page, rank).bytes, false);
            continue;
        }
        if (const auto image = directory.states().image_for_allocation(record.allocation)) {
            const auto allocations = directory.states().allocations(*image);
            if (!restore &&
                std::any_of(allocations.begin(), allocations.end(), [&](const auto& copy) {
                    return copy.domain.rank == rank && copy.domain.memory == ContextMemory::Host;
                }))
                continue;
            add(rank, {}, directory.states().device_binding(*image, rank).bytes, true);
        }
    }
    return result;
}

inline std::vector<runtime::ContextTransferRequirement>
host_write_work(const ContextDirectory& directory, const HostWriteRequirements& write) {
    std::vector<runtime::ContextTransferRequirement> out;
    if (write.state_images)
        for (auto rank : directory.states().ranks(write.state_variant))
            out.push_back({.direction   = runtime::ContextTransferDirection::DeviceToHost,
                           .image_count = write.state_images,
                           .work        = {write.state_images *
                                               directory.states().image_bytes(rank, write.state_variant),
                                           write.state_images},
                           .rank        = rank});
    for (std::uint16_t pool = 0; pool < write.kv_pages.size(); ++pool) {
        const auto count = write.kv_pages[pool];
        if (!count) continue;
        for (const auto& part : directory.pool(pool).pages().layout().parts)
            out.push_back({.resource    = {runtime::KvPoolId{pool}},
                           .direction   = runtime::ContextTransferDirection::DeviceToHost,
                           .page_groups = count,
                           .work        = {count * part.record.bytes, count},
                           .rank        = part.rank});
    }
    return out;
}

// Filter physical preparation releases (unused writer/capture destinations) from the
// contents that a paused snapshot actually needs on restore.
inline std::vector<runtime::ContextTransferRequirement>
pause_restore_work(const ContextDirectory& directory, StateId image,
                   std::span<const HistoryId> histories, const ContextReleaseSet& released) {
    const RecordReleaseLookup released_lookup(released.records);
    if (released_lookup.empty()) return {};
    ContextReleaseSet contents;
    for (const auto& record : directory.state_release(image).records)
        if (released_lookup.contains(record)) contents.records.push_back(record);
    for (std::uint16_t pool = 0; pool < histories.size(); ++pool) {
        const auto& storage = directory.pool(pool);
        const auto& mapping = storage.histories();
        const auto& pages   = storage.pages();
        for (std::uint32_t page = 0; page < mapping.mapped_pages(histories[pool]); ++page) {
            const auto handle = mapping.logical_page(histories[pool], page);
            for (const auto& part : pages.layout().parts) {
                if (!pages.has_rank(handle, part.rank)) continue;
                if (const auto record = pages.record(handle, ContextMemory::Device, part.rank);
                    record && released_lookup.contains(*record))
                    contents.records.push_back(*record);
            }
        }
    }
    return demotion_work(directory, contents, true);
}

class RecoveryWork final : public runtime::RecoveryWork {
public:
    // Request targets borrow the geometry of their still-owned RequestPlan.
    RecoveryWork(MetadataBudget& budget, std::uint32_t frontier,
                 std::span<const MediaIdentityView> media, std::uint32_t chunk,
                 std::uint32_t features)
        : memory_(budget), frontier_(frontier), chunk_(chunk), features_(features), input_(media) {
        memory_.acquire(sizeof(*this));
    }

    // Catalog descriptions retain compact reconstruction data, independently of prefix tokens.
    RecoveryWork(MetadataBudget& budget, std::uint32_t frontier,
                 std::shared_ptr<const ReplayMedia> media, std::uint32_t chunk,
                 std::uint32_t features)
        : memory_(budget), frontier_(frontier), chunk_(chunk), features_(features),
          media_(std::move(media)) {
        memory_.acquire(sizeof(*this));
    }

    [[nodiscard]] std::optional<std::uint32_t> text_chunk() const noexcept override {
        if (!media_ && input_.empty()) return chunk_;
        return std::nullopt;
    }

    runtime::PrefillWork rebuild(std::uint32_t begin) const override {
        if (!media_)
            return vision::recovery_work(
                input_, [](const auto& source) -> const auto& { return *source.item; }, begin,
                frontier_, chunk_, features_);
        std::vector<const frontend::VisionItem*> items;
        for (auto* media = media_.get(); media; media = media->previous().get()) {
            const auto& item = media->item();
            const auto last  = item.token_spans.back();
            if (last.begin + last.count <= begin) break;
            items.push_back(&item);
        }
        std::reverse(items.begin(), items.end());
        return vision::recovery_work(
            items, [](auto item) -> const auto& { return *item; }, begin, frontier_, chunk_,
            features_);
    }
private:
    MetadataAccount memory_;
    std::uint32_t frontier_, chunk_, features_;
    std::span<const MediaIdentityView> input_;
    std::shared_ptr<const ReplayMedia> media_;
};

static_assert(sizeof(RecoveryWork) <= runtime::kRecoveryWorkMetadataLimit);

inline std::shared_ptr<const runtime::RecoveryWork>
recovery_work(MetadataBudget& budget, std::uint32_t frontier,
              std::span<const MediaIdentityView> media, std::uint32_t chunk,
              std::uint32_t features) {
    return std::make_shared<RecoveryWork>(budget, frontier, media, chunk, features);
}

inline std::shared_ptr<const runtime::RecoveryWork>
recovery_work(MetadataBudget& budget, const PrefixStore& store, PrefixId prefix,
              std::uint32_t chunk, std::uint32_t features) {
    return std::make_shared<RecoveryWork>(budget, store.frontier(prefix),
                                          store.replay_media(prefix), chunk, features);
}

// Charge owned quote metadata for exactly as long as a decision or evaluation retains it.
struct RecoveryDescription final : runtime::RecoveryDescription {
    RecoveryDescription(MetadataBudget& budget, runtime::RecoveryDescription value)
        : runtime::RecoveryDescription(std::move(value)), account(budget) {
        auto bytes = sizeof(*this) + restores.capacity() * sizeof(runtime::RecoveryRestore);
        for (const auto& restore : restores)
            bytes += (restore.transfers.capacity() + restore.replay_transfers.capacity()) *
                     sizeof(runtime::ContextTransferRequirement);
        account.acquire(bytes);
    }

    MetadataAccount account;
};

inline std::shared_ptr<const runtime::RecoveryDescription>
recovery_description(MetadataBudget& budget, runtime::RecoveryDescription value) {
    return std::make_shared<RecoveryDescription>(budget, std::move(value));
}

// Descriptor and workspace limits are checked by their concrete implementations.

inline std::size_t recovery_value_storage_bytes(std::size_t capacity, std::size_t concurrency,
                                                std::size_t ranks = 1, std::size_t placements = 1) {
    if (!concurrency) return 0;
    // Required service can add up to one newly paused target per resident request.
    const auto records = std::max<std::size_t>(1, capacity) + concurrency;
    const auto native  = sizeof(RecoveryDescription) +
                        sizeof(runtime::RecoveryPoint<CheckpointHandle>) +
                        runtime::kRecoveryWorkMetadataLimit +
                        placements * (sizeof(runtime::RecoveryRestore) +
                                      12 * ranks * sizeof(runtime::ContextTransferRequirement));
    const auto priced =
        runtime::kRecoveryPricedDescriptorLimit +
        placements * sizeof(runtime::RecoveryRestoreCost) + runtime::kRecoveryWorkMetadataLimit +
        2 * sizeof(runtime::RecoveryPoint<CheckpointHandle>) + 2 * sizeof(CheckpointHandle);
    // Capture and execution may both wait per lane; admission/pause and synchronous price
    // views add a bounded overlap. Raw transfer inventories exist only during quotation.
    return records * (2 * concurrency + runtime::kRecoveryAuxiliaryViews) * priced +
           (2 * records + concurrency + 3) * native +
           (2 * records + 1) * runtime::kRecoveryEvaluationEntryLimit +
           (2 * records + 1) * placements * runtime::kRecoveryEvaluationPlacementLimit +
           RecoveryIndex<runtime::RecoveryHandle>::metadata_bytes(2 * records);
}

inline std::size_t recovery_value_metadata_bytes(std::size_t records, std::size_t concurrency,
                                                 std::size_t ranks      = 1,
                                                 std::size_t placements = 1) {
    return recovery_value_storage_bytes(records + 255, concurrency, ranks, placements);
}

// The checkpoint store reserves this workspace together with descriptor growth, before
// publication. Catalog entries cannot spend the last bytes needed to evaluate their eviction.
class RecoveryMetadata final : public MetadataCapacity {
public:
    RecoveryMetadata(MetadataBudget& owner, std::size_t concurrency, std::size_t ranks = 1,
                     std::size_t placements = 1)
        : budget_(recovery_value_storage_bytes(0, concurrency, ranks, placements), &owner),
          concurrency_(concurrency), ranks_(ranks), placements_(placements) {}

    std::size_t metadata_requirement(std::size_t capacity) const override {
        const auto bytes = required(capacity);
        return bytes > budget_.limit() ? bytes - budget_.limit() : 0;
    }

    void reserve_metadata(std::size_t capacity) override { budget_.grow(required(capacity)); }

    void trim_metadata(std::size_t capacity) noexcept override {
        budget_.trim_when_idle(required(capacity));
    }

    MetadataBudget& budget() const { return budget_; }

private:
    std::size_t required(std::size_t capacity) const {
        return recovery_value_storage_bytes(capacity, concurrency_, ranks_, placements_);
    }

    mutable MetadataBudget budget_;
    std::size_t concurrency_, ranks_, placements_;
};

} // namespace ninfer::models::context
