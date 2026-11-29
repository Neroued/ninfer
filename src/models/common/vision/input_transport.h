#pragma once

#include "distributed/topology.h"
#include "distributed/wire.h"
#include "models/common/vision/input.h"
#include "runtime/executor/input.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::vision {

// Retain a single frozen window mapping after the producer payload has retired.
template <class VisionWork>
class InputBindings {
public:
    void install(VisionWork work) {
        if (!work.window.id || !work.window.plan || !work.input ||
            (current_ && work.window.id <= current_->window.id))
            throw std::invalid_argument("Vision input window is empty or stale");
        current_ = std::move(work);
    }

    void release_payload(std::uint64_t id) {
        if (!current_ || current_->window.id != id || !current_->input)
            throw std::logic_error("Vision input payload has no matching production");
        current_->input.reset();
    }

    [[nodiscard]] VisionWork get(std::uint64_t id, bool produce) const {
        if (!current_ || current_->window.id != id || (produce && !current_->input))
            throw std::logic_error("Vision work has no installed window input");
        auto out           = *current_;
        out.window.produce = produce;
        if (!produce) out.input.reset();
        return out;
    }

private:
    std::optional<VisionWork> current_;
};

// Shared coordinator/worker transport for chunked Vision window patch payloads.
// BatchCodec provides:
//   static void encode_batch(distributed::wire::Encoder&, const Batch&);
//   static void decode_batch(distributed::wire::Decoder&, Batch&);
template <class VisionWork, class WindowInput, class BatchCodec>
class InputTransport {
public:
    InputTransport(std::uint32_t rank, std::uint32_t ranks, std::uint32_t replica_id,
                   std::uint32_t max_features) noexcept
        : rank_(rank), ranks_(ranks), replica_id_(replica_id), max_features_(max_features) {}

    void bind_storage(MemorySpan storage) { receiver_.bind(storage); }

    [[nodiscard]] const InputBindings<VisionWork>& bindings() const noexcept { return bindings_; }

    [[nodiscard]] std::vector<runtime::InputResource>
    prepare(const std::optional<VisionWork>& visual,
            const distributed::ExecutionTopology& topology) {
        if (!visual || !visual->window.produce) return {};
        const auto& rep    = topology.replica(replica_id_);
        const auto stage0  = rep.stage_ranks(0);
        if (!visual->input || visual->input->batches.size() != stage0.size())
            throw std::logic_error("Vision production does not cover the stage-0 execution ranks");
        bindings_.install(*visual);
        std::vector<runtime::InputResource> result;
        result.reserve(stage0.size());
        for (std::size_t tp = 0; tp < stage0.size(); ++tp) {
            const auto global_rank = stage0[tp];
            const auto& batch      = visual->input->batches.at(tp);
            runtime::InputResource resource{global_rank, visual->window.id, {}, {}, visual->input};
            distributed::wire::Encoder out;
            encode_window(out, visual->window);
            BatchCodec::encode_batch(out, batch);
            out.u64(batch.patches.size());
            for (auto part : batch.patches) {
                out.u64(part.size_bytes());
                resource.parts.push_back(std::as_bytes(part));
            }
            resource.metadata = std::move(out).take();
            result.push_back(std::move(resource));
        }
        return result;
    }

    [[nodiscard]] std::vector<runtime::InputRelease>
    retire(const std::optional<VisionWork>& visual) {
        if (!visual || !visual->window.produce) return {};
        const auto id = visual->window.id;
        bindings_.release_payload(id);
        return {{id}};
    }

    [[nodiscard]] std::optional<std::uint64_t> receive(distributed::wire::Kind kind,
                                                       std::span<const std::byte> bytes) {
        distributed::wire::Decoder in(bytes);
        const auto id = in.u64();
        if (kind == distributed::wire::Kind::InputRelease) {
            in.finish();
            if (!max_features_) return {};
            bindings_.release_payload(id);
            receiver_.release(id);
            return {};
        }
        if (kind == distributed::wire::Kind::InputBegin) {
            if (!max_features_ || receiving_)
                throw std::logic_error("Vision input receive slot is unavailable");
            distributed::wire::Decoder metadata(in.bytes());
            in.finish();
            auto use = decode_window(metadata);
            if (use.id != id || use.plan->features > max_features_)
                throw std::invalid_argument(
                    "Vision input differs from its prepared window capacity");
            auto input = std::make_shared<WindowInput>();
            input->batches.resize(ranks_);
            BatchCodec::decode_batch(metadata, input->batches.at(rank_));
            std::vector<std::size_t> sizes(metadata.count(8));
            for (auto& size : sizes) {
                size = metadata.u64();
                if (size % sizeof(std::uint16_t))
                    throw std::invalid_argument(
                        "Vision patch payload has an incomplete BF16 element");
            }
            metadata.finish();
            receiver_.begin(id, sizes);
            receiving_ = ReceivingInput{std::move(use), std::move(input)};
            return {};
        }
        if (!receiving_ || receiving_->window.id != id)
            throw std::logic_error("Vision input chunk has no active receiving window");
        if (kind == distributed::wire::Kind::InputChunk) {
            const auto part = in.u64(), offset = in.u64();
            const auto chunk = in.bytes();
            in.finish();
            receiver_.append(id, part, offset, chunk);
            return {};
        }
        if (kind != distributed::wire::Kind::InputEnd)
            throw std::invalid_argument("unknown Vision input action");
        in.finish();
        auto& input = *receiving_->input;
        for (auto part : receiver_.finish(id))
            input.batches.at(rank_).patches.emplace_back(
                static_cast<const std::uint16_t*>(part.data),
                part.bytes / sizeof(std::uint16_t));
        bindings_.install({std::move(receiving_->window), std::move(receiving_->input)});
        receiving_.reset();
        return id;
    }

private:
    struct ReceivingInput {
        WindowUse window;
        std::shared_ptr<WindowInput> input;
    };

    InputBindings<VisionWork> bindings_;
    InputReceiver receiver_;
    std::optional<ReceivingInput> receiving_;
    std::uint32_t rank_ = 0, ranks_ = 1, replica_id_ = 0, max_features_ = 0;
};

} // namespace ninfer::models::vision
