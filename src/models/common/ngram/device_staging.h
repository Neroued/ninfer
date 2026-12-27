#pragma once

#include "common/ngram/staging.h"
#include "ninfer/comm/collective.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"

#include <array>

namespace ninfer::models::common::ngram {

// Bound by the device execution owner. Only public L1 contracts are used here,
// keeping the CPU dispatcher and table library independent of device linkage.
class DeviceStaging final : public Staging {
    struct Fence final : Event {
        CompletionEvent event;

        explicit Fence(const DeviceContext& ctx) : event(ctx) {}

        void wait(ExecutionView view) const override { event.wait(view); }

        bool ready() const override { return event.ready(); }

        void synchronize() const override { event.synchronize(); }
    };

    struct Slot {
        PinnedHostBuffer inputs, host;
        DeviceBuffer output, selectors;
        Fence copied, consumed;
        std::vector<Fence> ready;
        std::vector<const Event*> events;

        Slot(const DeviceContext& ctx, const RowTable& table, std::uint32_t tokens)
            : inputs(tokens * sizeof(TokenId)),
              host(table.hasher().layer_count() * table.staging_bytes(tokens)),
              output(ctx.device_id(), table.hasher().layer_count() * table.layer_bytes(tokens)),
              copied(ctx), consumed(ctx) {
            const auto layers = table.hasher().layer_count();
            if (table.device_shard(0)) selectors = DeviceBuffer(ctx.device_id(), host.size());
            ready.reserve(layers);
            for (std::size_t l = 0; l < layers; ++l) {
                if (auto* shard = table.device_shard(l);
                    shard && shard->rows.device_id != ctx.device_id())
                    throw std::invalid_argument("ngram shard belongs to another device");
                events.push_back(&ready.emplace_back(ctx));
            }
        }
    };

    const DeviceContext& context_;
    std::array<std::unique_ptr<Slot>, kFlightSlots> slots_;
    ExecutionView submitting_;

public:
    DeviceStaging(const DeviceContext& ctx, const RowTable& table, std::uint32_t max_tokens)
        : context_(ctx) {
        for (auto& s : slots_) s = std::make_unique<Slot>(ctx, table, max_tokens);
    }

    FlightBuffers buffers(std::uint32_t index) override {
        auto& s = *slots_.at(index);
        return {s.inputs.span(), s.host.span(), s.output.span(), &s.copied, &s.consumed, s.events};
    }

    void append(std::uint32_t index, MemorySpan dst, std::size_t dst_pitch, ConstMemorySpan src,
                std::size_t src_pitch, std::size_t width, std::uint32_t rows,
                ExecutionView compute) override {
        submitting_ = compute;
        if (rows == 1)
            copy_bytes_async(dst.subspan(0, width), src.subspan(0, width), compute);
        else
            copy_rows_async(dst, dst_pitch, src, src_pitch, width, rows, compute);
        slots_[index]->copied.event.record(compute);
        submitting_ = {};
    }

    void upload(std::uint32_t index, std::size_t layer, ConstMemorySpan prepared,
                const DeviceShard* shard, Tensor output) override {
        auto& s             = *slots_[index];
        const auto transfer = context_.transfer_view();
        if (shard) {
            const auto count = output.ne[1] * output.ne[2];
            Tensor ids(s.selectors.span().subspan(layer * prepared.bytes, prepared.bytes),
                       DType::I32, {count});
            copy_bytes_async(ids.memory_span(), prepared, transfer);
            // Indexing moves opaque bytes. Use its byte-wide dtype, with no conversion.
            Tensor source(shard->rows.memory_span(), DType::FP8_E4M3FN,
                          {output.ne[0], 1, shard->rows.ne[1]});
            Tensor dest(output.memory_span(), DType::FP8_E4M3FN, {output.ne[0], 1, count});
            ops::gather_batch_rows(source, ids, dest, transfer);
        } else {
            copy_bytes_async(output.memory_span(), prepared, transfer);
        }
        s.ready[layer].event.record(transfer);
    }

    void mark_consumed(std::uint32_t index, ExecutionView compute) override {
        submitting_ = compute.valid() ? compute : context_.compute_view();
        slots_[index]->consumed.event.record(submitting_);
        submitting_ = {};
    }

    void synchronize() override {
        if (submitting_.valid()) {
            synchronize_execution(submitting_);
            submitting_ = {};
        }
        context_.synchronize(StreamDomain::Transfer);
        context_.synchronize(StreamDomain::Compute);
    }
};

// Run collectives only after claim, on the reader stream. A speculative flight
// can therefore be cancelled locally without leaving a peer waiting. Disk TP
// uses one AllGather, then restores [bytes, column, token] from rank-major order.
// Only column sharding requires scratch and output (one full layer each).
[[nodiscard]] inline Tensor stage_for_compute(const LayerView& view, ExecutionView exec,
                                              comm::CollectiveGroup* group = nullptr,
                                              MemorySpan scratch = {}, MemorySpan output = {}) {
    auto local = view.rows;
    view.ready_event->wait(exec);
    const auto cols = static_cast<std::uint32_t>(local.ne[1]);
    if (cols == view.columns) {
        if (const auto* shard = view.device_shard; shard && shard->ranks > 1) {
            if (!group || group->rank() != shard->rank || group->size() != shard->ranks)
                throw std::invalid_argument("ngram row shard group mismatch");
            group->enqueue(
                {comm::Collective::AllReduce, DType::U8, local.bytes(), comm::Reduction::Sum},
                local.const_memory_span(), local.memory_span(), &exec);
        }
        return local;
    }
    if (!group || group->size() * cols != view.columns ||
        group->rank() * cols != view.column_shard_begin)
        throw std::invalid_argument("ngram column shard group mismatch");
    const int width = local.ne[0] * local.ne[1];
    const int ranks = static_cast<int>(group->size());
    Tensor gathered(scratch, DType::FP8_E4M3FN, {width, local.ne[2], ranks});
    Tensor merged(output, DType::FP8_E4M3FN, {width * ranks, local.ne[2]});
    group->enqueue({comm::Collective::AllGather, DType::U8, local.bytes()},
                   local.const_memory_span(), gathered.memory_span(), &exec);
    ops::concat_outer_to_inner(gathered, merged, exec);
    return Tensor(output, DType::U8, {local.ne[0], static_cast<int>(view.columns), local.ne[2]});
}
} // namespace ninfer::models::common::ngram
