#include "models/glm5next/program/graph_inputs.h"

#include "core/transfer.h"
#include "models/glm5next/program/internal.h"

#include <algorithm>

namespace ninfer::models::glm5next::detail {
namespace {
std::vector<RecordSpec> specs(const ExecutionPlan& p) {
    std::vector<RecordSpec> out{{p.state.owner.image_bytes, p.state.owner.alignment},
                                {p.main.cache.page.page_bytes, p.main.cache.page.alignment}};
    if (p.mtp) out.push_back({p.mtp->cache.page.page_bytes, p.mtp->cache.page.alignment});
    return out;
}

std::vector<RecordRequest> demand(const ContextPoolGeometry& geometry, std::uint32_t batch) {
    std::vector<RecordRequest> out;
    for (auto id : geometry.spec_classes) out.push_back({id, batch});
    return out;
}
} // namespace

std::size_t graph_context_bytes(const ExecutionPlan& p) {
    const auto geometry = describe_context_pool(specs(p));
    return geometry.required_bytes(demand(geometry, p.shape.max_concurrency));
}

GraphInputs::GraphInputs(RankProgramImpl& p) : owner_(p) {}

void GraphInputs::prepare() {
    auto& p             = owner_;
    auto& r             = p.resources;
    const auto records  = specs(r.plan);
    const auto geometry = describe_context_pool(records);
    const auto requests = demand(geometry, p.shape.max_concurrency);
    const auto bytes    = geometry.required_bytes(requests);
    if (bytes > r.context_backing().bytes)
        throw std::logic_error("GLM Graph inputs exceed Context capacity");
    records_         = std::make_unique<ContextPool>(0, bytes, records);
    auto reservation = records_->reserve(requests);
    if (!reservation.reservation || !reservation.reservation->ready())
        throw std::logic_error("GLM Graph Context reservation failed");
    const auto allocate = [&](int kind) {
        const auto id = reservation.reservation->materialize(records_->record_class(kind));
        allocations_.push_back(id);
        const auto binding = records_->resolve(id);
        const auto span    = r.context_backing().subspan(binding.offset, binding.bytes);
        CUDA_CHECK(cudaMemsetAsync(span.data, 0, span.bytes, p.cuda.stream()));
        return std::int64_t(binding.offset);
    };
    for (std::uint32_t row = 0; row < p.shape.max_concurrency; ++row)
        states_.push_back(allocate(0));
    for (int pool = 0; pool < (r.mtp ? 2 : 1); ++pool) {
        auto& tables         = (pool ? *r.mtp : r.main).tables();
        const auto capacity  = tables.logical_page_capacity();
        const auto row_bytes = std::size_t(capacity) * sizeof(std::int64_t);
        mappings_[pool]      = PinnedHostBuffer(p.shape.max_concurrency * row_bytes);
        for (std::uint32_t row = 0; row < p.shape.max_concurrency; ++row) {
            const auto page_offset = allocate(pool + 1);
            const auto staging     = mappings_[pool].span().subspan(row * row_bytes, row_bytes);
            auto* offsets          = static_cast<std::int64_t*>(staging.data);
            std::fill_n(offsets, capacity, page_offset);
            tables.publish(row, 0, {offsets, capacity}, staging, p.cuda);
        }
    }
    p.device.synchronize();
}

GraphInputs::~GraphInputs() {
    (void)cudaStreamSynchronize(owner_.cuda.stream());
    for (auto id : allocations_) records_->release(id);
}

void GraphInputs::set(int g, int c, int width, int depth) {
    auto& p = owner_;
    auto& r = p.resources;
    p.device.synchronize();
    p.select_frame({std::uint32_t(g), std::uint32_t(c)});
    const auto& io = p.frame;
    const auto& a  = io.attention;
    const int rank = p.parameters.profile->local.rank, ranks = p.parameters.profile->local.size;
    const auto counts =
        p.resources.plan.batches->representative_owners({std::uint32_t(g), std::uint32_t(c)});
    std::vector<std::uint32_t> begins(ranks);
    std::uint32_t real_rows = 0;
    for (int i = 0; i < ranks; ++i) {
        begins[i] = real_rows;
        real_rows += counts[i];
    }
    const int capacity       = dimension(p.shape.max_context);
    const int block          = io.dflash && depth ? dimension(p.shape.draft_tokens + 1) : width;
    const int base           = std::clamp(capacity - block, 0, 4);
    const bool proposal_fits = io.mtp ? base != 0 : block <= capacity;
    const int extent         = proposal_fits ? std::min(depth, capacity - base - 1) : 0;
    const auto i32           = [&](const TensorRegion& region) {
        return static_cast<int*>(p.host(region).data);
    };
    const auto i64 = [&](const TensorRegion& region) {
        return static_cast<std::int64_t*>(p.host(region).data);
    };
    const auto batch = [&](const BatchLayout& b, int t, int start, int valid, bool ids = true) {
        for (int j = 0; j < g; ++j) {
            for (int k = 0; k < t; ++k) {
                if (ids) i32(b.ids)[j * t + k] = 0;
                i32(b.positions)[j * t + k] =
                    j < int(real_rows) ? start + std::min(k, std::max(0, valid - 1)) : 0;
            }
            i32(b.valid_columns)[j] = j < int(real_rows) ? valid : 0;
        }
    };
    batch(io.decode, width, base, extent + 1, false);
    for (int j = 0; j < g; ++j) i32(io.rows.anchors)[j] = 0;
    for (int j = 0; j < g; ++j) {
        const bool live                     = j < int(real_rows);
        i32(io.rows.live_rows)[j]           = live;
        i64(io.rows.source_offsets)[j]      = live ? states_[j] : -1;
        i64(io.rows.destination_offsets)[j] = live ? states_[j] : -1;
        i32(io.rows.base_positions)[j]      = live ? base : 0;
        i32(io.rows.accepted_columns)[j]    = live;
        i32(io.rows.count_columns)[j]       = 0;
        i32(io.rows.count_slots)[j]         = live ? j : -1;
        i32(io.rows.sampling_positions)[j]  = live ? base : 0;
        i32(io.rows.sampling_columns)[j]    = live;
    }
    for (int j = 0; j < c; ++j) {
        const bool live               = j < counts[rank];
        const int row                 = begins[rank] + j;
        i32(a.to_global)[j]           = live ? row : -1;
        i32(a.live_rows)[j]           = live;
        i32(a.live_columns)[j]        = live ? 0 : -1;
        i64(a.source_offsets)[j]      = live ? states_[row] : -1;
        i64(a.destination_offsets)[j] = live ? states_[row] : -1;
        i32(a.main_tables)[j]         = live ? row : -1;
        i32(a.mtp_tables)[j]          = live ? row : -1;
        i32(a.base_positions)[j]      = live ? base : 0;
        i32(a.record_offsets)[j]      = 0;
        i32(a.accepted_columns)[j]    = live ? 1 : 0;
        i32(a.active_columns)[j]      = live ? 0 : -1;
    }
    std::fill_n(i32(a.from_gather), g, -1);
    for (int rank = 0; rank < ranks; ++rank)
        for (int j = 0; j < counts[rank]; ++j) i32(a.from_gather)[begins[rank] + j] = rank * c + j;
    if (io.speculative)
        for (int j = 0; j < g; ++j) {
            i32(io.speculative->extents)[j]      = j < int(real_rows) ? extent : 0;
            i32(io.speculative->last_columns)[j] = j < int(real_rows) ? 0 : -1;
        }
    if (io.dflash) {
        for (int j = 0; j < g; ++j) {
            const bool active                = j < int(real_rows) && extent;
            i32(io.dflash->valid_columns)[j] = active ? p.shape.draft_tokens + 1 : 0;
            i32(io.dflash->proposal_rows)[j] = active;
        }
    }
    if (io.mtp) {
        const auto& m = *io.mtp;
        for (int s = 0; s < int(m.draft_steps.size()); ++s)
            batch(m.draft_steps[s], 1, s < extent ? std::max(base - 1, 0) + s : 0, s < extent,
                  false);
        for (int j = 0; j < g; ++j)
            i32(m.skip_first)[j] = j < int(real_rows) && (depth ? extent != 0 : base == 0);
    }
    p.fill_local_metadata(io.decode, width, c);
    if (io.mtp)
        for (const auto& step : io.mtp->draft_steps) p.fill_local_metadata(step, 1, c);
    auto* configs = static_cast<ops::SamplingConfig*>(p.host(*io.sampling).data);
    for (int j = 0; j < g; ++j) configs[j] = {.temperature = 0, .top_k = 1, .top_p = 1};
    if (io.sanitized_sampling) {
        auto* sanitized = static_cast<ops::SamplingConfig*>(p.host(*io.sanitized_sampling).data);
        for (int j = 0; j < g; ++j)
            sanitized[j] = {.temperature = 1.0f, .top_k = Vocabulary::candidates, .top_p = 1.0f};
    }
    p.upload_region(io.ingress, io.ingress.bytes);
    p.upload_region(io.commit_ingress, io.commit_ingress.bytes);
}
} // namespace ninfer::models::glm5next::detail
