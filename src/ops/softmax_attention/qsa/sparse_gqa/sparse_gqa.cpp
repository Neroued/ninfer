#include "ninfer/ops/qsa.h"
#include "core/layout.h"
#include "ops/common/host/graph_profile.h"
#include "ops/softmax_attention/qsa/geometry.h"
#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"
#include "ops/softmax_attention/qsa/validation.h"

#include <vector>

namespace ninfer::ops {
namespace {
using namespace detail::qsa;

void validate_profile(KvCacheStorage storage, int query_heads, int kv_heads, int batch, int lo,
                      int hi, int sms) {
    constexpr ViewValidation v{"qsa_sparse_gqa"};
    v.require(is_registered_head_geometry({query_heads, kv_heads}), "query/KV heads");
    v.require(
        storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
            storage == KvCacheStorage::Int8Group64 || storage == KvCacheStorage::Nvfp4Group16 ||
            storage == KvCacheStorage::Fp8KeyNvfp4Value,
        "cache storage");
    v.require(lo > 0 && hi >= lo && batch >= 1, "T/B interval");
    v.require(sms > 0, "SM count");
}

struct WorkspaceLayout {
    TensorRegion numerator, maximum, sum, union_tiles;
    std::size_t bytes = 0;
};

WorkspaceLayout workspace_layout(int tokens, int batch, int query_heads, SparseGqaPlan plan) {
    LayoutBuilder builder;
    WorkspaceLayout layout{};
    if (plan.partial) {
        const int parts  = batch * std::max(plan.splits, plan.natural_splits);
        layout.numerator = builder.add_tensor(DType::FP32, {256, query_heads, tokens, parts}, 256,
                                              "QSA numerator");
        layout.maximum =
            builder.add_tensor(DType::FP32, {query_heads, tokens, parts}, 256, "QSA maximum");
        layout.sum = builder.add_tensor(DType::FP32, {query_heads, tokens, parts}, 256, "QSA sum");
    }
    if (plan.instance == SparseGqaInstance::BlockUnion) {
        const int n =
            int(std::min<std::int64_t>(std::int64_t(tokens) * batch, kSparseGqaUnionWindow));
        const int groups   = sparse_gqa_union_rows(tokens) ? batch * sparse_gqa_union_groups(tokens)
                                                           : sparse_gqa_union_groups(n);
        layout.union_tiles = builder.add_tensor(
            DType::U8, {int(sizeof(SparseGqaUnionTile)), groups}, 256, "QSA block union");
    }
    layout.bytes = builder.finish(1);
    return layout;
}

struct PackedWindow {
    SparseGqaPlan plan{};
    WorkspaceLayout layout{};
};

struct PackedRun {
    int begin = 0, tokens = 0;
    int direct_segment = -1;
    int width          = 0;
    PackedWindow full, tail;
};

PackedWindow packed_window(KvCacheStorage storage, int query_heads, int kv_heads,
                           ContextBucket bucket, int width, int total_tokens, int segments,
                           int sms) {
    if (!width) return {};
    const auto plan = select_sparse_gqa_packed_window_plan(storage, width, total_tokens, segments,
                                                           {query_heads, kv_heads}, bucket, sms);
    return {plan, workspace_layout(width, 1, query_heads, plan)};
}

PackedWindow direct_segment(KvCacheStorage storage, HeadCounts heads, ContextBucket bucket, int n,
                            int sms) {
    auto plan = select_sparse_gqa_plan(storage, n, 1, heads, bucket, sms);
    if (plan.instance != SparseGqaInstance::BlockUnion) {
        plan.splits         = 1;
        plan.natural_splits = 0;
        plan.partial        = false;
    }
    plan.merge_node = plan.partial;
    return {plan, workspace_layout(n, 1, heads.query, plan)};
}

SparseGqaWorkspace bind_workspace(MemorySpan storage, const WorkspaceLayout& layout) {
    if (!layout.bytes) return {};
    const auto bind = [&](const TensorRegion& field) {
        return field.region.bytes ? field.bind(storage) : Tensor{};
    };
    return {bind(layout.numerator), bind(layout.maximum), bind(layout.sum),
            bind(layout.union_tiles)};
}
} // namespace

std::size_t qsa_sparse_gqa_workspace_capacity_bytes(KvCacheStorage storage, int query_heads,
                                                    int kv_heads, ContextBucketRange buckets,
                                                    int batch, int lo, int hi, int sms) {
    buckets.validate(ContextBucket::M1, "qsa_sparse_gqa");
    validate_profile(storage, query_heads, kv_heads, batch, lo, hi, sms);
    std::size_t maximum = 0;
    // Split workspace can shrink as query parallelism grows. Beyond the direct-output
    // threshold only the bounded union descriptor array can grow.
    const HeadCounts heads{query_heads, kv_heads};
    const auto partial_end = (sparse_gqa_direct_queries(heads, sms) - 1) / batch;
    const auto verify_end =
        heads == EightHeadGeometry::counts ? 2 * SparseGqaUnionTile::queries : 0;
    const auto end = std::min<std::int64_t>(hi, std::max<std::int64_t>(partial_end, verify_end));
    buckets.for_each([&](ContextBucket bucket) {
        const auto last =
            select_sparse_gqa_plan(storage, hi, batch, {query_heads, kv_heads}, bucket, sms);
        maximum = std::max(maximum, workspace_layout(hi, batch, query_heads, last).bytes);
        for (std::int64_t t = lo; t <= end; ++t) {
            const auto plan = select_sparse_gqa_plan(storage, int(t), batch,
                                                     {query_heads, kv_heads}, bucket, sms);
            maximum = std::max(maximum, workspace_layout(int(t), batch, query_heads, plan).bytes);
        }
    });
    return maximum;
}

OpGraphProfile qsa_sparse_gqa_graph_profile(KvCacheStorage storage, int query_heads, int kv_heads,
                                            ContextBucket bucket, int batch, int tokens, int sms) {
    ContextBucketRange{bucket}.validate(ContextBucket::M1, "qsa_sparse_gqa");
    validate_profile(storage, query_heads, kv_heads, batch, tokens, tokens, sms);
    const auto plan =
        select_sparse_gqa_plan(storage, tokens, batch, {query_heads, kv_heads}, bucket, sms);
    const auto layout = workspace_layout(tokens, batch, query_heads, plan);
    const auto flags =
        std::uint64_t(plan.instance) | (std::uint64_t(plan.partial) << 8) |
        (std::uint64_t(plan.direct_single) << 9) | (std::uint64_t(plan.delay_softmax) << 10) |
        (std::uint64_t(plan.merge_node) << 11) | (std::uint64_t(plan.reuse_buffer) << 12);
    std::array<std::uint64_t, 22> words{std::uint64_t(storage),
                                        std::uint64_t(query_heads),
                                        std::uint64_t(kv_heads),
                                        std::uint64_t(batch),
                                        std::uint64_t(tokens),
                                        std::uint64_t(sms),
                                        std::uint64_t(plan.key_rows),
                                        std::uint64_t(plan.splits),
                                        std::uint64_t(plan.natural_splits),
                                        std::uint64_t(plan.min_split_tiles),
                                        flags,
                                        layout.bytes,
                                        layout.numerator.region.offset,
                                        layout.numerator.region.bytes,
                                        layout.maximum.region.offset,
                                        layout.maximum.region.bytes,
                                        layout.sum.region.offset,
                                        layout.sum.region.bytes};
    std::size_t at             = 18;
    const auto append_launches = [&](int width) {
        for (const bool vector_cache : {false, true}) {
            words[at++] =
                sparse_gqa_launch_signature(storage, {query_heads, kv_heads}, bucket, plan,
                                            {tokens, batch, width, sms, vector_cache});
        }
    };
    const auto queries = std::int64_t(tokens) * batch;
    const int slab     = sparse_gqa_slab(plan);
    append_launches(int(std::min<std::int64_t>(queries, slab)));
    if (queries > slab && queries % slab) append_launches(int(queries % slab));
    return detail::make_op_graph_profile(words);
}

namespace {
void sparse_gqa(const Tensor& query, const Tensor& gate, const ConstPagedKVBatchLayerView& cache,
                const QsaBatchView& batch, const QsaBlockSelection& selected, ContextBucket bucket,
                MemoryArena& workspace, Tensor& out, CudaExecutionView execution,
                const RaggedSequenceView* ragged = nullptr) {
    ContextBucketRange{bucket}.validate(ContextBucket::M1, "qsa_sparse_gqa");
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("QSA workspace belongs to another device");
    }
    const detail::qsa::ViewValidation v{"qsa_sparse_gqa", execution.device()};
    const int tokens = query.ne[2], rows = query.ne[3];
    const int query_heads = query.ne[1], kv_heads = cache.num_kv_heads;
    const int sms = execution.multiprocessor_count();
    validate_profile(cache.storage, query_heads, kv_heads, rows, tokens, tokens, sms);
    v.dense(query, DType::BF16, {256, query_heads, tokens, rows}, 16, "query");
    v.dense(gate, DType::BF16, {256, query_heads, tokens, rows}, 16, "gate");
    v.dense(out, DType::BF16, {256, query_heads, tokens, rows}, 16, "output");
    v.require(cache.head_dim == 256, "cache geometry");
    const auto layout = paged_kv_storage_layout(cache.storage, 256);
    const auto plane  = [&](const ConstPagedPlaneView& data, const ConstPagedPlaneView& scales,
                           PagedKVVectorLayout format) {
        common::operand::paged_plane(
            data, format.data_dtype, {format.data_leading_extent, 64, kv_heads},
            dtype_size(format.data_dtype), "qsa_sparse_gqa", "cache data", execution.device());
        common::operand::same_paged_records(cache.k_pages, data, "qsa_sparse_gqa", "cache");
        v.require(data.records.page_tokens == 64 && data.plane.geometry.tokens_per_row == 1,
                   "record geometry");
        if (format.has_scale()) {
            common::operand::paged_plane(scales, format.scale_dtype,
                                          {format.scale_leading_extent, 64, kv_heads},
                                          dtype_size(format.scale_dtype), "qsa_sparse_gqa",
                                          "cache scales", execution.device());
            common::operand::same_paged_records(data, scales, "qsa_sparse_gqa", "scales");
        } else {
            v.require(!scales.data(), "absent scales");
        }
    };
    plane(cache.k_pages, cache.k_scale_pages, layout.key);
    plane(cache.v_pages, cache.v_scale_pages, layout.value);
    v.dense(batch.positions, DType::I32, {tokens, rows, 1, 1}, 4, "positions");
    v.metadata(batch.valid_columns, ragged ? ragged->num_seqs() : rows, "valid columns");
    v.metadata(batch.table_rows, ragged ? ragged->num_seqs() : rows, "table rows");
    v.dense(selected.block_ids, DType::I32, {512, tokens, rows, 1}, 4, "block ids");
    v.dense(selected.block_counts, DType::I32, {tokens, rows, 1, 1}, 4, "block counts");
    const Tensor* inputs[]{&query,
                           &gate,
                           &cache.k_pages.records.page_offsets,
                           &batch.positions,
                           &batch.valid_columns,
                           &batch.table_rows,
                           &selected.block_ids,
                           &selected.block_counts,
                           ragged ? &ragged->cu_seqlens : nullptr,
                           ragged ? &ragged->token_to_seq : nullptr};
    for (const auto* input : inputs)
        if (input && input->data) v.require(!v.overlap(out, *input), "output/input overlap");
    const auto check_scratch = [&](const SparseGqaWorkspace& scratch) {
        for (const auto* work :
             {&scratch.numerator, &scratch.maximum, &scratch.sum, &scratch.union_tiles}) {
            if (!work->data) continue;
            v.require(!v.overlap(*work, out), "workspace/output overlap");
            for (const auto* input : inputs)
                if (input && input->data)
                    v.require(!v.overlap(*work, *input), "workspace/input overlap");
        }
    };
    auto scope = workspace.scope();
    if (!ragged || ragged->num_seqs() == 1) {
        const auto plan    = select_sparse_gqa_plan(cache.storage, tokens, rows,
                                                    {query_heads, kv_heads}, bucket, sms);
        const auto layout  = workspace_layout(tokens, rows, query_heads, plan);
        const auto storage = layout.bytes ? workspace.alloc_bytes(layout.bytes, 256) : MemorySpan{};
        const auto scratch = bind_workspace(storage, layout);
        check_scratch(scratch);
        launch_sparse_gqa(query, gate, cache, batch, selected, bucket, plan, scratch, out,
                          execution);
        return;
    }

    const auto offsets = ragged->host_cu_seqlens;
    const int cutoff   = sparse_gqa_long_direct_tokens(bucket);
    PackedRun first;
    std::vector<PackedRun> remaining;
    std::size_t peak  = 0;
    const auto append = [&](PackedRun run) {
        peak = std::max({peak, run.full.layout.bytes, run.tail.layout.bytes});
        if (!first.tokens)
            first = run;
        else
            remaining.push_back(run);
    };
    const auto append_short = [&](int first_segment, int end_segment, bool peeled) {
        if (first_segment == end_segment) return;
        const auto windows =
            sparse_gqa_packed_windows(cache.storage, {query_heads, kv_heads}, bucket, peeled);
        const int count = end_segment - first_segment;
        const int n     = offsets[end_segment] - offsets[first_segment];
        if (windows.use_union(n, count)) {
            const auto shared =
                select_sparse_gqa_plan(cache.storage, n, 1, {query_heads, kv_heads}, bucket, sms);
            append({offsets[first_segment],
                    n,
                    -1,
                    n,
                    {shared, workspace_layout(n, 1, query_heads, shared)},
                    {}});
            return;
        }
        const int width = std::min(n, windows.limit(n, count));
        append({offsets[first_segment], n, -1, width,
                packed_window(cache.storage, query_heads, kv_heads, bucket, width, n, count, sms),
                packed_window(cache.storage, query_heads, kv_heads, bucket, n % width, n, count,
                              sms)});
    };
    int short_begin = 0;
    if (cutoff) {
        for (int s = 0; s < ragged->num_seqs(); ++s) {
            const int n = offsets[s + 1] - offsets[s];
            if (n < cutoff) continue;
            append_short(short_begin, s, true);
            append({offsets[s],
                    n,
                    s,
                    n,
                    direct_segment(cache.storage, {query_heads, kv_heads}, bucket, n, sms),
                    {}});
            short_begin = s + 1;
        }
    }
    append_short(short_begin, ragged->num_seqs(), short_begin != 0);

    const auto storage      = peak ? workspace.alloc_bytes(peak, 256) : MemorySpan{};
    const auto validate_run = [&](const PackedRun& run) {
        check_scratch(bind_workspace(storage, run.full.layout));
        check_scratch(bind_workspace(storage, run.tail.layout));
    };
    validate_run(first);
    for (const auto& run : remaining) validate_run(run);

    const auto launch_run = [&](const PackedRun& run) {
        if (run.direct_segment >= 0) {
            const int s = run.direct_segment, begin = run.begin, n = run.tokens;
            const QsaBatchView single{batch.positions.slice(0, begin, n),
                                      batch.valid_columns.slice(0, s, 1),
                                      batch.table_rows.slice(0, s, 1)};
            const QsaBlockSelection blocks{selected.block_ids.slice(1, begin, n),
                                           selected.block_counts.slice(0, begin, n)};
            auto destination = out.slice(2, begin, n);
            launch_sparse_gqa(query.slice(2, begin, n), gate.slice(2, begin, n), cache, single,
                              blocks, bucket, run.full.plan,
                              bind_workspace(storage, run.full.layout), destination, execution);
            return;
        }
        const auto full = bind_workspace(storage, run.full.layout);
        const auto tail = bind_workspace(storage, run.tail.layout);
        for (std::int64_t offset = 0; offset < run.tokens; offset += run.width) {
            const auto n        = int(std::min<std::int64_t>(run.width, run.tokens - offset));
            const bool complete = n == run.width;
            launch_sparse_gqa(query, gate, cache, batch, selected, bucket,
                              complete ? run.full.plan : run.tail.plan, complete ? full : tail, out,
                              execution, &ragged->token_to_seq, run.begin + offset, n);
        }
    };
    launch_run(first);
    for (const auto& run : remaining) launch_run(run);
}
} // namespace

void qsa_sparse_gqa(const Tensor& query, const Tensor& gate,
                    const ConstPagedKVBatchLayerView& cache, const QsaBatchView& batch,
                    const QsaBlockSelection& selected, ContextBucket bucket, MemoryArena& workspace,
                    Tensor& out, CudaExecutionView execution) {
    sparse_gqa(query, gate, cache, batch, selected, bucket, workspace, out, execution);
}

std::size_t qsa_sparse_gqa_ragged_workspace_capacity_bytes(KvCacheStorage storage, int query_heads,
                                                           int kv_heads, ContextBucketRange buckets,
                                                           int min_tokens, int max_tokens,
                                                           int min_segments, int max_segments,
                                                           int sm_count) {
    (void)common::operand::ragged_envelope(min_tokens, max_tokens, min_segments, max_segments,
                                           "qsa_sparse_gqa");
    buckets.validate(ContextBucket::M1, "qsa_sparse_gqa");
    validate_profile(storage, query_heads, kv_heads, 1, min_tokens, max_tokens, sm_count);
    std::size_t peak =
        min_segments == 1
            ? qsa_sparse_gqa_workspace_capacity_bytes(storage, query_heads, kv_heads, buckets, 1,
                                                      min_tokens, max_tokens, sm_count)
            : 0;
    if (max_segments == 1 || max_tokens < 2) return peak;

    buckets.for_each([&](ContextBucket bucket) {
        const auto windows   = sparse_gqa_packed_windows(storage, {query_heads, kv_heads}, bucket);
        const int cutoff     = sparse_gqa_long_direct_tokens(bucket);
        const auto max_short = std::int64_t(cutoff ? cutoff - 1 : std::numeric_limits<int>::max());
        constexpr auto pivot = SparseGqaPackedWindows::kLongSegment;
        const auto take      = [&](int width, int tokens, int segments) {
            peak = std::max(peak, packed_window(storage, query_heads, kv_heads, bucket, width,
                                                     tokens, segments, sm_count)
                                           .layout.bytes);
        };
        const auto window_period = [&](int period, std::int64_t lo, std::int64_t hi) {
            lo = std::max<std::int64_t>(lo, kSparseGqaPackedSkewQueries + 1);
            if (hi < lo) return;
            const auto last_partial =
                sparse_gqa_direct_queries({query_heads, kv_heads}, sm_count) - 1;
            const auto end = std::min<std::int64_t>({period, hi, last_partial});
            for (int width = 1; width <= end; ++width) {
                // A full window is witnessed by any total at least as large as
                // the period. For a remainder use the greatest matching total.
                const auto n = width == period ? hi : hi - (hi - width) % period;
                // Above the small-run cutoff, the split plan depends only on width.
                if (n >= lo) take(width, static_cast<int>(n), 1);
            }
        };

        const int lo_segments = std::max(2, min_segments);
        const int lo_tokens   = std::max(min_tokens, lo_segments);
        const auto hi_tokens  = std::min<std::int64_t>(max_tokens, max_segments * max_short);
        for (int n = lo_tokens; n <= std::min<std::int64_t>(hi_tokens, kSparseGqaPackedSkewQueries);
             ++n)
            for (int s = lo_segments; s <= std::min(n, max_segments); ++s) take(n, n, s);

        // In a mean-length band [a,b), feasible run lengths satisfy
        // s*a <= n < s*b and n <= s*max_short. A peeled neighbor can absorb
        // surplus tokens after one token per remaining required segment.
        const auto run_band = [&](SparseGqaPackedWindows policy, int a, std::int64_t b,
                                  std::int64_t lo, std::int64_t hi, int min_s, int max_s,
                                  std::int64_t spare) {
            lo = std::max(lo, std::int64_t(min_s) * a);
            hi = std::min({hi, std::int64_t(max_s) * b - 1, max_s * max_short});
            if (a > 1 && spare >= 0) hi = std::min(hi, spare + spare / (a - 1));
            if (hi < lo) return;
            if (policy.union_min_tokens && a >= SparseGqaPackedWindows::kUnionMean) {
                const auto first = std::max<std::int64_t>(lo, policy.union_min_tokens);
                if (first <= hi)
                    peak = std::max(peak, qsa_sparse_gqa_workspace_capacity_bytes(
                                              storage, query_heads, kv_heads, bucket, 1, int(first),
                                              int(hi), sm_count));
                hi = std::min<std::int64_t>(hi, policy.union_min_tokens - 1);
            }
            window_period(a >= pivot ? policy.long_width : policy.short_width, lo, hi);
        };
        const auto bands = [&](SparseGqaPackedWindows policy, std::int64_t lo, std::int64_t hi,
                               int min_s, int max_s, std::int64_t spare) {
            constexpr auto mean = SparseGqaPackedWindows::kUnionMean;
            if (policy.union_min_tokens) {
                run_band(policy, 1, mean, lo, hi, min_s, max_s, spare);
                run_band(policy, mean, pivot, lo, hi, min_s, max_s, spare);
            } else {
                run_band(policy, 1, pivot, lo, hi, min_s, max_s, spare);
            }
            run_band(policy, pivot, max_short + 1, lo, hi, min_s, max_s, spare);
        };
        bands(windows, lo_tokens, hi_tokens, lo_segments, max_segments, -1);
        if (!cutoff) return;

        const int min_other  = std::max(1, min_segments - 1);
        const int direct_max = max_tokens - min_other;
        if (direct_max < cutoff) return;
        // Every length in this interval can be witnessed with a second segment.
        // Once all partitions write directly, the descriptor grows to its bounded maximum.
        const HeadCounts heads{query_heads, kv_heads};
        const auto measure_direct = [&](int n) {
            peak = std::max(peak, direct_segment(storage, heads, bucket, n, sm_count).layout.bytes);
        };
        measure_direct(direct_max);
        const auto end =
            std::min<std::int64_t>(direct_max, sparse_gqa_direct_queries(heads, sm_count) - 1);
        for (int n = cutoff; n <= end; ++n) measure_direct(n);

        const int budget = max_tokens - cutoff, max_run_segments = max_segments - 1;
        const auto max_run = std::min<std::int64_t>(budget, max_run_segments * max_short);
        for (int n = 1; n <= std::min<std::int64_t>(max_run, kSparseGqaPackedSkewQueries); ++n) {
            const int min_run_segments = std::max(1, min_other - (budget - n));
            for (int s = min_run_segments; s <= std::min(n, max_run_segments); ++s) take(n, n, s);
        }
        bands(sparse_gqa_packed_windows(storage, heads, bucket, true), 1, max_run, 1,
              max_run_segments, budget - min_other);
    });
    return peak;
}

void qsa_sparse_gqa(const Tensor& query, const Tensor& gate,
                    const ConstPagedKVBatchLayerView& cache, const QsaRaggedBatchView& batch,
                    const QsaBlockSelection& selected, ContextBucket bucket, MemoryArena& workspace,
                    Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "qsa_sparse_gqa";
    const auto& seq          = batch.ragged;
    const auto device        = execution.device();
    operand::ragged_batch(seq, batch.positions, batch.table_rows, op, device);
    const int n = seq.total_tokens(), h = query.ne[1];
    for (const auto* t : std::array<const Tensor*, 3>{&query, &gate, &out})
        operand::tensor(*t, DType::BF16, {256, h, n}, 16, op, "activation", device);
    operand::tensor(selected.block_ids, DType::I32, {512, n}, 4, op, "block ids", device);
    operand::tensor(selected.block_counts, DType::I32, {n}, 4, op, "block counts", device);
    const QsaBatchView flat{batch.positions, seq.seq_lengths, batch.table_rows};
    sparse_gqa(query, gate, cache, flat, selected, bucket, workspace, out, execution, &seq);
}

} // namespace ninfer::ops
