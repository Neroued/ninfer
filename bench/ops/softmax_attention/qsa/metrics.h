#pragma once

#include "common/roofline.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <span>
#include <sstream>

namespace ninfer::bench::qsa {

inline std::string projection_metrics_csv(std::uint64_t weight_bytes, int n, int k, int tokens,
                                          double elapsed_us) {
    const auto bytes   = weight_bytes + 2ULL * (n + k) * tokens;
    const double flops = 2.0 * n * k * tokens;
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << bytes << ',' << flops << ','
        << bytes / (elapsed_us * 1000) << ',' << flops / (elapsed_us * 1e6) << ','
        << bytes / (kRoofline.memory_gbs * 1000) << ','
        << flops / (kRoofline.bf16_f32_tflops * 1e6);
    return out.str();
}

// Unique semantic payloads per call, independent of CTA tiling and workspace representation.
// The per-query cache sum exposes reuse; neither byte count is measured DRAM traffic.
struct Metrics {
    std::uint64_t live_queries = 0, scoring_queries = 0, candidate_blocks = 0, selected_tokens = 0;
    std::uint64_t qk_flops = 0, pv_flops = 0;
    std::uint64_t read_bytes = 0, write_bytes = 0;
    std::uint64_t kv_read = 0, kv_write = 0, index_read = 0, index_write = 0, record_write = 0;
    std::uint64_t per_query_cache_bytes = 0;
    std::uint64_t completed_blocks = 0, tail_write = 0;

    static constexpr const char* columns =
        "live_queries,scoring_queries,candidate_blocks,selected_tokens,qk_flops,pv_flops,"
        "logical_read_bytes,logical_write_bytes,logical_bytes,kv_read_bytes,kv_write_bytes,"
        "index_read_bytes,index_write_bytes,record_write_bytes,per_query_cache_bytes,"
        "logical_GBps,logical_TFLOps,memory_reference_GBps,bf16_f32_reference_TFLOps,"
        "memory_reference_us,compute_reference_us,roofline_reference_us,mbu_pct,mfu_pct";

    std::string csv(double elapsed_us) const {
        const auto bytes = read_bytes + write_bytes, flops = qk_flops + pv_flops;
        const double memory_us  = bytes / (kRoofline.sustained_read_gbs * 1000.0);
        const double compute_us = flops / (kRoofline.bf16_f32_tflops * 1.0e6);
        std::ostringstream out;
        out << std::fixed << std::setprecision(6) << live_queries << ',' << scoring_queries << ','
            << candidate_blocks << ',' << selected_tokens << ',' << qk_flops << ',' << pv_flops
            << ',' << read_bytes << ',' << write_bytes << ',' << bytes << ',' << kv_read << ','
            << kv_write << ',' << index_read << ',' << index_write << ',' << record_write << ','
            << per_query_cache_bytes << ',' << bytes / (elapsed_us * 1000.0) << ','
            << flops / (elapsed_us * 1.0e6) << ',' << kRoofline.sustained_read_gbs << ','
            << kRoofline.bf16_f32_tflops << ',' << memory_us << ',' << compute_us << ','
            << std::max(memory_us, compute_us) << ',' << 100 * memory_us / elapsed_us << ','
            << 100 * compute_us / elapsed_us;
        return out.str();
    }
};

inline Metrics indexer_metrics(int tokens, std::span<const int> contexts,
                               std::span<const int> lengths, int shared_prefix_tokens,
                               bool packed) {
    Metrics m;
    m.read_bytes  = lengths.size() * sizeof(std::int32_t);
    m.write_bytes = std::uint64_t(tokens) * (packed ? 1 : lengths.size()) * sizeof(std::int32_t);
    int shared_blocks = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        int maximum_scored = 0;
        m.live_queries += lengths[b];
        m.read_bytes += 4ULL * lengths[b];
        for (int t = 0; t < lengths[b]; ++t) {
            const int blocks = (contexts[b] - lengths[b] + t + 1) / 4;
            m.write_bytes += 4ULL * std::min(512, blocks);
            if (blocks <= 512) continue;
            ++m.scoring_queries;
            m.candidate_blocks += blocks;
            maximum_scored = blocks;
        }
        if (maximum_scored) m.read_bytes += 4ULL + 8ULL * ((maximum_scored + 15) / 16);
        const bool shares_prefix = !packed || contexts[b] - lengths[b] >= shared_prefix_tokens;
        const int shared = shares_prefix ? std::min(maximum_scored, shared_prefix_tokens / 4) : 0;
        m.index_read += 256ULL * (maximum_scored - shared);
        shared_blocks = std::max(shared_blocks, shared);
    }
    m.index_read += 256ULL * shared_blocks;
    m.qk_flops              = m.candidate_blocks * 2 * 4 * 128;
    m.per_query_cache_bytes = m.candidate_blocks * 256;
    m.read_bytes += m.index_read + m.scoring_queries * 4 * 128 * 2;
    return m;
}

inline Metrics prepare_metrics(int tokens, int axes, int query_heads, int kv_heads,
                               std::span<const int> bases, std::span<const int> lengths,
                               std::uint64_t kv_token_bytes, bool queries, bool packed,
                               bool update) {
    Metrics m;
    m.read_bytes              = lengths.size() * sizeof(std::int32_t);
    const auto query_elements = queries ? 256 * query_heads + 512 : 0;
    m.write_bytes = std::uint64_t(tokens) * (packed ? 1 : lengths.size()) * query_elements * 2;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        const int n = lengths[b], first = bases[b];
        if (!n) {
            if (update) m.read_bytes += 3 * 128 * 2 + 3 * 4 + 2 * sizeof(std::int64_t);
            continue;
        }
        m.live_queries += n;
        const int blocks = (first + n) / 4 - first / 4;
        m.completed_blocks += blocks;
        m.read_bytes +=
            std::uint64_t(n) * ((query_elements + 512 * kv_heads + 128) * 2 + 4 * (axes + 1));
        m.read_bytes += 8 + 8ULL * ((first + n - 1) / 64 - first / 64 + 1);
        if (first % 4 && (blocks || update)) m.read_bytes += 256ULL * (first % 4) + 12 + 16;
    }
    if (m.live_queries) m.read_bytes += (256 + (queries ? 256 + 128 : 0)) * 2;
    if (m.completed_blocks) m.read_bytes += 128 * 2;
    m.kv_write    = m.live_queries * kv_token_bytes;
    m.index_write = m.completed_blocks * 128 * 2;
    if (update) {
        // Raw records are scratch. The persisted result is one canonical tail per segment.
        m.tail_write = lengths.size() * (3 * 128 * 2 + 3 * 4);
        m.read_bytes += lengths.size() * 2 * sizeof(std::int64_t); // destination field offsets
    } else {
        m.record_write = m.live_queries * (128 * 2 + 3 * 4);
    }
    m.write_bytes += m.kv_write + m.index_write + m.record_write + m.tail_write;
    return m;
}

} // namespace ninfer::bench::qsa
