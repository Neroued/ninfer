#include "common/attention/kpool_mla_operands.h"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common::kpool {
namespace {
using Quant = context::KvQuantFormat;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("KPool MLA: invalid ") + what);
}

void tensor(const Tensor& t, DType type, int d, const char* name, int w = 1, int b = 1, int l = 1,
            bool padded = false) {
    require(t.data && is_device_memory(t.memory_kind) && t.dtype == type && t.ne[0] == d &&
                t.ne[1] == w && t.ne[2] == b && t.ne[3] == l && d > 0 && w > 0 && b > 0 && l > 0,
            name);
    if (padded) {
        // Records may be grouped by layer or by row and padded between
        // columns. Validate the occupied byte extent in physical order.
        require(t.nb[0] == 2, name);
        std::array<int, 3> axes{1, 2, 3};
        std::sort(axes.begin(), axes.end(), [&](int a, int b) { return t.nb[a] < t.nb[b]; });
        std::int64_t extent = 2 * d;
        for (int i : axes) {
            if (t.ne[i] == 1) continue;
            require(t.nb[i] >= extent && t.nb[i] % 2 == 0, name);
            extent += (t.ne[i] - 1) * t.nb[i];
        }
    } else
        require(t.is_contiguous(), name);
}

void norm(const Tensor& t, int d, const char* name) {
    tensor(t, t.dtype == DType::FP32 ? DType::FP32 : DType::BF16, d, name);
}

bool factor(QType q) { return q == QType::MXFP8 || q == QType::BF16; }

bool quant(Quant q) { return q == Quant::None || q == Quant::Fp8Group128Ue8m0; }

void geometry(KpoolMlaGeometry g) {
    require(g.valid() && g.query_heads == 64 && g.query_dim == 256 && g.value_dim == 256 &&
                g.latent_dim == 512 && (g.block_tokens == 4 || g.block_tokens == 1),
            "sparse geometry");
}
} // namespace

Batch batch(const Tensor& p, const Tensor& valid, const Tensor& rows,
            const RaggedBatchView* ragged) {
    const int n = ragged ? ragged->total_tokens : p.ne[0], s = ragged ? ragged->num_seqs : p.ne[1];
    const int b = ragged ? 1 : s;
    require(std::int64_t(n) * b <= INT_MAX, "column count");
    tensor(p, DType::I32, n, "positions", b);
    tensor(rows, DType::I32, s, "table rows");
    if (valid.data) tensor(valid, DType::I32, s, "valid columns");
    if (ragged) tensor(ragged->cu_seqlens, DType::I32, s + 1, "sequence offsets");
    return {static_cast<const int*>(p.data),
            static_cast<const int*>(valid.data),
            static_cast<const int*>(rows.data),
            ragged ? static_cast<const int*>(ragged->cu_seqlens.data) : nullptr,
            n,
            s,
            n * b};
}

Track track(const PagedKvTrackView& t, unsigned l, int d) {
    require(t.arena_base.data && is_device_memory(t.arena_base.kind) && t.num_planes &&
                t.residency == context::TrackResidency::DeviceResident && t.cp_size >= 1U &&
                t.cp_rank < t.cp_size && !t.sliding_window_blocks &&
                std::has_single_bit(t.block_tokens) && t.block_tokens >= 4,
            "paged track");
    tensor(t.page_table, DType::I32, t.max_pages_per_seq, "page table", t.page_table.ne[1]);
    const auto& p  = t.planes[0];
    const bool fp8 = p.quant == Quant::Fp8Group128Ue8m0;
    require(l < p.layers && p.leading_extent == unsigned(d) && p.head_extent == 1 &&
                quant(p.quant) && p.dtype == (fp8 ? DType::FP8_E4M3FN : DType::BF16),
            "data plane");
    const auto off = p.offset_bytes + l * p.layer_stride_bytes;
    auto* base     = reinterpret_cast<std::uint8_t*>(t.arena_base.data);
    require(off < t.arena_base.bytes && !(reinterpret_cast<std::uintptr_t>(base + off) % 16),
            "data offset");
    std::uint8_t* scales = nullptr;
    if (fp8) {
        const auto& q = t.planes[1];
        auto so       = q.offset_bytes + l * q.layer_stride_bytes;
        require(t.num_planes >= 2 && l < q.layers && q.leading_extent == unsigned(d / 128) &&
                    (q.dtype == DType::U8 || q.dtype == DType::UE8M0) && so < t.arena_base.bytes &&
                    (d == 128 || so % 16 == 0),
                "scale plane");
        scales = base + so;
    }
    return {base + off,
            scales,
            static_cast<const std::uint32_t*>(t.page_table.data),
            t.page_table.ne[0],
            std::countr_zero(t.block_tokens),
            static_cast<int>(t.cp_rank),
            static_cast<int>(t.cp_size),
            t.arena_base.bytes - off};
}

Tail tail(const KpoolTailStateView& t, int s, bool source, unsigned layers) {
    const auto& a = t.state;
    require(a.arena_base.data && is_device_memory(a.arena_base.kind) && a.num_seqs == s,
            "tail state");
    const auto& offsets = source ? a.src_offsets : a.dst_offsets;
    tensor(offsets, DType::I64, s, "tail offsets");
    Tail result{reinterpret_cast<std::uint8_t*>(a.arena_base.data),
                static_cast<const std::int64_t*>(offsets.data),
                {},
                {}};
    for (int i = 0; i < 2; ++i) {
        const auto& f = i ? t.raw_gates_field : t.raw_keys_field;
        require(f.dtype == DType::BF16 && f.per_layer_bytes >= 768 &&
                    (layers ? layers == f.layers : t.layer_idx < f.layers) &&
                    (f.layers == 1 || f.layer_stride_bytes >= 768) &&
                    f.offset_bytes + (f.layers - 1) * f.layer_stride_bytes + 768 <= a.image_bytes,
                "tail field");
        result.offset[i] = f.offset_bytes + (layers ? 0 : t.layer_idx * f.layer_stride_bytes);
        result.stride[i] = f.layer_stride_bytes;
    }
    return result;
}

void validate_prepare(Batch a, const KpoolMlaPrepareInput& i, const KpoolMlaPrepareParams& p,
                      const KpoolRawRecordWriteView& r, const KpoolMlaPrepareOutput& o, int pool,
                      const Track& latent, const Track& index) {
    require(latent.cp_size >= 1 && latent.cp_rank >= 0 && latent.cp_rank < latent.cp_size &&
                index.cp_size == latent.cp_size && index.cp_rank == latent.cp_rank,
            "CP topology");
    const int n = a.tokens, b = a.cu ? 1 : a.sequences;
    require(std::isfinite(p.rms_epsilon) && p.rms_epsilon > 0 && std::isfinite(p.index_epsilon) &&
                p.index_epsilon > 0,
            "epsilon");
    tensor(i.latent_raw, DType::BF16, 512, "latent", n, b);
    tensor(i.index_key_raw, DType::BF16, 128, "index key", n, b);
    tensor(i.pool_gate_raw, DType::BF16, 128, "gate", n, b);
    norm(p.latent_norm, 512, "latent norm");
    norm(p.index_norm, 128, "index norm");
    norm(p.index_bias, 128, "index bias");
    require(pool == 4 || pool == 1, "pool size");
    tensor(p.pool_ape, DType::BF16, 128, "pool APE", pool);
    if (i.query_raw.data) {
        tensor(i.query_raw, DType::BF16, 1536, "query", n, b);
        norm(p.query_norm, 1536, "query norm");
        tensor(o.query_lowrank, DType::BF16, 1536, "query output", n, b);
    } else
        require(!o.query_lowrank.data && !p.query_norm.data, "query binding");
    if (i.head_coeff_raw.data) {
        tensor(i.head_coeff_raw, DType::BF16, 32, "coefficients", n, b);
        tensor(o.head_coeff, DType::FP32, 32, "coefficient output", n, b);
    } else
        require(!o.head_coeff.data, "coefficient binding");
    if (r.raw_keys.data) {
        const int w = a.cu ? n : r.raw_keys.ne[1];
        tensor(r.raw_keys, DType::BF16, 128, "key records", w, b);
        tensor(r.raw_gates, DType::BF16, 128, "gate records", w, b);
        if (!a.cu)
            tensor(r.offsets, DType::I32, b, "record offsets");
        else
            require(!r.offsets.data, "ragged record offsets");
    } else
        require(!r.raw_gates.data && !r.offsets.data, "record binding");
}

int validate_extract(const KpoolRawRecordReadView& r, const Tensor& accepted, const Tensor& live,
                     const RaggedBatchView* ragged) {
    const int n = ragged ? ragged->total_tokens : r.raw_keys.ne[1], b = r.raw_keys.ne[2],
              l = r.raw_keys.ne[3];
    tensor(r.raw_keys, DType::BF16, 128, "key records", n, b, l, true);
    tensor(r.raw_gates, DType::BF16, 128, "gate records", n, b, l, true);
    if (ragged) {
        // Packed records collapse the sequence and token axes. A singleton
        // row axis can also be retained by a strided layer view.
        require(b == 1 || l == 1, "ragged record layers");
        tensor(ragged->cu_seqlens, DType::I32, ragged->num_seqs + 1, "sequence offsets");
        tensor(ragged->positions, DType::I32, n, "positions");
    } else {
        require(accepted.ne[0] <= b, "accepted row count");
        tensor(accepted, DType::I32, accepted.ne[0], "accepted");
        tensor(r.base_positions, DType::I32, b, "record bases");
        tensor(r.valid_columns, DType::I32, b, "record validity");
        if (live.data) tensor(live, DType::I32, accepted.ne[0], "live rows");
    }
    return ragged && l == 1 ? 2 : 3;
}

void validate_sparse(Batch a, const Tensor& q, const KpoolMlaFactors& f,
                     const SparseBlockSelection& sel, const Tensor& rows, KpoolMlaGeometry g,
                     const Tensor& out, KpoolSparseMlaOptions opt, const Track& latent) {
    geometry(g);
    require(latent.cp_size >= 1 && latent.cp_rank >= 0 && latent.cp_rank < latent.cp_size,
            "CP topology");
    if (latent.cp_size > 1) {
        require(opt.lse_out != nullptr && opt.lse_out->data != nullptr, "CP logsumexp");
    }
    const int n = a.tokens, b = a.cu ? 1 : a.sequences;
    tensor(q, DType::BF16, 256, "query", 64, n, b);
    tensor(out, DType::BF16, 256, "output", 64, n, b);
    for (const auto* w : {&f.key_up, &f.value_up}) {
        require(is_device_memory(w->memory_kind) && w->qdata && w->n == 64 * 256 && w->k == 512 &&
                    factor(w->qtype) &&
                    (w->qtype == QType::BF16
                         ? w->layout == QuantLayout::Contiguous
                         : w->layout == QuantLayout::RowGroupScale && w->scales && w->group == 32),
                "factor");
    }
    if (rows.data) tensor(rows, DType::I32, n, "selection rows", b);
    const int w = rows.data ? sel.block_counts.ne[0] : n,
              h = rows.data ? sel.block_counts.ne[1] : b;
    tensor(sel.block_counts, DType::I32, w, "block counts", h);
    tensor(sel.block_ids, DType::I32, g.selected_blocks, "block IDs", w, h);
    if (sel.selection_end.data) tensor(sel.selection_end, DType::I32, w, "selection ends", h);
    if (opt.lse_out) tensor(*opt.lse_out, DType::FP32, 64, "logsumexp", n, b);
    require(std::isfinite(opt.scale) && opt.scale >= 0, "scale");
}

int split_capacity(int columns, int sms) { return std::clamp(sms / columns, 1, 32); }

std::size_t capacity(KpoolMlaGeometry g, const KpoolMlaKvFormat& fmt, QType key, QType value, int b,
                     int lo, int hi, int sms) {
    geometry(g);
    require(factor(key) && factor(value) && quant(fmt.latent_quant) &&
                std::has_single_bit(fmt.page_tokens) && fmt.page_tokens >= 4,
            "sparse format");
    require(b > 0 && lo > 0 && hi >= lo && sms > 0 && std::int64_t(hi) * b <= INT_MAX,
            "capacity range");
    const int m                = std::min(kWindow, b * hi);
    const std::size_t per_head = 1024 + (fmt.latent_quant == Quant::None ? 0 : 516);
    // An unsplit full window and a split remainder reuse the same memory.
    // Only widths up to half an SM wave need any partials.
    const int split_width = std::min(m, sms / 2);
    const int partials    = std::min(split_width * 32, sms);
    return 64 * std::max(m * per_head, split_width * per_head + partials * 514 * sizeof(float));
}
} // namespace ninfer::ops::common::kpool
