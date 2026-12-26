#include "ninfer/core/weight_bank.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer {
namespace {

void check_expert(const WeightBankView& bank, std::uint32_t expert) {
    if (!bank.parent || expert >= bank.layout.region.count)
        throw std::out_of_range("weight bank expert is outside its domain");
}

} // namespace

WeightBankLayout describe_weight_bank(const WeightGeometry& g, const WeightBankRegion& r) {
    if (g.shape.size() < 2 || g.layout == QuantLayout::RowPagedG16_4K ||
        g.layout == QuantLayout::RowPagedG32_4K || g.layout == QuantLayout::RowInterleavedMxfp8 ||
        !r.count || !r.rows || r.row_stride < r.rows)
        throw std::invalid_argument("weight bank requires independently addressable matrices");
    const auto total_rows = g.elements / g.shape.back();
    if (r.row_begin >= total_rows || r.rows > total_rows - r.row_begin ||
        (r.count - 1) > (total_rows - r.row_begin - r.rows) / r.row_stride ||
        r.rows > std::numeric_limits<std::int32_t>::max() ||
        g.shape.back() > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("weight bank exceeds its parent or native matrix domain");
    const auto alignment = g.layout == QuantLayout::Csf32 ? 32
                           : g.layout == QuantLayout::BlockScaleK16M128x4 ||
                                   g.layout == QuantLayout::BatchedBlockScaleK16M128x4
                               ? 128
                               : g.scale_block_rows;
    if (r.row_begin % alignment || r.rows % alignment || r.row_stride % alignment)
        throw std::invalid_argument("weight bank splits a scale tile");
    WeightBankLayout out;
    out.region       = r;
    out.format       = g.format;
    out.layout       = g.layout;
    out.columns      = g.shape.back();
    const auto plane = [&](std::uint64_t offset, std::uint64_t bytes, std::uint64_t block) {
        return WeightBankPlane{offset + r.row_begin / block * bytes, r.rows / block * bytes,
                               r.row_stride / block * bytes};
    };
    out.codes = plane(0, g.code_bytes_per_row, 1);
    if (g.layout == QuantLayout::Exl3TileNMajor || g.layout == QuantLayout::Exl3TileKMajor) {
        const auto rows = g.shape[g.shape.size() - 2];
        if (r.row_begin % 128 || r.rows % 128 || r.row_begin % rows + r.rows > rows ||
            (r.count > 1 && r.row_stride % rows) ||
            (g.layout == QuantLayout::Exl3TileKMajor && r.rows != rows))
            throw std::invalid_argument(
                "EXL3 bank splits a Hadamard block or noncontiguous matrix");
        // Each projection owns a separate bank. Even a partial N view retains its
        // complete input transform. K sharding is materialized by slice_tensor.
        const auto suh = out.columns * 2;
        out.high       = {g.high_offset + r.row_begin / rows * suh, suh, r.row_stride / rows * suh};
        out.scales     = plane(g.scale_offset, g.scale_row_bytes, 1);
        return out;
    }
    if (g.high_bytes) out.high = plane(g.high_offset, g.high_bytes_per_row, 1);
    if (g.layout == QuantLayout::Csf32) {
        const auto rows = g.shape[g.shape.size() - 2];
        if (r.rows != rows || r.row_begin % rows || r.row_stride % rows)
            throw std::invalid_argument("CSF bank entries must preserve complete matrix domains");
        const auto& c     = g.csf;
        const auto first  = r.row_begin / rows;
        const auto stride = r.row_stride / rows;
        const auto fixed  = [&](std::uint64_t offset, std::uint64_t bytes) {
            return WeightBankPlane{offset + first * bytes, bytes, stride * bytes};
        };
        out.csf = {fixed(c.bases_offset, rows),
                   fixed(c.nibbles_offset, c.nibble_bytes_per_matrix),
                   fixed(c.offsets_offset, c.offsets_per_matrix * 2),
                   fixed(c.page_bases_offset, c.pages_per_matrix * 4),
                   c.exceptions_offset,
                   c.exception_count};
    } else if (g.scale_bytes) {
        out.scales = plane(g.scale_offset, g.scale_row_bytes, g.scale_block_rows);
    }
    if (g.matrix_scale_count) {
        const auto domain      = g.shape[g.shape.size() - 2];
        const auto last        = r.row_begin + (r.count - 1) * r.row_stride + r.rows - 1;
        const bool same_domain = r.row_begin / domain == last / domain;
        if (r.row_begin % domain + r.rows > domain || (!same_domain && r.row_stride % domain))
            throw std::invalid_argument("weight bank crosses matrix scale domains");
        out.has_matrix_scales   = true;
        out.matrix_scale_begin  = r.row_begin / domain;
        out.matrix_scale_stride = same_domain ? 0 : r.row_stride / domain;
        if (out.matrix_scale_begin >= g.matrix_scale_count ||
            (out.matrix_scale_stride &&
             (g.matrix_scale_count - 1 - out.matrix_scale_begin) / out.matrix_scale_stride <
                 static_cast<std::uint64_t>(r.count - 1))) {
            throw std::invalid_argument("weight bank matrix scales exceed parent domain");
        }
    }
    return out;
}

WeightBankView bind_weight_bank(const WeightParent& parent, const WeightBankLayout& layout) {
    if (!parent.data || layout != describe_weight_bank(parent.geometry, layout.region) ||
        parent.matrix_scales.size() != parent.geometry.matrix_scale_count)
        throw std::invalid_argument("weight bank backing differs from its layout");
    for (const auto value : parent.matrix_scales) {
        if (!std::isfinite(value) || value <= 0)
            throw std::invalid_argument("weight bank scalar must be finite and positive");
    }
    return {&parent, layout};
}

ConstMemorySpan WeightBankView::plane(const WeightBankPlane& plane, std::uint32_t expert) const {
    check_expert(*this, expert);
    if (!plane.expert_bytes) return {nullptr, 0, parent->memory_kind, parent->device_id};
    const auto offset = plane.offset + expert * plane.expert_stride;
    if (offset > parent->geometry.bytes || plane.expert_bytes > parent->geometry.bytes - offset)
        throw std::out_of_range("weight bank plane exceeds its backing");
    return {parent->data + offset, static_cast<std::size_t>(plane.expert_bytes),
            parent->memory_kind, parent->device_id};
}

float WeightBankView::matrix_scale(std::uint32_t expert) const {
    check_expert(*this, expert);
    if (!layout.has_matrix_scales) return 1.0F;
    return parent->matrix_scales[layout.matrix_scale_begin + expert * layout.matrix_scale_stride];
}

Weight matrix_weight(const WeightBankView& bank, std::uint32_t expert, float input_scale) {
    check_expert(bank, expert);
    const auto& r    = bank.layout.region;
    const auto k     = bank.layout.columns;
    const auto begin = (r.row_begin + expert * r.row_stride) * k;
    return native_weight({{r.rows, k}, {{bank.parent, begin, begin + r.rows * k}}}, input_scale);
}

ExpertMatrixDeviceView device_weight_bank(const WeightBankView& bank) {
    if (!bank.parent || !is_device_memory(bank.parent->memory_kind))
        throw std::invalid_argument("device weight bank requires device memory backing");
    const auto& layout = bank.layout;
    ExpertMatrixDeviceView out;
    out.format         = layout.format;
    out.layout         = layout.layout;
    out.physical_count = layout.region.count;
    if (bank.parent->prepared.storage_tag != 0U) {
        const auto& g  = bank.parent->geometry;
        const auto& pm = bank.parent->prepared;
        const auto& r  = layout.region;
        if (g.shape.size() == 2U && pm.slice_kind == PreparedSliceKind::RowBlocked &&
            pm.slice_rows > 0U && r.rows != g.shape[0]) {
            if ((r.row_begin % pm.slice_rows) != 0U || (r.rows % pm.slice_rows) != 0U ||
                (r.row_stride % pm.slice_rows) != 0U) {
                throw std::invalid_argument(
                    "prepared device weight bank requires slice_rows-aligned row entries");
            }
            const auto first_blk = r.row_begin / pm.slice_rows;
            const auto step_blk  = r.row_stride / pm.slice_rows;
            out.codes        = bank.parent->data + pm.code_offset + first_blk * pm.block_code_bytes;
            out.high         = nullptr;
            out.scales       = pm.scale_bytes
                                   ? (bank.parent->data + pm.scale_offset +
                                      first_blk * pm.block_scale_bytes)
                                   : nullptr;
            out.code_stride  = step_blk * pm.block_code_bytes;
            out.high_stride  = 0U;
            out.scale_stride = step_blk * pm.block_scale_bytes;
            out.prepared     = pm;
        } else {
            const auto matrix_rows = g.shape[g.shape.size() - 2];
            if (r.rows != matrix_rows || (r.row_begin % matrix_rows) != 0U ||
                (r.row_stride % matrix_rows) != 0U) {
                throw std::invalid_argument(
                    "prepared device weight bank requires complete matrix entries");
            }
            const auto first_expert = r.row_begin / matrix_rows;
            const auto expert_step  = r.row_stride / matrix_rows;
            out.codes        = bank.parent->data + pm.code_offset + first_expert * pm.code_stride;
            out.high         = nullptr;
            out.scales       = pm.scale_bytes
                                   ? (bank.parent->data + pm.scale_offset +
                                      first_expert * pm.scale_stride)
                                   : nullptr;
            out.code_stride  = expert_step * pm.code_stride;
            out.high_stride  = 0U;
            out.scale_stride = expert_step * pm.scale_stride;
            out.prepared     = pm;
        }
    } else {
        out.codes        = bank.plane(layout.codes, 0).data;
        out.high         = bank.plane(layout.high, 0).data;
        out.scales       = bank.plane(layout.scales, 0).data;
        out.code_stride  = layout.codes.expert_stride;
        out.high_stride  = layout.high.expert_stride;
        out.scale_stride = layout.scales.expert_stride;
    }
    if (layout.has_matrix_scales) {
        const auto& g = bank.parent->geometry;
        if (g.matrix_scale_offset > g.bytes ||
            g.matrix_scale_count > (g.bytes - g.matrix_scale_offset) / sizeof(float)) {
            throw std::out_of_range("device weight bank matrix scales exceed backing");
        }
        out.matrix_scales = reinterpret_cast<const float*>(bank.parent->data + g.matrix_scale_offset) +
                            layout.matrix_scale_begin;
        out.matrix_scale_stride = layout.matrix_scale_stride;
    }
    if (layout.layout == QuantLayout::Csf32) {
        const auto& c = layout.csf;
        out.csf = {csf32_scale_view(*bank.parent, layout.matrix_scale_begin), c.bases.expert_stride,
                   c.nibbles.expert_stride, c.offsets.expert_stride, c.page_bases.expert_stride};
    }
    return out;
}

ExpertBankDeviceView device_expert_bank(const WeightBankView& gate_up, const WeightBankView& down) {
    if (!gate_up.parent || !down.parent ||
        gate_up.parent->memory_kind != down.parent->memory_kind ||
        gate_up.parent->device_id != down.parent->device_id ||
        gate_up.layout.region.count != down.layout.region.count)
        throw std::invalid_argument("expert bank matrices differ in device or count");
    return {device_weight_bank(gate_up), device_weight_bank(down), gate_up.layout.region.count,
            gate_up.parent->memory_kind, gate_up.parent->device_id, {}};
}

ExpertBankDeviceView device_expert_bank(const WeightBankView& gate, const WeightBankView& up,
                                        const WeightBankView& down) {
    if (!gate.parent || !up.parent || !down.parent ||
        gate.parent->memory_kind != up.parent->memory_kind ||
        gate.parent->memory_kind != down.parent->memory_kind ||
        gate.parent->device_id != up.parent->device_id ||
        gate.parent->device_id != down.parent->device_id ||
        gate.layout.region.count != up.layout.region.count ||
        gate.layout.region.count != down.layout.region.count)
        throw std::invalid_argument("split expert bank matrices differ in device or count");
    return {device_weight_bank(gate), device_weight_bank(down), gate.layout.region.count,
            gate.parent->memory_kind, gate.parent->device_id, device_weight_bank(up)};
}

ExpertMatrixEntryLayout plan_expert_matrix(LayoutBuilder& builder, const WeightBankLayout& matrix) {
    if (matrix.layout == QuantLayout::Csf32)
        throw std::invalid_argument("CSF expert storage uses a compact bank and shared exceptions");
    const auto add = [&](const WeightBankPlane& plane) {
        return plane.expert_bytes ? builder.add(plane.expert_bytes, 16, "expert plane")
                                  : LayoutRegion{};
    };
    return {add(matrix.codes), add(matrix.high), add(matrix.scales)};
}

ExpertMatrixDeviceView indexed_weight_matrix(const WeightParent& parent,
                                             const std::uint64_t* offsets,
                                             const float* matrix_scales, ConstMemorySpan storage) {
    const auto& g = parent.geometry;
    if (!parent.data || !is_device_memory(parent.memory_kind) || !offsets ||
        parent.memory_kind != storage.kind || parent.device_id != storage.device_id ||
        g.shape.size() != 2 || g.layout == QuantLayout::Csf32)
        throw std::invalid_argument("indexed expert matrix requires a resident encoded matrix");
    ExpertMatrixDeviceView out;
    out.codes               = parent.data;
    out.high                = g.high_bytes ? parent.data + g.high_offset : nullptr;
    out.scales              = g.scale_bytes ? parent.data + g.scale_offset : nullptr;
    out.offsets             = offsets;
    out.matrix_scales       = matrix_scales;
    out.matrix_scale_stride = matrix_scales ? 1U : 0U;
    out.indexed_storage     = storage;
    out.format              = g.format;
    out.layout              = g.layout;
    return out;
}

} // namespace ninfer
