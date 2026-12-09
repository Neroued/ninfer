#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_bank.h"
#include "ops/common/testing/linear/reference.h"
#include "ops/common/testing/moe/reference.h"
#include "ops/common/testing/moe/weight_factory.h"
#include "ops/common/testing/prng.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ninfer::test::moe_util {


inline Tensor make_dev_tensor(DeviceBuffer& buf, DType dtype,
                              std::initializer_list<std::int32_t> shape) {
    std::size_t elems = 1;
    for (std::int32_t d : shape) { elems *= static_cast<std::size_t>(d); }
    return Tensor(buf.span().subspan(0, elems * dtype_size(dtype)), dtype, shape);
}

struct DeviceSyntheticBank {
    ops::common::SyntheticWeightBank host;
    DeviceBuffer dev_buf;
    DeviceBuffer dev_matrix_scales;
    WeightParent dev_parent{};
    WeightBankView dev_bank_view{};
    ExpertMatrixDeviceView dev_matrix_view{};
    Weight dev_single_weight{};

    WeightBankView host_bank_view() const {
        return bind_weight_bank(host.parent, host.bank_layout);
    }

    static DeviceSyntheticBank create(DeviceContext& ctx, QType format, QuantLayout layout,
                                      std::uint64_t matrices, std::uint64_t rows,
                                      std::uint64_t cols, std::uint64_t seed,
                                      float amp = 0.22F) {
        DeviceSyntheticBank out;
        out.host = ops::common::make_synthetic_moe_bank(format, layout, matrices, rows, cols, seed,
                                                        amp);
        out.dev_buf = DeviceBuffer(ctx.device_id(), out.host.storage.size());
        CUDA_CHECK(cudaMemcpy(out.dev_buf.data(), out.host.storage.data(), out.host.storage.size(),
                              cudaMemcpyHostToDevice));
        out.dev_parent             = out.host.parent;
        out.dev_parent.memory_kind = MemoryKind::Device;
        out.dev_parent.device_id   = ctx.device_id();
        out.dev_parent.data        = out.dev_buf.data();
        if (!out.host.matrix_scales.empty()) {
            out.dev_matrix_scales =
                DeviceBuffer(ctx.device_id(), out.host.matrix_scales.size() * sizeof(float));
            CUDA_CHECK(cudaMemcpy(out.dev_matrix_scales.data(), out.host.matrix_scales.data(),
                                  out.host.matrix_scales.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }

        if (matrices >= 1 && layout != QuantLayout::RowScale) {
            out.dev_bank_view   = bind_weight_bank(out.dev_parent, out.host.bank_layout);
            out.dev_matrix_view = device_weight_bank(out.dev_bank_view);
            if (!out.host.matrix_scales.empty()) {
                out.dev_matrix_view.matrix_scales =
                    reinterpret_cast<const float*>(out.dev_matrix_scales.data());
            }
        } else if (layout == QuantLayout::RowScale) {
            out.dev_matrix_view.codes        = out.dev_buf.data();
            out.dev_matrix_view.scales       = out.dev_buf.data() + out.dev_parent.geometry.scale_offset;
            out.dev_matrix_view.code_stride  = rows * out.dev_parent.geometry.code_bytes_per_row;
            out.dev_matrix_view.scale_stride = rows * out.dev_parent.geometry.scale_row_bytes;
            out.dev_matrix_view.format       = format;
            out.dev_matrix_view.layout       = layout;
            out.dev_matrix_view.physical_count = static_cast<std::uint32_t>(matrices);
        }

        if (matrices == 1) {
            WeightView wv;
            wv.shape = {rows, cols};
            wv.parts = {{&out.dev_parent, 0, out.dev_parent.geometry.elements}};
            out.dev_single_weight = native_weight(wv, 1.0F);
        }
        return out;
    }
};

struct CompareMetrics {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cosine  = 1.0;
    int nonfinite  = 0;
};

inline CompareMetrics compare_f64_vs_bf16(const std::vector<double>& ref,
                                          const std::vector<std::uint16_t>& got) {
    CompareMetrics m{};
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(ops::common::bf16_bits_to_float(got[i]));
        const double r = ref[i];
        if (!std::isfinite(g)) {
            ++m.nonfinite;
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > m.max_abs) { m.max_abs = d; }
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
    }
    m.rel_l2 = (ref2 > 1e-18) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    m.cosine = (ref2 > 1e-18 && got2 > 1e-18) ? (dot / (std::sqrt(ref2) * std::sqrt(got2))) : 1.0;
    return m;
}

inline CompareMetrics compare_f64_vs_fp32(const std::vector<double>& ref,
                                          const std::vector<float>& got) {
    CompareMetrics m{};
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g)) {
            ++m.nonfinite;
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > m.max_abs) { m.max_abs = d; }
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
    }
    m.rel_l2 = (ref2 > 1e-18) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    m.cosine = (ref2 > 1e-18 && got2 > 1e-18) ? (dot / (std::sqrt(ref2) * std::sqrt(got2))) : 1.0;
    return m;
}

} // namespace ninfer::test::moe_util
