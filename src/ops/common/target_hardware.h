#pragma once

#include "ninfer/context/types.h"
#include "ninfer/types.h"

#include <cstddef>
#include <span>

namespace ninfer::ops::common {

// Pure chip physical hardware profile shared across ALL L1 op domains (linear, attention,
// linear_attention, moe, comm) and benchmark harnesses. Measured physical constants only;
// domain-specific empirical efficiencies live in targets/<target>/<domain>/.
struct ChipHardwareProfile {
    const char* name              = "unknown";
    int sm_count                  = 1;
    std::size_t l2_bytes          = 16ULL << 20;
    std::size_t smem_per_sm_bytes = 99ULL << 10;
    double dram_spec_gbps         = 0.0; // 0.0 -> defaults to hbm_bw_gbps in bench reporting
    double hbm_bw_gbps            = 1000.0;
    double hbm_write_bw_gbps      = 0.0; // 0.0 -> symmetric with hbm_bw_gbps
    double l2_bw_gbps             = 4000.0;
    double bw_sat_fraction        = 0.35;
    double bf16_tflops            = 100.0;
    double fp8_tflops             = 200.0;
    double mxfp8_tflops           = 200.0;
    double fp4_tflops             = 400.0;
    double int8_tflops            = 0.0;
    double sm_clock_ghz           = 0.0; // 0.0 -> static SKU clock
    double launch_overhead_us     = 3.0;
};

struct LinearFormatSupport {
    QType qtype        = QType::BF16;
    QuantLayout layout = QuantLayout::Contiguous;
};

struct AttentionKvSupport {
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
};

// Declarative static capabilities exported by each target's hw_profile.cpp so tests and benches
// probe supported formats cleanly without vendor #ifdefs or warp_size heuristics.
struct TargetCapabilities {
    std::span<const LinearFormatSupport> linear_formats{};
    std::span<const LinearFormatSupport> moe_formats{};
    std::span<const QType> embedding_qtypes{};
    std::span<const QType> kv_materialize_qtypes{};
    std::span<const AttentionKvSupport> attention_kv_formats{};
    bool has_fused_bf16_swiglu = false;
    bool has_sparse_attention  = false;
    bool has_hc_ple            = false;

    [[nodiscard]] bool supports_linear(QType qtype, QuantLayout layout) const noexcept {
        for (const auto& f : linear_formats) {
            if (f.qtype == qtype && f.layout == layout) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_linear_qtype(QType qtype) const noexcept {
        for (const auto& f : linear_formats) {
            if (f.qtype == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_moe(QType qtype, QuantLayout layout) const noexcept {
        for (const auto& f : moe_formats) {
            if (f.qtype == qtype && f.layout == layout) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_moe_qtype(QType qtype) const noexcept {
        for (const auto& f : moe_formats) {
            if (f.qtype == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_embedding(QType qtype) const noexcept {
        for (const auto qt : embedding_qtypes) {
            if (qt == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_kv_materialize(QType qtype) const noexcept {
        for (const auto qt : kv_materialize_qtypes) {
            if (qt == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_attention_kv(context::KvQuantFormat k_quant,
                                             context::KvQuantFormat v_quant) const noexcept {
        for (const auto& f : attention_kv_formats) {
            if (f.k_quant == k_quant && f.v_quant == v_quant) { return true; }
        }
        return false;
    }
};

// Target-implemented hooks (provided by ninfer_ops_target_hw in src/ops/targets/<T>/hw_profile.cpp).
[[nodiscard]] const ChipHardwareProfile& target_chip_profile(int device_id = 0) noexcept;
[[nodiscard]] const TargetCapabilities& target_capabilities() noexcept;

} // namespace ninfer::ops::common
