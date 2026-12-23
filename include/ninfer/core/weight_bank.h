#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer {

inline constexpr std::uint64_t kExpertAbsentOffset = UINT64_MAX;

struct ExpertMatrixEntryLayout {
    LayoutRegion codes, high, scales;
    friend bool operator==(const ExpertMatrixEntryLayout&,
                           const ExpertMatrixEntryLayout&) = default;
};

struct ExpertBankId {
    std::uint32_t index = UINT32_MAX;
    friend bool operator==(ExpertBankId, ExpertBankId) = default;
};

struct ExpertKey {
    ExpertBankId bank;
    std::uint32_t expert = 0;
    friend bool operator==(ExpertKey, ExpertKey) = default;
};

// Rows are measured in the flattened parent, preserving its last (K) axis.
struct WeightBankRegion {
    std::uint64_t row_begin  = 0;
    std::uint32_t count      = 0;
    std::uint64_t rows       = 0;
    std::uint64_t row_stride = 0;

    friend bool operator==(const WeightBankRegion&, const WeightBankRegion&) = default;
};

struct WeightBankPlane {
    std::uint64_t offset        = 0;
    std::uint64_t expert_bytes  = 0;
    std::uint64_t expert_stride = 0;

    friend bool operator==(const WeightBankPlane&, const WeightBankPlane&) = default;
};

struct Csf32BankLayout {
    WeightBankPlane bases, nibbles, offsets, page_bases;
    std::uint64_t exceptions_offset = 0, exception_count = 0;
    friend bool operator==(const Csf32BankLayout&, const Csf32BankLayout&) = default;
};

// Pointer-free description. Plane offsets refer to the original encoded parent.
struct WeightBankLayout {
    WeightBankRegion region;
    QType format          = QType::BF16;
    QuantLayout layout    = QuantLayout::Contiguous;
    std::uint64_t columns = 0;
    WeightBankPlane codes, high, scales;
    std::uint64_t matrix_scale_begin  = 0;
    std::uint64_t matrix_scale_stride = 0;
    bool has_matrix_scales            = false;
    Csf32BankLayout csf;

    friend bool operator==(const WeightBankLayout&, const WeightBankLayout&) = default;
};

// Borrows immutable backing and Host matrix-scale metadata from the model.
struct WeightBankView {
    const WeightParent* parent = nullptr;
    WeightBankLayout layout;

    [[nodiscard]] ConstMemorySpan plane(const WeightBankPlane& plane, std::uint32_t expert) const;
    // Returns the identity when the representation has no matrix scalar.
    [[nodiscard]] float matrix_scale(std::uint32_t expert) const;
};

struct ExpertBankSource {
    WeightBankView gate_up;
    WeightBankView down;
    // Optional for CPU-only math and resident device banks; GPU offload requires mapped host views.
    MappedHostView gate_up_upload;
    MappedHostView down_upload;
};

struct Csf32BankDeviceView {
    Csf32ScaleView first;
    std::uint64_t bases_stride = 0, nibbles_stride = 0;
    std::uint64_t offsets_stride = 0, page_bases_stride = 0;
};

// Affine planes use base + physical_expert * stride; expert_indices optionally maps
// logical IDs to physical slots. Indexed storage uses offsets[logical_expert] instead.
struct ExpertMatrixDeviceView {
    const std::byte* codes            = nullptr;
    const std::byte* high             = nullptr;
    const std::byte* scales           = nullptr;
    std::uint64_t code_stride         = 0;
    std::uint64_t high_stride         = 0;
    std::uint64_t scale_stride        = 0;
    const std::uint64_t* offsets      = nullptr;
    const float* matrix_scales        = nullptr;
    std::uint64_t matrix_scale_stride = 0;
    ConstMemorySpan indexed_storage;
    QType format                        = QType::BF16;
    QuantLayout layout                  = QuantLayout::Contiguous;
    const std::uint32_t* expert_indices = nullptr;
    std::uint32_t physical_count        = 0;
    Csf32BankDeviceView csf;
    PreparedWeightMeta prepared{};
};

struct ExpertBankDeviceView {
    ExpertMatrixDeviceView gate_up, down;
    std::uint32_t count    = 0;
    MemoryKind memory_kind = MemoryKind::Device;
    std::int32_t device_id = -1;
    // Optional separate up-projection (w3) bank when gate (w1) and up (w3) carry independent
    // input transforms (e.g. EXL3 dual suh). When up.codes != nullptr, gate_up holds w1 [I, H]
    // and up holds w3 [I, H].
    ExpertMatrixDeviceView up{};
};

[[nodiscard]] ExpertMatrixEntryLayout plan_expert_matrix(LayoutBuilder&, const WeightBankLayout&);
[[nodiscard]] ExpertMatrixDeviceView indexed_weight_matrix(const WeightParent&,
                                                           const std::uint64_t* offsets,
                                                           const float* matrix_scales,
                                                           ConstMemorySpan storage);

[[nodiscard]] WeightBankLayout describe_weight_bank(const WeightGeometry& geometry,
                                                    const WeightBankRegion& region);
[[nodiscard]] WeightBankView bind_weight_bank(const WeightParent& parent,
                                              const WeightBankLayout& layout);
[[nodiscard]] Weight matrix_weight(const WeightBankView& bank, std::uint32_t expert,
                                   float input_scale = 0.0F);
[[nodiscard]] ExpertMatrixDeviceView device_weight_bank(const WeightBankView& bank);
[[nodiscard]] ExpertBankDeviceView device_expert_bank(const WeightBankView& gate_up,
                                                      const WeightBankView& down);
[[nodiscard]] ExpertBankDeviceView device_expert_bank(const WeightBankView& gate,
                                                      const WeightBankView& up,
                                                      const WeightBankView& down);

} // namespace ninfer
