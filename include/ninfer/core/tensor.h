#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace ninfer {

// Non-owning 1D..4D strided tensor view backed by ninfer::MemorySpan.
struct Tensor {
    void* data             = nullptr;
    DType dtype            = DType::BF16;
    MemoryKind memory_kind = MemoryKind::Cpu;
    std::int32_t device_id = -1;
    std::int32_t ne[4]     = {1, 1, 1, 1};
    std::int64_t nb[4]     = {0, 0, 0, 0};

    Tensor() noexcept = default;
    // A null CPU span describes planned capacity; a bound span supplies actual residency.
    Tensor(MemorySpan memory, DType dtype, std::initializer_list<std::int32_t> shape);
    Tensor(void* data, MemoryKind memory_kind, std::int32_t device_id, DType dtype,
           std::initializer_list<std::int32_t> shape);

    [[nodiscard]] static Tensor metadata(DType dtype, std::initializer_list<std::int32_t> shape);

    [[nodiscard]] std::int64_t numel() const;
    [[nodiscard]] std::size_t bytes() const;
    [[nodiscard]] bool is_contiguous() const;

    [[nodiscard]] MemorySpan memory_span() const;
    [[nodiscard]] ConstMemorySpan const_memory_span() const;

    [[nodiscard]] Tensor view(std::initializer_list<std::int32_t> shape) const;
    [[nodiscard]] Tensor reshape(std::initializer_list<std::int32_t> shape) const;
    [[nodiscard]] Tensor slice(int dim, std::int32_t start, std::int32_t len) const;
    [[nodiscard]] Tensor permute(std::initializer_list<int> order) const;
};

} // namespace ninfer
