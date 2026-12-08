#pragma once

#include "ops/common/linear/weight_factory.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ninfer::ops::test_util {

inline std::vector<std::uint16_t> make_host_bf16(std::size_t count, std::uint64_t seed,
                                          float scale = 0.5F) {
    std::vector<std::uint16_t> v(count);
    for (std::size_t i = 0; i < count; ++i) {
        v[i] = common::float_to_bf16_bits_rn(uniform_f32(i, seed, -scale, scale));
    }
    return v;
}

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

inline ErrorStats compare_bf16_vs_f64(const std::vector<std::uint16_t>& got,
                               const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double max_abs         = 0.0;
    double diff_sq         = 0.0;
    double ref_sq          = 0.0;
    std::size_t non_finite = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(common::bf16_bits_to_float(got[i]));
        if (!std::isfinite(g)) {
            ++non_finite;
            continue;
        }
        const double r = ref[i];
        const double d = std::abs(g - r);
        max_abs        = std::max(max_abs, d);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    REQUIRE(non_finite == 0);
    const double rel = ref_sq > 1e-12 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return {max_abs, rel};
}

struct CanaryDeviceBuffer {
    static constexpr std::size_t kGuardBytes = 4096;
    static constexpr std::uint8_t kPoison    = 0xA5U;
    DeviceBuffer backing;
    std::size_t payload_bytes = 0;

    CanaryDeviceBuffer(std::int32_t dev_id, std::size_t bytes)
        : backing(dev_id, bytes + 2 * kGuardBytes), payload_bytes(bytes) {
        CUDA_CHECK(cudaMemset(backing.data(), kPoison, bytes + 2 * kGuardBytes));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    MemorySpan span() noexcept {
        return backing.span().subspan(kGuardBytes, payload_bytes);
    }

    bool verify_guards() const {
        std::vector<std::uint8_t> pre(kGuardBytes), post(kGuardBytes);
        auto* base = reinterpret_cast<const std::uint8_t*>(backing.data());
        CUDA_CHECK(cudaMemcpy(pre.data(), base, kGuardBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(post.data(), base + kGuardBytes + payload_bytes, kGuardBytes,
                              cudaMemcpyDeviceToHost));
        for (auto v : pre) {
            if (v != kPoison) { return false; }
        }
        for (auto v : post) {
            if (v != kPoison) { return false; }
        }
        return true;
    }
};

} // namespace ninfer::ops::test_util
