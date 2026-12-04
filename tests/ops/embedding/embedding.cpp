#include "ops/suite.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "ninfer/ops/embedding.h"
#include "ops/op_tester.h"
#include "core/device.h"
#include "core/decode_graph.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kVocab             = 248320;
constexpr std::int32_t kLastFrontendToken = 248076;
constexpr std::int32_t kMaskToken         = 248077; // existing DFlash
constexpr std::int32_t kDFlash2MaskToken  = 248070;
constexpr std::int32_t kQ6D               = 5120;
constexpr std::int32_t kQ8VisionD         = 2048;
constexpr std::int32_t kQ8TextD           = 5120;
constexpr std::int32_t kFp8D              = 5120;
constexpr std::int32_t kDenseRows         = 2304;
constexpr std::int32_t kDenseD            = 1152;
constexpr std::int32_t kQ6Group           = 64;
constexpr std::int32_t kQ8Group           = 32;

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

std::uint16_t f32_to_f16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::uint32_t mantissa   = bits & 0x007fffffu;
    int exponent             = static_cast<int>((bits >> 23) & 0xffu) - 127;
    if (((bits >> 23) & 0xffu) == 0xffu) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00u : 0x7e00u));
    }
    if (exponent > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent >= -14) {
        std::uint32_t half_exponent = static_cast<std::uint32_t>(exponent + 15);
        std::uint32_t rounded       = mantissa + 0x00000fffu + ((mantissa >> 13) & 1u);
        if ((rounded & 0x00800000u) != 0) {
            rounded = 0;
            if (++half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
        return static_cast<std::uint16_t>(sign | (half_exponent << 10) | (rounded >> 13));
    }
    if (exponent < -24) return static_cast<std::uint16_t>(sign);

    mantissa |= 0x00800000u;
    const int shift             = -exponent - 14;
    std::uint32_t half_mantissa = mantissa >> (shift + 13);
    const std::uint32_t rem     = mantissa & ((1u << (shift + 13)) - 1u);
    const std::uint32_t halfway = 1u << (shift + 12);
    if (rem > halfway || (rem == halfway && (half_mantissa & 1u) != 0)) { ++half_mantissa; }
    return static_cast<std::uint16_t>(sign | half_mantissa);
}

float f16_to_f32(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    const std::uint32_t exp  = (value >> 10) & 0x1fu;
    std::uint32_t mantissa   = value & 0x03ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            bits = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23) |
                   ((mantissa & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

double decode_e4m3fn(std::uint8_t word) {
    const bool negative   = (word & 0x80u) != 0;
    const std::uint32_t e = (word >> 3) & 0x0fu;
    const std::uint32_t m = word & 0x07u;
    if (e == 0x0fu && m == 0x07u) {
        throw std::invalid_argument("embedding test E4M3FN code is NaN");
    }
    const double magnitude =
        e == 0 ? static_cast<double>(m) * std::ldexp(1.0, -9)
               : (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, static_cast<int>(e) - 7);
    return negative ? -magnitude : magnitude;
}

std::uint16_t load_u16_le(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    if (offset + 2 > bytes.size()) throw std::out_of_range("embedding test scale read");
    return static_cast<std::uint16_t>(bytes[offset]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[offset + 1]) << 8);
}

void store_u16_le(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
    bytes[offset]     = static_cast<std::uint8_t>(value);
    bytes[offset + 1] = static_cast<std::uint8_t>(value >> 8);
}

std::vector<std::int32_t> repeated_ids(std::size_t count) {
    constexpr std::int32_t values[] = {
        0, 1, 42, 12345, kLastFrontendToken, kMaskToken, kVocab - 1, 42,
    };
    std::vector<std::int32_t> result(count);
    for (std::size_t i = 0; i < count; ++i) result[i] = values[i % std::size(values)];
    return result;
}

std::vector<std::int32_t> dflash2_ids(std::size_t count, bool masked = false) {
    std::vector<std::int32_t> ids(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (masked)
            ids[i] = i % 16 == 0 && count > 1 ? 12345 : kDFlash2MaskToken;
        else if (i % 31 == 30)
            ids[i] = kLastFrontendToken;
        else if (i % 32 == 31)
            ids[i] = kVocab - 1;
        else
            ids[i] = (static_cast<int>((i + (i / 128) * 17) % 128) * 9973 + 12345) %
                     (kLastFrontendToken + 1);
    }
    return ids;
}

std::vector<std::int32_t> dflash2_fixture_ids() {
    auto ids = dflash2_ids(128);
    for (int i = 0; i < 128; ++i) ids.push_back((i * 9973 + 12345) % (kLastFrontendToken + 1));
    const auto edges = repeated_ids(8);
    ids.insert(ids.end(), edges.begin(), edges.end());
    ids.push_back(kDFlash2MaskToken);
    return ids;
}

template <typename T>
std::vector<T> guarded_to_host(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> result(count);
    buffer.copy_to_host(result.data(), count * sizeof(T));
    return result;
}

int verify_input(const char* label, const GuardedDeviceBuffer& ids,
                 const std::vector<std::int32_t>& expected) {
    int failures = ids.verify_guards(label);
    failures += verify_exact(label, guarded_to_host<std::int32_t>(ids, expected.size()), expected);
    return failures;
}

// No reduction or intermediate rounding is needed: represented code * scale is exact in FP32
// for these fixtures. BF16 final RNE has at most 1/256 relative error; 0x3c04 FP16 scale * code 1
// is a legal halfway case whose correct BF16 result exceeds the old 0.0038 bound. Half the
// minimum BF16 subnormal handles underflow. Compare the unrounded FP64 ideal at every element.
constexpr PointwiseCriterion kQuantizedOutputTolerance{
    /*absolute=*/0x1p-134,
    /*relative=*/0x1p-8,
};

int verify_quantized(const char* label, const GuardedDeviceBuffer& output,
                     const std::vector<double>& expected, std::size_t offset = 0) {
    std::vector<std::uint16_t> bits(expected.size());
    output.copy_to_host(bits.data(), bits.size() * 2, offset);
    std::vector<double> actual(bits.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        actual[i] = static_cast<double>(bf16_to_f32(bits[i]));
    }
    return verify_pointwise(label, actual, expected, kQuantizedOutputTolerance);
}

struct Q6Row {
    std::int32_t id;
    std::vector<std::uint8_t> low;
    std::vector<std::uint8_t> high;
    std::vector<std::uint8_t> scales;
};

class Q6Table {
public:
    Q6Table()
        : groups_(kQ6D / kQ6Group),
          low_plane_bytes_(static_cast<std::size_t>(kVocab) * groups_ * 32),
          high_offset_(align_up(low_plane_bytes_, 256)),
          high_plane_bytes_(static_cast<std::size_t>(kVocab) * groups_ * 16),
          scale_offset_(high_offset_ + align_up(high_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * groups_ * 2) {
        for (const std::int32_t row : repeated_ids(8)) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::Q6_G64_FP16;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.device           = payload_.device();
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = base + high_offset_;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = high_plane_bytes_;
        result.group_size       = kQ6Group;
        result.group            = kQ6Group;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = kQ6D;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = kQ6D;
        result.n                = kVocab;
        result.k                = kQ6D;
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(kQ6D) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Q6Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("Q6 oracle row was not materialized");
            for (std::int32_t d = 0; d < kQ6D; ++d) {
                const std::int32_t group = d / kQ6Group;
                const std::int32_t lane  = d % kQ6Group;
                const std::uint32_t low =
                    (row->low[static_cast<std::size_t>(group) * 32 + lane / 2] >>
                     ((lane & 1) * 4)) &
                    0x0fu;
                const std::int32_t bit = lane * 2;
                const std::uint32_t high =
                    (row->high[static_cast<std::size_t>(group) * 16 + bit / 8] >> (bit & 7)) &
                    0x03u;
                const std::uint32_t encoded = low | (high << 4);
                const int code = (encoded & 0x20u) != 0 ? static_cast<int>(encoded) - 64
                                                        : static_cast<int>(encoded);
                const double scale =
                    static_cast<double>(f16_to_f32(load_u16_le(row->scales, group * 2)));
                result[t * static_cast<std::size_t>(kQ6D) + d] = static_cast<double>(code) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Q6Row& row : rows_) {
            std::vector<std::uint8_t> got(row.low.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  static_cast<std::size_t>(row.id) * groups_ * 32);
            failures += verify_exact(label, got, row.low);
            got.resize(row.high.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  high_offset_ + static_cast<std::size_t>(row.id) * groups_ * 16);
            failures += verify_exact(label, got, row.high);
            got.resize(row.scales.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * groups_ * 2);
            failures += verify_exact(label, got, row.scales);
        }
        return failures;
    }

private:
    const Q6Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Q6Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Q6Row row{id, std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 32),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 16),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 2)};
        for (std::int32_t group = 0; group < groups_; ++group) {
            const float magnitude = 0.0013f + 0.00037f * static_cast<float>((id + group * 3) % 11);
            const std::uint16_t scale = f32_to_f16((group & 1) ? -magnitude : magnitude);
            store_u16_le(row.scales, static_cast<std::size_t>(group) * 2, scale);
            for (std::int32_t lane = 0; lane < kQ6Group; ++lane) {
                int code = ((id % 61 + group * 17 + lane * 11) & 63) - 32;
                if (lane == 0) code = -32;
                if (lane == 1) code = 31;
                if (lane == 2) code = 0;
                const std::uint32_t encoded =
                    static_cast<std::uint32_t>(static_cast<std::uint8_t>(code)) & 0x3fu;
                auto& low = row.low[static_cast<std::size_t>(group) * 32 + lane / 2];
                low |= static_cast<std::uint8_t>((encoded & 0x0fu) << ((lane & 1) * 4));
                const std::int32_t bit = lane * 2;
                row.high[static_cast<std::size_t>(group) * 16 + bit / 8] |=
                    static_cast<std::uint8_t>(((encoded >> 4) & 0x03u) << (bit & 7));
            }
        }
        payload_.copy_from_host(row.low.data(), row.low.size(),
                                static_cast<std::size_t>(id) * groups_ * 32);
        payload_.copy_from_host(row.high.data(), row.high.size(),
                                high_offset_ + static_cast<std::size_t>(id) * groups_ * 16);
        payload_.copy_from_host(row.scales.data(), row.scales.size(),
                                scale_offset_ + static_cast<std::size_t>(id) * groups_ * 2);
        rows_.push_back(std::move(row));
    }

    std::int32_t groups_;
    std::size_t low_plane_bytes_;
    std::size_t high_offset_;
    std::size_t high_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Q6Row> rows_;
};

struct Q8Row {
    std::int32_t id;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};

class Q8Table {
public:
    explicit Q8Table(std::int32_t d)
        : d_(d), groups_(d / kQ8Group), code_plane_bytes_(static_cast<std::size_t>(kVocab) * d),
          scale_offset_(align_up(code_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * groups_ * 2) {
        for (const std::int32_t row : d == 5120 ? dflash2_fixture_ids() : repeated_ids(8)) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::Q8_G32_FP16;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.device           = payload_.device();
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = nullptr;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = 0;
        result.group_size       = kQ8Group;
        result.group            = kQ8Group;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = d_;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = d_;
        result.n                = kVocab;
        result.k                = d_;
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(d_) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Q8Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("Q8 oracle row was not materialized");
            for (std::int32_t d = 0; d < d_; ++d) {
                const std::uint8_t raw = row->codes[d];
                const int code = raw < 0x80u ? static_cast<int>(raw) : static_cast<int>(raw) - 256;
                const double scale                           = static_cast<double>(f16_to_f32(
                    load_u16_le(row->scales, static_cast<std::size_t>(d / kQ8Group) * 2)));
                result[t * static_cast<std::size_t>(d_) + d] = static_cast<double>(code) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Q8Row& row : rows_) {
            std::vector<std::uint8_t> got(row.codes.size());
            payload_.copy_to_host(got.data(), got.size(), static_cast<std::size_t>(row.id) * d_);
            failures += verify_exact(label, got, row.codes);
            got.resize(row.scales.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * groups_ * 2);
            failures += verify_exact(label, got, row.scales);
        }
        return failures;
    }

private:
    const Q8Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Q8Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Q8Row row{id, std::vector<std::uint8_t>(d_),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 2)};
        for (std::int32_t group = 0; group < groups_; ++group) {
            const float magnitude = 0.00091f + 0.00023f * static_cast<float>((id + group * 5) % 13);
            const std::uint16_t scale = id == kDFlash2MaskToken && group == 0
                                            ? std::uint16_t{0x3c04}
                                        : id == kDFlash2MaskToken && group == 1
                                            ? std::uint16_t{0x8001}
                                            : f32_to_f16((group & 1) ? -magnitude : magnitude);
            store_u16_le(row.scales, static_cast<std::size_t>(group) * 2, scale);
            for (std::int32_t lane = 0; lane < kQ8Group; ++lane) {
                int code = ((id % 251 + group * 29 + lane * 17) & 255) - 128;
                if (lane == 0) code = -128;
                if (lane == 1) code = 127;
                if (lane == 2) code = 0;
                if (lane == 3) code = -1;
                if (lane == 4) code = 1;
                row.codes[static_cast<std::size_t>(group) * kQ8Group + lane] =
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
            }
        }
        payload_.copy_from_host(row.codes.data(), row.codes.size(),
                                static_cast<std::size_t>(id) * d_);
        payload_.copy_from_host(row.scales.data(), row.scales.size(),
                                scale_offset_ + static_cast<std::size_t>(id) * groups_ * 2);
        rows_.push_back(std::move(row));
    }

    std::int32_t d_;
    std::int32_t groups_;
    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Q8Row> rows_;
};

struct Fp8Row {
    std::int32_t id;
    std::vector<std::uint8_t> codes;
    std::uint16_t scale;
};

class Fp8Table {
public:
    explicit Fp8Table(int width = kFp8D)
        : width_(width), code_plane_bytes_(static_cast<std::size_t>(kVocab) * width),
          scale_offset_(align_up(code_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * 2) {
        for (const std::int32_t row : dflash2_fixture_ids()) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::FP8_E4M3FN_ROW_BF16;
        result.layout           = QuantLayout::RowScale;
        result.scale_dtype      = DType::BF16;
        result.device           = payload_.device();
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = nullptr;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = 0;
        result.group_size       = width_;
        result.group            = width_;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = width_;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = width_;
        result.n                = kVocab;
        result.k                = width_;
        result.scale_ne[0]      = kVocab;
        result.scale_nb[0]      = 2;
        result.scale_nb[1]      = static_cast<std::int64_t>(kVocab) * 2;
        result.scale_nb[2]      = result.scale_nb[1];
        result.scale_nb[3]      = result.scale_nb[1];
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(width_) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Fp8Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("FP8 oracle row was not materialized");
            const double scale = static_cast<double>(bf16_to_f32(row->scale));
            for (std::int32_t d = 0; d < width_; ++d) {
                result[t * static_cast<std::size_t>(width_) + d] =
                    decode_e4m3fn(row->codes[static_cast<std::size_t>(d)]) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Fp8Row& row : rows_) {
            std::vector<std::uint8_t> got(row.codes.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  static_cast<std::size_t>(row.id) * width_);
            failures += verify_exact(label, got, row.codes);
            std::uint8_t scale_bytes[2]{};
            payload_.copy_to_host(scale_bytes, sizeof(scale_bytes),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * 2);
            const std::uint16_t scale = static_cast<std::uint16_t>(scale_bytes[0]) |
                                        static_cast<std::uint16_t>(scale_bytes[1] << 8);
            if (scale != row.scale) {
                std::cerr << label << " scale changed for row " << row.id << '\n';
                ++failures;
            }
        }
        return failures;
    }

private:
    const Fp8Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Fp8Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Fp8Row row{id, std::vector<std::uint8_t>(width_),
                   id == 0    ? std::uint16_t{0}
                   : id == 1  ? std::uint16_t{1}
                   : id == 42 ? std::uint16_t{0x0080}
                   : id == kDFlash2MaskToken
                       ? f32_to_bf16(1.15625f)
                       : f32_to_bf16(0.0017f + 0.00031f * static_cast<float>(id % 13))};
        for (std::int32_t d = 0; d < width_; ++d) {
            auto code = static_cast<std::uint8_t>(d + id * 37);
            if ((code & 0x7fu) == 0x7fu) --code;
            row.codes[d] = id == 0 ? 0 : code;
        }
        payload_.copy_from_host(row.codes.data(), row.codes.size(),
                                static_cast<std::size_t>(id) * width_);
        const std::uint8_t scale_bytes[]{static_cast<std::uint8_t>(row.scale),
                                         static_cast<std::uint8_t>(row.scale >> 8)};
        payload_.copy_from_host(scale_bytes, sizeof(scale_bytes),
                                scale_offset_ + static_cast<std::size_t>(id) * 2);
        rows_.push_back(std::move(row));
    }

    int width_;
    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Fp8Row> rows_;
};

template <typename Table>
int run_quantized_case(const char* label, Table& table, const std::vector<std::int32_t>& ids,
                       std::int32_t d, bool replay = false, std::size_t output_offset = 0) {
    GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output(static_cast<std::size_t>(d) * ids.size() * 2 + output_offset);
    Tensor input(device_ids.span(), DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor result(output.span().subspan(output_offset), DType::BF16,
                  {d, static_cast<std::int32_t>(ids.size())});
    Weight weight = table.weight();
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] { ops::embedding(input, weight, result, device.execution_view()); };
    int failures      = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        const auto selected = phase == 0 ? ids : dflash2_ids(ids.size(), true);
        device_ids.copy_from_host(selected.data(), selected.size() * 4);
        output.fill(0x7d);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream(), launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream());
        else
            launch();
        cuda_synchronize(device.stream());
        failures += verify_quantized(label, output, table.oracle(selected), output_offset);
        failures += output.verify_guards(label) + verify_input(label, device_ids, selected);
        failures += table.verify_unchanged(label);
        if (output_offset) {
            std::vector<std::uint8_t> prefix(output_offset);
            output.copy_to_host(prefix.data(), prefix.size());
            failures += verify_exact(label, prefix, std::vector<std::uint8_t>(output_offset, 0x7d));
        }
    }
    return failures;
}

int validate_fp8(Fp8Table& table) {
    int failures                        = 0;
    const std::vector<std::int32_t> ids = {0};
    GuardedDeviceBuffer device_ids(sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), sizeof(std::int32_t));
    GuardedDeviceBuffer output(static_cast<std::size_t>(kFp8D) * sizeof(std::uint16_t));
    Tensor input(device_ids.span(), DType::I32, {1});
    Tensor result(output.span(), DType::BF16, {kFp8D, 1});
    Weight invalid      = table.weight();
    invalid.scale_dtype = DType::FP16;
    try {
        ops::embedding(input, invalid, result, ninfer::test::cuda_environment().default_execution);
        std::cerr << "embedding FP8 accepted malformed row-scale metadata\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

int test_dense_glm_mask() {
    constexpr int rows = 154880, hidden = 4096;
    const std::vector<int> ids{0, 77439, 77440, 154855, 154856, 154879, 154856, 12345};
    GuardedDeviceBuffer table(std::size_t(rows) * hidden * 2), output(ids.size() * hidden * 2);
    table.fill(0xff);
    output.fill(0x7d);
    std::vector<std::uint16_t> expected(ids.size() * hidden), row(hidden);
    for (std::size_t t = 0; t < ids.size(); ++t) {
        for (int d = 0; d < hidden; ++d)
            row[d] =
                std::uint16_t(std::uint32_t(ids[t]) * 1664525U + std::uint32_t(d) * 1013904223U);
        table.copy_from_host(row.data(), hidden * 2, std::size_t(ids[t]) * hidden * 2);
        std::copy(row.begin(), row.end(), expected.begin() + t * hidden);
    }
    auto db = to_device(ids);
    Tensor input(db.span(), DType::I32, {int(ids.size())}),
        out(output.span(), DType::BF16, {hidden, int(ids.size())});
    Weight w{};
    w.qtype         = QType::BF16;
    w.layout        = QuantLayout::Contiguous;
    w.device        = table.device();
    w.payload       = table.data();
    w.qdata         = table.data();
    w.payload_bytes = table.bytes();
    w.ndim          = 2;
    w.shape[0] = w.padded_shape[0] = w.n = rows;
    w.shape[1] = w.padded_shape[1] = w.k = hidden;
    auto e                               = cuda_environment().context.execution_view();
    cuda_synchronize();
    DecodeGraphDefinition definition;
    definition.capture(e.stream(), [&] { ops::embedding(input, w, out, e); });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.launch(e.stream());
    cuda_synchronize(e.stream());
    return verify_exact("GLM physical embedding and mask rows",
                        from_device<std::uint16_t>(output.data(), expected.size()), expected) +
           table.verify_guards("GLM embedding table") +
           output.verify_guards("GLM embedding output");
}

int test_dense(int dimension = kDenseD, int tokens = 7, int offset = 0, bool graph = false) {
    std::vector<std::uint16_t> table(static_cast<std::size_t>(kDenseRows) * dimension);
    for (std::int32_t row = 0; row < kDenseRows; ++row) {
        for (std::int32_t d = 0; d < dimension; ++d) {
            table[static_cast<std::size_t>(row) * dimension + d] = std::uint16_t(
                (std::uint32_t(row) * 1664525u + std::uint32_t(d) * 1013904223u) >> 8);
        }
    }
    std::vector<std::int32_t> ids(tokens);
    for (int i = 0; i < tokens; ++i)
        ids[i] = i % 5 == 0 ? kDenseRows - 1 : (i / 2 * 17) % kDenseRows;
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(dimension) * ids.size());
    for (std::size_t t = 0; t < ids.size(); ++t) {
        std::copy_n(table.data() + static_cast<std::size_t>(ids[t]) * dimension, dimension,
                    expected.data() + t * dimension);
    }

    std::vector<std::uint16_t> storage(offset, 0x7d7d);
    storage.insert(storage.end(), table.begin(), table.end());
    GuardedDeviceBuffer device_table(storage.size() * 2);
    device_table.copy_from_host(storage.data(), storage.size() * 2);
    auto* table_data = static_cast<std::uint16_t*>(device_table.data()) + offset;
    GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output((expected.size() + offset) * sizeof(std::uint16_t));
    output.fill(0x7d);

    Weight weight{};
    weight.qtype           = QType::BF16;
    weight.layout          = QuantLayout::Contiguous;
    weight.device          = device_table.device();
    weight.payload         = table_data;
    weight.payload_bytes   = table.size() * 2;
    weight.qdata           = table_data;
    weight.ndim            = 2;
    weight.shape[0]        = kDenseRows;
    weight.shape[1]        = dimension;
    weight.padded_shape[0] = kDenseRows;
    weight.padded_shape[1] = dimension;
    weight.n               = kDenseRows;
    weight.k               = dimension;

    Tensor input(device_ids.span(), DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor result(output.span().subspan(offset * 2), DType::BF16,
                  {dimension, static_cast<std::int32_t>(ids.size())});
    const auto execution = cuda_environment().context.execution_view();
    cuda_synchronize();
    const auto launch = [&] { ops::embedding(input, weight, result, execution); };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    if (graph) {
        definition.capture(execution.stream(), launch);
        executable.instantiate(definition);
        executable.launch(execution.stream());
    } else
        launch();
    cuda_synchronize();

    expected.insert(expected.begin(), offset, 0x7d7d);
    int failures = verify_exact("embedding BF16",
                                guarded_to_host<std::uint16_t>(output, expected.size()), expected);
    failures += output.verify_guards("embedding BF16 output");
    failures += verify_input("embedding BF16 ids", device_ids, ids);
    failures += device_table.verify_guards("embedding BF16 table");
    failures += verify_exact("embedding BF16 table",
                             guarded_to_host<std::uint16_t>(device_table, storage.size()), storage);
    return failures;
}

} // namespace

namespace {
struct Case {
    int tokens;
    bool graph         = false;
    int output_offset  = 0;
    bool alternate_ids = false;
};

template <class Table, class MakeTable>
void add_quantized_cases(OpSuite& suite, std::string format, int width, bool repeated,
                         std::vector<Case> cases, MakeTable make_table) {
    std::vector<OpCase> catalogue;
    for (const auto& c : cases)
        catalogue.push_back(
            {"embedding/" + format + "/d" + std::to_string(width) + "/t" +
                 std::to_string(c.tokens) + "/offset" + std::to_string(c.output_offset) +
                 (c.alternate_ids ? "/alternate" : "") + (c.graph ? "/graph" : "/eager"),
             {{"format", format}, {"execution", c.graph ? "graph" : "eager"}}});
    suite.add(std::move(catalogue), [=](auto selected) {
        Table table  = make_table();
        int failures = 0;
        for (auto i : selected) {
            const auto& c = cases[i];
            const auto ids =
                repeated ? repeated_ids(c.tokens) : dflash2_ids(c.tokens, c.alternate_ids);
            failures +=
                run_quantized_case(format.c_str(), table, ids, width, c.graph, c.output_offset);
        }
        return failures;
    });
}
} // namespace

void add_embedding_cases(ninfer::test::OpSuite& suite) {
    suite.add("embedding/bf16/glm_mask_domain", test_dense_glm_mask,
              {{"format", "bf16"}, {"execution", "graph"}});

    suite.add("embedding/bf16/rows", [] { return test_dense(); },
              {{"format", "bf16"}, {"execution", "eager"}});
    for (int tokens : {1, 48, 257})
        suite.add("embedding/bf16/d2560/t" + std::to_string(tokens),
                  [=] { return test_dense(2560, tokens, 0, tokens == 48); },
                  {{"format", "bf16"}, {"execution", tokens == 48 ? "graph" : "eager"}});
    suite.add("embedding/bf16/d2560/unaligned", [] { return test_dense(2560, 9, 1); },
              {{"format", "bf16"}, {"execution", "eager"}});
    for (int tokens : {1, 8, 17, 128, 257, 4097})
        suite.add("embedding/bf16/d4096/t" + std::to_string(tokens),
                  [=] { return test_dense(4096, tokens, 0, tokens == 17); },
                  {{"format", "bf16"}, {"execution", tokens == 17 ? "graph" : "eager"}});
    suite.add("embedding/bf16/d4096/unaligned", [] { return test_dense(4096, 9, 1); },
              {{"format", "bf16"}, {"execution", "eager"}});
    add_quantized_cases<Q6Table>(suite, "q6", kQ6D, true, {{1}, {7}, {128}},
                                 [] { return Q6Table{}; });
    add_quantized_cases<Q8Table>(suite, "q8", kQ8VisionD, true, {{1}, {6}, {16}, {1024}},
                                 [] { return Q8Table(kQ8VisionD); });
    const auto text_cases = [](int offset) {
        std::vector<Case> cases{{1}, {7}, {128}, {1, false, 0, true}};
        for (int t :
             {1, 2, 7, 8, 15, 16, 63, 64, 65, 96, 127, 128, 129, 175, 176, 177, 256, 1024, 2048})
            cases.push_back({t, true});
        for (int t : {3, 257}) cases.push_back({t, true, offset});
        return cases;
    };
    add_quantized_cases<Q8Table>(suite, "q8", kQ8TextD, false, text_cases(2),
                                 [] { return Q8Table(kQ8TextD); });
    add_quantized_cases<Fp8Table>(suite, "fp8", kFp8D, false, text_cases(4),
                                  [] { return Fp8Table{}; });
    add_quantized_cases<Fp8Table>(
        suite, "fp8", 2048, false,
        {{1}, {4}, {8, true}, {9}, {16}, {65, true}, {256}, {1024, true}, {3, true, 4}, {4096}},
        [] { return Fp8Table{2048}; });
    suite.add("embedding/fp8/d2048/empty",
              [] {
                  Fp8Table table{2048};
                  GuardedDeviceBuffer ids(sizeof(std::int32_t)), output(2048 * 2);
                  const std::int32_t row = 0;
                  ids.copy_from_host(&row, sizeof(row));
                  output.fill(0x7d);
                  Tensor input(ids.span(), DType::I32, {1});
                  Tensor result(output.span(), DType::BF16, {2048, 1});
                  input.ne[0] = result.ne[1] = 0;
                  const auto cuda            = ninfer::test::cuda_environment().default_execution;
                  ops::embedding(input, table.weight(), result, cuda);
                  cuda_synchronize(cuda.stream());
                  const std::vector<std::uint16_t> sentinel(2048, 0x7d7d);
                  return verify_exact("FP8 d2048 empty",
                                      guarded_to_host<std::uint16_t>(output, 2048), sentinel) +
                         output.verify_guards("FP8 d2048 empty");
              },
              {{"format", "fp8"}});
    suite.add("embedding/fp8/d2048/invalid_alignment",
              [] {
                  Fp8Table table{2048};
                  GuardedDeviceBuffer ids(sizeof(std::int32_t)), output(2048 * 2 + 2);
                  Tensor input(ids.span(), DType::I32, {1});
                  Tensor unaligned(output.span().subspan(2), DType::BF16, {2048, 1});
                  const auto cuda = ninfer::test::cuda_environment().default_execution;
                  try {
                      ops::embedding(input, table.weight(), unaligned, cuda);
                      std::cerr << "embedding FP8 accepted two-byte alignment\n";
                  } catch (const std::invalid_argument&) { return 0; }
                  return 1;
              },
              {{"format", "fp8"}});
    suite.add("embedding/fp8/scale_contract",
              [] {
                  Fp8Table table;
                  return validate_fp8(table);
              },
              {{"format", "fp8"}});
}
