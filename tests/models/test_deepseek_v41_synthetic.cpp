#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "common/ngram/device_staging.h"
#include "common/ngram/driver.h"
#include "common/ngram/table.h"
#include "common/runtime_assembly.h"
#include "common/target_hardware.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/engram_hasher.h"
#include "deepseek_v41/execution/engram.h"
#include "deepseek_v41/program/internal.h"
#include "deepseek_v41/program/register.h"
#include "deepseek_v41/sharding.h"
#include "deepseek_v41/vision/preprocessor.h"
#include "deepseek_v41/weights.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/framing.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/residual/engram.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::models::deepseek_v41;

// ============================================================================
// 1. Deterministic PRNG & Numeric Helpers
// ============================================================================

[[nodiscard]] std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) noexcept : state(seed) {}
    std::uint64_t next_u64() noexcept {
        state = splitmix64(state);
        return state;
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11U) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

[[nodiscard]] std::uint16_t f32_to_bf16(float v) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) { return static_cast<std::uint16_t>((u >> 16U) | 0x0040U); }
    u += 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

[[nodiscard]] float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}

[[nodiscard]] std::uint16_t f32_to_fp16(float v) noexcept {
    if (v == 0.0F) { return 0U; }
    const std::uint32_t u    = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t sign = (u >> 16U) & 0x8000U;
    const int exp            = static_cast<int>((u >> 23U) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = u & 0x007FFFFFU;
    if (exp <= 0) { return static_cast<std::uint16_t>(sign); }
    if (exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7BFFU); }
    const std::uint32_t rb      = (mant >> 12U) & 1U;
    const std::uint32_t shifted = (mant >> 13U) + rb;
    if (shifted == 0x400U) {
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp + 1) << 10U));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) | shifted);
}

[[nodiscard]] std::uint8_t f32_to_fp8_e4m3fn(float v) noexcept {
    if (v == 0.0F) { return 0U; }
    const bool neg    = v < 0.0F;
    const float av    = std::min(std::fabs(v), 448.0F);
    std::uint32_t raw = 0U;
    if (av < 0.015625F) {
        const float scaled = av * 512.0F;
        raw                = static_cast<std::uint32_t>(scaled);
        const float frac   = scaled - static_cast<float>(raw);
        if (frac > 0.5F || (frac == 0.5F && (raw & 1U) != 0U)) { ++raw; }
    } else {
        const auto u                = std::bit_cast<std::uint32_t>(av);
        const std::uint32_t exp_fp8 = ((u >> 23U) & 0xFFU) - 120U;
        const std::uint32_t mant    = (u >> 20U) & 7U;
        raw                         = (exp_fp8 << 3U) | mant;
        const std::uint32_t rem     = u & 0xFFFFFU;
        if (rem > 0x80000U || (rem == 0x80000U && (raw & 1U) != 0U)) { ++raw; }
        if (raw > 0x7EU) { raw = 0x7EU; }
    }
    return static_cast<std::uint8_t>(raw | (neg ? 0x80U : 0x00U));
}

void write_u64_le(std::byte* dst, std::uint64_t v) noexcept {
    for (unsigned i = 0; i < 8U; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    }
}

void write_u32_le(std::byte* dst, std::uint32_t v) noexcept {
    for (unsigned i = 0; i < 4U; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    }
}

void write_f32_le(std::byte* dst, float v) noexcept {
    write_u32_le(dst, std::bit_cast<std::uint32_t>(v));
}

void write_u16_le(std::byte* dst, std::uint16_t v) noexcept {
    dst[0] = static_cast<std::byte>(v & 0xFFU);
    dst[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

// ============================================================================
// 2. Micro-40+3L DeepSeek-V4.1-Flash Synthetic GPU Artifact Builder
//    Satisfies ALL SM12x hard kernel invariants:
//      H=256 (%16 mHC, %128 EXL3, %256 FP4), head_dim=512, rope_dim=64,
//      index_n_heads=32, index_head_dim=128, candidate_block_size=8,
//      moe_inter=256 (%128 EXL3, %256 FP4), engram_head_dim=256.
// ============================================================================

enum class SynthLayout {
    F4F8,      // FP4_E2M1_G256_FP32 interleaved gate_up+down AllowA8 + RowInterleavedMxfp8 Engram
    SparkExl3, // EXL3_MUL1_B3/B2 3-bank w1/w3/w2 + RowPagedG32_4K Engram
};

struct SyntheticDsv41GpuOptions {
    SynthLayout layout           = SynthLayout::F4F8;
    bool engram_paged4k          = false;
    bool include_vision          = true;
    bool include_proposal_head   = true;
    bool include_confidence_head = true;
    bool include_bias_vl         = true;
    bool include_engram          = true;
    std::uint64_t seed           = 0x4453563431ULL;
};

[[nodiscard]] bool target_supports_exl3_moe() {
    return ops::common::target_capabilities().supports_moe_qtype(QType::EXL3_MUL1_B3);
}

[[nodiscard]] model::KvQuantKind default_synth_kv_quant() {
    return target_supports_exl3_moe() ? model::KvQuantKind::Nvfp4G16 : model::KvQuantKind::Fp8G128;
}

struct SyntheticDsv41GpuArtifact {
    static constexpr std::uint32_t kH           = 256;
    static constexpr std::uint32_t kV           = 256;
    static constexpr std::uint32_t kL           = 40;
    static constexpr std::uint32_t kDsparkL     = 3;
    static constexpr std::uint32_t kHq          = 16;
    static constexpr std::uint32_t kHeadDim     = 512;
    static constexpr std::uint32_t kRopeDim     = 64;
    static constexpr std::uint32_t kQLora       = 128;
    static constexpr std::uint32_t kOLora       = 128;
    static constexpr std::uint32_t kOGroups     = 2;
    static constexpr std::uint32_t kWindow      = 128;
    static constexpr std::uint32_t kIndexHeads  = 32;
    static constexpr std::uint32_t kIndexDim    = 128;
    static constexpr std::uint32_t kIndexTopK   = 64;
    static constexpr std::uint32_t kCandTopK    = 32;
    static constexpr std::uint32_t kCandBlk     = 8;
    static constexpr std::uint32_t kMainExperts = 8;
    static constexpr std::uint32_t kMainTopK    = 6;
    static constexpr std::uint32_t kDspExperts  = 4;
    static constexpr std::uint32_t kDspTopK     = 3;
    static constexpr std::uint32_t kMoeInter    = 256;
    static constexpr std::uint32_t kDspBlock    = 5;
    static constexpr std::uint32_t kMarkovRank  = 32;
    static constexpr std::uint32_t kVisLayers   = 2;
    static constexpr std::uint32_t kVisH        = 64;
    static constexpr std::uint32_t kVisHeads    = 4;
    static constexpr std::uint32_t kVisInter    = 128;
    static constexpr std::uint32_t kStreams     = 4;
    static constexpr TokenId kEosId             = 1;
    static constexpr TokenId kNoiseId           = 253;
    static constexpr TokenId kImageTokId        = 254;

    std::filesystem::path dir;
    std::filesystem::path path;
    std::string tag;

    explicit SyntheticDsv41GpuArtifact(const SyntheticDsv41GpuOptions& opts = {},
                                       std::string_view label = "gpu")
        : tag(label) {
        build(opts);
    }

    SyntheticDsv41GpuArtifact(const SyntheticDsv41GpuArtifact&)            = delete;
    SyntheticDsv41GpuArtifact& operator=(const SyntheticDsv41GpuArtifact&) = delete;

    ~SyntheticDsv41GpuArtifact() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }

private:
    static std::string make_minimal_tokenizer_json() {
        std::ostringstream os;
        os << R"({"model":{"type":"BPE","vocab":{)";
        for (std::uint32_t i = 0; i < kV; ++i) {
            if (i > 0) os << ',';
            if (i == static_cast<std::uint32_t>(kImageTokId)) {
                os << R"("<｜deepseek_image｜>":)" << i;
            } else if (i == static_cast<std::uint32_t>(kNoiseId)) {
                os << R"("<noise>":)" << i;
            } else if (i == static_cast<std::uint32_t>(kEosId)) {
                os << R"("<eos>":)" << i;
            } else if (i == 97U) {
                os << R"("a":97)";
            } else if (i == 98U) {
                os << R"("b":98)";
            } else if (i == 99U) {
                os << R"("c":99)";
            } else {
                os << R"("t)" << i << R"(":)" << i;
            }
        }
        os << R"(},"merges":[]},"decoder":{"type":"ByteLevel"},)"
           << R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
           << R"({"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated"},)"
           << R"({"type":"Split","pattern":{"Regex":"b"},"behavior":"Isolated"},)"
           << R"({"type":"Split","pattern":{"Regex":"c"},"behavior":"Isolated"},)"
           << R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
           << R"("added_tokens":[{"id":)" << kImageTokId
           << R"(,"content":"<｜deepseek_image｜>","special":false,)"
           << R"("single_word":false,"normalized":false,"lstrip":false,"rstrip":false}]})";
        return os.str();
    }

    void build(const SyntheticDsv41GpuOptions& opts) {
        struct TensorEntry {
            std::string id;
            std::vector<std::uint64_t> shape;
            QType format;
            QuantLayout layout;
            std::uint64_t offset = 0;
            std::uint64_t bytes  = 0;
        };
        struct ResourceEntry {
            std::string id;
            std::uint64_t offset = 0;
            std::uint64_t bytes  = 0;
        };
        struct Part {
            std::string object;
            std::uint64_t begin = 0;
            std::uint64_t end   = 0;
        };
        struct Binding {
            std::string name;
            std::string whole;
            std::vector<Part> parts;
        };
        struct UseEntry {
            std::string param;
            std::string input;
            std::string policy;
        };

        Rng rng(opts.seed);
        std::vector<std::byte> payload;
        std::vector<TensorEntry> tensors;
        std::vector<ResourceEntry> resources;
        std::vector<Binding> bindings;
        std::vector<UseEntry> uses;

        auto reserve = [&](std::uint64_t n, std::uint64_t align) -> std::uint64_t {
            const std::uint64_t off = artifact::align_up(payload.size(), align, "align");
            payload.resize(static_cast<std::size_t>(off + n), std::byte{0});
            return off;
        };

        auto add_bf16 = [&](std::string id, std::vector<std::uint64_t> shape,
                            float scale = 0.04F) -> std::string {
            const auto geom = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
            const auto off  = reserve(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
            for (std::uint64_t i = 0; i < geom.elements; ++i) {
                write_u16_le(payload.data() + off + 2U * i,
                             f32_to_bf16(rng.uniform(-scale, scale)));
            }
            tensors.push_back({id, std::move(shape), QType::BF16, QuantLayout::Contiguous, off,
                               geom.bytes});
            return id;
        };

        auto add_fp32_const = [&](std::string id, std::vector<std::uint64_t> shape, float base,
                                  float jitter = 0.0F) -> std::string {
            const auto geom = weight_geometry(QType::FP32, QuantLayout::Contiguous, shape);
            const auto off  = reserve(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
            for (std::uint64_t i = 0; i < geom.elements; ++i) {
                const float v = jitter > 0.0F ? (base + rng.uniform(-jitter, jitter)) : base;
                write_f32_le(payload.data() + off + 4U * i, v);
            }
            tensors.push_back({id, std::move(shape), QType::FP32, QuantLayout::Contiguous, off,
                               geom.bytes});
            return id;
        };

        auto add_fp8_row = [&](std::string id, std::vector<std::uint64_t> shape,
                               float row_scale = 0.04F) -> std::string {
            const auto geom =
                weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, shape);
            const auto off = reserve(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
            for (std::uint64_t i = 0; i < geom.elements; ++i) {
                payload[static_cast<std::size_t>(off + i)] =
                    static_cast<std::byte>(f32_to_fp8_e4m3fn(rng.uniform(-1.0F, 1.0F)));
            }
            const std::uint64_t rows = geom.elements / shape.back();
            for (std::uint64_t r = 0; r < rows; ++r) {
                write_u16_le(payload.data() + off + geom.scale_offset + 2U * r,
                             f32_to_bf16(row_scale));
            }
            tensors.push_back({id, std::move(shape), QType::FP8_E4M3FN_ROW_BF16,
                               QuantLayout::RowScale, off, geom.bytes});
            return id;
        };

        auto add_mxfp8 = [&](std::string id, std::vector<std::uint64_t> shape,
                             std::uint8_t ue8m0_exp = 122U) -> std::string {
            const auto geom = weight_geometry(QType::MXFP8, QuantLayout::RowGroupScale, shape);
            const auto off  = reserve(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
            for (std::uint64_t i = 0; i < geom.code_bytes; ++i) {
                payload[static_cast<std::size_t>(off + i)] =
                    static_cast<std::byte>(f32_to_fp8_e4m3fn(rng.uniform(-1.25F, 1.25F)));
            }
            std::memset(payload.data() + off + geom.scale_offset, ue8m0_exp,
                        static_cast<std::size_t>(geom.scale_bytes));
            tensors.push_back(
                {id, std::move(shape), QType::MXFP8, QuantLayout::RowGroupScale, off, geom.bytes});
            return id;
        };

        auto add_fp4_g256 = [&](std::string id, std::vector<std::uint64_t> shape,
                                float scale_amp = 0.0078F) -> std::string {
            const auto geom =
                weight_geometry(QType::FP4_E2M1_G256_FP32, QuantLayout::RowGroupScale, shape);
            const auto off = reserve(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
            for (std::uint64_t i = 0; i < geom.code_bytes; ++i) {
                payload[static_cast<std::size_t>(off + i)] =
                    static_cast<std::byte>(rng.next_u64() & 0xFFU);
            }
            const std::uint64_t groups = geom.elements / geom.group_size;
            for (std::uint64_t g = 0; g < groups; ++g) {
                write_f32_le(payload.data() + off + geom.scale_offset + 4U * g,
                             rng.uniform(0.75F, 1.25F) * scale_amp);
            }
            tensors.push_back({id, std::move(shape), QType::FP4_E2M1_G256_FP32,
                               QuantLayout::RowGroupScale, off, geom.bytes});
            return id;
        };

        auto add_exl3 = [&](std::string id, std::vector<std::uint64_t> shape, QType qt,
                            QuantLayout lay, float suh_v = 0.05F,
                            float svh_v = 0.05F) -> std::string {
            const auto geom = weight_geometry(qt, lay, shape);
            const auto off  = reserve(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
            for (std::uint64_t i = 0; i < geom.code_bytes; i += 2U) {
                write_u16_le(payload.data() + off + i,
                             static_cast<std::uint16_t>(rng.next_u64() & 0xFFFFU));
            }
            const std::uint16_t h_suh = f32_to_fp16(suh_v);
            const std::uint16_t h_svh = f32_to_fp16(svh_v);
            for (std::uint64_t i = 0; i < geom.high_bytes / 2U; ++i) {
                write_u16_le(payload.data() + off + geom.high_offset + 2U * i, h_suh);
            }
            for (std::uint64_t i = 0; i < geom.scale_bytes / 2U; ++i) {
                write_u16_le(payload.data() + off + geom.scale_offset + 2U * i, h_svh);
            }
            tensors.push_back({id, std::move(shape), qt, lay, off, geom.bytes});
            return id;
        };

        auto add_engram_table = [&](std::string id, std::uint64_t rows,
                                    QuantLayout lay) -> std::string {
            const std::vector<std::uint64_t> shape{rows, 256U};
            const auto geom = weight_geometry(QType::MXFP8, lay, shape);
            const auto off  = reserve(geom.bytes, std::max<std::uint64_t>(4096U, geom.alignment));
            auto fill_row   = [&](std::byte* dst) {
                for (std::size_t c = 0; c < 256U; ++c) {
                    dst[c] = static_cast<std::byte>(f32_to_fp8_e4m3fn(rng.uniform(-1.5F, 1.5F)));
                }
                // UE8M0 exponent 125 => 2^-2 = 0.25 (distinct, non-zero, well-conditioned)
                for (std::size_t g = 0; g < 8U; ++g) { dst[256U + g] = static_cast<std::byte>(125U); }
            };
            if (lay == QuantLayout::RowPagedG32_4K) {
                const std::uint64_t rpp = geom.rows_per_page; // 15
                for (std::uint64_t r = 0; r < rows; ++r) {
                    const std::uint64_t pg  = r / rpp;
                    const std::uint64_t loc = r % rpp;
                    fill_row(payload.data() + off + pg * 4096U + loc * geom.row_bytes);
                }
            } else {
                for (std::uint64_t r = 0; r < rows; ++r) {
                    fill_row(payload.data() + off + r * geom.row_bytes);
                }
            }
            tensors.push_back({id, shape, QType::MXFP8, lay, off, geom.bytes});
            return id;
        };

        auto add_resource = [&](std::string id, const void* data, std::size_t n) {
            const auto off = reserve(n, 256U);
            if (n > 0U) { std::memcpy(payload.data() + off, data, n); }
            resources.push_back({std::move(id), off, n});
        };

        auto bind_whole = [&](std::string name, std::string obj) {
            bindings.push_back({std::move(name), std::move(obj), {}});
        };
        auto bind_part = [&](std::string name, std::string obj, std::uint64_t b, std::uint64_t e) {
            bindings.push_back({std::move(name), {}, {{std::move(obj), b, e}}});
        };

        // 24 distinct small primes per Engram layer whose exact sums match table heights.
        const std::array<std::int64_t, 24> primes_l0 = {
            31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
            83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
        };
        const std::array<std::int64_t, 24> primes_l1 = {
            37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
        };
        std::uint64_t sum_p0 = 0, sum_p1 = 0;
        for (auto p : primes_l0) sum_p0 += static_cast<std::uint64_t>(p);
        for (auto p : primes_l1) sum_p1 += static_cast<std::uint64_t>(p);

        const std::uint64_t H  = kH;
        const std::uint64_t V  = kV;
        const std::uint64_t Hq = kHq;
        const std::uint64_t D  = kHeadDim;
        const std::uint64_t Qr = kQLora;
        const std::uint64_t Or = kOLora;
        const std::uint64_t G  = kOGroups;
        const std::uint64_t Kg = (Hq * D) / G;
        const std::uint64_t Hi = kIndexHeads;
        const std::uint64_t Di = kIndexDim;
        const std::uint64_t I  = kMoeInter;
        const std::uint64_t S  = kStreams;

        // Root text embeddings & heads
        bind_whole("text/token_embedding", add_bf16("obj_tok_emb", {V, H}, 0.25F));
        bind_whole("text/final_norm", add_fp32_const("obj_final_norm", {H}, 1.0F, 0.05F));
        bind_whole("text/output_head", add_bf16("obj_out_head", {V, H}, 0.12F));
        if (opts.include_proposal_head) {
            bind_whole("proposal/head", add_fp8_row("obj_prop_head", {V, H}, 0.12F));
            uses.push_back({"proposal/head", "dspark/final_hidden",
                            opts.layout == SynthLayout::SparkExl3 ? "AllowA8" : "A16Only"});
        }

        auto is_kv_src = [](std::uint32_t l) { return l == 2 || l == 8 || l == 14 || l == 20; };
        auto is_idx_src = [](std::uint32_t l) {
            return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 ||
                   l == 36;
        };
        auto ratio_of = [](std::uint32_t l) -> std::uint32_t {
            if (l < 2) return 0U;
            if (l < 20) return 2U;
            return 1U;
        };

        auto add_mhc = [&](const std::string& p, const std::string& kind) {
            const std::string hc = p + "hc_" + kind + "_";
            bind_whole(hc + "fn", add_bf16(hc + "fn", {S * (S + 2U), S * H}, 0.02F));
            bind_whole(hc + "base", add_fp32_const(hc + "base", {S * (S + 2U)}, 0.05F, 0.05F));
            bind_whole(hc + "scale", add_fp32_const(hc + "scale", {3U}, 0.1F, 0.02F));
            bind_whole(p + kind + "_norm", add_fp32_const(p + kind + "_norm", {H}, 1.0F, 0.05F));
        };

        auto add_moe = [&](const std::string& p, std::uint64_t E, bool with_bias_vl,
                           std::uint32_t layer_idx, bool is_dspark) {
            const std::string f = p + "ffn/";
            bind_whole(f + "gate", add_bf16(f + "gate", {E, H}, 0.15F));
            // Give text bias and vision bias_vl opposite preferences so bias_vl clearly shifts routing!
            {
                const std::vector<std::uint64_t> sh_e{E};
                const auto geom = weight_geometry(QType::FP32, QuantLayout::Contiguous, sh_e);
                const auto off  = reserve(geom.bytes, 256U);
                for (std::uint64_t e = 0; e < E; ++e) {
                    write_f32_le(payload.data() + off + 4U * e, 0.25F * static_cast<float>(e));
                }
                tensors.push_back(
                    {f + "gate/bias", sh_e, QType::FP32, QuantLayout::Contiguous, off, geom.bytes});
                bind_whole(f + "gate/bias", f + "gate/bias");
            }
            if (with_bias_vl) {
                const std::vector<std::uint64_t> sh_e{E};
                const auto geom = weight_geometry(QType::FP32, QuantLayout::Contiguous, sh_e);
                const auto off  = reserve(geom.bytes, 256U);
                for (std::uint64_t e = 0; e < E; ++e) {
                    write_f32_le(payload.data() + off + 4U * e,
                                 0.25F * static_cast<float>(E - 1U - e) + 1.5F);
                }
                tensors.push_back({f + "gate/bias_vl", sh_e, QType::FP32, QuantLayout::Contiguous,
                                   off, geom.bytes});
                bind_whole(f + "gate/bias_vl", f + "gate/bias_vl");
            }
            bind_whole(f + "shared_experts/w1",
                       add_bf16(f + "shared_experts/w1", {I, H}, 0.03F));
            bind_whole(f + "shared_experts/w3",
                       add_bf16(f + "shared_experts/w3", {I, H}, 0.03F));
            bind_whole(f + "shared_experts/w2",
                       add_bf16(f + "shared_experts/w2", {H, I}, 0.03F));

            if (opts.layout == SynthLayout::SparkExl3) {
                // Mirror real Spark EXL3 heterogeneous per-layer bitwidths:
                //   main L0..17 & L25..39: (b3, b3, b3)
                //   main L18..24:          (b2, b2, b3)
                //   DSpark L0..2:          (b4, b4, b4)
                const bool mid_b2 = !is_dspark && (layer_idx >= 18U && layer_idx <= 24U);
                const QType q_gu =
                    is_dspark ? QType::EXL3_MUL1_B4
                              : (mid_b2 ? QType::EXL3_MUL1_B2 : QType::EXL3_MUL1_B3);
                const QType q_dn = is_dspark ? QType::EXL3_MUL1_B4 : QType::EXL3_MUL1_B3;
                bind_whole(f + "experts/w1",
                           add_exl3(f + "experts/w1", {E, I, H}, q_gu,
                                    QuantLayout::Exl3TileNMajor));
                bind_whole(f + "experts/w3",
                           add_exl3(f + "experts/w3", {E, I, H}, q_gu,
                                    QuantLayout::Exl3TileNMajor));
                bind_whole(f + "experts/w2",
                           add_exl3(f + "experts/w2", {E, H, I}, q_dn,
                                    QuantLayout::Exl3TileKMajor));
            } else {
                // Fused interleaved gate_up [E, 2*I, H] + down [E, H, I]:
                // MXFP8 AllowA8 when supported, otherwise FP4_E2M1_G256_FP32 AllowA8.
                const bool has_mxfp8_moe =
                    ops::common::target_capabilities().supports_moe_qtype(QType::MXFP8);
                const std::string gu_obj =
                    has_mxfp8_moe ? add_mxfp8(f + "experts/gate_up_obj", {E, 2U * I, H}, 122U)
                                  : add_fp4_g256(f + "experts/gate_up_obj", {E, 2U * I, H});
                const std::uint64_t w_elems = I * H;
                std::vector<Part> w1_parts, w3_parts;
                w1_parts.reserve(E);
                w3_parts.reserve(E);
                for (std::uint64_t e = 0; e < E; ++e) {
                    const std::uint64_t base = e * 2U * w_elems;
                    w1_parts.push_back({gu_obj, base, base + w_elems});
                    w3_parts.push_back({gu_obj, base + w_elems, base + 2U * w_elems});
                }
                bindings.push_back({f + "experts/w1", {}, std::move(w1_parts)});
                bindings.push_back({f + "experts/w3", {}, std::move(w3_parts)});
                bind_whole(f + "experts/w2",
                           has_mxfp8_moe ? add_mxfp8(f + "experts/w2", {E, H, I}, 122U)
                                         : add_fp4_g256(f + "experts/w2", {E, H, I}));
                uses.push_back({f + "experts/w1", f + "experts/w1/input", "AllowA8"});
                uses.push_back({f + "experts/w3", f + "experts/w3/input", "AllowA8"});
                uses.push_back({f + "experts/w2", f + "experts/w2/input", "AllowA8"});
            }
        };

        // Main 40 layers
        for (std::uint32_t l = 0; l < kL; ++l) {
            const std::string p = "text/layers/" + std::to_string(l) + "/";
            add_mhc(p, "attn");
            add_mhc(p, "ffn");
            // Fused wq_a + wkv physical object
            const auto qkv_obj = add_bf16(p + "attn/wq_a_wkv_obj", {Qr + D, H}, 0.03F);
            bind_part(p + "attn/wq_a", qkv_obj, 0U, Qr * H);
            bind_part(p + "attn/wkv", qkv_obj, Qr * H, (Qr + D) * H);
            bind_whole(p + "attn/q_norm", add_fp32_const(p + "attn/q_norm", {Qr}, 1.0F, 0.05F));
            bind_whole(p + "attn/kv_norm", add_fp32_const(p + "attn/kv_norm", {D}, 1.0F, 0.05F));
            bind_whole(p + "attn/wq_b", add_bf16(p + "attn/wq_b", {Hq * D, Qr}, 0.025F));
            bind_whole(p + "attn/attn_sink",
                       add_fp32_const(p + "attn/attn_sink", {Hq}, 0.0F, 0.25F));
            if (opts.layout == SynthLayout::SparkExl3) {
                bind_whole(p + "attn/wo_a", add_mxfp8(p + "attn/wo_a", {G, Or, Kg}, 121U));
                uses.push_back({p + "attn/wo_a", p + "attn/wo_a/input", "AllowA8"});
            } else {
                bind_whole(p + "attn/wo_a", add_bf16(p + "attn/wo_a", {G, Or, Kg}, 0.02F));
            }
            bind_whole(p + "attn/wo_b", add_bf16(p + "attn/wo_b", {H, G * Or}, 0.025F));

            if (is_kv_src(l)) {
                const std::uint32_t r = ratio_of(l);
                if (r > 1U) {
                    const auto comp_obj =
                        add_bf16(p + "attn/compressor/fused_obj", {2U * D, H}, 0.03F);
                    bind_part(p + "attn/compressor/wkv", comp_obj, 0U, D * H);
                    bind_part(p + "attn/compressor/wgate", comp_obj, D * H, 2U * D * H);
                } else {
                    bind_whole(p + "attn/compressor/wkv",
                               add_bf16(p + "attn/compressor/wkv", {D, H}, 0.03F));
                }
                bind_whole(p + "attn/compressor/norm",
                           add_fp32_const(p + "attn/compressor/norm", {D}, 1.0F, 0.05F));
                bind_whole(p + "attn/indexer/wk",
                           add_bf16(p + "attn/indexer/wk", {Di, D}, 0.03F));
                bind_whole(p + "attn/indexer/k_norm",
                           add_fp32_const(p + "attn/indexer/k_norm", {Di}, 1.0F, 0.05F));
            }
            if (is_idx_src(l)) {
                bind_whole(p + "attn/indexer/wq_b",
                           add_bf16(p + "attn/indexer/wq_b", {Hi * Di, Qr}, 0.025F));
                bind_whole(p + "attn/indexer/weights_proj",
                           add_bf16(p + "attn/indexer/weights_proj", {Hi, H}, 0.04F));
            }
            if (opts.include_engram && (l == 1U || l == 14U)) {
                const std::uint64_t cols  = 3U * 8U;
                const std::uint64_t erows = (l == 1U) ? sum_p0 : sum_p1;
                const QuantLayout elay =
                    (opts.layout == SynthLayout::SparkExl3 || opts.engram_paged4k)
                        ? QuantLayout::RowPagedG32_4K
                        : QuantLayout::RowInterleavedMxfp8;
                bind_whole(p + "engram/wkv",
                           add_bf16(p + "engram/wkv", {(S + 1U) * H, cols * 256U}, 0.03F));
                bind_whole(p + "engram/qk_weight",
                           add_fp32_const(p + "engram/qk_weight", {S, H}, 1.0F, 0.15F));
                bind_whole(p + "engram/embed",
                           add_engram_table(p + "engram/embed", erows, elay));
            }
            add_moe(p, kMainExperts, opts.include_bias_vl, l, false);
        }

        // DSpark 3 layers (4 experts / top-3)
        bind_whole("dspark/layers/0/main_proj",
                   add_bf16("dspark/layers/0/main_proj", {H, 3U * H}, 0.03F));
        bind_whole("dspark/layers/0/main_norm",
                   add_fp32_const("dspark/layers/0/main_norm", {H}, 1.0F, 0.05F));
        for (std::uint32_t d = 0; d < kDsparkL; ++d) {
            const std::string p = "dspark/layers/" + std::to_string(d) + "/";
            add_mhc(p, "attn");
            add_mhc(p, "ffn");
            bind_whole(p + "attn/wkv", add_bf16(p + "attn/wkv", {D, H}, 0.03F));
            bind_whole(p + "attn/kv_norm", add_fp32_const(p + "attn/kv_norm", {D}, 1.0F, 0.05F));
            bind_whole(p + "attn/wq_a", add_bf16(p + "attn/wq_a", {Qr, H}, 0.03F));
            bind_whole(p + "attn/q_norm", add_fp32_const(p + "attn/q_norm", {Qr}, 1.0F, 0.05F));
            bind_whole(p + "attn/wq_b", add_bf16(p + "attn/wq_b", {Hq * D, Qr}, 0.025F));
            bind_whole(p + "attn/attn_sink",
                       add_fp32_const(p + "attn/attn_sink", {Hq}, 0.0F, 0.25F));
            if (opts.layout == SynthLayout::SparkExl3) {
                bind_whole(p + "attn/wo_a", add_mxfp8(p + "attn/wo_a", {G, Or, Kg}, 121U));
                uses.push_back({p + "attn/wo_a", p + "attn/wo_a/input", "AllowA8"});
            } else {
                bind_whole(p + "attn/wo_a", add_bf16(p + "attn/wo_a", {G, Or, Kg}, 0.02F));
            }
            bind_whole(p + "attn/wo_b", add_bf16(p + "attn/wo_b", {H, G * Or}, 0.025F));
            add_moe(p, kDspExperts, false, d, true);
        }
        const std::string plast = "dspark/layers/" + std::to_string(kDsparkL - 1U) + "/";
        bind_whole(plast + "norm", add_fp32_const(plast + "norm", {H}, 1.0F, 0.05F));
        bind_whole(plast + "markov_head/embed",
                   add_bf16(plast + "markov_head/embed", {V, kMarkovRank}, 0.15F));
        bind_whole(plast + "markov_head/head",
                   add_bf16(plast + "markov_head/head", {V, kMarkovRank}, 0.15F));
        if (opts.include_confidence_head) {
            bind_whole(plast + "confidence_head/proj",
                       add_fp32_const(plast + "confidence_head/proj", {1U, H + kMarkovRank}, 0.02F,
                                      0.02F));
        }

        // Vision (2L ViT + 3x3 Aligner + 3 separator vectors)
        if (opts.include_vision) {
            const std::uint64_t Hv = kVisH;
            const std::uint64_t Iv = kVisInter;
            const std::uint64_t Pw = 3U * 14U * 14U;
            const std::uint64_t Aw = 9U * Hv;
            bind_whole("vision/patch_embed/proj",
                       add_bf16("vision/patch_embed/proj", {Hv, Pw}, 0.05F));
            bind_whole("vision/patch_embed/proj/bias",
                       add_bf16("vision/patch_embed/proj/bias", {Hv}, 0.05F));
            bind_whole("vision/norm", add_fp32_const("vision/norm", {Hv}, 1.0F, 0.05F));
            for (std::uint32_t i = 0; i < kVisLayers; ++i) {
                const std::string b = "vision/blocks/" + std::to_string(i) + "/";
                bind_whole(b + "norm1", add_fp32_const(b + "norm1", {Hv}, 1.0F, 0.05F));
                bind_whole(b + "norm2", add_fp32_const(b + "norm2", {Hv}, 1.0F, 0.05F));
                bind_whole(b + "attn/wqkv", add_bf16(b + "attn/wqkv", {3U * Hv, Hv}, 0.05F));
                bind_whole(b + "attn/wqkv/bias",
                           add_bf16(b + "attn/wqkv/bias", {3U * Hv}, 0.05F));
                bind_whole(b + "attn/wo", add_bf16(b + "attn/wo", {Hv, Hv}, 0.05F));
                bind_whole(b + "attn/wo/bias", add_bf16(b + "attn/wo/bias", {Hv}, 0.05F));
                bind_whole(b + "mlp/w1", add_bf16(b + "mlp/w1", {2U * Iv, Hv}, 0.05F));
                bind_whole(b + "mlp/w2", add_bf16(b + "mlp/w2", {Hv, Iv}, 0.05F));
            }
            bind_whole("vision/aligner/w1", add_bf16("vision/aligner/w1", {H, Aw}, 0.08F));
            bind_whole("vision/aligner/w1/bias", add_bf16("vision/aligner/w1/bias", {H}, 0.05F));
            bind_whole("vision/aligner/w2", add_bf16("vision/aligner/w2", {H, H}, 0.08F));
            bind_whole("vision/aligner/w2/bias", add_bf16("vision/aligner/w2/bias", {H}, 0.05F));
            bind_whole("vision/image_start", add_bf16("vision/image_start", {H}, 0.40F));
            bind_whole("vision/image_newline", add_bf16("vision/image_newline", {H}, 0.40F));
            bind_whole("vision/image_end", add_bf16("vision/image_end", {H}, 0.40F));
        }

        // Embedded text resources: tokenizer + generation_config + baked Engram resources
        const std::string tok_json = make_minimal_tokenizer_json();
        const std::string tok_cfg  = R"({"bos_token":"<eos>","eos_token":"<eos>"})";
        const std::string gen_cfg  = R"({"eos_token_id":[1],"temperature":0.0})";
        add_resource("resource/text/tokenizer.json", tok_json.data(), tok_json.size());
        add_resource("resource/text/tokenizer_config.json", tok_cfg.data(), tok_cfg.size());
        add_resource("resource/text/generation_config.json", gen_cfg.data(), gen_cfg.size());

        if (opts.include_engram) {
            std::vector<std::int32_t> cmap(V);
            for (std::uint64_t i = 0; i < V; ++i) { cmap[i] = static_cast<std::int32_t>(i % 64U); }
            std::vector<std::int64_t> mult = {
                1000003LL, 2000003LL, 3000017LL, 4000037LL,
                5000011LL, 6000011LL, 7000003LL, 8000009LL,
            };
            std::vector<std::int64_t> primes;
            primes.insert(primes.end(), primes_l0.begin(), primes_l0.end());
            primes.insert(primes.end(), primes_l1.begin(), primes_l1.end());
            add_resource("resource/text/compressed_token_map", cmap.data(),
                         cmap.size() * sizeof(std::int32_t));
            add_resource("resource/text/engram_multipliers", mult.data(),
                         mult.size() * sizeof(std::int64_t));
            add_resource("resource/text/engram_primes", primes.data(),
                         primes.size() * sizeof(std::int64_t));
        }

        // Assemble component metadata JSON
        std::ostringstream ratios;
        ratios << "[";
        for (std::uint32_t l = 0; l < kL + kDsparkL; ++l) {
            if (l > 0) ratios << ',';
            ratios << (l >= kL ? 0U : ratio_of(l));
        }
        ratios << "]";

        std::ostringstream comp;
        comp << R"({"text":{"config":{)"
             << R"("model_type":"deepseek_v41_text","architectures":["DeepseekV41ForCausalLM"],)"
             << R"("hidden_size":)" << H << R"(,"vocab_size":)" << V << R"(,"num_hidden_layers":)"
             << kL << R"(,"num_nextn_predict_layers":)" << kDsparkL
             << R"(,"rms_norm_eps":1e-20,"swiglu_limit":10.0,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,)"
             << R"("rope_theta":10000.0,"compress_rope_theta":160000.0,)"
             << R"("rope_scaling":{"rope_type":"yarn","factor":16.0,"beta_fast":32.0,"beta_slow":1.0,)"
             << R"("original_max_position_embeddings":65536},)"
             << R"("num_attention_heads":)" << Hq << R"(,"head_dim":)" << D
             << R"(,"qk_rope_head_dim":)" << kRopeDim << R"(,"q_lora_rank":)" << Qr
             << R"(,"o_lora_rank":)" << Or << R"(,"o_groups":)" << G << R"(,"sliding_window":)"
             << kWindow << R"(,"index_n_heads":)" << Hi << R"(,"index_head_dim":)" << Di
             << R"(,"index_topk":)" << kIndexTopK
             << R"(,"candidate_source_layer_id":20,"candidate_topk_blocks":)" << kCandTopK
             << R"(,"candidate_block_size":)" << kCandBlk << R"(,"compress_ratios":)"
             << ratios.str()
             << R"(,"kv_source_layer_ids":[2,8,14,20],"index_source_layer_ids":[2,8,14,20,24,28,32,36],)"
             << R"("scoring_func":"sqrtsoftplus","norm_topk_prob":true,"n_routed_experts":)"
             << kMainExperts << R"(,"n_shared_experts":1,"num_experts_per_tok":)" << kMainTopK
             << R"(,"moe_intermediate_size":)" << I
             << R"(,"gate_temp":1.0,"routed_scaling_factor":1.5,)"
             << R"("image_token_id":)" << kImageTokId << R"(,"eos_token_id":[)" << kEosId << "]";
        if (opts.include_engram) {
            comp << R"(,"engram_layer_ids":[1,14],"engram_num_embeddings":[)" << sum_p0 << ','
                 << sum_p1
                 << R"(],"engram_max_ngram_size":4,"engram_vocab_size":)" << V
                 << R"(,"engram_compressed_vocab_size":64,"engram_n_heads":8,"engram_head_dim":256,)"
                 << R"("engram_pad_token_id":2)";
        }
        comp << R"(},"resources":{"tokenizer.json":"resource/text/tokenizer.json",)"
             << R"("tokenizer_config.json":"resource/text/tokenizer_config.json",)"
             << R"("generation_config.json":"resource/text/generation_config.json")";
        if (opts.include_engram) {
            comp << R"(,"compressed_token_map":"resource/text/compressed_token_map",)"
                 << R"("engram_multipliers":"resource/text/engram_multipliers",)"
                 << R"("engram_primes":"resource/text/engram_primes")";
        }
        comp << "}";
        if (opts.include_proposal_head) { comp << R"(,"proposal":{"domain":"full"})"; }
        comp << "}";
        comp << R"(,"dspark":{"target":"text","config":{)"
             << R"("model_type":"deepseek_v41_dspark","num_hidden_layers":)" << kDsparkL
             << R"(,"dspark_block_size":)" << kDspBlock << R"(,"dspark_noise_token_id":)"
             << kNoiseId << R"(,"dspark_target_layer_ids":[37,38,39],"dspark_markov_rank":)"
             << kMarkovRank << R"(,"dspark_n_routed_experts":)" << kDspExperts
             << R"(,"dspark_num_experts_per_tok":)" << kDspTopK << "}}";
        if (opts.include_vision) {
            comp << R"(,"vision":{"target":"text","config":{)"
                 << R"("num_hidden_layers":)" << kVisLayers << R"(,"hidden_size":)" << kVisH
                 << R"(,"num_attention_heads":)" << kVisHeads << R"(,"intermediate_size":)"
                 << kVisInter
                 << R"(,"patch_size":14,"downsample_ratio":3,"min_pixels":196,"max_image_tokens":64,)"
                 << R"("rope_theta":10000.0,"norm_eps":1e-6}})";
        }
        comp << "}";

        const std::uint64_t payload_total =
            artifact::align_up(std::max<std::size_t>(payload.size(), 4096U), 4096U, "payload");
        payload.resize(static_cast<std::size_t>(payload_total), std::byte{0});

        std::ostringstream js;
        js << R"({"files":[{"path":null,"payload_bytes":)" << payload_total << R"(}],"objects":[)";
        bool first = true;
        for (const auto& t : tensors) {
            if (!first) js << ',';
            first = false;
            js << R"({"id":")" << t.id << R"(","kind":"tensor","shape":[)";
            for (std::size_t d = 0; d < t.shape.size(); ++d) {
                if (d > 0) js << ',';
                js << t.shape[d];
            }
            js << R"(],"format":")" << artifact::format_name(t.format) << R"(","layout":")"
               << artifact::layout_name(t.layout) << R"(","offset":)" << t.offset << R"(,"bytes":)"
               << t.bytes << "}";
        }
        for (const auto& r : resources) {
            if (!first) js << ',';
            first = false;
            js << R"({"id":")" << r.id
               << R"(","kind":"resource","encoding":"raw_bytes_v1","offset":)" << r.offset
               << R"(,"bytes":)" << r.bytes << "}";
        }
        js << R"(],"components":)" << comp.str() << R"(,"bindings":{)";
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (i > 0) js << ',';
            const auto& b = bindings[i];
            js << '"' << b.name << R"(":)";
            if (!b.whole.empty()) {
                js << R"({"object":")" << b.whole << R"("})";
            } else {
                js << R"({"parts":[)";
                for (std::size_t j = 0; j < b.parts.size(); ++j) {
                    if (j > 0) js << ',';
                    js << R"({"object":")" << b.parts[j].object << R"(","range":[)"
                       << b.parts[j].begin << ',' << b.parts[j].end << "]}";
                }
                js << "]}";
            }
        }
        js << R"(},"uses":[)";
        for (std::size_t i = 0; i < uses.size(); ++i) {
            if (i > 0) js << ',';
            js << R"({"parameter":")" << uses[i].param << R"(","input":")" << uses[i].input
               << R"(","activation_policy":")" << uses[i].policy << R"("})";
        }
        js << R"(],"metadata":{"name":"dsv41-gpu-synthetic"}})";

        const std::string json_str = js.str();
        std::array<std::byte, 32> header{};
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
        write_u64_le(header.data() + 8, json_str.size());
        for (std::size_t i = 0; i < 16U; ++i) { header[16U + i] = static_cast<std::byte>(0x61U + i); }
        const auto payload_start =
            artifact::align_up(32U + json_str.size(), artifact::kPayloadAlignment, "ps");

        static std::atomic<std::uint64_t> seq{0U};
        dir = std::filesystem::temp_directory_path() /
              ("ninfer_dsv41_gpu_" + tag + "_" + std::to_string(::getpid()) + "_" +
               std::to_string(seq.fetch_add(1U)));
        std::filesystem::create_directories(dir);
        path = dir / "model.ninfer";

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        REQUIRE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(header.data()),
                  static_cast<std::streamsize>(header.size()));
        ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
        const std::size_t pad = static_cast<std::size_t>(payload_start - (32U + json_str.size()));
        if (pad > 0U) {
            std::vector<char> zeros(pad, 0);
            ofs.write(zeros.data(), static_cast<std::streamsize>(pad));
        }
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
        ofs.close();
        REQUIRE(ofs.good());
    }
};

// ============================================================================
// 3. Test Helpers (Page Binding, Step Execution, Logprob Comparison)
// ============================================================================

struct ArenaLayoutHelper {
    std::size_t state_stride = 0;
    std::size_t page_stride  = 0;
    std::uint32_t num_seqs   = 0;
    std::uint32_t num_pages  = 0;
    std::size_t pages_base   = 0;
    std::size_t bridge_base  = 0;

    [[nodiscard]] std::size_t state_offset(std::uint32_t seq) const noexcept {
        return static_cast<std::size_t>(seq) * state_stride;
    }
    [[nodiscard]] std::size_t page_offset(std::uint32_t seq, std::uint32_t pg) const noexcept {
        return pages_base + (static_cast<std::size_t>(seq) * num_pages + pg) * page_stride;
    }
    [[nodiscard]] std::size_t bridge_offset(std::uint32_t slot, std::size_t bridge_bytes) const noexcept {
        return bridge_base + static_cast<std::size_t>(slot) * align_up(bridge_bytes, 256U);
    }
};

ArenaLayoutHelper make_arena_helper(const context::CompiledContextSchema& schema,
                                    std::size_t arena_bytes, std::uint32_t num_seqs,
                                    std::uint32_t num_pages, std::size_t reserve_bridge = 0U) {
    ArenaLayoutHelper h{};
    h.state_stride = align_up(schema.device_state_bytes, 256U);
    h.page_stride  = align_up(schema.paged_tracks.at(0).record_bytes, 256U);
    h.num_seqs     = num_seqs;
    h.num_pages    = num_pages;
    h.pages_base   = align_up(static_cast<std::size_t>(num_seqs) * h.state_stride, 256U);
    h.bridge_base  = align_up(
        h.pages_base + static_cast<std::size_t>(num_seqs) * num_pages * h.page_stride, 256U);
    REQUIRE(h.bridge_base + reserve_bridge <= arena_bytes);
    return h;
}

context::ContextStepPatch make_page_patch(const ArenaLayoutHelper& h, std::uint32_t seq) {
    context::ContextStepPatch patch{};
    for (std::uint32_t pg = 0; pg < h.num_pages; ++pg) {
        patch.device_page_writes.push_back(context::PageTableWrite{
            .track_id     = 0U,
            .table_row    = seq,
            .logical_page = pg,
            .offset       = context::PageOffset256::from_bytes(h.page_offset(seq, pg)),
        });
    }
    return patch;
}

model::ModelLoadOptions make_base_opts(const SyntheticDsv41GpuArtifact& art) {
    model::ModelLoadOptions opt{};
    opt.artifact_path          = art.path.string();
    opt.model_id               = "dsv41-synthetic";
    opt.device_id              = 0;
    opt.kv_quant               = model::KvQuantKind::Fp8G128;
    opt.max_batch_size         = 4U;
    opt.max_prefill_tokens     = 256U;
    opt.max_context_tokens     = 512U;
    opt.memory.kv_cache_budget = std::size_t{64} << 20;
    opt.enable_vision          = false;
    opt.enable_graph           = false;
    opt.enable_warmup          = false;
    opt.enable_decode_overlap  = false;
    opt.enable_prefix_cache    = false;
    opt.ngram_placement        = model::NgramPlacement::Device;
    opt.parallel.stage_layers  = {{0U, SyntheticDsv41GpuArtifact::kL}};
    return opt;
}

std::vector<model::SequenceStepOutput> run_step_blocking(model::ExecutionBackend& backend,
                                                         const model::StepCommand& cmd,
                                                         bool auto_approve_spec = false,
                                                         std::vector<TokenId>* out_drafts = nullptr) {
    model::CollectiveEnvelope env{};
    env.step_id     = cmd.step_id;
    env.flight_slot = cmd.flight_slot;
    env.replica_commands.push_back(cmd);
    backend.submit_envelope(env);

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    std::vector<model::SequenceStepOutput> result;
    bool retired = false;
    while (!retired && std::chrono::steady_clock::now() < dl) {
        if (auto_approve_spec) {
            for (const auto& need : backend.poll_decisions(0U)) {
                model::DecisionBatch dec{};
                dec.step_id     = need.step_id;
                dec.flight_slot = need.flight_slot;
                dec.replica_id  = need.replica_id;
                dec.stage       = need.stage;
                for (const auto& req : need.requests) {
                    if (out_drafts != nullptr && need.stage == model::DecisionStage::DraftProposal) {
                        *out_drafts = req.proposed_drafts;
                    }
                    dec.inputs.push_back(model::SequenceDecisionInput{
                        .request_id                = req.request_id,
                        .seq_id                    = req.seq_id,
                        .mask_active               = false,
                        .grammar_rejected_proposal = false,
                        .approved_drafts           = req.proposed_drafts,
                        .grammar_mask              = {},
                    });
                }
                backend.submit_decisions(dec);
            }
        }
        for (const auto& o : backend.poll_outcomes(0U)) {
            INFO(o.error);
            REQUIRE(o.ok());
            if (!o.outputs.empty()) { result = o.outputs; }
            if (o.device_retired) { retired = true; }
        }
        if (!retired) { std::this_thread::yield(); }
    }
    REQUIRE(retired);
    return result;
}

void check_finite_logprobs(const model::SequenceStepOutput& out, std::size_t expected_top_k) {
    REQUIRE(!out.generated_tokens.empty());
    REQUIRE(!out.token_logprobs.empty());
    for (const auto& lp : out.token_logprobs) {
        CHECK(std::isfinite(lp.logprob));
        CHECK(lp.logprob <= 0.01F);
        REQUIRE(lp.top_logprobs.size() == expected_top_k);
        for (const auto& [tid, val] : lp.top_logprobs) {
            CHECK(tid >= 0);
            CHECK(tid < static_cast<TokenId>(SyntheticDsv41GpuArtifact::kV));
            CHECK(std::isfinite(val));
        }
    }
}

float max_shared_top_logprob_diff(const model::TokenLogprob& a, const model::TokenLogprob& b,
                                  std::size_t& shared_count) {
    shared_count = 0U;
    float max_d  = 0.0F;
    for (const auto& [ta, la] : a.top_logprobs) {
        for (const auto& [tb, lb] : b.top_logprobs) {
            if (ta == tb) {
                ++shared_count;
                max_d = std::max(max_d, std::fabs(la - lb));
            }
        }
    }
    return max_d;
}

// 1x1 dark and bright PNGs for real VisionPreprocessor E2E tests
constexpr std::string_view kDarkPngUri =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGPgAgAADAALZzornAAAAABJRU5ErkJggg==";
constexpr std::string_view kLightPngUri =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4AAAA8gDxnPEd5gAAAABJRU5ErkJggg==";

} // namespace

// ============================================================================
// Scenario 1: Prefill Exact vs YoCo Bounded Replay, Multi-Turn Warm/Cold/Short
//             Followup, Dual Layouts (F4F8 & Spark EXL3) + Nvfp4G16 & Fp8G128
// ============================================================================

TEST_CASE("dsv41 GPU: Prefill Exact vs YoCo Bounded Replay, multi-turn followup, F4F8 & Spark EXL3") {
    runtime::register_builtin_models();

    // 1A. F4F8 layout (AllowA8) + target-native KV
    SyntheticDsv41GpuArtifact f4f8_art({.layout = SynthLayout::F4F8}, "f4f8_yoco");
    auto opt      = make_base_opts(f4f8_art);
    opt.kv_quant  = default_synth_kv_quant();
    auto inst     = runtime::load_model_instance(opt);
    const auto& d = inst->descriptor();
    CHECK(d.architecture == "deepseek_v41");
    CHECK(d.model_spec.decoder_start_layer == 20U);
    CHECK(d.model_spec.decoder_tail_tokens == 134U);
    CHECK(d.model_spec.supports_exact_swa);
    CHECK(d.model_spec.pd_handoff_mode == model::PdHandoffMode::FullState);

    auto& backend = inst->execution_backend();
    const auto ah = make_arena_helper(d.model_spec.context_schema, inst->device_arena()->size(),
                                      2U, 8U);
    {
        DeviceContext zctx(0);
        zero_device_bytes_kernel_async(inst->device_arena()->span(), zctx.compute_view());
        zctx.synchronize(StreamDomain::Compute);
    }

    // 200-token prompt (> 128 SWA window, spans 7 compressed pages of 32 tokens!)
    constexpr std::uint32_t kPromptLen = 200U;
    std::vector<TokenId> prompt(kPromptLen);
    for (std::uint32_t i = 0; i < kPromptLen; ++i) {
        prompt[i] = static_cast<TokenId>(10U + ((i * 17U + 3U) % 200U));
    }

    // Sequence 0: Exact Prefill (require_exact_swa = true, zero compaction)
    model::StepCommand cmd_exact{};
    cmd_exact.step_id       = 1U;
    cmd_exact.flight_slot   = 0U;
    cmd_exact.mode          = model::StepMode::Prefill;
    cmd_exact.context_patch = make_page_patch(ah, 0U);
    {
        model::SequenceStepWork w{};
        w.request_id              = 1U;
        w.seq_id                  = 1U;
        w.table_row               = 0U;
        w.kind                    = model::SequenceWorkKind::Prefill;
        w.token_offset            = 0U;
        w.token_count             = kPromptLen;
        w.input_tokens            = prompt;
        w.zero_init_state         = true;
        w.src_state_offset        = context::kInvalidByteOffset;
        w.dst_state_offset        = ah.state_offset(0U);
        w.require_exact_swa       = true;
        w.decoder_start_pos       = 0U;
        w.sampling.temperature    = 0.0F;
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs   = 8U;
        cmd_exact.work.push_back(std::move(w));
    }
    const auto out_exact = run_step_blocking(backend, cmd_exact);
    REQUIRE(out_exact.size() == 1U);
    check_finite_logprobs(out_exact[0], 8U);

    // Sequence 1: YoCo Bounded Replay (decoder_start_pos = 200 - 134 = 66, L19->L20 compaction!)
    model::StepCommand cmd_yoco{};
    cmd_yoco.step_id       = 2U;
    cmd_yoco.flight_slot   = 1U;
    cmd_yoco.mode          = model::StepMode::Prefill;
    cmd_yoco.context_patch = make_page_patch(ah, 1U);
    {
        model::SequenceStepWork w{};
        w.request_id              = 2U;
        w.seq_id                  = 2U;
        w.table_row               = 1U;
        w.kind                    = model::SequenceWorkKind::Prefill;
        w.token_offset            = 0U;
        w.token_count             = kPromptLen;
        w.input_tokens            = prompt;
        w.zero_init_state         = true;
        w.src_state_offset        = context::kInvalidByteOffset;
        w.dst_state_offset        = ah.state_offset(1U);
        w.require_exact_swa       = false;
        w.decoder_start_pos       = kPromptLen - d.model_spec.decoder_tail_tokens;
        w.decoder_swa_valid_floor = w.decoder_start_pos;
        w.sampling.temperature    = 0.0F;
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs   = 8U;
        cmd_yoco.work.push_back(std::move(w));
    }
    const auto out_yoco = run_step_blocking(backend, cmd_yoco);
    REQUIRE(out_yoco.size() == 1U);
    check_finite_logprobs(out_yoco[0], 8U);

    // Verify ALL live compressed planes (c2 L2/8/14 + c1 L20) were populated on every active page
    // on both Exact & YoCo (deterministic bit-exact plane equality across Exact vs YoCo is verified
    // in 1B on EXL3 without MXFP8 atomic FP32 MoE reduction jitter).
    DeviceContext readback(0);
    const auto& track0 = d.model_spec.context_schema.paged_tracks.at(0);
    const std::uint32_t populated_pages =
        (kPromptLen + track0.spec.block_tokens - 1U) / track0.spec.block_tokens;
    std::vector<std::byte> pg_exact(ah.page_stride), pg_yoco(ah.page_stride);
    for (std::uint32_t pg = 0; pg < populated_pages; ++pg) {
        copy_bytes({pg_exact.data(), ah.page_stride, MemoryKind::Cpu},
                   inst->device_arena()->span().subspan(ah.page_offset(0U, pg), ah.page_stride),
                   readback.compute_view());
        copy_bytes({pg_yoco.data(), ah.page_stride, MemoryKind::Cpu},
                   inst->device_arena()->span().subspan(ah.page_offset(1U, pg), ah.page_stride),
                   readback.compute_view());
        for (const auto& p : track0.planes) {
            bool any_ex = false, any_yo = false;
            for (std::size_t b = 0U; b < p.bytes; ++b) {
                if (pg_exact[p.offset_bytes + b] != std::byte{0}) { any_ex = true; }
                if (pg_yoco[p.offset_bytes + b] != std::byte{0}) { any_yo = true; }
            }
            CHECK(any_ex);
            CHECK(any_yo);
        }
    }

    // Verify final top-8 logprobs remain tightly aligned between Exact (full L20..39 multi-hop SWA)
    // and YoCo Bounded Replay (L20..39 SWA floored at decoder_start_pos=66). Because Exact vs YoCo
    // have genuinely different multi-hop SWA receptive fields on untrained random weights, require
    // >= 4/8 shared top-8 tokens and tight logprob agreement (< 0.50).
    std::size_t shared = 0U;
    const float max_lp_diff = max_shared_top_logprob_diff(
        out_exact[0].token_logprobs[0], out_yoco[0].token_logprobs[0], shared);
    CHECK(shared >= 4U);
    CHECK(max_lp_diff < 0.50F);

    // Multi-turn warm continuation: 16-token short followup on Seq 1 + readonly prefix replay!
    std::vector<TokenId> followup(16U);
    for (std::uint32_t i = 0; i < 16U; ++i) { followup[i] = static_cast<TokenId>(30U + i); }
    model::StepCommand cmd_follow{};
    cmd_follow.step_id     = 3U;
    cmd_follow.flight_slot = 0U;
    cmd_follow.mode        = model::StepMode::Prefill;
    {
        model::SequenceStepWork w{};
        w.request_id        = 2U;
        w.seq_id            = 2U;
        w.table_row         = 1U;
        w.kind              = model::SequenceWorkKind::Prefill;
        w.token_offset      = kPromptLen;
        w.token_count       = 16U;
        w.input_tokens      = followup;
        w.ngram_history_ids = {prompt[kPromptLen - 3U], prompt[kPromptLen - 2U],
                               prompt[kPromptLen - 1U]};
        w.zero_init_state   = false;
        w.src_state_offset  = ah.state_offset(1U);
        w.dst_state_offset  = ah.state_offset(1U);
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs    = 4U;
        cmd_follow.work.push_back(std::move(w));
    }
    const auto out_follow = run_step_blocking(backend, cmd_follow);
    REQUIRE(out_follow.size() == 1U);
    check_finite_logprobs(out_follow[0], 4U);

    // Snapshot seq 0 compressed pages BEFORE readonly replay to verify prefix-cache immutability!
    std::vector<std::vector<std::byte>> snap_before_replay(6U, std::vector<std::byte>(ah.page_stride));
    for (std::uint32_t pg = 0; pg < 6U; ++pg) {
        copy_bytes({snap_before_replay[pg].data(), ah.page_stride, MemoryKind::Cpu},
                   inst->device_arena()->span().subspan(ah.page_offset(0U, pg), ah.page_stride),
                   readback.compute_view());
    }
    readback.synchronize(StreamDomain::Compute);

    // Prefix-cache readonly replay (re-seeding SWA tail 128 tokens without rewriting compressed KV)
    model::StepCommand cmd_replay{};
    cmd_replay.step_id     = 4U;
    cmd_replay.flight_slot = 1U;
    cmd_replay.mode        = model::StepMode::Prefill;
    {
        model::SequenceStepWork w{};
        w.request_id              = 1U;
        w.seq_id                  = 1U;
        w.table_row               = 0U;
        w.kind                    = model::SequenceWorkKind::Prefill;
        w.token_offset            = kPromptLen - 128U;
        w.token_count             = 128U;
        w.input_tokens            = std::vector<TokenId>(prompt.end() - 128, prompt.end());
        w.ngram_history_ids       = {prompt[kPromptLen - 131U], prompt[kPromptLen - 130U],
                                     prompt[kPromptLen - 129U]};
        w.zero_init_state         = true;
        w.src_state_offset        = context::kInvalidByteOffset;
        w.dst_state_offset        = ah.state_offset(0U);
        w.is_kv_readonly_replay   = true;
        w.encoder_swa_valid_floor = kPromptLen - 128U;
        w.decoder_swa_valid_floor = kPromptLen - 128U;
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs    = 4U;
        cmd_replay.work.push_back(std::move(w));
    }
    const auto out_replay = run_step_blocking(backend, cmd_replay);
    REQUIRE(out_replay.size() == 1U);
    check_finite_logprobs(out_replay[0], 4U);
    // Compressed KV pages MUST remain bit-for-bit immutable after readonly replay!
    for (std::uint32_t pg = 0; pg < 6U; ++pg) {
        std::vector<std::byte> snap_after(ah.page_stride);
        copy_bytes({snap_after.data(), ah.page_stride, MemoryKind::Cpu},
                   inst->device_arena()->span().subspan(ah.page_offset(0U, pg), ah.page_stride),
                   readback.compute_view());
        readback.synchronize(StreamDomain::Compute);
        CHECK(snap_after == snap_before_replay[pg]);
    }

    // 1B. Spark EXL3 layout (3-bank EXL3_MUL1_B3/B2 + RowPagedG32_4K DiskIoUringTable + Nvfp4G16):
    //     Deterministic EXL3 MoE lets us verify bit-exact equality across ALL 8 live compressed
    //     planes (c2 L2/8/14 + c1 L20 via run_l20_kv_bridge_ragged) between Exact and YoCo!
    if (!target_supports_exl3_moe()) { return; }
    SyntheticDsv41GpuArtifact exl3_art({.layout = SynthLayout::SparkExl3}, "spark_exl3");
    std::atomic<bool> offload_busy{false};
    auto exl3_opt               = make_base_opts(exl3_art);
    exl3_opt.kv_quant           = model::KvQuantKind::Nvfp4G16;
    exl3_opt.ngram_placement    = model::NgramPlacement::Disk;
    exl3_opt.host_offload_busy  = &offload_busy;
    auto exl3_inst              = runtime::load_model_instance(exl3_opt);
    CHECK(exl3_inst->descriptor().ngram_placement_name == "disk");
    CHECK(exl3_inst->descriptor().ngram_format_name == "mxfp8_paged4k");
    const auto ah_exl3 = make_arena_helper(exl3_inst->descriptor().model_spec.context_schema,
                                           exl3_inst->device_arena()->size(), 2U, 8U);
    {
        DeviceContext zctx(0);
        zero_device_bytes_kernel_async(exl3_inst->device_arena()->span(), zctx.compute_view());
        zctx.synchronize(StreamDomain::Compute);
    }

    auto make_exl3_cmd = [&](model::StepId sid, std::uint32_t row, bool exact) {
        model::StepCommand c{};
        c.step_id       = sid;
        c.flight_slot   = row % 2U;
        c.mode          = model::StepMode::Prefill;
        c.context_patch = make_page_patch(ah_exl3, row);
        model::SequenceStepWork w{};
        w.request_id              = 10U + row;
        w.seq_id                  = 10U + row;
        w.table_row               = row;
        w.kind                    = model::SequenceWorkKind::Prefill;
        w.token_offset            = 0U;
        w.token_count             = kPromptLen;
        w.input_tokens            = prompt;
        w.zero_init_state         = true;
        w.src_state_offset        = context::kInvalidByteOffset;
        w.dst_state_offset        = ah_exl3.state_offset(row);
        w.require_exact_swa       = exact;
        w.decoder_start_pos       = exact ? 0U : (kPromptLen - d.model_spec.decoder_tail_tokens);
        w.decoder_swa_valid_floor = w.decoder_start_pos;
        w.sampling.temperature    = 0.0F;
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs   = 8U;
        c.work.push_back(std::move(w));
        return c;
    };

    const auto out_exl3_exact =
        run_step_blocking(exl3_inst->execution_backend(), make_exl3_cmd(1U, 0U, true));
    const auto out_exl3_yoco =
        run_step_blocking(exl3_inst->execution_backend(), make_exl3_cmd(2U, 1U, false));
    REQUIRE(out_exl3_exact.size() == 1U);
    REQUIRE(out_exl3_yoco.size() == 1U);
    check_finite_logprobs(out_exl3_exact[0], 8U);
    check_finite_logprobs(out_exl3_yoco[0], 8U);
    CHECK_FALSE(offload_busy.load(std::memory_order_relaxed));

    const auto& exl3_track0 =
        exl3_inst->descriptor().model_spec.context_schema.paged_tracks.at(0);
    std::vector<std::byte> ex_pg0(ah_exl3.page_stride), ex_pg1(ah_exl3.page_stride);
    for (std::uint32_t pg = 0; pg < 6U; ++pg) {
        copy_bytes({ex_pg0.data(), ah_exl3.page_stride, MemoryKind::Cpu},
                   exl3_inst->device_arena()->span().subspan(ah_exl3.page_offset(0U, pg),
                                                             ah_exl3.page_stride),
                   readback.compute_view());
        copy_bytes({ex_pg1.data(), ah_exl3.page_stride, MemoryKind::Cpu},
                   exl3_inst->device_arena()->span().subspan(ah_exl3.page_offset(1U, pg),
                                                             ah_exl3.page_stride),
                   readback.compute_view());
        for (const auto& p : exl3_track0.planes) {
            std::size_t diff_cnt = 0U;
            for (std::size_t b = 0U; b < p.bytes; ++b) {
                if (ex_pg0[p.offset_bytes + b] != ex_pg1[p.offset_bytes + b]) { ++diff_cnt; }
            }
            CHECK(diff_cnt == 0U);
        }
    }
    std::size_t exl3_shared = 0U;
    const float exl3_lp_diff = max_shared_top_logprob_diff(
        out_exl3_exact[0].token_logprobs[0], out_exl3_yoco[0].token_logprobs[0], exl3_shared);
    CHECK(exl3_shared >= 5U);
    CHECK(exl3_lp_diff < 0.50F);
}

// ============================================================================
// Scenario 2: Decode + DSpark 3L 5-Step Markov + Exact Verify (Greedy &
//             Stochastic), ca_state Odd/Even Rollback, Segmented Engram CUDA
//             Graph vs Eager Parity, Dedicated vs Main Proposal Head
// ============================================================================

TEST_CASE("dsv41 GPU: DSpark 3L 5-step Markov, Exact Verify, ca_state rollback & Graph vs Eager") {
    runtime::register_builtin_models();
    SyntheticDsv41GpuArtifact art({.layout = SynthLayout::F4F8}, "dspark_graph");

    // Host Verify spans both unified (10 x 6) and segmented (12 x 6) target captures.
    if (!DeviceContext(0).properties().memory_profile.shared_physical_memory) {
        auto opt             = make_base_opts(art);
        opt.ngram_placement  = model::NgramPlacement::Host;
        opt.speculative      = model::SpeculativeKind::DSpark;
        opt.draft_tokens     = 5U;
        opt.max_batch_size   = 12U;
        opt.enable_graph     = true;
        opt.enable_warmup    = true;
        DeepSeekV41InstanceState st(opt);
        const auto report = st.warmup({});
        REQUIRE(report.graphs_captured > 0U);
        CHECK(report.graphs_captured == common::total_planned_graphs(st.graph_capture_plan.memory));
    }

    auto run_trace = [&](const SyntheticDsv41GpuArtifact& target_art,
                         model::NgramPlacement ngram_place, bool use_graph,
                         model::ProposalHeadMode prop_mode, std::uint64_t& out_hits,
                         std::vector<model::TokenLogprob>& out_lps) {
        auto opt             = make_base_opts(target_art);
        opt.kv_quant         = model::KvQuantKind::Fp8G128;
        opt.ngram_placement  = ngram_place;
        opt.speculative      = model::SpeculativeKind::DSpark;
        opt.draft_tokens     = 5U;
        opt.proposal_head    = prop_mode;
        opt.enable_graph     = use_graph;
        opt.enable_warmup    = use_graph;
        auto inst            = runtime::load_model_instance(opt);
        REQUIRE(inst->descriptor().speculative_enabled);
        CHECK(inst->descriptor().speculative_mode_name == "dspark");
        CHECK(inst->descriptor().draft_tokens == 5U);
        if (use_graph) {
            const auto rep = inst->warmup();
            CHECK(rep.graphs_captured > 0U);
        }

        auto& backend = inst->execution_backend();
        const auto ah = make_arena_helper(inst->descriptor().model_spec.context_schema,
                                          inst->device_arena()->size(), 1U, 4U);
        const std::uint64_t hits_before = inst->graph_body_hits();

        // Prefill 37 tokens (ODD length so first verify tests odd ca_state boundary!)
        std::vector<TokenId> prompt(37U);
        for (std::uint32_t i = 0; i < 37U; ++i) { prompt[i] = static_cast<TokenId>(12U + i); }
        model::StepCommand pcmd{};
        pcmd.step_id       = 1U;
        pcmd.flight_slot   = 0U;
        pcmd.mode          = model::StepMode::Prefill;
        pcmd.context_patch = make_page_patch(ah, 0U);
        {
            model::SequenceStepWork w{};
            w.request_id               = 1U;
            w.seq_id                   = 1U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Prefill;
            w.token_offset             = 0U;
            w.token_count              = 37U;
            w.input_tokens             = prompt;
            w.zero_init_state          = true;
            w.src_state_offset         = context::kInvalidByteOffset;
            w.dst_state_offset         = ah.state_offset(0U);
            w.sampling.temperature     = 0.0F;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 6U;
            pcmd.work.push_back(std::move(w));
        }
        const auto pout = run_step_blocking(backend, pcmd);
        REQUIRE(pout.size() == 1U);
        check_finite_logprobs(pout[0], 6U);
        out_lps.push_back(pout[0].token_logprobs[0]);

        TokenId cur_tok      = pout[0].generated_tokens[0];
        std::uint32_t curpos = 37U;
        std::vector<TokenId> hist_all = prompt;
        hist_all.push_back(cur_tok);

        // Exercise Decode on odd and even positions.
        for (int ds = 0; ds < 2; ++ds) {
            model::StepCommand dcmd{};
            dcmd.step_id           = static_cast<model::StepId>(2 + ds);
            dcmd.flight_slot       = static_cast<std::uint32_t>(ds % 2);
            dcmd.mode              = model::StepMode::Decode;
            dcmd.is_decode_step    = true;
            dcmd.use_graph         = use_graph;
            dcmd.graph_bucket_rows = 1U;
            model::SequenceStepWork w{};
            w.request_id               = 1U;
            w.seq_id                   = 1U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Decode;
            w.token_offset             = curpos;
            w.token_count              = 1U;
            w.input_tokens             = {cur_tok};
            w.ngram_history_ids        = {hist_all[hist_all.size() - 4U],
                                          hist_all[hist_all.size() - 3U],
                                          hist_all[hist_all.size() - 2U]};
            w.zero_init_state          = false;
            w.src_state_offset         = ah.state_offset(0U);
            w.dst_state_offset         = ah.state_offset(0U);
            w.sampling.temperature     = 0.0F;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 6U;
            dcmd.work.push_back(std::move(w));
            const auto dout = run_step_blocking(backend, dcmd);
            REQUIRE(dout.size() == 1U);
            check_finite_logprobs(dout[0], 6U);
            out_lps.push_back(dout[0].token_logprobs[0]);
            cur_tok = dout[0].generated_tokens[0];
            ++curpos;
            hist_all.push_back(cur_tok);
        }

        // 4 Speculative Verify steps (2 Greedy + 2 Stochastic Exact rejection sampling)
        // across odd & even starting positions!
        for (int vs = 0; vs < 4; ++vs) {
            model::StepCommand scmd{};
            scmd.step_id           = static_cast<model::StepId>(10 + vs);
            scmd.flight_slot       = static_cast<std::uint32_t>(vs % 2);
            scmd.mode              = model::StepMode::SpeculativeVerify;
            scmd.is_decode_step    = true;
            scmd.use_graph         = use_graph;
            scmd.graph_bucket_rows = 1U;
            scmd.verify_width      = 6U; // anchor + 5 drafts
            model::SequenceStepWork w{};
            w.request_id               = 1U;
            w.seq_id                   = 1U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::SpecVerify;
            w.token_offset             = curpos;
            w.token_count              = 1U;
            w.draft_budget             = 5U;
            w.input_tokens             = {cur_tok};
            w.ngram_history_ids        = {hist_all[hist_all.size() - 4U],
                                          hist_all[hist_all.size() - 3U],
                                          hist_all[hist_all.size() - 2U]};
            w.zero_init_state          = false;
            w.src_state_offset         = ah.state_offset(0U);
            w.dst_state_offset         = ah.state_offset(0U);
            w.sampling.temperature     = (vs < 2) ? 0.0F : 0.85F;
            w.sampling.top_p           = (vs < 2) ? 1.0F : 0.95F;
            w.sampling.seed            = 12345ULL + static_cast<std::uint64_t>(vs);
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 6U;
            scmd.work.push_back(std::move(w));

            std::vector<TokenId> drafts;
            const auto sout = run_step_blocking(backend, scmd, true, &drafts);
            REQUIRE(sout.size() == 1U);
            REQUIRE(sout[0].generated_tokens.size() >= 1U);
            REQUIRE(sout[0].generated_tokens.size() <= 6U);
            check_finite_logprobs(sout[0], 6U);
            if (vs == 0) { out_lps.push_back(sout[0].token_logprobs[0]); }
            for (const TokenId gt : sout[0].generated_tokens) {
                CHECK(gt >= 0);
                CHECK(gt < static_cast<TokenId>(SyntheticDsv41GpuArtifact::kV));
                hist_all.push_back(gt);
            }
            curpos += static_cast<std::uint32_t>(sout[0].generated_tokens.size());
            cur_tok = hist_all.back();
        }
        out_hits = inst->graph_body_hits() - hits_before;
    };

    // 2A. F4F8 + Device Engram (1-segment unified graph) + Dedicated vs Main proposal head
    std::uint64_t hits_eager = 0U, hits_graph = 0U, hits_main = 0U;
    std::vector<model::TokenLogprob> lps_eager, lps_graph, lps_main;
    run_trace(art, model::NgramPlacement::Device, false, model::ProposalHeadMode::Dedicated,
              hits_eager, lps_eager);
    run_trace(art, model::NgramPlacement::Device, true, model::ProposalHeadMode::Dedicated,
              hits_graph, lps_graph);
    run_trace(art, model::NgramPlacement::Device, false, model::ProposalHeadMode::Main,
              hits_main, lps_main);

    CHECK(hits_eager == 0U);
    CHECK(hits_graph == 6U); // Two Decode and four Verify steps.
    REQUIRE(lps_eager.size() == lps_graph.size());
    for (std::size_t i = 0; i < lps_eager.size(); ++i) {
        std::size_t shared = 0U;
        const float d      = max_shared_top_logprob_diff(lps_eager[i], lps_graph[i], shared);
        CHECK(shared >= 4U);
        CHECK(d < 0.15F);
    }
    REQUIRE(lps_main.size() == lps_eager.size());

    // 2B. Disk Engram splits each trunk at L1 and L14.
    SyntheticDsv41GpuArtifact exl3_art(
        {.layout         = target_supports_exl3_moe() ? SynthLayout::SparkExl3 : SynthLayout::F4F8,
         .engram_paged4k = true},
        "dspark_disk_graph");
    std::uint64_t hits_disk_eager = 0U, hits_disk_graph = 0U;
    std::vector<model::TokenLogprob> lps_disk_eager, lps_disk_graph;
    run_trace(exl3_art, model::NgramPlacement::Disk, false, model::ProposalHeadMode::Dedicated,
              hits_disk_eager, lps_disk_eager);
    run_trace(exl3_art, model::NgramPlacement::Disk, true, model::ProposalHeadMode::Dedicated,
              hits_disk_graph, lps_disk_graph);

    CHECK(hits_disk_eager == 0U);
    CHECK(hits_disk_graph == 18U); // Three segments on each of six steps.
    REQUIRE(lps_disk_eager.size() == lps_disk_graph.size());
    for (std::size_t i = 0; i < lps_disk_eager.size(); ++i) {
        std::size_t shared = 0U;
        const float d = max_shared_top_logprob_diff(lps_disk_eager[i], lps_disk_graph[i], shared);
        CHECK(shared >= 5U);
        CHECK(d < 0.05F);
    }
}

// ============================================================================
// Scenario 3: Engram L1/L14 Async Dual ready_event (HostMappedTable vs
//             DeviceShardedTable exact match + image_mask bit-exact zeroing)
// ============================================================================

TEST_CASE("dsv41 GPU: Engram L1/L14 HostMapped vs DeviceSharded parity & active_mask=0 passthrough") {
    SyntheticDsv41GpuArtifact art({.layout = SynthLayout::F4F8}, "engram_host_dev");
    const artifact::Reader reader(art.path.string());
    const auto cfg  = parse_config(reader);
    auto baked      = load_engram_resources(reader, cfg);
    DeepSeekEngramHasher hasher(cfg, std::move(baked));

    DeviceContext dev_ctx(0);
    const auto exec = dev_ctx.compute_view();

    model::ParallelConfig pc{};
    pc.stage_layers = {{0U, SyntheticDsv41GpuArtifact::kL}};
    const auto topo = model::build_topology(pc);
    DeepSeekV41LoadOptions lopts{};
    lopts.load_vision        = false;
    lopts.load_dspark_full   = false;
    lopts.load_device_engram = true;
    auto weights = load_weights(reader, cfg, topo, 0U, 0, lopts, nullptr, &exec);
    dev_ctx.synchronize(StreamDomain::Compute);

    std::vector<std::string> obj_ids;
    std::vector<std::string_view> obj_views;
    for (const auto lid : cfg.text.engram.layer_ids) {
        const auto& b = reader.directory().bindings.at("text/layers/" + std::to_string(lid) +
                                                       "/engram/embed");
        obj_ids.push_back(artifact::object_id(reader.directory().object(b.parts.front().object)));
    }
    for (const auto& s : obj_ids) { obj_views.push_back(s); }

    common::ngram::DeviceShardedTable dev_table(hasher, weights->device_engram_tables, 0U, 1U);
    common::ngram::HostMappedTable host_table(hasher, reader, obj_views);

    constexpr std::int32_t kT = 8;
    const std::int32_t H      = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t S      = static_cast<std::int32_t>(cfg.text.mhc.streams);
    const std::array<TokenId, kT> ids = {
        11, 22, 33, SyntheticDsv41GpuArtifact::kImageTokId, 44, 55, 66, 77};
    const std::array<std::uint32_t, 2> offsets = {0U, static_cast<std::uint32_t>(kT)};
    const std::array<TokenId, 3> hist          = {5, 6, 7};
    const std::array<std::uint8_t, kT> act_h   = {1, 1, 1, 0, 1, 1, 1, 1};

    // Deterministic input residual [H, S, T]
    Rng rng(999ULL);
    std::vector<std::uint16_t> res_init(static_cast<std::size_t>(H * S * kT));
    for (auto& v : res_init) { v = f32_to_bf16(rng.uniform(-1.0F, 1.0F)); }

    DeviceBuffer act_dev(0, kT);
    act_dev.copy_from_host(act_h.data(), kT);
    Tensor act_t(act_dev.span(), DType::U8, {kT});

    const std::size_t ws_bytes =
        std::max(engram_injection_workspace_bytes(cfg, weights->layers[1].engram, kT, false),
                 engram_injection_workspace_bytes(cfg, weights->layers[14].engram, kT, false)) +
        (std::size_t{4} << 20);
    DeviceBuffer ws_buf(0, ws_bytes);
    WorkspaceArena ws(ws_buf.span());

    auto run_engram_table = [&](common::ngram::RowTable& table) -> std::vector<std::uint16_t> {
        common::ngram::DeviceStaging staging(dev_ctx, table, static_cast<std::uint32_t>(kT));
        common::ngram::NgramDriver driver(table, staging, static_cast<std::uint32_t>(kT));
        REQUIRE(driver.begin_ragged(0U, static_cast<std::uint32_t>(kT), offsets, hist, ids, act_h));

        DeviceBuffer res_dev(0, res_init.size() * sizeof(std::uint16_t));
        res_dev.copy_from_host(res_init.data(), res_dev.size());
        Tensor res_t(res_dev.span(), DType::BF16, {H, S, kT});

        // Independently await layer 0 (L1) and layer 1 (L14) ready_events!
        for (std::size_t slot = 0U; slot < 2U; ++slot) {
            std::optional<common::ngram::LayerView> view;
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!view.has_value() && std::chrono::steady_clock::now() < dl) {
                driver.progress();
                view = driver.try_consume_layer(0U, slot);
                if (!view.has_value()) { std::this_thread::yield(); }
            }
            REQUIRE(view.has_value());
            REQUIRE(view->ready_event != nullptr);
            const std::uint32_t lid = cfg.text.engram.layer_ids[slot];
            run_engram_injection(cfg, weights->layers[lid].engram, *view, act_t, nullptr, res_t, ws,
                                 exec);
        }
        driver.mark_consumed(0U, exec);
        dev_ctx.synchronize(StreamDomain::Compute);
        driver.drain();

        std::vector<std::uint16_t> out(res_init.size());
        copy_bytes({reinterpret_cast<std::byte*>(out.data()), out.size() * 2U, MemoryKind::Cpu},
                   res_dev.span(), exec);
        dev_ctx.synchronize(StreamDomain::Compute);
        return out;
    };

    const auto out_dev  = run_engram_table(dev_table);
    const auto out_host = run_engram_table(host_table);

    // 1. HostMappedTable & DeviceShardedTable MUST match bit-for-bit identically!
    CHECK(out_dev == out_host);

    // 2. Token 3 (active_mask == 0, image token) MUST be bit-exact passthrough!
    const std::size_t tok_elems = static_cast<std::size_t>(H * S);
    for (std::size_t i = 0; i < tok_elems; ++i) {
        CHECK(out_dev[3U * tok_elems + i] == res_init[3U * tok_elems + i]);
    }
    // 3. Active text token 4 MUST have a strictly non-zero finite residual delta!
    float max_delta = 0.0F;
    for (std::size_t i = 0; i < tok_elems; ++i) {
        const float a = bf16_to_f32(res_init[4U * tok_elems + i]);
        const float b = bf16_to_f32(out_dev[4U * tok_elems + i]);
        CHECK(std::isfinite(b));
        max_delta = std::max(max_delta, std::fabs(b - a));
    }
    CHECK(max_delta > 1e-3F);
}

// ============================================================================
// Scenario 4: Vision 2L ViT + 3x3 Aligner + L0 4-Type Overwrite +
//             VisionOutputPool Cache Hit + bias_vl Routing
// ============================================================================

TEST_CASE("dsv41 GPU: Vision ViT + 3x3 Aligner, L0 4-type overwrite, pool hit & bias_vl routing") {
    runtime::register_builtin_models();
    SyntheticDsv41GpuArtifact art({.layout = SynthLayout::F4F8, .include_vision = true}, "vision");

    auto opt          = make_base_opts(art);
    opt.enable_vision = true;
    DeepSeekV41InstanceState st(opt);
    REQUIRE(st.mm_preprocessor != nullptr);
    REQUIRE(st.vision_runner != nullptr);
    REQUIRE(st.vision_output_pool.has_value());

    const auto ah =
        make_arena_helper(st.ctx_layout.compiled, st.zone3_device_arena.size(), 3U, 4U);

    auto expand_img = [&](std::string_view uri) {
        model::MediaInput mi{"image", std::string(uri), {}};
        model::MultimodalExpandInput in{};
        in.rendered_prompt = "ab<｜deepseek_image｜>c";
        in.media           = std::span(&mi, 1);
        auto exp           = st.mm_preprocessor->expand(in);
        REQUIRE(exp.slices.size() == 1U);
        CHECK(exp.slices[0].token_count ==
              deepseek_v41::vision::num_image_tokens(exp.slices[0].grid_h, exp.slices[0].grid_w));
        st.mm_preprocessor->materialize_slices(exp.slices, {});
        return exp;
    };

    // 1. First image run (dark PNG -> cache miss -> ViT + 3x3 Aligner + L0 overwrite + bias_vl)
    const auto exp_dark1 = expand_img(kDarkPngUri);
    model::StepCommand cmd1{};
    cmd1.step_id       = 1U;
    cmd1.flight_slot   = 0U;
    cmd1.mode          = model::StepMode::Prefill;
    cmd1.context_patch = make_page_patch(ah, 0U);
    {
        model::SequenceStepWork w{};
        w.request_id               = 1U;
        w.seq_id                   = 1U;
        w.table_row                = 0U;
        w.kind                     = model::SequenceWorkKind::Prefill;
        w.token_offset             = 0U;
        w.token_count              = static_cast<std::uint32_t>(exp_dark1.expanded_tokens.size());
        w.input_tokens             = exp_dark1.expanded_tokens;
        w.multimodal_slices        = exp_dark1.slices;
        w.zero_init_state          = true;
        w.src_state_offset         = context::kInvalidByteOffset;
        w.dst_state_offset         = ah.state_offset(0U);
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs    = 6U;
        cmd1.work.push_back(std::move(w));
    }
    const auto out1 = run_step_blocking(*st.gpu_backend, cmd1);
    REQUIRE(out1.size() == 1U);
    check_finite_logprobs(out1[0], 6U);
    CHECK(st.vision_output_pool->stats().misses >= 1U);

    // 2. Second identical image -> MUST hit VisionOutputPool cache and match run 1!
    const auto hits_before = st.vision_output_pool->stats().hits;
    const auto exp_dark2   = expand_img(kDarkPngUri);
    model::StepCommand cmd2{};
    cmd2.step_id       = 2U;
    cmd2.flight_slot   = 1U;
    cmd2.mode          = model::StepMode::Prefill;
    cmd2.context_patch = make_page_patch(ah, 1U);
    {
        model::SequenceStepWork w{};
        w.request_id               = 2U;
        w.seq_id                   = 2U;
        w.table_row                = 1U;
        w.kind                     = model::SequenceWorkKind::Prefill;
        w.token_offset             = 0U;
        w.token_count              = static_cast<std::uint32_t>(exp_dark2.expanded_tokens.size());
        w.input_tokens             = exp_dark2.expanded_tokens;
        w.multimodal_slices        = exp_dark2.slices;
        w.zero_init_state          = true;
        w.src_state_offset         = context::kInvalidByteOffset;
        w.dst_state_offset         = ah.state_offset(1U);
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs    = 6U;
        cmd2.work.push_back(std::move(w));
    }
    const auto out2 = run_step_blocking(*st.gpu_backend, cmd2);
    REQUIRE(out2.size() == 1U);
    check_finite_logprobs(out2[0], 6U);
    CHECK(st.vision_output_pool->stats().hits > hits_before);
    std::size_t shared12 = 0U;
    CHECK(max_shared_top_logprob_diff(out1[0].token_logprobs[0], out2[0].token_logprobs[0],
                                      shared12) < 1e-3F);
    CHECK(shared12 == 6U);

    // 3. Different image (light PNG) OR text-only (no slices) MUST shift logits measurably!
    const auto exp_light = expand_img(kLightPngUri);
    model::StepCommand cmd3{};
    cmd3.step_id       = 3U;
    cmd3.flight_slot   = 0U;
    cmd3.mode          = model::StepMode::Prefill;
    cmd3.context_patch = make_page_patch(ah, 2U);
    {
        model::SequenceStepWork w{};
        w.request_id               = 3U;
        w.seq_id                   = 3U;
        w.table_row                = 2U;
        w.kind                     = model::SequenceWorkKind::Prefill;
        w.token_offset             = 0U;
        w.token_count              = static_cast<std::uint32_t>(exp_light.expanded_tokens.size());
        w.input_tokens             = exp_light.expanded_tokens;
        w.multimodal_slices        = exp_light.slices;
        w.zero_init_state          = true;
        w.src_state_offset         = context::kInvalidByteOffset;
        w.dst_state_offset         = ah.state_offset(2U);
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs    = 6U;
        cmd3.work.push_back(std::move(w));
    }
    const auto out3 = run_step_blocking(*st.gpu_backend, cmd3);
    REQUIRE(out3.size() == 1U);
    check_finite_logprobs(out3[0], 6U);

    // Also run text-only (same token IDs, empty multimodal_slices -> no vision overwrite, no bias_vl)
    model::StepCommand cmd_txt = cmd3;
    cmd_txt.step_id            = 4U;
    cmd_txt.flight_slot        = 1U;
    cmd_txt.work[0].multimodal_slices.clear();
    const auto out_txt = run_step_blocking(*st.gpu_backend, cmd_txt);
    REQUIRE(out_txt.size() == 1U);
    check_finite_logprobs(out_txt[0], 6U);
    std::size_t shared_vis_txt = 0U;
    const float diff_vis_txt   = max_shared_top_logprob_diff(
        out1[0].token_logprobs[0], out_txt[0].token_logprobs[0], shared_vis_txt);
    CHECK((shared_vis_txt < 6U || diff_vis_txt > 1e-4F));
}

// ============================================================================
// Scenario 5: PD Form I (FullState + Light DSpark) & PD Form II (Encoder-Only
//             20L + L20.kv_bridge + BridgePool -> D start_layer=20 First
//             Sampling + tail_image_mask) Closed-Loop Handoff vs Unified Ref
// ============================================================================

TEST_CASE("dsv41 GPU: PD Form I (FullState+Light DSpark) & Form II (EncoderBridge -> D start_layer=20)") {
    runtime::register_builtin_models();
    SyntheticDsv41GpuArtifact art({.layout = SynthLayout::F4F8, .include_vision = true}, "pd_forms");

    constexpr std::uint32_t kPromptLen = 160U; // > 134 tail window!
    std::vector<TokenId> prompt(kPromptLen);
    for (std::uint32_t i = 0; i < kPromptLen; ++i) {
        prompt[i] = static_cast<TokenId>(15U + ((i * 13U + 5U) % 200U));
    }

    DeviceContext copy_ctx(0);

    // Reference: Unified Prefill + 1 Decode step on the same 160-token prompt
    model::TokenLogprob ref_prefill_lp{};
    model::TokenLogprob ref_decode_lp{};
    TokenId ref_first_tok = 0;
    {
        auto uopt          = make_base_opts(art);
        uopt.speculative   = model::SpeculativeKind::DSpark;
        uopt.draft_tokens  = 5U;
        auto uinst         = runtime::load_model_instance(uopt);
        const auto ah      = make_arena_helper(uinst->descriptor().model_spec.context_schema,
                                               uinst->device_arena()->size(), 1U, 6U);
        model::StepCommand pcmd{};
        pcmd.step_id       = 1U;
        pcmd.flight_slot   = 0U;
        pcmd.mode          = model::StepMode::Prefill;
        pcmd.context_patch = make_page_patch(ah, 0U);
        {
            model::SequenceStepWork w{};
            w.request_id               = 1U;
            w.seq_id                   = 1U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Prefill;
            w.token_offset             = 0U;
            w.token_count              = kPromptLen;
            w.input_tokens             = prompt;
            w.zero_init_state          = true;
            w.src_state_offset         = context::kInvalidByteOffset;
            w.dst_state_offset         = ah.state_offset(0U);
            w.decoder_start_pos        = kPromptLen - 134U;
            w.decoder_swa_valid_floor  = kPromptLen - 134U;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 8U;
            pcmd.work.push_back(std::move(w));
        }
        const auto po = run_step_blocking(uinst->execution_backend(), pcmd);
        REQUIRE(po.size() == 1U);
        check_finite_logprobs(po[0], 8U);
        ref_prefill_lp = po[0].token_logprobs[0];
        ref_first_tok  = po[0].generated_tokens[0];

        model::StepCommand dcmd{};
        dcmd.step_id           = 2U;
        dcmd.flight_slot       = 1U;
        dcmd.mode              = model::StepMode::Decode;
        dcmd.is_decode_step    = true;
        dcmd.graph_bucket_rows = 1U;
        {
            model::SequenceStepWork w{};
            w.request_id               = 1U;
            w.seq_id                   = 1U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Decode;
            w.token_offset             = kPromptLen;
            w.token_count              = 1U;
            w.input_tokens             = {ref_first_tok};
            w.ngram_history_ids        = {prompt[kPromptLen - 3U], prompt[kPromptLen - 2U],
                                          prompt[kPromptLen - 1U]};
            w.zero_init_state          = false;
            w.src_state_offset         = ah.state_offset(0U);
            w.dst_state_offset         = ah.state_offset(0U);
            w.decoder_swa_valid_floor  = kPromptLen - 134U;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 8U;
            dcmd.work.push_back(std::move(w));
        }
        const auto dout = run_step_blocking(uinst->execution_backend(), dcmd);
        REQUIRE(dout.size() == 1U);
        check_finite_logprobs(dout[0], 8U);
        ref_decode_lp = dout[0].token_logprobs[0];
    }

    // 5A. PD Form I: PrefillOnly (FullState + Light DSpark) -> DecodeOnly (FullState + Full DSpark)
    {
        auto popt              = make_base_opts(art);
        popt.serving_role      = ServingRole::PrefillOnly;
        popt.pd_handoff_mode   = model::PdHandoffMode::FullState;
        DeepSeekV41InstanceState p_st(popt);
        REQUIRE(p_st.weights->dspark.loaded);
        CHECK(p_st.weights->dspark.light_swa_only);
        CHECK(p_st.weights->owns_output_head);
        CHECK(p_st.runtime_desc.model_spec.seeds_draft_context);

        auto dopt            = make_base_opts(art);
        dopt.serving_role    = ServingRole::DecodeOnly;
        dopt.pd_handoff_mode = model::PdHandoffMode::FullState;
        dopt.speculative     = model::SpeculativeKind::DSpark;
        dopt.draft_tokens    = 5U;
        DeepSeekV41InstanceState d_st(dopt);
        CHECK_FALSE(d_st.weights->vision.has_value());
        REQUIRE(d_st.weights->dspark.loaded);
        CHECK_FALSE(d_st.weights->dspark.light_swa_only);

        const auto pah = make_arena_helper(p_st.ctx_layout.compiled, p_st.zone3_device_arena.size(),
                                           1U, 6U);
        const auto dah = make_arena_helper(d_st.ctx_layout.compiled, d_st.zone3_device_arena.size(),
                                           1U, 6U);
        REQUIRE(pah.state_stride == dah.state_stride);
        REQUIRE(pah.page_stride == dah.page_stride);

        model::StepCommand pcmd{};
        pcmd.step_id       = 1U;
        pcmd.flight_slot   = 0U;
        pcmd.mode          = model::StepMode::Prefill;
        pcmd.context_patch = make_page_patch(pah, 0U);
        {
            model::SequenceStepWork w{};
            w.request_id               = 10U;
            w.seq_id                   = 10U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Prefill;
            w.token_offset             = 0U;
            w.token_count              = kPromptLen;
            w.input_tokens             = prompt;
            w.zero_init_state          = true;
            w.src_state_offset         = context::kInvalidByteOffset;
            w.dst_state_offset         = pah.state_offset(0U);
            w.decoder_start_pos        = kPromptLen - 134U;
            w.decoder_swa_valid_floor  = kPromptLen - 134U;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 8U;
            pcmd.work.push_back(std::move(w));
        }
        const auto pout = run_step_blocking(*p_st.gpu_backend, pcmd);
        REQUIRE(pout.size() == 1U);
        check_finite_logprobs(pout[0], 8U);

        // Transfer full StateImage (Region 1 + Region 2 incl. dspark_swa) + all 6 compressed pages P -> D!
        copy_bytes(d_st.zone3_device_arena.span().subspan(dah.state_offset(0U), dah.state_stride),
                   p_st.zone3_device_arena.span().subspan(pah.state_offset(0U), pah.state_stride),
                   copy_ctx.compute_view());
        for (std::uint32_t pg = 0; pg < 6U; ++pg) {
            copy_bytes(
                d_st.zone3_device_arena.span().subspan(dah.page_offset(0U, pg), dah.page_stride),
                p_st.zone3_device_arena.span().subspan(pah.page_offset(0U, pg), pah.page_stride),
                copy_ctx.compute_view());
        }
        copy_ctx.synchronize(StreamDomain::Compute);

        // Run Decode on D and verify exact parity with Unified reference!
        model::StepCommand dcmd{};
        dcmd.step_id           = 1U;
        dcmd.flight_slot       = 0U;
        dcmd.mode              = model::StepMode::Decode;
        dcmd.is_decode_step    = true;
        dcmd.graph_bucket_rows = 1U;
        dcmd.context_patch     = make_page_patch(dah, 0U);
        {
            model::SequenceStepWork w{};
            w.request_id               = 10U;
            w.seq_id                   = 10U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Decode;
            w.token_offset             = kPromptLen;
            w.token_count              = 1U;
            w.input_tokens             = {ref_first_tok};
            w.ngram_history_ids        = {prompt[kPromptLen - 3U], prompt[kPromptLen - 2U],
                                          prompt[kPromptLen - 1U]};
            w.zero_init_state          = false;
            w.src_state_offset         = dah.state_offset(0U);
            w.dst_state_offset         = dah.state_offset(0U);
            w.decoder_swa_valid_floor  = kPromptLen - 134U;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 8U;
            dcmd.work.push_back(std::move(w));
        }
        const auto dout = run_step_blocking(*d_st.gpu_backend, dcmd);
        REQUIRE(dout.size() == 1U);
        check_finite_logprobs(dout[0], 8U);
        std::size_t shared = 0U;
        CHECK(max_shared_top_logprob_diff(ref_decode_lp, dout[0].token_logprobs[0], shared) < 0.15F);
        CHECK(shared >= 6U);

        // Also run a DSpark Verify step on D to prove P's Light DSpark seeded dspark_swa validly!
        model::StepCommand scmd{};
        scmd.step_id           = 2U;
        scmd.flight_slot       = 1U;
        scmd.mode              = model::StepMode::SpeculativeVerify;
        scmd.is_decode_step    = true;
        scmd.graph_bucket_rows = 1U;
        scmd.verify_width      = 6U;
        {
            model::SequenceStepWork w{};
            w.request_id               = 10U;
            w.seq_id                   = 10U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::SpecVerify;
            w.token_offset             = kPromptLen + 1U;
            w.token_count              = 1U;
            w.draft_budget             = 5U;
            w.input_tokens             = {dout[0].generated_tokens[0]};
            w.ngram_history_ids        = {prompt[kPromptLen - 2U], prompt[kPromptLen - 1U],
                                          ref_first_tok};
            w.zero_init_state          = false;
            w.src_state_offset         = dah.state_offset(0U);
            w.dst_state_offset         = dah.state_offset(0U);
            w.decoder_swa_valid_floor  = kPromptLen - 134U;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 4U;
            scmd.work.push_back(std::move(w));
        }
        const auto sout = run_step_blocking(*d_st.gpu_backend, scmd, true);
        REQUIRE(sout.size() == 1U);
        check_finite_logprobs(sout[0], 4U);
    }

    // 5B. PD Form II: Encoder-Only 20L P + L20.kv_bridge + BridgePool -> D start_layer=20!
    {
        auto popt            = make_base_opts(art);
        popt.serving_role    = ServingRole::PrefillOnly;
        popt.pd_handoff_mode = model::PdHandoffMode::EncoderBridge;
        DeepSeekV41InstanceState p_st(popt);
        CHECK(p_st.ctx_layout.encoder_only_prefill);
        CHECK(p_st.ctx_layout.region2_bytes == 0U);
        CHECK_FALSE(p_st.weights->owns_output_head);
        CHECK_FALSE(p_st.weights->dspark.loaded);
        CHECK(p_st.weights->layers[20].loaded);
        CHECK(p_st.weights->layers[20].kv_bridge_only);
        CHECK_FALSE(p_st.weights->layers[21].loaded);

        auto dopt            = make_base_opts(art);
        dopt.serving_role    = ServingRole::DecodeOnly;
        dopt.pd_handoff_mode = model::PdHandoffMode::EncoderBridge;
        dopt.speculative     = model::SpeculativeKind::DSpark;
        dopt.draft_tokens    = 5U;
        DeepSeekV41InstanceState d_st(dopt);
        CHECK(d_st.ctx_layout.region1_bytes == p_st.ctx_layout.region1_bytes);
        CHECK(d_st.ctx_layout.bridge_row_bytes == p_st.ctx_layout.bridge_row_bytes);

        const std::uint32_t tail_rows  = d_st.ctx_layout.swa_ring_slots; // 134
        const std::size_t bridge_bytes = tail_rows * p_st.ctx_layout.bridge_row_bytes;
        const auto pah = make_arena_helper(p_st.ctx_layout.compiled, p_st.zone3_device_arena.size(),
                                           2U, 6U, 2U * align_up(bridge_bytes, 256U));
        const auto dah = make_arena_helper(d_st.ctx_layout.compiled, d_st.zone3_device_arena.size(),
                                           2U, 6U, 2U * align_up(bridge_bytes, 256U));

        // Step 1 on Form II P: runs L0..19 + L20.kv_bridge + writes 134 bridge rows at bridge_offset!
        model::StepCommand pcmd{};
        pcmd.step_id       = 1U;
        pcmd.flight_slot   = 0U;
        pcmd.mode          = model::StepMode::Prefill;
        pcmd.context_patch = make_page_patch(pah, 0U);
        {
            model::SequenceStepWork w{};
            w.request_id          = 20U;
            w.seq_id              = 20U;
            w.table_row           = 0U;
            w.kind                = model::SequenceWorkKind::Prefill;
            w.token_offset        = 0U;
            w.token_count         = kPromptLen;
            w.decoder_start_pos   = kPromptLen - tail_rows;
            w.input_tokens        = prompt;
            w.zero_init_state     = true;
            w.src_state_offset    = context::kInvalidByteOffset;
            w.dst_state_offset    = pah.state_offset(0U);
            w.bridge_arena_offset = pah.bridge_offset(0U, bridge_bytes);
            w.sample              = false;
            pcmd.work.push_back(std::move(w));
        }
        const auto pout = run_step_blocking(*p_st.gpu_backend, pcmd);
        CHECK(pout.empty()); // Form II P does NOT sample!

        // Transfer: Region-1 StateImage + all 6 compressed pages (incl. L20 c1!) + 134 bridge rows!
        copy_bytes(
            d_st.zone3_device_arena.span().subspan(dah.state_offset(0U), p_st.ctx_layout.region1_bytes),
            p_st.zone3_device_arena.span().subspan(pah.state_offset(0U), p_st.ctx_layout.region1_bytes),
            copy_ctx.compute_view());
        for (std::uint32_t pg = 0; pg < 6U; ++pg) {
            copy_bytes(
                d_st.zone3_device_arena.span().subspan(dah.page_offset(0U, pg), dah.page_stride),
                p_st.zone3_device_arena.span().subspan(pah.page_offset(0U, pg), pah.page_stride),
                copy_ctx.compute_view());
        }
        copy_bytes(
            d_st.zone3_device_arena.span().subspan(dah.bridge_offset(0U, bridge_bytes), bridge_bytes),
            p_st.zone3_device_arena.span().subspan(pah.bridge_offset(0U, bridge_bytes), bridge_bytes),
            copy_ctx.compute_view());
        copy_ctx.synchronize(StreamDomain::Compute);

        // Step 2 on Form II D: start_layer = 20 -> reads 134 bridge rows, skips L0..19 & Engram,
        // runs L20..39 + lm_head first sampling + seeds dspark_swa!
        model::StepCommand d_bridge_cmd{};
        d_bridge_cmd.step_id       = 1U;
        d_bridge_cmd.flight_slot   = 0U;
        d_bridge_cmd.mode          = model::StepMode::Prefill;
        d_bridge_cmd.context_patch = make_page_patch(dah, 0U);
        {
            model::SequenceStepWork w{};
            w.request_id               = 20U;
            w.seq_id                   = 20U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::Prefill;
            w.start_layer              = 20U;
            w.token_offset             = kPromptLen - tail_rows;
            w.decoder_start_pos        = kPromptLen - tail_rows;
            w.decoder_swa_valid_floor  = kPromptLen - tail_rows;
            w.token_count              = tail_rows;
            w.zero_init_state          = false; // Region 1 already populated from P!
            w.src_state_offset         = dah.state_offset(0U);
            w.dst_state_offset         = dah.state_offset(0U);
            w.bridge_arena_offset      = dah.bridge_offset(0U, bridge_bytes);
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 8U;
            d_bridge_cmd.work.push_back(std::move(w));
        }
        const auto db_out = run_step_blocking(*d_st.gpu_backend, d_bridge_cmd);
        REQUIRE(db_out.size() == 1U);
        check_finite_logprobs(db_out[0], 8U);

        // Form II D first-token logprobs MUST match Unified Reference Prefill tightly!
        std::size_t shared = 0U;
        const float lp_err =
            max_shared_top_logprob_diff(ref_prefill_lp, db_out[0].token_logprobs[0], shared);
        CHECK(shared >= 6U);
        CHECK(lp_err < 0.15F);

        // Multi-chunk Form II P capture (Chunk 0: 128 tokens, Chunk 1: 32 tokens, decoder_start_pos=26):
        // verifies exact dst_row_offset = keep_beg - tail_beg across chunks without overwriting row 0!
        {
            const auto& pah_mc = pah;
            const auto& dah_mc = dah;
            // Chunk 0: tokens [0..128) -> writes bridge rows [0..102)
            model::StepCommand mc0{};
            mc0.step_id       = 10U;
            mc0.flight_slot   = 1U;
            mc0.mode          = model::StepMode::Prefill;
            mc0.context_patch = make_page_patch(pah_mc, 1U);
            {
                model::SequenceStepWork w{};
                w.request_id          = 21U;
                w.seq_id              = 21U;
                w.table_row           = 1U;
                w.kind                = model::SequenceWorkKind::Prefill;
                w.token_offset        = 0U;
                w.token_count         = 128U;
                w.decoder_start_pos   = kPromptLen - tail_rows;
                w.input_tokens.assign(prompt.begin(), prompt.begin() + 128);
                w.zero_init_state     = true;
                w.src_state_offset    = context::kInvalidByteOffset;
                w.dst_state_offset    = pah_mc.state_offset(1U);
                w.bridge_arena_offset = pah_mc.bridge_offset(1U, bridge_bytes);
                w.sample              = false;
                mc0.work.push_back(std::move(w));
            }
            CHECK(run_step_blocking(*p_st.gpu_backend, mc0).empty());

            // Chunk 1: tokens [128..160) -> writes bridge rows [102..134)
            model::StepCommand mc1{};
            mc1.step_id     = 11U;
            mc1.flight_slot = 0U;
            mc1.mode        = model::StepMode::Prefill;
            {
                model::SequenceStepWork w{};
                w.request_id          = 21U;
                w.seq_id              = 21U;
                w.table_row           = 1U;
                w.kind                = model::SequenceWorkKind::Prefill;
                w.token_offset        = 128U;
                w.token_count         = 32U;
                w.decoder_start_pos   = kPromptLen - tail_rows;
                w.input_tokens.assign(prompt.begin() + 128, prompt.end());
                w.ngram_history_ids   = {prompt[125], prompt[126], prompt[127]};
                w.zero_init_state     = false;
                w.src_state_offset    = pah_mc.state_offset(1U);
                w.dst_state_offset    = pah_mc.state_offset(1U);
                w.bridge_arena_offset = pah_mc.bridge_offset(1U, bridge_bytes);
                w.sample              = false;
                mc1.work.push_back(std::move(w));
            }
            CHECK(run_step_blocking(*p_st.gpu_backend, mc1).empty());

            copy_bytes(d_st.zone3_device_arena.span().subspan(dah_mc.state_offset(1U),
                                                              p_st.ctx_layout.region1_bytes),
                       p_st.zone3_device_arena.span().subspan(pah_mc.state_offset(1U),
                                                              p_st.ctx_layout.region1_bytes),
                       copy_ctx.compute_view());
            for (std::uint32_t pg = 0; pg < 6U; ++pg) {
                copy_bytes(d_st.zone3_device_arena.span().subspan(dah_mc.page_offset(1U, pg),
                                                                  dah_mc.page_stride),
                           p_st.zone3_device_arena.span().subspan(pah_mc.page_offset(1U, pg),
                                                                  pah_mc.page_stride),
                           copy_ctx.compute_view());
            }
            copy_bytes(d_st.zone3_device_arena.span().subspan(
                           dah_mc.bridge_offset(1U, bridge_bytes), bridge_bytes),
                       p_st.zone3_device_arena.span().subspan(
                           pah_mc.bridge_offset(1U, bridge_bytes), bridge_bytes),
                       copy_ctx.compute_view());
            copy_ctx.synchronize(StreamDomain::Compute);

            model::StepCommand d_mc{};
            d_mc.step_id       = 10U;
            d_mc.flight_slot   = 1U;
            d_mc.mode          = model::StepMode::Prefill;
            d_mc.context_patch = make_page_patch(dah_mc, 1U);
            {
                model::SequenceStepWork w{};
                w.request_id               = 21U;
                w.seq_id                   = 21U;
                w.table_row                = 1U;
                w.kind                     = model::SequenceWorkKind::Prefill;
                w.start_layer              = 20U;
                w.token_offset             = kPromptLen - tail_rows;
                w.decoder_start_pos        = kPromptLen - tail_rows;
                w.decoder_swa_valid_floor  = kPromptLen - tail_rows;
                w.token_count              = tail_rows;
                w.zero_init_state          = false;
                w.src_state_offset         = dah_mc.state_offset(1U);
                w.dst_state_offset         = dah_mc.state_offset(1U);
                w.bridge_arena_offset      = dah_mc.bridge_offset(1U, bridge_bytes);
                w.sampling.return_logprobs = true;
                w.sampling.top_logprobs    = 8U;
                d_mc.work.push_back(std::move(w));
            }
            const auto db_mc_out = run_step_blocking(*d_st.gpu_backend, d_mc);
            REQUIRE(db_mc_out.size() == 1U);
            check_finite_logprobs(db_mc_out[0], 8U);
            std::size_t shared_mc = 0U;
            CHECK(max_shared_top_logprob_diff(ref_prefill_lp, db_mc_out[0].token_logprobs[0],
                                              shared_mc) < 0.15F);
            CHECK(shared_mc >= 6U);
        }

        // Also test Form II D with non-zero tail_image_mask bits (17 B) on IDENTICAL bridge inputs
        // -> isolates pure bias_vl differential MoE routing (image_mask=0 vs image_mask=1)!
        d_bridge_cmd.step_id                    = 2U;
        d_bridge_cmd.flight_slot                = 1U;
        d_bridge_cmd.context_patch              = {};
        d_bridge_cmd.work[0].tail_image_mask.fill(0xFFU);
        const auto db_vl_out = run_step_blocking(*d_st.gpu_backend, d_bridge_cmd);
        REQUIRE(db_vl_out.size() == 1U);
        check_finite_logprobs(db_vl_out[0], 8U);
        {
            std::size_t shared_vl = 0U;
            const float diff_vl   = max_shared_top_logprob_diff(
                db_out[0].token_logprobs[0], db_vl_out[0].token_logprobs[0], shared_vl);
            CHECK((shared_vl < 8U || diff_vl > 1e-3F));
        }

        // And continue straight into Decode + DSpark Verify on Form II D!
        model::StepCommand d_step{};
        d_step.step_id           = 3U;
        d_step.flight_slot       = 0U;
        d_step.mode              = model::StepMode::SpeculativeVerify;
        d_step.is_decode_step    = true;
        d_step.graph_bucket_rows = 1U;
        d_step.verify_width      = 6U;
        {
            model::SequenceStepWork w{};
            w.request_id               = 20U;
            w.seq_id                   = 20U;
            w.table_row                = 0U;
            w.kind                     = model::SequenceWorkKind::SpecVerify;
            w.token_offset             = kPromptLen;
            w.token_count              = 1U;
            w.draft_budget             = 5U;
            w.input_tokens             = {db_out[0].generated_tokens[0]};
            w.ngram_history_ids        = {prompt[kPromptLen - 3U], prompt[kPromptLen - 2U],
                                          prompt[kPromptLen - 1U]};
            w.zero_init_state          = false;
            w.src_state_offset         = dah.state_offset(0U);
            w.dst_state_offset         = dah.state_offset(0U);
            w.decoder_swa_valid_floor  = kPromptLen - tail_rows;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 4U;
            d_step.work.push_back(std::move(w));
        }
        const auto ds_out = run_step_blocking(*d_st.gpu_backend, d_step, true);
        REQUIRE(ds_out.size() == 1U);
        check_finite_logprobs(ds_out[0], 4U);
    }
}

// ============================================================================
// Scenario 6: 40+3L Heterogeneous EPLB (Main 8E/top-6 + DSpark 4E/top-3)
//             Closed-Loop Multi-Step Execution under DP=2 + EP=2 Loopback
// ============================================================================

TEST_CASE("dsv41 GPU: 40+3L heterogeneous EPLB (main 8E/top-6 + DSpark 4E/top-3) closed-loop") {
    runtime::register_builtin_models();
    SyntheticDsv41GpuArtifact art({.layout = SynthLayout::F4F8, .include_vision = true},
                                  "eplb_40_3");

    distributed::DistributedDriverConfig dcfg{};
    dcfg.bootstrap_port      = 0U;
    dcfg.bootstrap_bind_host = "127.0.0.1";
    dcfg.local_device_ids    = {0, 0};
    dcfg.worker_binary       = MODEL_TEST_WORKER;

    auto& opt                     = dcfg.rank0_options;
    opt                           = make_base_opts(art);
    opt.enable_vision             = true;
    opt.speculative               = model::SpeculativeKind::DSpark;
    opt.draft_tokens              = 5U;
    opt.proposal_head             = model::ProposalHeadMode::Dedicated;
    opt.comm_backend              = "synthetic_loopback";
    opt.moe_backend               = "ep_dense_agrs";
    opt.parallel.dp_size          = 2U;
    opt.parallel.ep_size          = 2U;
    opt.parallel.rank_device_ids  = {0, 0};
    opt.eplb.mode                 = eplb::EplbMode::On;
    opt.eplb.extra_slots_per_rank = 1;
    opt.eplb.fast_window_steps    = 2U;
    opt.eplb.slow_window_steps    = 4U;
    opt.eplb.enable_calibration   = false;
    runtime::normalize_model_parallel_config(opt.artifact_path, opt.parallel);

    distributed::DistributedExecutionDriver driver(dcfg, runtime::load_model_instance);
    driver.on_execution_thread_start();
    auto& inst = *driver.local_instance();
    REQUIRE(inst.descriptor().eplb_enabled);
    CHECK(inst.descriptor().eplb_extra_slots == 1U);

    const auto& schema = inst.descriptor().model_spec.context_schema;
    const auto ah      = make_arena_helper(schema, inst.device_arena()->size(), 2U, 4U);

    // Run 9 lockstep steps across 2 DP/EP replicas:
    //   Step 0: unequal-length Prefill (rank 0 = 24 toks, rank 1 = 16 toks) -> exercises padded EP!
    //   Step 1..7: Decode + SpecVerify (exercises 40 main 8E/top-6 + 3 DSpark 4E/top-3 EPLB).
    //   Step 8: coupled Ragged Prefill with Vision on rank 0 + ZeroSource on rank 1 -> exercises
    //           EpDenseAgRs image_token_mask slice/zero-pad (F-17) AND coupled ZeroSource ragged (F-05)!
    std::array<TokenId, 2> last_toks  = {20, 40};
    std::array<std::uint32_t, 2> pos  = {0U, 0U};

    for (unsigned step = 0U; step < 9U; ++step) {
        const bool is_prefill      = (step == 0U);
        const bool is_vis_zerosrc  = (step == 8U);
        const bool is_spec         = (!is_prefill && !is_vis_zerosrc && (step % 3U == 0U));
        model::CollectiveEnvelope env{};
        env.step_id     = step + 1U;
        env.flight_slot = step % 2U;

        model::MultimodalExpandResult vis_exp{};
        if (is_vis_zerosrc) {
            auto* mm = inst.multimodal_preprocessor();
            REQUIRE(mm != nullptr);
            model::MediaInput mi{"image", std::string(kDarkPngUri), {}};
            model::MultimodalExpandInput in{};
            in.rendered_prompt = "ab<｜deepseek_image｜>c";
            in.media           = std::span(&mi, 1);
            vis_exp            = mm->expand(in);
            mm->materialize_slices(vis_exp.slices, {});
        }

        for (unsigned r = 0U; r < 2U; ++r) {
            auto& cmd          = env.replica_commands.emplace_back();
            cmd.step_id        = env.step_id;
            cmd.flight_slot    = env.flight_slot;
            cmd.replica_id     = r;
            cmd.is_decode_step = !(is_prefill || is_vis_zerosrc);
            cmd.use_graph      = false;
            cmd.graph_bucket_rows = (is_prefill || is_vis_zerosrc) ? 0U : 1U;
            cmd.verify_width      = is_spec ? 6U : 1U;
            if (is_vis_zerosrc) {
                const auto vt = static_cast<std::uint32_t>(vis_exp.expanded_tokens.size());
                cmd.collective.domain_max_tokens         = vt;
                cmd.collective.encoder_domain_max_tokens = vt;
                cmd.collective.decoder_domain_max_tokens = vt;
                cmd.collective.verify_width              = 1U;
                cmd.mode = (r == 0U) ? model::StepMode::Prefill : model::StepMode::ZeroSource;
                if (r == 0U) {
                    cmd.context_patch = make_page_patch(ah, 1U);
                    auto& w             = cmd.work.emplace_back();
                    w.request_id        = 200U;
                    w.seq_id            = 200U;
                    w.table_row         = 1U;
                    w.kind              = model::SequenceWorkKind::Prefill;
                    w.token_offset      = 0U;
                    w.token_count       = vt;
                    w.input_tokens      = vis_exp.expanded_tokens;
                    w.multimodal_slices = vis_exp.slices;
                    w.zero_init_state   = true;
                    w.src_state_offset  = context::kInvalidByteOffset;
                    w.dst_state_offset  = ah.state_offset(1U);
                    w.sampling.return_logprobs = true;
                    w.sampling.top_logprobs    = 4U;
                }
                continue;
            }
            const std::uint32_t ptoks = (r == 0U) ? 24U : 16U;
            cmd.collective.domain_max_tokens         = is_prefill ? 24U : (is_spec ? 6U : 1U);
            cmd.collective.encoder_domain_max_tokens = is_prefill ? 24U : 0U;
            cmd.collective.decoder_domain_max_tokens = is_prefill ? 24U : 0U;
            cmd.collective.verify_width              = cmd.verify_width;
            cmd.mode = is_prefill ? model::StepMode::Prefill
                                  : (is_spec ? model::StepMode::SpeculativeVerify
                                             : model::StepMode::Decode);
            if (is_prefill) { cmd.context_patch = make_page_patch(ah, 0U); }

            auto& w             = cmd.work.emplace_back();
            w.request_id        = 100U + r;
            w.seq_id            = 100U + r;
            w.table_row         = 0U;
            w.kind              = is_prefill ? model::SequenceWorkKind::Prefill
                                             : (is_spec ? model::SequenceWorkKind::SpecVerify
                                                        : model::SequenceWorkKind::Decode);
            w.token_offset      = pos[r];
            w.token_count       = is_prefill ? ptoks : 1U;
            w.draft_budget      = is_spec ? 5U : 0U;
            if (is_prefill) {
                w.input_tokens.resize(ptoks);
                for (std::uint32_t j = 0; j < ptoks; ++j) {
                    w.input_tokens[j] = static_cast<TokenId>(10U + r * 30U + j);
                }
            } else {
                w.input_tokens      = {last_toks[r]};
                w.ngram_history_ids = {10, 11, 12};
            }
            w.zero_init_state          = is_prefill;
            w.src_state_offset         = is_prefill ? context::kInvalidByteOffset : ah.state_offset(0U);
            w.dst_state_offset         = ah.state_offset(0U);
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 4U;
        }

        driver.submit_envelope(env);
        const auto dl    = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        unsigned retired = 0U;
        while (retired < 2U && std::chrono::steady_clock::now() < dl) {
            for (const auto& need : driver.poll_decisions(0U)) {
                model::DecisionBatch dec{};
                dec.step_id     = need.step_id;
                dec.flight_slot = need.flight_slot;
                dec.replica_id  = need.replica_id;
                dec.stage       = need.stage;
                for (const auto& req : need.requests) {
                    dec.inputs.push_back(model::SequenceDecisionInput{
                        .request_id                = req.request_id,
                        .seq_id                    = req.seq_id,
                        .mask_active               = false,
                        .grammar_rejected_proposal = false,
                        .approved_drafts           = req.proposed_drafts,
                        .grammar_mask              = {},
                    });
                }
                driver.submit_decisions(dec);
            }
            for (const auto& out : driver.poll_outcomes(0U)) {
                INFO(out.error);
                REQUIRE(out.ok());
                if (out.device_retired) { ++retired; }
                if (out.tokens_ready && !out.outputs.empty()) {
                    const auto r = out.replica_id;
                    REQUIRE(r < 2U);
                    check_finite_logprobs(out.outputs[0], 4U);
                    if (!is_vis_zerosrc) {
                        last_toks[r] = out.outputs[0].generated_tokens.back();
                        pos[r] += static_cast<std::uint32_t>(
                            is_prefill ? (r == 0U ? 24U : 16U)
                                       : out.outputs[0].generated_tokens.size());
                    }
                }
            }
            if (retired < 2U) { std::this_thread::yield(); }
        }
        REQUIRE(retired == 2U);
    }

    const auto stats = inst.eplb_stats();
    CHECK(stats.steps_observed == 9U);
    CHECK(stats.slow_windows >= 2U);
    CHECK(stats.plans_aborted == 0U);
}

// ============================================================================
// Scenario 7: Regression Suite for F-03, F-04, F-10, F-13, F-14
//   7A. B=2, W=3 & W=6 SpecVerify + strided draft readback + grammar forced
//       rejection + ca_state rollback (Graph vs Eager)
//   7B. Overlap warmup -> host-anchor first Decode (g_resolved_tok exactness)
//   7C. Mixed YoCo batch with a 0-tail sequence (dec_seqs < B) & stage_ragged
//       mixed is_kv_readonly_replay rejection
// ============================================================================

TEST_CASE("dsv41 GPU: B=2 W=3/6 SpecVerify, Overlap warmup host-anchor decode, 0-tail YoCo & mixed replay reject") {
    runtime::register_builtin_models();
    SyntheticDsv41GpuArtifact art(
        {.layout         = target_supports_exl3_moe() ? SynthLayout::SparkExl3 : SynthLayout::F4F8,
         .engram_paged4k = true},
        "h4_regressions");

    // 7A. B=2, W=3 & W=6 SpecVerify + grammar strided readback + forced rejection (Graph vs Eager)
    {
        auto run_b2_spec = [&](bool use_graph) {
            auto opt            = make_base_opts(art);
            opt.kv_quant        = default_synth_kv_quant();
            opt.ngram_placement = model::NgramPlacement::Disk;
            opt.speculative     = model::SpeculativeKind::DSpark;
            opt.draft_tokens    = 5U;
            opt.enable_graph    = use_graph;
            opt.enable_warmup   = use_graph;
            auto inst           = runtime::load_model_instance(opt);
            if (use_graph) {
                const auto rep = inst->warmup();
                CHECK(rep.graphs_captured > 0U);
            }
            auto& backend = inst->execution_backend();
            const auto ah = make_arena_helper(inst->descriptor().model_spec.context_schema,
                                              inst->device_arena()->size(), 2U, 4U);

            // Prefill 2 sequences (odd lengths 33 & 35)
            std::array<std::vector<TokenId>, 2> hist;
            std::array<TokenId, 2> anchor{};
            std::array<std::uint32_t, 2> curpos = {33U, 35U};
            for (std::uint32_t s = 0; s < 2U; ++s) {
                hist[s].resize(curpos[s]);
                for (std::uint32_t i = 0; i < curpos[s]; ++i) {
                    hist[s][i] = static_cast<TokenId>(10U + s * 40U + i);
                }
            }
            model::StepCommand pcmd{};
            pcmd.step_id     = 1U;
            pcmd.flight_slot = 0U;
            pcmd.mode        = model::StepMode::Prefill;
            for (std::uint32_t s = 0; s < 2U; ++s) {
                auto p = make_page_patch(ah, s);
                pcmd.context_patch.device_page_writes.insert(
                    pcmd.context_patch.device_page_writes.end(),
                    p.device_page_writes.begin(), p.device_page_writes.end());
                model::SequenceStepWork w{};
                w.request_id               = s + 1U;
                w.seq_id                   = s + 1U;
                w.table_row                = s;
                w.kind                     = model::SequenceWorkKind::Prefill;
                w.token_offset             = 0U;
                w.token_count              = curpos[s];
                w.input_tokens             = hist[s];
                w.zero_init_state          = true;
                w.src_state_offset         = context::kInvalidByteOffset;
                w.dst_state_offset         = ah.state_offset(s);
                w.sampling.return_logprobs = true;
                w.sampling.top_logprobs    = 4U;
                pcmd.work.push_back(std::move(w));
            }
            const auto pout = run_step_blocking(backend, pcmd);
            REQUIRE(pout.size() == 2U);
            for (std::uint32_t s = 0; s < 2U; ++s) {
                anchor[s] = pout[s].generated_tokens[0];
                hist[s].push_back(anchor[s]);
            }

            std::vector<model::TokenLogprob> out_lps;
            // Step 1: B=2, W=3 (draft_budget=2 < K=5) with grammar forced rejection on seq 0!
            // Step 2: B=2, W=6 (draft_budget=5) exercising full-width B=2 SpecVerify + ca_state rollback!
            const std::array<std::uint32_t, 2> widths = {3U, 6U};
            for (std::size_t wi = 0; wi < widths.size(); ++wi) {
                const std::uint32_t W = widths[wi];
                model::StepCommand scmd{};
                scmd.step_id           = static_cast<model::StepId>(10 + wi);
                scmd.flight_slot       = static_cast<std::uint32_t>(wi % 2);
                scmd.mode              = model::StepMode::SpeculativeVerify;
                scmd.is_decode_step    = true;
                scmd.use_graph         = use_graph;
                scmd.graph_bucket_rows = 2U;
                scmd.verify_width      = W;
                for (std::uint32_t s = 0; s < 2U; ++s) {
                    model::SequenceStepWork w{};
                    w.request_id               = s + 1U;
                    w.seq_id                   = s + 1U;
                    w.table_row                = s;
                    w.kind                     = model::SequenceWorkKind::SpecVerify;
                    w.token_offset             = curpos[s];
                    w.token_count              = 1U;
                    w.draft_budget             = W - 1U;
                    w.input_tokens             = {anchor[s]};
                    w.ngram_history_ids        = {hist[s][hist[s].size() - 4U],
                                                  hist[s][hist[s].size() - 3U],
                                                  hist[s][hist[s].size() - 2U]};
                    w.zero_init_state          = false;
                    w.src_state_offset         = ah.state_offset(s);
                    w.dst_state_offset         = ah.state_offset(s);
                    w.sampling.temperature     = 0.0F;
                    w.sampling.return_logprobs = true;
                    w.sampling.top_logprobs    = 4U;
                    scmd.work.push_back(std::move(w));
                }

                model::CollectiveEnvelope env{};
                env.step_id     = scmd.step_id;
                env.flight_slot = scmd.flight_slot;
                env.replica_commands.push_back(scmd);
                backend.submit_envelope(env);

                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(120);
                std::vector<model::SequenceStepOutput> sout;
                bool retired = false;
                while (!retired && std::chrono::steady_clock::now() < dl) {
                    for (const auto& need : backend.poll_decisions(0U)) {
                        model::DecisionBatch dec{};
                        dec.step_id     = need.step_id;
                        dec.flight_slot = need.flight_slot;
                        dec.replica_id  = need.replica_id;
                        dec.stage       = need.stage;
                        REQUIRE(need.requests.size() == 2U);
                        for (std::size_t ri = 0; ri < need.requests.size(); ++ri) {
                            const auto& req = need.requests[ri];
                            if (need.stage == model::DecisionStage::DraftProposal) {
                                // Strided readback MUST yield exactly W - 1 valid tokens per row!
                                REQUIRE(req.proposed_drafts.size() == W - 1U);
                                for (const TokenId dt : req.proposed_drafts) {
                                    CHECK(dt >= 0);
                                    CHECK(dt < static_cast<TokenId>(SyntheticDsv41GpuArtifact::kV));
                                }
                            }
                            model::SequenceDecisionInput in{};
                            in.request_id      = req.request_id;
                            in.seq_id          = req.seq_id;
                            in.approved_drafts = req.proposed_drafts;
                            // On W=3 seq 0, force rejection at position 0 via a single-token grammar mask!
                            if (W == 3U && ri == 0U && !req.proposed_drafts.empty()) {
                                const TokenId forced =
                                    static_cast<TokenId>((req.proposed_drafts[0] + 7) % 200);
                                const std::size_t words_per_pos =
                                    (SyntheticDsv41GpuArtifact::kV + 31U) / 32U;
                                in.mask_active = true;
                                in.grammar_mask.assign(W * words_per_pos, 0U);
                                for (std::uint32_t c = 0; c < W; ++c) {
                                    in.grammar_mask[c * words_per_pos +
                                                    static_cast<std::size_t>(forced) / 32U] =
                                        (1U << (static_cast<std::uint32_t>(forced) % 32U));
                                }
                            }
                            dec.inputs.push_back(std::move(in));
                        }
                        backend.submit_decisions(dec);
                    }
                    for (const auto& o : backend.poll_outcomes(0U)) {
                        INFO(o.error);
                        REQUIRE(o.ok());
                        if (!o.outputs.empty()) { sout = o.outputs; }
                        if (o.device_retired) { retired = true; }
                    }
                    if (!retired) { std::this_thread::yield(); }
                }
                REQUIRE(retired);
                REQUIRE(sout.size() == 2U);
                if (W == 3U) {
                    // Forced rejection at col 0 on seq 0 -> exactly 1 licensed token!
                    CHECK(sout[0].generated_tokens.size() == 1U);
                }
                for (std::uint32_t s = 0; s < 2U; ++s) {
                    check_finite_logprobs(sout[s], 4U);
                    out_lps.push_back(sout[s].token_logprobs[0]);
                    for (const TokenId gt : sout[s].generated_tokens) { hist[s].push_back(gt); }
                    curpos[s] += static_cast<std::uint32_t>(sout[s].generated_tokens.size());
                    anchor[s] = hist[s].back();
                }
            }
            // One trailing Decode step verifying clean ca_state & SWA state post-rollback!
            model::StepCommand dcmd{};
            dcmd.step_id           = 20U;
            dcmd.flight_slot       = 0U;
            dcmd.mode              = model::StepMode::Decode;
            dcmd.is_decode_step    = true;
            dcmd.use_graph         = use_graph;
            dcmd.graph_bucket_rows = 2U;
            for (std::uint32_t s = 0; s < 2U; ++s) {
                model::SequenceStepWork w{};
                w.request_id               = s + 1U;
                w.seq_id                   = s + 1U;
                w.table_row                = s;
                w.kind                     = model::SequenceWorkKind::Decode;
                w.token_offset             = curpos[s];
                w.token_count              = 1U;
                w.input_tokens             = {anchor[s]};
                w.ngram_history_ids        = {hist[s][hist[s].size() - 4U],
                                              hist[s][hist[s].size() - 3U],
                                              hist[s][hist[s].size() - 2U]};
                w.zero_init_state          = false;
                w.src_state_offset         = ah.state_offset(s);
                w.dst_state_offset         = ah.state_offset(s);
                w.sampling.return_logprobs = true;
                w.sampling.top_logprobs    = 4U;
                dcmd.work.push_back(std::move(w));
            }
            const auto dout = run_step_blocking(backend, dcmd);
            REQUIRE(dout.size() == 2U);
            for (std::uint32_t s = 0; s < 2U; ++s) {
                check_finite_logprobs(dout[s], 4U);
                out_lps.push_back(dout[s].token_logprobs[0]);
            }
            return out_lps;
        };

        const auto eager_lps = run_b2_spec(false);
        const auto graph_lps = run_b2_spec(true);
        REQUIRE(eager_lps.size() == graph_lps.size());
        for (std::size_t i = 0; i < eager_lps.size(); ++i) {
            std::size_t shared = 0U;
            CHECK(max_shared_top_logprob_diff(eager_lps[i], graph_lps[i], shared) < 0.05F);
            CHECK(shared >= 3U);
        }
    }

    // 7B. Overlap warmup (enable_decode_overlap=true, enable_graph=true) -> host-anchor first Decode
    //     MUST resolve the live host token into g_resolved_tok (matching eager on BOTH Disk 2-seg & Device 1-seg!).
    {
        SyntheticDsv41GpuArtifact dev_art({.layout = SynthLayout::F4F8}, "h4_overlap_dev");
        auto run_first_host_decode = [&](const SyntheticDsv41GpuArtifact& target,
                                         model::NgramPlacement place, bool enable_overlap_graph,
                                         TokenId host_tok) {
            auto opt                  = make_base_opts(target);
            opt.kv_quant              = default_synth_kv_quant();
            opt.ngram_placement       = place;
            opt.enable_decode_overlap = enable_overlap_graph;
            opt.enable_graph          = enable_overlap_graph;
            opt.enable_warmup         = enable_overlap_graph;
            auto inst                 = runtime::load_model_instance(opt);
            if (enable_overlap_graph) {
                const auto rep = inst->warmup();
                CHECK(rep.graphs_captured > 0U);
            }
            auto& backend = inst->execution_backend();
            const auto ah = make_arena_helper(inst->descriptor().model_spec.context_schema,
                                              inst->device_arena()->size(), 1U, 4U);
            std::vector<TokenId> prompt(32U);
            for (std::uint32_t i = 0; i < 32U; ++i) { prompt[i] = static_cast<TokenId>(15U + i); }
            model::StepCommand pcmd{};
            pcmd.step_id       = 1U;
            pcmd.flight_slot   = 0U;
            pcmd.mode          = model::StepMode::Prefill;
            pcmd.context_patch = make_page_patch(ah, 0U);
            {
                model::SequenceStepWork w{};
                w.request_id       = 1U;
                w.seq_id           = 1U;
                w.table_row        = 0U;
                w.kind             = model::SequenceWorkKind::Prefill;
                w.token_offset     = 0U;
                w.token_count      = 32U;
                w.input_tokens     = prompt;
                w.zero_init_state  = true;
                w.src_state_offset = context::kInvalidByteOffset;
                w.dst_state_offset = ah.state_offset(0U);
                pcmd.work.push_back(std::move(w));
            }
            (void)run_step_blocking(backend, pcmd);

            // Host-anchor first Decode (use_gpu_prev_token = false) under captured overlap graph!
            model::StepCommand dcmd{};
            dcmd.step_id           = 2U;
            dcmd.flight_slot       = 1U;
            dcmd.mode              = model::StepMode::Decode;
            dcmd.is_decode_step    = true;
            dcmd.use_graph         = enable_overlap_graph;
            dcmd.graph_bucket_rows = 1U;
            {
                model::SequenceStepWork w{};
                w.request_id               = 1U;
                w.seq_id                   = 1U;
                w.table_row                = 0U;
                w.kind                     = model::SequenceWorkKind::Decode;
                w.token_offset             = 32U;
                w.token_count              = 1U;
                w.use_gpu_prev_token       = false;
                w.input_tokens             = {host_tok};
                w.ngram_history_ids        = {prompt[29], prompt[30], prompt[31]};
                w.zero_init_state          = false;
                w.src_state_offset         = ah.state_offset(0U);
                w.dst_state_offset         = ah.state_offset(0U);
                w.sampling.temperature     = 0.0F;
                w.sampling.return_logprobs = true;
                w.sampling.top_logprobs    = 6U;
                dcmd.work.push_back(std::move(w));
            }
            const auto dout = run_step_blocking(backend, dcmd);
            REQUIRE(dout.size() == 1U);
            check_finite_logprobs(dout[0], 6U);
            return dout[0].token_logprobs[0];
        };

        for (const auto& [target_ptr, place, tol] : std::array{
                 std::tuple{&art, model::NgramPlacement::Disk, 0.02F},
                 std::tuple{&dev_art, model::NgramPlacement::Device, 0.15F},
             }) {
            const auto lp_eager_a = run_first_host_decode(*target_ptr, place, false, 77);
            const auto lp_graph_a = run_first_host_decode(*target_ptr, place, true, 77);
            const auto lp_graph_b = run_first_host_decode(*target_ptr, place, true, 188);
            std::size_t shared_a  = 0U;
            CHECK(max_shared_top_logprob_diff(lp_eager_a, lp_graph_a, shared_a) < tol);
            CHECK(shared_a >= 5U);
            // Different host tokens MUST produce measurably distinct outputs (proving g_resolved_tok is live!).
            std::size_t shared_ab = 0U;
            const float diff_ab   = max_shared_top_logprob_diff(lp_graph_a, lp_graph_b, shared_ab);
            CHECK((shared_ab < 6U || diff_ab > 1e-3F));
        }
    }

    // 7C. Mixed YoCo batch with a 0-tail sequence (dec_seqs < B) & stage_ragged mixed readonly reject
    {
        auto opt            = make_base_opts(art);
        opt.kv_quant        = default_synth_kv_quant();
        opt.ngram_placement = model::NgramPlacement::Disk;
        DeepSeekV41InstanceState st(opt);
        const auto ah =
            make_arena_helper(st.ctx_layout.compiled, st.zone3_device_arena.size(), 3U, 8U);

        std::vector<TokenId> seq0_toks(64U), seq1_toks(140U);
        for (std::uint32_t i = 0; i < 64U; ++i) { seq0_toks[i] = static_cast<TokenId>(10U + i); }
        for (std::uint32_t i = 0; i < 140U; ++i) {
            seq1_toks[i] = static_cast<TokenId>(40U + (i % 150U));
        }

        // Run Seq 1 solo on slot 2 as golden reference.
        model::StepCommand solo_cmd{};
        solo_cmd.step_id       = 1U;
        solo_cmd.flight_slot   = 0U;
        solo_cmd.mode          = model::StepMode::Prefill;
        solo_cmd.context_patch = make_page_patch(ah, 2U);
        {
            model::SequenceStepWork w{};
            w.request_id               = 3U;
            w.seq_id                   = 3U;
            w.table_row                = 2U;
            w.kind                     = model::SequenceWorkKind::Prefill;
            w.token_offset             = 0U;
            w.token_count              = 140U;
            w.input_tokens             = seq1_toks;
            w.zero_init_state          = true;
            w.src_state_offset         = context::kInvalidByteOffset;
            w.dst_state_offset         = ah.state_offset(2U);
            w.decoder_start_pos        = 6U;
            w.decoder_swa_valid_floor  = 6U;
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 6U;
            solo_cmd.work.push_back(std::move(w));
        }
        const auto solo_out = run_step_blocking(*st.gpu_backend, solo_cmd);
        REQUIRE(solo_out.size() == 1U);
        check_finite_logprobs(solo_out[0], 6U);

        // Now batch Seq 0 (0 decoder tokens: token_count=64, decoder_start_pos=120) + Seq 1 (134 dec toks)!
        model::StepCommand mix_cmd{};
        mix_cmd.step_id     = 2U;
        mix_cmd.flight_slot = 1U;
        mix_cmd.mode        = model::StepMode::Prefill;
        for (std::uint32_t s : {0U, 1U}) {
            auto p = make_page_patch(ah, s);
            mix_cmd.context_patch.device_page_writes.insert(
                mix_cmd.context_patch.device_page_writes.end(),
                p.device_page_writes.begin(), p.device_page_writes.end());
        }
        {
            model::SequenceStepWork w0{};
            w0.request_id              = 1U;
            w0.seq_id                  = 1U;
            w0.table_row               = 0U;
            w0.kind                    = model::SequenceWorkKind::Prefill;
            w0.token_offset            = 0U;
            w0.token_count             = 64U;
            w0.input_tokens            = seq0_toks;
            w0.zero_init_state         = true;
            w0.src_state_offset        = context::kInvalidByteOffset;
            w0.dst_state_offset        = ah.state_offset(0U);
            w0.decoder_start_pos       = 120U; // 0 decoder tokens in this chunk -> dropped from dec_seqs!
            w0.decoder_swa_valid_floor = 120U;
            w0.sample                  = false;
            mix_cmd.work.push_back(std::move(w0));

            model::SequenceStepWork w1 = solo_cmd.work[0];
            w1.request_id              = 2U;
            w1.seq_id                  = 2U;
            w1.table_row               = 1U;
            w1.dst_state_offset        = ah.state_offset(1U);
            mix_cmd.work.push_back(std::move(w1));
        }
        const auto mix_out = run_step_blocking(*st.gpu_backend, mix_cmd);
        REQUIRE(mix_out.size() == 1U);
        check_finite_logprobs(mix_out[0], 6U);
        // The 140- and 204-token quantized encoder batches already differ before
        // vocabulary projection. Use the cross-path logprob budget for this comparison.
        const auto& mix_lp      = mix_out[0].token_logprobs[0];
        std::size_t shared_yoco = 0U;
        CHECK(max_shared_top_logprob_diff(solo_out[0].token_logprobs[0], mix_lp, shared_yoco) <
              0.15F);
        CHECK(shared_yoco >= 5U);

        // Hold the encoder shape and token order fixed. Retaining one decoder token in the
        // unsampled row keeps both rows in the decoder batch and shifts the projected column.
        auto retained                            = mix_cmd;
        retained.step_id                         = 3U;
        retained.flight_slot                     = 0U;
        retained.work[0].decoder_start_pos       = 63U;
        retained.work[0].decoder_swa_valid_floor = 63U;
        const auto retained_out                  = run_step_blocking(*st.gpu_backend, retained);
        REQUIRE(retained_out.size() == 1U);
        CHECK(retained_out[0].seq_id == mix_out[0].seq_id);
        check_finite_logprobs(retained_out[0], 6U);
        std::size_t shared_retained = 0U;
        CHECK(max_shared_top_logprob_diff(retained_out[0].token_logprobs[0], mix_lp,
                                          shared_retained) < 0.05F);
        CHECK(shared_retained >= 5U);

        // Mixed is_kv_readonly_replay in one ragged command MUST throw std::invalid_argument (F-10)!
        std::array<model::SequenceStepWork, 2> bad_work = {mix_cmd.work[0], mix_cmd.work[1]};
        bad_work[0].is_kv_readonly_replay               = true;
        bad_work[1].is_kv_readonly_replay               = false;
        DeepSeekV41StageOptions sopts{};
        CHECK_THROWS_AS(
            (void)st.step_meta->stage_ragged(bad_work, st.dev_ctx.compute_view(), sopts),
            std::invalid_argument);
    }
}
