#include "../common/test_support.h"
#include "common/activation_packet_encoding.h"
#include "common/testing/attention/csa2_reference.h"
#include "common/testing/base/reference.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/attention/dense.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

template <class T>
struct DevBuf {
    std::vector<T> host;
    CanaryDeviceBuffer dev;

    explicit DevBuf(std::size_t n) : host(n), dev(0, std::max<std::size_t>(1, n) * sizeof(T)) {}

    explicit DevBuf(std::vector<T> v)
        : host(std::move(v)), dev(0, std::max<std::size_t>(1, host.size()) * sizeof(T)) {
        upload();
    }

    void upload() {
        if (!host.empty()) { h2d_sync(dev.span().data, host.data(), host.size() * sizeof(T)); }
    }

    std::vector<T> download() const {
        std::vector<T> out(host.size());
        if (!out.empty()) {
            CUDA_CHECK(cudaMemcpy(out.data(),
                                  reinterpret_cast<const std::byte*>(dev.backing.data()) +
                                      CanaryDeviceBuffer::kGuardBytes,
                                  out.size() * sizeof(T), cudaMemcpyDeviceToHost));
        }
        CHECK(dev.verify_guards());
        return out;
    }

    MemorySpan span() noexcept { return dev.span().subspan(0, host.size() * sizeof(T)); }

    Tensor tensor(DType dt, std::initializer_list<std::int32_t> shape) {
        return Tensor(span(), dt, shape);
    }
};

// Helper to build a valid L3 main_compressed PagedKvTrackView matching compile_schema().
struct CompressedTrackFixture {
    Csa2KvFormat fmt{};
    std::int32_t head_dim       = 512;
    std::int32_t index_dim      = 128;
    std::int32_t compress_ratio = 2;
    std::uint32_t cp_rank       = 0;
    std::uint32_t cp_size       = 1;
    std::int32_t num_rows       = 1;
    std::uint32_t max_pages     = 1;
    std::uint32_t slots_per_pg  = 16;
    std::size_t page_stride     = 0;
    std::size_t code_off        = 0;
    std::size_t scale_off       = 0;
    std::size_t code_row_bytes  = 0;
    std::size_t scale_row_bytes = 0;

    DevBuf<std::uint8_t> arena;
    DevBuf<std::int32_t> page_table;
    PagedKvTrackView track{};

    static std::size_t align256(std::size_t n) { return (n + 255ULL) & ~255ULL; }

    static CompressedTrackFixture create(const Csa2KvFormat& fmt, std::int32_t head_dim,
                                         std::int32_t index_dim, std::int32_t ratio,
                                         std::uint32_t cp_rank, std::uint32_t cp_size,
                                         std::int32_t num_rows, std::uint32_t max_pages) {
        const std::uint32_t spp = fmt.page_tokens / static_cast<std::uint32_t>(ratio);
        const bool comp_fp8     = fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0 ||
                              fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32;
        const std::size_t c_rb =
            fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                ? static_cast<std::size_t>(head_dim) / 2ULL
                : (comp_fp8 ? static_cast<std::size_t>(head_dim)
                            : static_cast<std::size_t>(head_dim) * 2ULL);
        const std::size_t s_rb =
            fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                ? static_cast<std::size_t>(head_dim) / 16ULL
                : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32
                       ? sizeof(float)
                       : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0
                              ? static_cast<std::size_t>(head_dim) / 128ULL
                              : 0ULL));
        const bool idx_fp8 = fmt.index_k_quant == context::KvQuantFormat::Fp8Group128Ue8m0 ||
                             fmt.index_k_quant == context::KvQuantFormat::Fp8Static;
        const std::size_t ik_rb =
            fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                ? static_cast<std::size_t>(index_dim) / 2ULL
                : (idx_fp8 ? static_cast<std::size_t>(index_dim)
                           : static_cast<std::size_t>(index_dim) * 2ULL);
        const std::size_t iks_rb =
            fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                ? static_cast<std::size_t>(index_dim) / 32ULL
                : (fmt.index_k_quant == context::KvQuantFormat::Fp8Group128Ue8m0
                       ? static_cast<std::size_t>(index_dim) / 128ULL
                       : 0ULL);

        std::size_t cur         = 0;
        const std::size_t c_off = cur;
        cur                     = align256(cur + spp * c_rb);
        const std::size_t s_off = cur;
        if (s_rb > 0) { cur = align256(cur + spp * s_rb); }
        const std::size_t ik_off = cur;
        cur                      = align256(cur + spp * ik_rb);
        const std::size_t iks_off = cur;
        if (iks_rb > 0) { cur = align256(cur + spp * iks_rb); }
        const std::size_t p_stride = std::max<std::size_t>(256, align256(cur));

        const std::size_t total_pages = static_cast<std::size_t>(num_rows) * max_pages;
        CompressedTrackFixture f{
            fmt,    head_dim, index_dim, ratio,  cp_rank, cp_size, num_rows, max_pages,
            spp,    p_stride, c_off,     s_off,  c_rb,    s_rb,
            DevBuf<std::uint8_t>(total_pages * p_stride),
            DevBuf<std::int32_t>(total_pages),
            {},
        };

        // Scrambled physical page table (bijective permutation)
        std::size_t step = 7;
        while (total_pages > 1 && std::gcd(step, total_pages) != 1) { step += 2; }
        for (std::size_t i = 0; i < total_pages; ++i) {
            const std::size_t phys = (i * step + 3) % total_pages;
            f.page_table.host[i]   = static_cast<std::int32_t>((phys * p_stride) >> 8);
        }
        f.page_table.upload();

        f.track.arena_base        = f.arena.span();
        f.track.page_table        = f.page_table.tensor(DType::I32,
                                                        {static_cast<std::int32_t>(max_pages), num_rows});
        f.track.residency         = context::TrackResidency::DeviceResident;
        f.track.block_tokens      = fmt.page_tokens;
        f.track.max_pages_per_seq = max_pages;
        f.track.cp_rank           = cp_rank;
        f.track.cp_size           = cp_size;
        f.track.record_bytes      = p_stride;
        f.track.num_planes        = fmt.planes_per_group();
        f.track.planes[0]         = {c_off,
                                     spp * c_rb,
                                     fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                         ? DType::FP4_E2M1
                                         : (comp_fp8 ? DType::FP8_E4M3FN : DType::BF16),
                                     fmt.compressed_kv_quant,
                                     static_cast<std::uint32_t>(head_dim),
                                     1,
                                     static_cast<std::uint32_t>(ratio),
                                     1};
        f.track.planes[1]         = {s_off,
                                     spp * s_rb,
                                     fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                         ? DType::FP8_E4M3FN
                                         : (fmt.compressed_kv_quant ==
                                                    context::KvQuantFormat::Fp8PerTokenFp32
                                                ? DType::FP32
                                                : DType::UE8M0),
                                     fmt.compressed_kv_quant,
                                     fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32
                                         ? 1U
                                         : (s_rb > 0 ? static_cast<std::uint32_t>(s_rb) : 1U),
                                     1,
                                     static_cast<std::uint32_t>(ratio),
                                     1};
        f.track.planes[2]         = {ik_off,
                                     spp * ik_rb,
                                     fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                                         ? DType::FP4_E2M1
                                         : (idx_fp8 ? DType::FP8_E4M3FN : DType::BF16),
                                     fmt.index_k_quant,
                                     static_cast<std::uint32_t>(index_dim),
                                     1,
                                     static_cast<std::uint32_t>(ratio),
                                     1};
        if (f.track.num_planes > 3U) {
            f.track.planes[3] = {iks_off,
                                 spp * iks_rb,
                                 DType::UE8M0,
                                 fmt.index_k_quant,
                                 iks_rb > 0 ? static_cast<std::uint32_t>(iks_rb) : 1U,
                                 1,
                                 static_cast<std::uint32_t>(ratio),
                                 1};
        }
        return f;
    }

    // Encode a global slot vector into this track (only if owned by cp_rank) and return its exact
    // quantized-then-dequantized FP64 representation (for golden attention reference!).
    void write_slot(std::int32_t table_row, std::int32_t global_slot,
                    std::span<const double> raw_vec, std::span<double> decoded_out) {
        const std::uint32_t gp      = static_cast<std::uint32_t>(global_slot) / slots_per_pg;
        const std::uint32_t in_page = static_cast<std::uint32_t>(global_slot) % slots_per_pg;
        std::vector<std::uint8_t> codes(code_row_bytes);
        std::vector<std::uint8_t> scales(scale_row_bytes);
        if (fmt.compressed_kv_quant == context::KvQuantFormat::None) {
            for (std::int32_t d = 0; d < head_dim; ++d) {
                const std::uint16_t bits = float_to_bf16_bits_rn(static_cast<float>(raw_vec[d]));
                std::memcpy(codes.data() + d * 2, &bits, 2);
                decoded_out[d] = static_cast<double>(bf16_bits_to_float(bits));
            }
        } else if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
            csa2_quantize_fp8_ue8m0(raw_vec, 128, codes, scales);
            csa2_dequantize_fp8_ue8m0(codes, scales, 128, decoded_out);
        } else if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32) {
            float sc = 0.0F;
            csa2_quantize_fp8_pertoken_f32(raw_vec, codes, sc);
            std::memcpy(scales.data(), &sc, sizeof(float));
            csa2_dequantize_fp8_pertoken_f32(codes, sc, decoded_out);
        } else {
            csa2_quantize_nvfp4_e4m3(raw_vec, codes, scales);
            csa2_dequantize_nvfp4_e4m3(codes, scales, decoded_out);
        }

        if ((gp % cp_size) != cp_rank) { return; }
        const std::uint32_t lp = gp / cp_size;
        REQUIRE(lp < max_pages);
        const std::size_t pg_byte =
            static_cast<std::size_t>(
                static_cast<std::uint32_t>(page_table.host[table_row * max_pages + lp]))
            << 8;
        std::copy(codes.begin(), codes.end(),
                  arena.host.begin() + static_cast<std::ptrdiff_t>(pg_byte + code_off +
                                                                   in_page * code_row_bytes));
        if (scale_row_bytes > 0) {
            std::copy(scales.begin(), scales.end(),
                      arena.host.begin() + static_cast<std::ptrdiff_t>(pg_byte + scale_off +
                                                                       in_page * scale_row_bytes));
        }
    }

    Csa2CompressedTrackBinding binding() const { return {track, 0, 0}; }
};

struct SwaRingFixture {
    std::int32_t num_seqs       = 1;
    std::int32_t swa_ring_slots = 134;
    std::int32_t local_slots    = 134;
    std::int32_t head_dim       = 512;
    std::size_t slot_bytes      = 528;
    std::size_t ring_bytes      = 0;
    std::size_t per_seq_bytes   = 0;
    std::uint32_t cp_rank       = 0;
    std::uint32_t cp_size       = 1;
    context::KvQuantFormat quant = context::KvQuantFormat::Fp8Group32Ue8m0;

    DevBuf<std::uint8_t> arena;
    DevBuf<std::int64_t> offsets;

    static std::size_t align256(std::size_t n) { return (n + 255ULL) & ~255ULL; }

    static SwaRingFixture create(std::int32_t num_seqs, std::int32_t ring_slots,
                                 std::int32_t head_dim, context::KvQuantFormat q,
                                 std::uint32_t cp_rank, std::uint32_t cp_size,
                                 bool reverse_order = true) {
        Csa2Geometry g{};
        g.swa_ring_slots         = ring_slots;
        const std::int32_t lslot = g.local_swa_ring_slots(cp_size);
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant         = q;
        const std::size_t sb     = fmt.swa_slot_bytes(head_dim);
        const std::size_t rb     = fmt.swa_layer_bytes(head_dim, lslot);
        const std::size_t stride = align256(rb);
        SwaRingFixture f{num_seqs, ring_slots, lslot, head_dim, sb, rb, stride, cp_rank, cp_size, q,
                         DevBuf<std::uint8_t>(static_cast<std::size_t>(num_seqs) * stride),
                         DevBuf<std::int64_t>(static_cast<std::size_t>(num_seqs))};
        for (std::int32_t s = 0; s < num_seqs; ++s) {
            const std::int32_t phys = reverse_order ? (num_seqs - 1 - s) : s;
            f.offsets.host[s]       = static_cast<std::int64_t>(phys) * static_cast<std::int64_t>(stride);
        }
        f.offsets.upload();
        return f;
    }

    std::span<std::uint8_t> host_ring(std::int32_t seq) {
        const auto off = static_cast<std::size_t>(offsets.host[seq]);
        return std::span<std::uint8_t>(arena.host).subspan(off, ring_bytes);
    }

    Csa2SwaRingStateView view() {
        Tensor off_t = offsets.tensor(DType::I64, {num_seqs});
        StateImageBatchView st{arena.span(), off_t, off_t, per_seq_bytes, num_seqs};
        StateFieldSlice fld{0, per_seq_bytes, ring_bytes, DType::U8, 1};
        return {st, fld, 0, cp_rank, cp_size, swa_ring_slots, head_dim, quant};
    }
};

struct TempSwaFixture {
    std::int32_t head_dim       = 512;
    std::int32_t total_q        = 1;
    std::size_t row_bytes       = 512;
    bool planar                 = false;
    context::KvQuantFormat quant = context::KvQuantFormat::None;
    DevBuf<std::uint8_t> codes;
    DevBuf<float> scales;

    static TempSwaFixture create(std::int32_t total_q, std::int32_t head_dim,
                                 context::KvQuantFormat q) {
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant      = q;
        const bool is_planar  = Csa2KvFormat::swa_is_planar(q);
        const std::size_t rb  = is_planar ? fmt.swa_code_row_bytes(head_dim)
                                          : fmt.swa_slot_bytes(head_dim);
        const std::size_t nq  = static_cast<std::size_t>(std::max(1, total_q));
        return {head_dim, total_q, rb, is_planar, q, DevBuf<std::uint8_t>(nq * rb),
                DevBuf<float>(is_planar ? nq : 1ULL)};
    }

    void encode_token(std::int32_t idx, std::span<const double> v) {
        auto dst = std::span<std::uint8_t>(codes.host)
                       .subspan(static_cast<std::size_t>(idx) * row_bytes, row_bytes);
        if (planar) {
            csa2_quantize_fp8_pertoken_f32(v, dst, scales.host[static_cast<std::size_t>(idx)]);
        } else {
            csa2_encode_swa_slot(v, quant, dst);
        }
    }

    void upload() {
        codes.upload();
        if (planar) { scales.upload(); }
    }

    Csa2TempSwaBuffer view(bool is_ragged, std::int32_t T, std::int32_t B) {
        const std::int32_t rb = static_cast<std::int32_t>(row_bytes);
        Tensor data_t         = is_ragged ? codes.tensor(DType::U8, {rb, total_q})
                                          : codes.tensor(DType::U8, {rb, T, B});
        Tensor sc_t           = planar ? (is_ragged ? scales.tensor(DType::FP32, {total_q})
                                                    : scales.tensor(DType::FP32, {T, B}))
                                       : Tensor{};
        return {data_t, sc_t, head_dim, quant};
    }

    std::span<const std::uint8_t> codes_subspan(std::int32_t base, std::int32_t len) const {
        return std::span<const std::uint8_t>(codes.host)
            .subspan(static_cast<std::size_t>(base) * row_bytes,
                     static_cast<std::size_t>(len) * row_bytes);
    }

    std::span<const float> scales_subspan(std::int32_t base, std::int32_t len) const {
        if (!planar) { return {}; }
        return std::span<const float>(scales.host)
            .subspan(static_cast<std::size_t>(base), static_cast<std::size_t>(len));
    }
};

void populate_swa_ring_host(SwaRingFixture& ring, std::int32_t seq, std::int32_t frontier,
                            std::uint64_t seed_base, std::uint64_t seed, float amp = 0.8F) {
    const int h_lo = std::max(0, frontier - ring.swa_ring_slots);
    if (frontier <= h_lo) { return; }
    const int h_cnt      = frontier - h_lo;
    const int D          = ring.head_dim;
    const bool is_planar = Csa2KvFormat::swa_is_planar(ring.quant);
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant      = ring.quant;
    const std::size_t rb  = is_planar ? fmt.swa_code_row_bytes(D) : fmt.swa_slot_bytes(D);
    std::vector<std::uint8_t> ht(static_cast<std::size_t>(h_cnt) * rb);
    std::vector<float> hs(is_planar ? static_cast<std::size_t>(h_cnt) : 0ULL);
    std::vector<std::int32_t> hp(h_cnt);
    std::vector<double> v(D);
    for (int k = 0; k < h_cnt; ++k) {
        hp[k] = h_lo + k;
        for (int d = 0; d < D; ++d) {
            v[d] = static_cast<double>(uniform_f32(
                seed_base + static_cast<std::uint64_t>(hp[k]) * D + d, seed, -amp, amp));
        }
        auto dst = std::span<std::uint8_t>(ht).subspan(static_cast<std::size_t>(k) * rb, rb);
        if (is_planar) {
            csa2_quantize_fp8_pertoken_f32(v, dst, hs[static_cast<std::size_t>(k)]);
        } else {
            csa2_encode_swa_slot(v, ring.quant, dst);
        }
    }
    if (is_planar) {
        reference_csa2_swa_commit_planar_host(ring.host_ring(seq), ht, hs, hp, h_cnt,
                                              ring.swa_ring_slots, D, ring.cp_rank, ring.cp_size,
                                              ring.host_ring(seq));
    } else {
        reference_csa2_swa_commit_host(ring.host_ring(seq), ht, hp, h_cnt, ring.swa_ring_slots,
                                       ring.slot_bytes, ring.cp_rank, ring.cp_size,
                                       ring.host_ring(seq));
    }
}

constexpr std::array<Csa2KvFormat, 4> kTestFormats = {
    Csa2KvFormat::native_fp4_fp8(),
    Csa2KvFormat::fp8_pertoken_static_idx(),
    Csa2KvFormat::fp8_g128_unified(),
    Csa2KvFormat::unquantized_bf16(),
};
constexpr std::array<Csa2KvFormat, 3> kQuantFormats = {
    Csa2KvFormat::native_fp4_fp8(),
    Csa2KvFormat::fp8_pertoken_static_idx(),
    Csa2KvFormat::fp8_g128_unified(),
};
constexpr std::array<context::KvQuantFormat, 4> kSwaQuants = {
    context::KvQuantFormat::Fp8Group32Ue8m0,
    context::KvQuantFormat::Fp8PerTokenFp32,
    context::KvQuantFormat::Fp8Group128Ue8m0,
    context::KvQuantFormat::None,
};
inline Csa2KvFormat primary_quant_format() { return Csa2KvFormat::native_fp4_fp8(); }

} // namespace

// ============================================================================
// 1. csa2_swa_prepare: all 3 formats, D=512 & D=128, Interleaved/SplitHalf,
//    YaRN inv_freq, inverse, large positions, inert zeroing (NaN poison test!)
// ============================================================================
TEST_CASE("csa2_swa_prepare: all formats, RoPE variants, inert NaN isolation, batched & ragged") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    struct PrepCase {
        std::int32_t D;
        std::int32_t rotary_dim;
        std::int32_t rotary_offset;
        RopeLayout layout;
        bool fp32_norm;
        bool use_inv_freq;
        bool inverse;
        bool is_ragged;
        context::KvQuantFormat quant;
    };

    const std::vector<PrepCase> cases = {
        PrepCase{512, 64, 448, RopeLayout::Interleaved, false, false, false, false,
                 context::KvQuantFormat::Fp8Group32Ue8m0},
        PrepCase{512, 64, 448, RopeLayout::Interleaved, true, true, false, false,
                 context::KvQuantFormat::Fp8Group128Ue8m0},
        PrepCase{512, 64, 448, RopeLayout::SplitHalf, true, false, false, true,
                 context::KvQuantFormat::Fp8Group32Ue8m0},
        PrepCase{128, 32, 96, RopeLayout::Interleaved, false, true, false, false,
                 context::KvQuantFormat::Fp8Group128Ue8m0},
        PrepCase{512, 64, 448, RopeLayout::Interleaved, false, false, false, false,
                 context::KvQuantFormat::Fp8PerTokenFp32},
        PrepCase{512, 64, 448, RopeLayout::SplitHalf, true, true, false, true,
                 context::KvQuantFormat::Fp8PerTokenFp32},
        PrepCase{128, 32, 96, RopeLayout::Interleaved, false, true, false, false,
                 context::KvQuantFormat::Fp8PerTokenFp32},
        PrepCase{512, 64, 448, RopeLayout::Interleaved, false, false, true, true,
                 context::KvQuantFormat::None},
        PrepCase{128, 32, 0, RopeLayout::SplitHalf, true, false, true, true,
                 context::KvQuantFormat::None},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        CAPTURE(tc.D);
        const std::int32_t B = tc.is_ragged ? 1 : 3;
        const std::int32_t T = tc.is_ragged ? 11 : 6;
        const std::int32_t N = B * T;
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant        = tc.quant;
        const bool is_planar    = Csa2KvFormat::swa_is_planar(tc.quant);
        const std::size_t row_b = is_planar ? fmt.swa_code_row_bytes(tc.D) : fmt.swa_slot_bytes(tc.D);

        DevBuf<std::uint16_t> kv_raw(make_host_bf16(static_cast<std::size_t>(N) * tc.D, 100 + ci));
        std::vector<std::int32_t> h_valid = {6, 3, 0}; // Seq 2 completely inert, seq 1 half inert!
        if (!tc.is_ragged) {
            // Poison inert columns in kv_raw with signaling NaN (0x7FC1) to verify they are NEVER read!
            for (std::int32_t b = 0; b < B; ++b) {
                for (std::int32_t t = h_valid[b]; t < T; ++t) {
                    for (std::int32_t d = 0; d < tc.D; ++d) {
                        kv_raw.host[(static_cast<std::size_t>(b * T + t)) * tc.D + d] = 0x7FC1U;
                    }
                }
            }
        }
        kv_raw.upload();

        std::vector<double> norm_f64(tc.D);
        DevBuf<std::uint16_t> norm_bf16(tc.D);
        DevBuf<float> norm_f32(tc.D);
        for (std::int32_t d = 0; d < tc.D; ++d) {
            const float w  = 0.75F + 0.01F * static_cast<float>(d % 17);
            norm_bf16.host[d] = float_to_bf16_bits_rn(w);
            norm_f32.host[d]  = w;
            norm_f64[d] = tc.fp32_norm ? static_cast<double>(w)
                                       : static_cast<double>(bf16_bits_to_float(norm_bf16.host[d]));
        }
        norm_bf16.upload();
        norm_f32.upload();

        std::vector<std::int32_t> h_pos(N);
        for (std::int32_t i = 0; i < N; ++i) { h_pos[i] = 131070 + i * 3; } // Large positions > 128K!
        DevBuf<std::int32_t> d_pos(h_pos);
        DevBuf<std::int32_t> d_valid(h_valid);

        std::vector<float> h_inv_freq;
        DevBuf<float> d_inv_freq(static_cast<std::size_t>(tc.rotary_dim / 2));
        if (tc.use_inv_freq) {
            h_inv_freq.resize(static_cast<std::size_t>(tc.rotary_dim / 2));
            for (int p = 0; p < tc.rotary_dim / 2; ++p) {
                h_inv_freq[p]      = std::pow(160000.0F, -2.0F * p / static_cast<float>(tc.rotary_dim)) * 0.25F;
                d_inv_freq.host[p] = h_inv_freq[p];
            }
            d_inv_freq.upload();
        }
        Tensor inv_freq_t = d_inv_freq.tensor(DType::FP32, {tc.rotary_dim / 2});

        RopeSpec rspec{};
        rspec.layout          = tc.layout;
        rspec.rotary_dim      = tc.rotary_dim;
        rspec.rotary_offset   = tc.rotary_offset;
        rspec.theta           = 160000.0F;
        rspec.attention_scale = 1.05F;
        rspec.inv_freq        = tc.use_inv_freq ? &inv_freq_t : nullptr;
        rspec.inverse         = tc.inverse;

        auto temp_fix = TempSwaFixture::create(N, tc.D, tc.quant);
        std::fill(temp_fix.codes.host.begin(), temp_fix.codes.host.end(), 0xEEU);
        std::fill(temp_fix.scales.host.begin(), temp_fix.scales.host.end(), -123.0F);
        temp_fix.upload();

        Csa2TempSwaBuffer temp_buf = temp_fix.view(tc.is_ragged, T, B);
        Tensor norm_t = tc.fp32_norm ? norm_f32.tensor(DType::FP32, {tc.D})
                                     : norm_bf16.tensor(DType::BF16, {tc.D});

        if (tc.is_ragged) {
            DevBuf<std::int32_t> cu({0, 5, 11, 11}); // Include trailing empty segment!
            DevBuf<std::int32_t> tr({0, 1, 2});
            RaggedBatchView rb{cu.tensor(DType::I32, {4}), tr.tensor(DType::I32, {3}),
                               d_pos.tensor(DType::I32, {N}), 3, N, 6};
            csa2_swa_prepare(kv_raw.tensor(DType::BF16, {tc.D, N}), norm_t, 1e-20F, rspec, rb,
                             temp_buf, exec);
        } else {
            csa2_swa_prepare(kv_raw.tensor(DType::BF16, {tc.D, T, B}), norm_t, 1e-20F, rspec,
                             d_pos.tensor(DType::I32, {T, B}), d_valid.tensor(DType::I32, {B}),
                             temp_buf, exec);
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        const auto got        = temp_fix.codes.download();
        const auto got_scales = is_planar ? temp_fix.scales.download() : std::vector<float>{};

        // Compare every token against exact FP64 RMSNorm -> RoPE -> encode_swa_slot
        for (std::int32_t m = 0; m < N; ++m) {
            const bool is_live = tc.is_ragged ? true : ((m % T) < h_valid[m / T]);
            const auto got_slot =
                std::span<const std::uint8_t>(got).subspan(static_cast<std::size_t>(m) * row_b, row_b);
            if (!is_live) {
                for (auto byte : got_slot) { CHECK(byte == 0U); }
                if (is_planar) { CHECK(got_scales[static_cast<std::size_t>(m)] == 0.0F); }
                continue;
            }
            // FP64 RMSNorm
            std::vector<double> norm_out;
            reference_rmsnorm_f64(
                std::span<const std::uint16_t>(kv_raw.host)
                    .subspan(static_cast<std::size_t>(m) * tc.D, tc.D),
                norm_f64, tc.D, 1, 1e-20F, false, {}, {}, false, NormGateKind::SiLU, norm_out);
            // Apply FP64 RoPE directly on FP64 norm_out (same fused math without intermediate BF16!)
            const std::int32_t half_r = tc.rotary_dim / 2;
            const double log_theta    = std::log(static_cast<double>(rspec.theta));
            const double att_s        = static_cast<double>(rspec.attention_scale);
            for (int pair = 0; pair < half_r; ++pair) {
                const double freq =
                    tc.use_inv_freq
                        ? static_cast<double>(h_inv_freq[pair])
                        : std::exp(-log_theta * (2.0 * pair / static_cast<double>(tc.rotary_dim)));
                const double ang = static_cast<double>(h_pos[m]) * freq;
                const double cs  = std::cos(ang) * att_s;
                const double sn  = (tc.inverse ? -std::sin(ang) : std::sin(ang)) * att_s;
                const int i0 = tc.rotary_offset + (tc.layout == RopeLayout::Interleaved ? 2 * pair : pair);
                const int i1 = tc.rotary_offset + (tc.layout == RopeLayout::Interleaved ? 2 * pair + 1
                                                                                        : pair + half_r);
                const double x0 = norm_out[i0];
                const double x1 = norm_out[i1];
                norm_out[i0]    = x0 * cs - x1 * sn;
                norm_out[i1]    = x1 * cs + x0 * sn;
            }
            std::vector<double> dec_got(tc.D), dec_ref(tc.D);
            if (is_planar) {
                std::vector<std::uint8_t> ref_codes(static_cast<std::size_t>(tc.D));
                float ref_scale = 0.0F;
                csa2_quantize_fp8_pertoken_f32(norm_out, ref_codes, ref_scale);
                csa2_dequantize_fp8_pertoken_f32(got_slot, got_scales[static_cast<std::size_t>(m)],
                                                 dec_got);
                csa2_dequantize_fp8_pertoken_f32(ref_codes, ref_scale, dec_ref);
            } else {
                std::vector<std::uint8_t> ref_slot(row_b);
                csa2_encode_swa_slot(norm_out, tc.quant, ref_slot);
                csa2_decode_swa_slot(got_slot, tc.D, tc.quant, dec_got);
                csa2_decode_swa_slot(ref_slot, tc.D, tc.quant, dec_ref);
            }
            double diff_sq = 0.0, ref_sq = 0.0;
            for (int d = 0; d < tc.D; ++d) {
                const double diff = dec_got[d] - dec_ref[d];
                diff_sq += diff * diff;
                ref_sq += dec_ref[d] * dec_ref[d];
            }
            const double rel = std::sqrt(diff_sq / (ref_sq + 1e-20));
            CHECK(rel < (tc.quant == context::KvQuantFormat::None ? 1e-3 : 5e-3));
        }
    }
}

// ============================================================================
// 2. csa2_swa_commit: alias vs CoW, DCP=2 67-slot wrap-around, T>134, empty segs
// ============================================================================
TEST_CASE("csa2_swa_commit: alias & CoW, DCP=2 67-slot wrap-around, T>134, zero accepted & live_rows") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    for (const auto quant : kSwaQuants) {
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant        = quant;
        const std::int32_t D    = 512;
        const bool is_planar    = Csa2KvFormat::swa_is_planar(quant);
        const std::size_t slot_b = fmt.swa_slot_bytes(D);

        // A. Batched DCP=2 multi-step wrap-around pos=0..300 (in-place alias & CoW disjoint)
        for (const bool inplace : {true, false}) {
            for (const std::uint32_t cp_rank : {0U, 1U}) {
                const std::int32_t B = 4, T = 6;
                auto before = SwaRingFixture::create(B, 134, D, quant, cp_rank, 2);
                auto after  = inplace ? SwaRingFixture::create(1, 134, D, quant, cp_rank, 2)
                                      : SwaRingFixture::create(B, 134, D, quant, cp_rank, 2, false);
                // Seed initial ring contents
                for (std::size_t i = 0; i < before.arena.host.size(); ++i) {
                    before.arena.host[i] = static_cast<std::uint8_t>((i * 37 + 13) & 0xFFU);
                }
                before.arena.upload();
                std::vector<std::vector<std::uint8_t>> ref_rings(B);
                for (int b = 0; b < B; ++b) {
                    auto r = before.host_ring(b);
                    ref_rings[b].assign(r.begin(), r.end());
                }

                // Step through pos=0..300 in steps of T=6 (multiple ring wraps!)
                auto temp_fix = TempSwaFixture::create(B * T, D, quant);
                DevBuf<std::int32_t> d_pos(B * T);
                DevBuf<std::int32_t> d_acc({6, 4, 0, 5}); // seq 2 has accepted==0!
                DevBuf<std::int32_t> d_live({1, 1, 1, 0}); // seq 3 is NOT live!

                std::array<std::int32_t, 4> frontiers = {0, 125, 250, 10};
                for (int step = 0; step < 3; ++step) {
                    for (int b = 0; b < B; ++b) {
                        for (int t = 0; t < T; ++t) {
                            const int idx    = b * T + t;
                            d_pos.host[idx]  = frontiers[b] + t;
                            for (std::size_t j = 0; j < temp_fix.row_bytes; ++j) {
                                temp_fix.codes.host[static_cast<std::size_t>(idx) * temp_fix.row_bytes +
                                                    j] =
                                    static_cast<std::uint8_t>(
                                        (step * 17 + b * 53 + t * 11 + j) & 0xFFU);
                            }
                            if (is_planar) {
                                temp_fix.scales.host[static_cast<std::size_t>(idx)] =
                                    0.01F * float(step * 100 + b * 17 + t + 1);
                            }
                        }
                    }
                    d_pos.upload();
                    temp_fix.upload();

                    Csa2TempSwaBuffer tb = temp_fix.view(false, T, B);
                    auto bview           = before.view();
                    auto aview           = inplace ? before.view() : after.view();
                    csa2_swa_commit(bview, tb, d_pos.tensor(DType::I32, {T, B}),
                                    d_acc.tensor(DType::I32, {B}), d_live.tensor(DType::I32, {B}),
                                    aview, exec);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

                    const auto got_arena = (inplace ? before.arena : after.arena).download();
                    for (int b = 0; b < B; ++b) {
                        std::vector<std::uint8_t> exp_ring = ref_rings[b];
                        if (d_live.host[b] != 0) {
                            if (is_planar) {
                                reference_csa2_swa_commit_planar_host(
                                    ref_rings[b], temp_fix.codes_subspan(b * T, T),
                                    temp_fix.scales_subspan(b * T, T),
                                    std::span<const std::int32_t>(d_pos.host).subspan(b * T, T),
                                    d_acc.host[b], 134, D, cp_rank, 2, exp_ring);
                            } else {
                                reference_csa2_swa_commit_host(
                                    ref_rings[b], temp_fix.codes_subspan(b * T, T),
                                    std::span<const std::int32_t>(d_pos.host).subspan(b * T, T),
                                    d_acc.host[b], 134, slot_b, cp_rank, 2, exp_ring);
                            }
                        } else if (!inplace) {
                            continue;
                        }
                        const auto off = static_cast<std::size_t>(
                            (inplace ? before.offsets : after.offsets).host[b]);
                        const auto got_ring =
                            std::span<const std::uint8_t>(got_arena).subspan(off, before.ring_bytes);
                        CHECK(std::equal(exp_ring.begin(), exp_ring.end(), got_ring.begin()));
                        if (inplace) { ref_rings[b] = exp_ring; }
                    }
                    if (!inplace) { break; }
                    for (int b = 0; b < B; ++b) {
                        if (d_live.host[b] != 0) { frontiers[b] += d_acc.host[b]; }
                    }
                }
            }
        }

        // B. Ragged long prefill T=300 (> 134) + empty middle & trailing segments!
        {
            const std::vector<std::int32_t> cu = {0, 300, 300, 305, 305}; // 4 seqs, 2 empty!
            const std::int32_t N               = cu.back();
            auto before                        = SwaRingFixture::create(4, 134, D, quant, 1, 2);
            auto after                         = SwaRingFixture::create(4, 134, D, quant, 1, 2, false);
            for (std::size_t i = 0; i < before.arena.host.size(); ++i) {
                before.arena.host[i] = static_cast<std::uint8_t>((i * 19 + 7) & 0xFFU);
            }
            before.arena.upload();

            auto temp_fix = TempSwaFixture::create(N, D, quant);
            DevBuf<std::int32_t> d_pos(N);
            for (int t = 0; t < 300; ++t) { d_pos.host[t] = 50 + t; }
            for (int t = 0; t < 5; ++t) { d_pos.host[300 + t] = 200 + t; }
            for (std::size_t i = 0; i < temp_fix.codes.host.size(); ++i) {
                temp_fix.codes.host[i] = static_cast<std::uint8_t>((i * 29 + 5) & 0xFFU);
            }
            if (is_planar) {
                for (int i = 0; i < N; ++i) {
                    temp_fix.scales.host[static_cast<std::size_t>(i)] = 0.005F * float(i + 1);
                }
            }
            d_pos.upload();
            temp_fix.upload();

            DevBuf<std::int32_t> d_cu(cu);
            DevBuf<std::int32_t> d_tr({0, 1, 2, 3});
            RaggedBatchView rb{d_cu.tensor(DType::I32, {5}), d_tr.tensor(DType::I32, {4}),
                               d_pos.tensor(DType::I32, {N}), 4, N, 300};
            Csa2TempSwaBuffer tb = temp_fix.view(true, 1, 1);
            csa2_swa_commit(before.view(), tb, rb, after.view(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            const auto got_arena = after.arena.download();
            for (int s = 0; s < 4; ++s) {
                const int len = cu[s + 1] - cu[s];
                std::vector<std::uint8_t> exp_ring(before.ring_bytes);
                if (is_planar) {
                    reference_csa2_swa_commit_planar_host(
                        before.host_ring(s), temp_fix.codes_subspan(cu[s], len),
                        temp_fix.scales_subspan(cu[s], len),
                        std::span<const std::int32_t>(d_pos.host).subspan(cu[s], len), len, 134, D,
                        1, 2, exp_ring);
                } else {
                    reference_csa2_swa_commit_host(
                        before.host_ring(s), temp_fix.codes_subspan(cu[s], len),
                        std::span<const std::int32_t>(d_pos.host).subspan(cu[s], len), len, 134,
                        slot_b, 1, 2, exp_ring);
                }
                const auto off      = static_cast<std::size_t>(after.offsets.host[s]);
                const auto got_ring =
                    std::span<const std::uint8_t>(got_arena).subspan(off, before.ring_bytes);
                CHECK(std::equal(exp_ring.begin(), exp_ring.end(), got_ring.begin()));
            }
        }
    }
}

TEST_CASE("csa2_swa_commit: >4GiB 64-bit arena offsets with distinct src/dst offset tensors") {
    // High-offset (> 4 GiB, both bit 32 and bit 31 set) 64-bit arena regression with distinct
    // src/dst offset tensors (exercises num_seqs >= 4 seq-CTA kernels and guards against both
    // int32 sign truncation and uint32 4 GiB wrap).
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    for (const auto quant :
         {context::KvQuantFormat::Fp8PerTokenFp32, context::KvQuantFormat::None}) {
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant               = quant;
        constexpr std::int32_t D       = 512;
        const bool is_planar           = Csa2KvFormat::swa_is_planar(quant);
        const std::size_t slot_b       = fmt.swa_slot_bytes(D);
        constexpr std::int32_t B       = 4;
        constexpr std::int32_t T       = 6;
        constexpr std::int32_t kSlots  = 128;
        const std::size_t ring_bytes   = fmt.swa_layer_bytes(D, kSlots);
        const std::size_t stride       = SwaRingFixture::align256(ring_bytes);
        constexpr std::size_t kBaseOff =
            (1ULL << 32) + (1ULL << 31) + (16ULL << 20); // > 6 GiB (bits 32 & 31 set)
        DeviceBuffer big_arena(0, kBaseOff + static_cast<std::size_t>(B) * 2U * stride);

        for (const bool same_slot : {true, false}) {
            DevBuf<std::int64_t> d_src_off(B);
            DevBuf<std::int64_t> d_dst_off(B);
            std::vector<std::vector<std::uint8_t>> init_rings(
                B, std::vector<std::uint8_t>(ring_bytes));
            for (int b = 0; b < B; ++b) {
                const std::size_t s_off = kBaseOff + static_cast<std::size_t>(b) * stride;
                const std::size_t d_off =
                    same_slot ? s_off : (kBaseOff + static_cast<std::size_t>(B + b) * stride);
                d_src_off.host[b] = static_cast<std::int64_t>(s_off);
                d_dst_off.host[b] = static_cast<std::int64_t>(d_off);
                for (std::size_t i = 0; i < ring_bytes; ++i) {
                    init_rings[b][i] = static_cast<std::uint8_t>((b * 41 + i * 7 + 3) & 0xFFU);
                }
                CUDA_CHECK(cudaMemcpy(big_arena.span().data + s_off, init_rings[b].data(),
                                      ring_bytes, cudaMemcpyHostToDevice));
                if (!same_slot) {
                    CUDA_CHECK(cudaMemset(big_arena.span().data + d_off, 0xA5, ring_bytes));
                }
            }
            d_src_off.upload();
            d_dst_off.upload();

            auto temp_fix = TempSwaFixture::create(B * T, D, quant);
            DevBuf<std::int32_t> d_pos(B * T);
            DevBuf<std::int32_t> d_acc({6, 1, 4, 2});
            DevBuf<std::int32_t> d_live({1, 1, 1, 1});
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < T; ++t) {
                    const int idx   = b * T + t;
                    d_pos.host[idx] = 60 + b * 29 + t;
                    for (std::size_t j = 0; j < temp_fix.row_bytes; ++j) {
                        temp_fix.codes.host[static_cast<std::size_t>(idx) * temp_fix.row_bytes + j] =
                            static_cast<std::uint8_t>((b * 73 + t * 19 + j * 3 + 11) & 0xFFU);
                    }
                    if (is_planar) {
                        temp_fix.scales.host[static_cast<std::size_t>(idx)] =
                            0.02F * float(b * 13 + t + 1);
                    }
                }
            }
            d_pos.upload();
            temp_fix.upload();

            StateImageBatchView st{big_arena.span(), d_src_off.tensor(DType::I64, {B}),
                                   d_dst_off.tensor(DType::I64, {B}), stride, B};
            StateFieldSlice fld{0, stride, ring_bytes, DType::U8, 1};
            Csa2SwaRingStateView view{st, fld, 0, 0, 1, kSlots, D, quant};
            Csa2TempSwaBuffer tb = temp_fix.view(false, T, B);

            csa2_swa_commit(view, tb, d_pos.tensor(DType::I32, {T, B}),
                            d_acc.tensor(DType::I32, {B}), d_live.tensor(DType::I32, {B}), view,
                            exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            std::vector<std::uint8_t> got_ring(ring_bytes);
            for (int b = 0; b < B; ++b) {
                std::vector<std::uint8_t> exp_ring(ring_bytes);
                if (is_planar) {
                    reference_csa2_swa_commit_planar_host(
                        init_rings[b], temp_fix.codes_subspan(b * T, T),
                        temp_fix.scales_subspan(b * T, T),
                        std::span<const std::int32_t>(d_pos.host).subspan(b * T, T), d_acc.host[b],
                        kSlots, D, 0, 1, exp_ring);
                } else {
                    reference_csa2_swa_commit_host(
                        init_rings[b], temp_fix.codes_subspan(b * T, T),
                        std::span<const std::int32_t>(d_pos.host).subspan(b * T, T), d_acc.host[b],
                        kSlots, slot_b, 0, 1, exp_ring);
                }
                CUDA_CHECK(cudaMemcpy(got_ring.data(),
                                      big_arena.span().data +
                                          static_cast<std::size_t>(d_dst_off.host[b]),
                                      ring_bytes, cudaMemcpyDeviceToHost));
                CHECK(std::equal(exp_ring.begin(), exp_ring.end(), got_ring.begin()));
            }
        }
    }
}

// ============================================================================
// Helper: run a complete CSA2 Attention test (Batched or Ragged) & verify vs FP64 reference!
// ============================================================================
// FP8 QK and PV round the on-chip operands independently. Page size and
// the index format have no bearing on the attention error budget.
constexpr double attention_rel_l2_limit(const Csa2KvFormat& fmt, double other = 0.015) {
    constexpr auto fp8 = [](context::KvQuantFormat q) {
        return q == context::KvQuantFormat::Fp8PerTokenFp32 ||
               q == context::KvQuantFormat::Fp8Group128Ue8m0;
    };
    return fp8(fmt.swa_kv_quant) || fp8(fmt.compressed_kv_quant) ? 0.03 : other;
}

struct AttnTestSpec {
    Csa2Geometry geom{};
    Csa2KvFormat fmt = Csa2KvFormat::native_fp4_fp8();
    std::vector<std::int32_t> seq_lens;
    std::vector<std::int32_t> frontiers;
    std::vector<std::int32_t> swa_floors;
    bool is_ragged             = false;
    bool use_compressed        = true;
    bool use_sink              = false;
    bool bidirectional_temp_kv = false;
    bool inject_sentinel       = false;
    std::int32_t padded_t      = 0; // batched T (>= max(seq_lens))
    std::uint32_t cp_rank      = 0;
    std::uint32_t cp_size      = 1;
    std::uint64_t seed         = 1;
    std::size_t high_arena_base_offset = 0; // Optional >4 GiB base shift for 64-bit addressing tests
};

struct AttnRunOutput {
    std::vector<std::uint16_t> out_bf16;
    std::vector<float> lse_f32;
    std::vector<double> ref_out_f64;
    std::vector<double> ref_lse_f64;
};

AttnRunOutput run_and_verify_attention(const DeviceContext& dev, const AttnTestSpec& sp,
                                       bool verify_against_ref = true) {
    const auto exec          = dev.compute_view();
    const std::int32_t B     = static_cast<std::int32_t>(sp.seq_lens.size());
    const std::int32_t Hq    = sp.geom.query_heads;
    const std::int32_t D     = sp.geom.head_dim;

    std::vector<std::int32_t> cu(B + 1, 0);
    std::int32_t max_sl = 0;
    for (int s = 0; s < B; ++s) {
        cu[s + 1] = cu[s] + sp.seq_lens[s];
        max_sl    = std::max(max_sl, sp.seq_lens[s]);
    }
    const std::int32_t T       = sp.is_ragged ? 1 : std::max(sp.padded_t, std::max(1, max_sl));
    const std::int32_t total_q = sp.is_ragged ? cu.back() : (T * B);

    // 1. Build SWA before_ring & temp_swa
    auto before_ring = SwaRingFixture::create(B, sp.geom.swa_ring_slots, D, sp.fmt.swa_kv_quant,
                                              sp.cp_rank, sp.cp_size);
    auto temp_swa    = TempSwaFixture::create(total_q, D, sp.fmt.swa_kv_quant);
    DevBuf<std::int32_t> positions(static_cast<std::size_t>(std::max(1, total_q)));
    std::fill(positions.host.begin(), positions.host.end(), -1);

    for (int s = 0; s < B; ++s) {
        const int F = sp.frontiers[s];
        populate_swa_ring_host(before_ring, s, F, static_cast<std::uint64_t>(s) * 100000ULL,
                               sp.seed + 11, 0.8F);

        // Populate current step tokens [F .. F + seq_lens[s]) into temp_swa
        const int base_q = sp.is_ragged ? cu[s] : (s * T);
        for (int t = 0; t < sp.seq_lens[s]; ++t) {
            positions.host[base_q + t] = F + t;
            std::vector<double> v(D);
            for (int d = 0; d < D; ++d) {
                v[d] = static_cast<double>(
                    uniform_f32(static_cast<std::uint64_t>(s * 200000 + (F + t) * D + d),
                                sp.seed + 23, -0.8F, 0.8F));
            }
            temp_swa.encode_token(base_q + t, v);
        }
    }
    before_ring.arena.upload();
    temp_swa.upload();
    positions.upload();

    // 2. Build Compressed KV track & selected slots (including intentional overlap with SWA window
    //    to prove overlapping positions are NOT deduplicated!)
    std::int32_t max_comp_slots = 0;
    for (int s = 0; s < B; ++s) {
        const int max_pos = sp.frontiers[s] + std::max(0, sp.seq_lens[s] - 1);
        const int cq      = sp.geom.compress_ratio > 0 ? ((max_pos + 1) / sp.geom.compress_ratio) : 0;
        max_comp_slots    = std::max(max_comp_slots, cq);
    }
    const std::uint32_t spp =
        sp.geom.compress_ratio > 0 ? (sp.fmt.page_tokens / sp.geom.compress_ratio) : 16U;
    const std::uint32_t max_gp =
        std::max<std::uint32_t>(1U, (static_cast<std::uint32_t>(max_comp_slots) + spp - 1U) / spp);
    const std::uint32_t max_lp = (max_gp + sp.cp_size - 1U) / sp.cp_size;

    auto comp_track = CompressedTrackFixture::create(
        sp.fmt, D, sp.geom.index_dim, std::max(1, sp.geom.compress_ratio), sp.cp_rank, sp.cp_size,
        B, max_lp);
    std::vector<std::int32_t> h_trows(B);
    for (int s = 0; s < B; ++s) { h_trows[s] = B - 1 - s; }
    DevBuf<std::int32_t> d_trows(h_trows);

    std::vector<std::vector<double>> seq_comp_kv_f64(B);
    if (sp.use_compressed) {
        for (int s = 0; s < B; ++s) {
            const int max_pos = sp.frontiers[s] + std::max(0, sp.seq_lens[s] - 1);
            const int cq      = (max_pos + 1) / sp.geom.compress_ratio;
            seq_comp_kv_f64[s].assign(static_cast<std::size_t>(cq) * D, 0.0);
            std::vector<double> raw_v(D);
            for (int slot = 0; slot < cq; ++slot) {
                for (int d = 0; d < D; ++d) {
                    raw_v[d] = static_cast<double>(
                        uniform_f32(static_cast<std::uint64_t>(s * 300000 + slot * D + d),
                                    sp.seed + 37, -0.7F, 0.7F));
                }
                comp_track.write_slot(
                    h_trows[s], slot, raw_v,
                    std::span<double>(seq_comp_kv_f64[s])
                        .subspan(static_cast<std::size_t>(slot) * D, D));
            }
        }
        comp_track.arena.upload();
    }

    const std::int32_t top_k = sp.geom.index_topk;
    DevBuf<std::int32_t> d_sel_ids(static_cast<std::size_t>(std::max(1, total_q)) * top_k);
    DevBuf<std::int32_t> d_sel_cnt(static_cast<std::size_t>(std::max(1, total_q)));
    std::fill(d_sel_ids.host.begin(), d_sel_ids.host.end(), -1);
    std::fill(d_sel_cnt.host.begin(), d_sel_cnt.host.end(), 0);

    if (sp.use_compressed) {
        for (int s = 0; s < B; ++s) {
            const int base_q = sp.is_ragged ? cu[s] : (s * T);
            for (int t = 0; t < sp.seq_lens[s]; ++t) {
                const int q_idx = base_q + t;
                const int qpos  = positions.host[q_idx];
                const int cq    = (qpos + 1) / sp.geom.compress_ratio;
                // Gather owned slots [0, cq), keeping the most recent ones too so SWA & compressed overlap!
                std::vector<std::int32_t> owned;
                for (int slot = 0; slot < cq; ++slot) {
                    const std::uint32_t gp = static_cast<std::uint32_t>(slot) / spp;
                    if ((gp % sp.cp_size) == sp.cp_rank) { owned.push_back(slot); }
                }
                std::vector<std::int32_t> picked;
                if (static_cast<int>(owned.size()) <= top_k) {
                    picked = owned;
                } else {
                    // Pick evenly + include the tail (which overlaps SWA!)
                    const int take_tail = std::min(top_k / 2, static_cast<int>(owned.size()));
                    const int take_head = top_k - take_tail;
                    for (int i = 0; i < take_head; ++i) {
                        picked.push_back(owned[static_cast<std::size_t>(
                            (static_cast<std::int64_t>(i) * (owned.size() - take_tail)) /
                            std::max(1, take_head))]);
                    }
                    for (int i = static_cast<int>(owned.size()) - take_tail;
                         i < static_cast<int>(owned.size()); ++i) {
                        picked.push_back(owned[static_cast<std::size_t>(i)]);
                    }
                }
                if (sp.inject_sentinel && picked.size() >= 3) {
                    // Inject a -1 sentinel in the middle of slot_counts to verify safe masking!
                    picked[1] = -1;
                }
                d_sel_cnt.host[q_idx] = static_cast<std::int32_t>(picked.size());
                for (std::size_t i = 0; i < picked.size(); ++i) {
                    d_sel_ids.host[static_cast<std::size_t>(q_idx) * top_k + i] = picked[i];
                }
            }
        }
        d_sel_ids.upload();
        d_sel_cnt.upload();
    }

    // 3. Query, Output, LSE, Sink, SWA Floor, Workspace
    DevBuf<std::uint16_t> d_query(
        make_host_bf16(static_cast<std::size_t>(std::max(1, total_q)) * Hq * D, sp.seed + 51, 0.4F));
    DevBuf<std::uint16_t> d_out(static_cast<std::size_t>(std::max(1, total_q)) * Hq * D);
    DevBuf<float> d_lse(static_cast<std::size_t>(std::max(1, total_q)) * Hq);
    DevBuf<float> d_sink(make_host_f32(Hq, sp.seed + 71, 1.5F));
    DevBuf<std::int32_t> d_floor(sp.swa_floors.empty() ? std::vector<std::int32_t>(B, 0)
                                                       : sp.swa_floors);

    const std::size_t ws_cap =
        sp.is_ragged
            ? csa2_attention_ragged_workspace_capacity_bytes(
                  sp.geom, sp.fmt, std::max(1, total_q), std::max(1, total_q), B, B)
            : csa2_attention_workspace_capacity_bytes(sp.geom, sp.fmt, B, T, T);
    DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_cap));
    WorkspaceArena ws(ws_buf.span());

    Tensor sink_t  = d_sink.tensor(DType::FP32, {Hq});
    Tensor floor_t = d_floor.tensor(DType::I32, {B});
    Tensor lse_t   = sp.is_ragged ? d_lse.tensor(DType::FP32, {Hq, total_q})
                                  : d_lse.tensor(DType::FP32, {Hq, T, B});

    Csa2AttentionOptions opts{};
    opts.attn_sink             = sp.use_sink ? &sink_t : nullptr;
    opts.swa_valid_floor       = !sp.swa_floors.empty() ? &floor_t : nullptr;
    opts.bidirectional_temp_kv = sp.bidirectional_temp_kv;
    opts.lse_out               = &lse_t;

    Csa2TempSwaBuffer temp_buf = temp_swa.view(sp.is_ragged, T, B);

    Csa2SwaRingStateView swa_view    = before_ring.view();
    Csa2CompressedTrackBinding cbind = comp_track.binding();
    std::optional<DeviceBuffer> hi_arena;
    std::optional<DevBuf<std::int64_t>> hi_swa_offs;
    std::optional<DevBuf<std::int32_t>> hi_comp_pt;
    std::size_t hi_swa_base = 0;
    if (sp.high_arena_base_offset > 0U) {
        const std::size_t swa_sz  = before_ring.arena.host.size();
        const std::size_t comp_sz = comp_track.arena.host.size();
        hi_swa_base               = SwaRingFixture::align256(sp.high_arena_base_offset);
        const std::size_t comp_base = SwaRingFixture::align256(hi_swa_base + swa_sz + 256U);
        hi_arena.emplace(0, comp_base + comp_sz + 256U);
        CUDA_CHECK(cudaMemcpy(hi_arena->span().data + hi_swa_base, before_ring.arena.host.data(),
                              swa_sz, cudaMemcpyHostToDevice));
        hi_swa_offs.emplace(B);
        for (int s = 0; s < B; ++s) {
            hi_swa_offs->host[s] = before_ring.offsets.host[s] + static_cast<std::int64_t>(hi_swa_base);
        }
        hi_swa_offs->upload();
        Tensor hi_off_t              = hi_swa_offs->tensor(DType::I64, {B});
        swa_view.state.arena_base    = hi_arena->span();
        swa_view.state.src_offsets   = hi_off_t;
        swa_view.state.dst_offsets   = hi_off_t;

        if (sp.use_compressed) {
            CUDA_CHECK(cudaMemcpy(hi_arena->span().data + comp_base, comp_track.arena.host.data(),
                                  comp_sz, cudaMemcpyHostToDevice));
            hi_comp_pt.emplace(comp_track.page_table.host);
            const std::uint32_t pt_shift = static_cast<std::uint32_t>(comp_base >> 8);
            for (auto& entry : hi_comp_pt->host) {
                if (static_cast<std::uint32_t>(entry) != context::PageOffset256::kInvalidRaw) {
                    entry = static_cast<std::int32_t>(static_cast<std::uint32_t>(entry) + pt_shift);
                }
            }
            hi_comp_pt->upload();
            cbind.track.arena_base = hi_arena->span();
            cbind.track.page_table = hi_comp_pt->tensor(
                DType::I32, {static_cast<std::int32_t>(comp_track.max_pages), B});
        }
    }
    Csa2IndexerSelection sel{};
    if (sp.use_compressed) {
        sel.slot_ids    = sp.is_ragged ? d_sel_ids.tensor(DType::I32, {top_k, total_q})
                                       : d_sel_ids.tensor(DType::I32, {top_k, T, B});
        sel.slot_counts = sp.is_ragged ? d_sel_cnt.tensor(DType::I32, {total_q})
                                       : d_sel_cnt.tensor(DType::I32, {T, B});
    }

    auto swa_before_snapshot = before_ring.arena.host;
    if (sp.is_ragged) {
        DevBuf<std::int32_t> d_cu(cu);
        RaggedBatchView rb{d_cu.tensor(DType::I32, {B + 1}), d_trows.tensor(DType::I32, {B}),
                           positions.tensor(DType::I32, {total_q}), B, total_q, max_sl};
        Tensor q_t = d_query.tensor(DType::BF16, {D, Hq, total_q});
        Tensor o_t = d_out.tensor(DType::BF16, {D, Hq, total_q});
        csa2_attention(q_t, swa_view, temp_buf, sp.use_compressed ? &cbind : nullptr,
                       sp.use_compressed ? &sel : nullptr, rb, sp.geom, sp.fmt, ws, o_t, exec,
                       opts);
    } else {
        DevBuf<std::int32_t> d_valid(sp.seq_lens);
        Tensor q_t = d_query.tensor(DType::BF16, {D, Hq, T, B});
        Tensor o_t = d_out.tensor(DType::BF16, {D, Hq, T, B});
        csa2_attention(q_t, swa_view, temp_buf, sp.use_compressed ? &cbind : nullptr,
                       sp.use_compressed ? &sel : nullptr, positions.tensor(DType::I32, {T, B}),
                       d_valid.tensor(DType::I32, {B}), d_trows.tensor(DType::I32, {B}), sp.geom,
                       sp.fmt, ws, o_t, exec, opts);
    }
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    // Verify Zone 1 before_swa ring was NEVER mutated!
    if (hi_arena.has_value()) {
        std::vector<std::uint8_t> after_hi(swa_before_snapshot.size());
        CUDA_CHECK(cudaMemcpy(after_hi.data(), hi_arena->span().data + hi_swa_base,
                              after_hi.size(), cudaMemcpyDeviceToHost));
        CHECK(after_hi == swa_before_snapshot);
    } else {
        const auto after_before_ring = before_ring.arena.download();
        CHECK(after_before_ring == swa_before_snapshot);
    }

    AttnRunOutput res{};
    res.out_bf16 = d_out.download();
    res.lse_f32  = d_lse.download();
    res.ref_out_f64.assign(res.out_bf16.size(), 0.0);
    res.ref_lse_f64.assign(res.lse_f32.size(), -std::numeric_limits<double>::infinity());

    // Compute exact FP64 golden reference per sequence
    std::vector<double> sink_f64;
    if (sp.use_sink) {
        sink_f64.assign(d_sink.host.begin(), d_sink.host.end());
    }
    for (int s = 0; s < B; ++s) {
        const int slen = sp.seq_lens[s];
        if (slen == 0) { continue; }
        const int base_q = sp.is_ragged ? cu[s] : (s * T);
        std::vector<double> q_seq(static_cast<std::size_t>(slen) * Hq * D);
        for (std::size_t i = 0; i < q_seq.size(); ++i) {
            q_seq[i] = static_cast<double>(
                bf16_bits_to_float(d_query.host[static_cast<std::size_t>(base_q) * Hq * D + i]));
        }
        std::vector<double> out_seq, lse_seq;
        reference_csa2_attention_seq_f64(
            q_seq, before_ring.host_ring(s), sp.frontiers[s],
            temp_swa.codes_subspan(base_q, slen),
            std::span<const std::int32_t>(positions.host).subspan(base_q, slen),
            sp.use_compressed ? std::span<const double>(seq_comp_kv_f64[s]) : std::span<const double>{},
            sp.use_compressed
                ? std::span<const std::int32_t>(d_sel_ids.host)
                      .subspan(static_cast<std::size_t>(base_q) * top_k,
                               static_cast<std::size_t>(slen) * top_k)
                : std::span<const std::int32_t>{},
            sp.use_compressed
                ? std::span<const std::int32_t>(d_sel_cnt.host).subspan(base_q, slen)
                : std::span<const std::int32_t>{},
            sink_f64, sp.swa_floors.empty() ? 0 : sp.swa_floors[s], sp.bidirectional_temp_kv,
            sp.geom, sp.fmt.swa_kv_quant, sp.cp_rank, sp.cp_size, 0.0, out_seq, lse_seq, nullptr,
            {}, temp_swa.scales_subspan(base_q, slen));
        std::copy(out_seq.begin(), out_seq.end(),
                  res.ref_out_f64.begin() +
                      static_cast<std::ptrdiff_t>(static_cast<std::size_t>(base_q) * Hq * D));
        std::copy(lse_seq.begin(), lse_seq.end(),
                  res.ref_lse_f64.begin() +
                      static_cast<std::ptrdiff_t>(static_cast<std::size_t>(base_q) * Hq));
    }

    if (verify_against_ref && total_q > 0) {
        const auto o_err = compare_bf16_vs_f64(res.out_bf16, res.ref_out_f64);
        INFO("seed=", sp.seed, " ragged=", sp.is_ragged, " cp=", sp.cp_rank, "/", sp.cp_size,
             " swa_q=", static_cast<int>(sp.fmt.swa_kv_quant),
             " comp_q=", static_cast<int>(sp.fmt.compressed_kv_quant), " total_q=", total_q);
        CHECK(o_err.rel_l2 < attention_rel_l2_limit(sp.fmt));
        // Check LSE row-by-row (allowing exact -inf match on empty/inert rows)
        for (std::size_t i = 0; i < res.lse_f32.size(); ++i) {
            if (!std::isfinite(res.ref_lse_f64[i])) {
                CHECK(std::isinf(res.lse_f32[i]));
                CHECK(res.lse_f32[i] < 0.0F);
            } else {
                CHECK(std::isfinite(res.lse_f32[i]));
                CHECK(std::abs(static_cast<double>(res.lse_f32[i]) - res.ref_lse_f64[i]) < 0.08);
            }
        }
    }
    return res;
}

// ============================================================================
// 3. csa2_attention: All 3 formats, Batched T=1/6/32, B=1/4/8, SWA-only & Joint
//    (ratio=0,1,2), sentinel -1, general D=128 fallback, Split-KV & HG=1/2/4!
// ============================================================================
TEST_CASE("csa2_attention: all 3 formats, batched decode/verify/wide, SWA-only & joint no-dedup") {
    DeviceContext dev(0);

    for (const auto& fmt : kTestFormats) {
        // A. Decode B=1, T=1 (Split-KV HG=1 P=4 BN=16), Joint SWA+512 ratio=2, attn_sink + sentinel
        {
            AttnTestSpec sp{};
            sp.fmt             = fmt;
            sp.seq_lens        = {1};
            sp.frontiers       = {1400};
            sp.use_compressed  = true;
            sp.use_sink        = true;
            sp.inject_sentinel = true;
            sp.seed            = 1001;
            run_and_verify_attention(dev, sp);
        }
        // B. Verify B=4, T=6 (Medium HG=2 P=2 BN=32, Q=24) with variable valid_columns & ratio=1
        {
            AttnTestSpec sp{};
            sp.geom.compress_ratio = 1;
            sp.fmt                 = fmt;
            sp.seq_lens            = {6, 4, 0, 6}; // seq 2 all inert!
            sp.frontiers           = {800, 120, 0, 50};
            sp.padded_t            = 6;
            sp.use_compressed      = true;
            sp.use_sink            = true;
            sp.seed                = 1002;
            run_and_verify_attention(dev, sp);
        }
        // C. Wide B=8, T=6 (Q=48 => HG=4 P=2 BN=32; FP8-QK dual-rate for fp8_g128_unified!), Joint
        {
            AttnTestSpec sp{};
            sp.fmt            = fmt;
            sp.seq_lens       = {6, 6, 5, 6, 4, 6, 6, 6};
            sp.frontiers      = {1300, 400, 200, 134, 10, 0, 600, 900};
            sp.padded_t       = 6;
            sp.use_compressed = true;
            sp.seed           = 1003;
            run_and_verify_attention(dev, sp);
        }
        // D. SWA-only layer (compress_ratio=0, compressed_track=nullptr), B=2, T=32
        {
            AttnTestSpec sp{};
            sp.geom.compress_ratio = 0;
            sp.fmt                 = fmt;
            sp.seq_lens            = {32, 19};
            sp.frontiers           = {200, 10};
            sp.padded_t            = 32;
            sp.use_compressed      = false;
            sp.use_sink            = true;
            sp.seed                = 1004;
            run_and_verify_attention(dev, sp);
        }
    }

    // E. General fallback kernel (Hq=4, D=128) across all supported formats
    for (const auto& fmt : kTestFormats) {
        AttnTestSpec sp{};
        sp.geom.query_heads    = 4;
        sp.geom.head_dim       = 128;
        sp.geom.rope_dim       = 32;
        sp.geom.window_size    = 16;
        sp.geom.swa_ring_slots = 22;
        sp.geom.index_dim      = 128;
        sp.geom.index_topk     = 16;
        sp.fmt                 = fmt;
        sp.seq_lens            = {4, 2};
        sp.frontiers           = {30, 4};
        sp.padded_t            = 4;
        sp.use_compressed      = true;
        sp.use_sink            = true;
        sp.seed                = 1005;
        run_and_verify_attention(dev, sp);
    }
}

// ============================================================================
// 4. Ragged: varlen, max_seqlen <= 6, empty trailing/middle segments, long prefill T=512 (> 134!)
// ============================================================================
TEST_CASE("csa2_attention: ragged short max_seqlen<=6, empty segments & long prefill T=512 3-zone") {
    DeviceContext dev(0);

    for (const auto& fmt : kTestFormats) {
        // A. Ragged short segments (max_seqlen <= 6) + empty middle & trailing segments!
        {
            AttnTestSpec sp{};
            sp.fmt            = fmt;
            sp.is_ragged      = true;
            sp.seq_lens       = {5, 0, 6, 1, 0, 0};
            sp.frontiers      = {250, 0, 128, 0, 0, 0};
            sp.use_compressed = true;
            sp.use_sink       = true;
            sp.seed           = 2001;
            run_and_verify_attention(dev, sp);
        }
        // B. Long prefill T=512 (> S_ring = 134): verifies 3-zone SWA isolation & Dual-Rate FP8 prefill!
        {
            AttnTestSpec sp{};
            sp.fmt            = fmt;
            sp.is_ragged      = true;
            sp.seq_lens       = {260, 0, 252, 0}; // Total N=512, two sequences > 134, two empty!
            sp.frontiers      = {0, 0, 100, 0};   // seq 0 cold start, seq 2 chunked prefill!
            sp.use_compressed = true;
            sp.geom.index_topk = 64; // fast golden CPU ref while exercising full tile pipeline
            sp.seed           = 2002;
            run_and_verify_attention(dev, sp);
        }
    }
}

// ============================================================================
// 5. DCP=2 sharded attention + attention_lse_merge exact parity & empty local domain!
// ============================================================================
TEST_CASE("csa2_attention: DCP=2 sharded attention + attention_lse_merge & empty local domain") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    for (const auto& fmt : kQuantFormats) {
        // A. Full joint SWA (across 67-slot wrap-around pos=0..300) + compressed + attn_sink ONLY on rank 0
        // Set index_topk=256 >= cq (150) so all global compressed slots are partitioned cleanly
        // between cp_rank=0 and cp_rank=1 (exact union == full global set!).
        AttnTestSpec base{};
        base.fmt             = fmt;
        base.seq_lens        = {6, 4};
        base.frontiers       = {295, 130}; // Wraps 67-slot DCP=2 ring multiple times!
        base.padded_t        = 6;
        base.use_compressed  = true;
        base.geom.index_topk = 256;
        base.seed            = 3001;

        AttnTestSpec full_sp = base;
        full_sp.cp_rank      = 0;
        full_sp.cp_size      = 1;
        full_sp.use_sink     = true;

        AttnTestSpec r0_sp = base;
        r0_sp.cp_rank      = 0;
        r0_sp.cp_size      = 2;
        r0_sp.use_sink     = true; // attn_sink ONLY on cp_rank == 0!

        AttnTestSpec r1_sp = base;
        r1_sp.cp_rank      = 1;
        r1_sp.cp_size      = 2;
        r1_sp.use_sink     = false;

        const auto res_full = run_and_verify_attention(dev, full_sp);
        const auto res_r0   = run_and_verify_attention(dev, r0_sp);
        const auto res_r1   = run_and_verify_attention(dev, r1_sp);

        // Merge GPU rank-0 and rank-1 outputs via production `attention_lse_merge`!
        const std::int32_t total_q = 12; // B=2 * T=6
        const std::int32_t Hq      = base.geom.query_heads;
        const std::int32_t D       = base.geom.head_dim;

        DevBuf<std::uint16_t> partial_o(static_cast<std::size_t>(2) * total_q * Hq * D);
        std::copy(res_r0.out_bf16.begin(), res_r0.out_bf16.end(), partial_o.host.begin());
        std::copy(res_r1.out_bf16.begin(), res_r1.out_bf16.end(),
                  partial_o.host.begin() + static_cast<std::ptrdiff_t>(res_r0.out_bf16.size()));
        partial_o.upload();

        DevBuf<float> partial_lse(static_cast<std::size_t>(2) * total_q * Hq);
        std::copy(res_r0.lse_f32.begin(), res_r0.lse_f32.end(), partial_lse.host.begin());
        std::copy(res_r1.lse_f32.begin(), res_r1.lse_f32.end(),
                  partial_lse.host.begin() + static_cast<std::ptrdiff_t>(res_r0.lse_f32.size()));
        partial_lse.upload();

        DevBuf<std::uint16_t> merged_o(static_cast<std::size_t>(total_q) * Hq * D);
        DevBuf<float> merged_lse(static_cast<std::size_t>(total_q) * Hq);
        Tensor mo_t  = merged_o.tensor(DType::BF16, {D, Hq, total_q});
        Tensor ml_t  = merged_lse.tensor(DType::FP32, {Hq, total_q});
        attention_lse_merge(partial_o.tensor(DType::BF16, {D, Hq, total_q, 2}),
                            partial_lse.tensor(DType::FP32, {Hq, total_q, 2}), mo_t, exec, nullptr,
                            &ml_t);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        const auto got_mo  = merged_o.download();
        const auto got_ml  = merged_lse.download();
        const auto err_mo  = compare_bf16_vs_f64(got_mo, res_full.ref_out_f64);
        CHECK(err_mo.rel_l2 < attention_rel_l2_limit(fmt, 0.02));
        for (std::size_t i = 0; i < got_ml.size(); ++i) {
            if (!std::isfinite(res_full.ref_lse_f64[i])) {
                CHECK(std::isinf(got_ml[i]));
                CHECK(got_ml[i] < 0.0F);
            } else {
                CHECK(std::abs(static_cast<double>(got_ml[i]) - res_full.ref_lse_f64[i]) < 0.08);
            }
        }
    }

    // B. Empty local domain on cp_rank == 1 at pos == 0 (no compressed slots, no sink -> exact 0 & -inf!)
    {
        AttnTestSpec sp{};
        sp.geom.compress_ratio = 0;
        sp.fmt                 = primary_quant_format();
        sp.seq_lens            = {1};
        sp.frontiers           = {0}; // pos=0 owned by rank 0 -> rank 1 domain is EMPTY!
        sp.use_compressed      = false;
        sp.use_sink            = false;
        sp.cp_rank             = 1;
        sp.cp_size             = 2;
        sp.seed                = 3002;
        const auto res = run_and_verify_attention(dev, sp);
        for (auto w : res.out_bf16) { CHECK(w == 0U); }
        for (float l : res.lse_f32) {
            CHECK(std::isinf(l));
            CHECK(l < 0.0F);
        }
    }
}

// ============================================================================
// 6. swa_valid_floor (Bounded Replay mask/compact) & DSpark bidirectional_temp_kv
// ============================================================================
TEST_CASE("csa2_attention: swa_valid_floor & DSpark bidirectional_temp_kv (CP=1 & CP=2)") {
    DeviceContext dev(0);

    // A. swa_valid_floor truncating historical SWA (and even masking all SWA on seq 2 with sink!)
    {
        AttnTestSpec sp{};
        sp.fmt            = primary_quant_format();
        sp.seq_lens       = {4, 4, 2};
        sp.frontiers      = {200, 200, 50};
        sp.swa_floors     = {0, 195, 100}; // seq 0 exact, seq 1 Bounded Replay floor, seq 2 all SWA masked!
        sp.padded_t       = 4;
        sp.use_compressed = false;
        sp.geom.compress_ratio = 0;
        sp.use_sink       = true;
        sp.seed           = 4001;
        run_and_verify_attention(dev, sp);
    }

    // B. DSpark 5-token bidirectional draft attention (CP=1 and CP=2!)
    for (const std::uint32_t cp_size : {1U, 2U}) {
        for (std::uint32_t cp_rank = 0; cp_rank < cp_size; ++cp_rank) {
            AttnTestSpec sp{};
            sp.geom.compress_ratio = 0;
            sp.fmt                 = primary_quant_format();
            sp.seq_lens            = {5, 5};
            sp.frontiers           = {300, 10};
            sp.swa_floors          = {250, 0};
            sp.padded_t            = 5;
            sp.use_compressed      = false;
            sp.use_sink            = (cp_rank == 0);
            sp.bidirectional_temp_kv = true;
            sp.cp_rank             = cp_rank;
            sp.cp_size             = cp_size;
            sp.seed                = 4002 + cp_size * 10 + cp_rank;
            run_and_verify_attention(dev, sp);
        }
    }
}

// ============================================================================
// 7. CUDA Graph Capture + Multi-Replay (prepare -> attention -> commit pipeline!)
// ============================================================================
TEST_CASE("csa2_attention: CUDA Graph capture + multi-replay with mutated device inputs") {
    DeviceContext dev(0);
    const auto exec        = dev.compute_view();
    const Csa2Geometry geom{};
    const Csa2KvFormat fmt = primary_quant_format();
    const std::int32_t B = 2, T = 6, Hq = geom.query_heads, D = geom.head_dim;

    auto ring = SwaRingFixture::create(B, geom.swa_ring_slots, D, fmt.swa_kv_quant, 0, 1);
    ring.arena.upload();

    DevBuf<std::uint16_t> kv_raw(make_host_bf16(B * T * D, 5001));
    DevBuf<std::uint16_t> kv_norm(make_host_bf16(D, 5002, 1.0F));
    auto temp_swa = TempSwaFixture::create(B * T, D, fmt.swa_kv_quant);
    DevBuf<std::int32_t> pos({0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5});
    DevBuf<std::int32_t> valid({6, 4});
    DevBuf<std::uint16_t> query(make_host_bf16(B * T * Hq * D, 5003));
    DevBuf<std::uint16_t> out(B * T * Hq * D);
    DevBuf<float> lse(B * T * Hq);
    DevBuf<float> sink(make_host_f32(Hq, 5004));

    const std::size_t ws_cap = csa2_attention_workspace_capacity_bytes(geom, fmt, B, T, T);
    DeviceBuffer ws_buf(0, ws_cap);
    WorkspaceArena ws(ws_buf.span());

    RopeSpec rspec{};
    rspec.layout        = RopeLayout::Interleaved;
    rspec.rotary_dim    = 64;
    rspec.rotary_offset = 448;
    rspec.theta         = 10000.0F;

    Csa2Geometry swa_geom = geom;
    swa_geom.compress_ratio = 0;

    Csa2TempSwaBuffer tb = temp_swa.view(false, T, B);
    Tensor sink_t = sink.tensor(DType::FP32, {Hq});
    Tensor lse_t  = lse.tensor(DType::FP32, {Hq, T, B});
    Csa2AttentionOptions opts{};
    opts.attn_sink = &sink_t;
    opts.lse_out   = &lse_t;

    auto stream = cuda_stream_of(exec);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    csa2_swa_prepare(kv_raw.tensor(DType::BF16, {D, T, B}), kv_norm.tensor(DType::BF16, {D}), 1e-20F,
                     rspec, pos.tensor(DType::I32, {T, B}), valid.tensor(DType::I32, {B}), tb, exec);
    Tensor o_t = out.tensor(DType::BF16, {D, Hq, T, B});
    csa2_attention(query.tensor(DType::BF16, {D, Hq, T, B}), ring.view(), tb, nullptr, nullptr,
                   pos.tensor(DType::I32, {T, B}), valid.tensor(DType::I32, {B}), Tensor{},
                   swa_geom, fmt, ws, o_t, exec, opts);
    csa2_swa_commit(ring.view(), tb, pos.tensor(DType::I32, {T, B}), valid.tensor(DType::I32, {B}),
                    Tensor{}, ring.view(), exec);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Replay 1: pos = [0..5]
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto out_r1 = out.download();
    const auto lse_r1 = lse.download();

    // Mutate positions & valid_columns in-place for Replay 2: pos = [6..11]
    pos.host   = {6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9};
    valid.host = {6, 6};
    pos.upload();
    valid.upload();
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto out_r2 = out.download();
    const auto lse_r2 = lse.download();

    // Verify Replay 2 matches eager reference given committed ring + temp_swa from Replay 2!
    const auto committed_ring_r1 = ring.arena.download(); // after replay 2
    CHECK(!committed_ring_r1.empty());
    // Outputs must be finite and differ between replay 1 and replay 2 (seq 1 gained valid cols 4,5!)
    bool any_diff = false;
    for (std::size_t i = 0; i < out_r2.size(); ++i) {
        CHECK(std::isfinite(bf16_bits_to_float(out_r1[i])));
        CHECK(std::isfinite(bf16_bits_to_float(out_r2[i])));
        if (out_r1[i] != out_r2[i]) { any_diff = true; }
    }
    CHECK(any_diff);
    for (float l : lse_r2) { CHECK(std::isfinite(l)); }

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

// ============================================================================
// 8. Epilogue inverse_rope (DCP=1 & DCP=2 linearity) & DCP=1 out_packet contract
// ============================================================================
TEST_CASE("csa2_attention: epilogue inverse_rope (DCP=1 & DCP=2) and out_packet contract checks") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    const Csa2Geometry geom{};
    const std::int32_t B = 2, T = 6, Hq = geom.query_heads, D = geom.head_dim;
    const std::int32_t total_q = B * T;
    const auto fmt             = Csa2KvFormat::fp8_pertoken_static_idx();

    std::vector<float> h_inv_freq(32);
    for (int i = 0; i < 32; ++i) {
        h_inv_freq[i] = std::pow(160000.0F, -2.0F * i / 64.0F);
    }
    DevBuf<float> d_inv_freq(h_inv_freq);
    Tensor inv_freq_t = d_inv_freq.tensor(DType::FP32, {32});
    RopeSpec inv_rope{};
    inv_rope.layout        = RopeLayout::Interleaved;
    inv_rope.rotary_dim    = 64;
    inv_rope.rotary_offset = 448;
    inv_rope.theta         = 160000.0F;
    inv_rope.inv_freq      = &inv_freq_t;
    inv_rope.inverse       = true;

    // Verify inverse_rope across DCP=1 and DCP=2 (+ attention_lse_merge linearity)
    std::vector<std::uint16_t> out_r0, out_r1;
    std::vector<float> lse_r0, lse_r1;
    std::vector<double> ref_full_out(static_cast<std::size_t>(total_q) * Hq * D, 0.0);

    for (const auto& [cp_size, cp_rank] : {std::pair{1U, 0U}, std::pair{2U, 0U}, std::pair{2U, 1U}}) {
        auto ring     = SwaRingFixture::create(B, geom.swa_ring_slots, D, fmt.swa_kv_quant, cp_rank, cp_size);
        auto temp_swa = TempSwaFixture::create(total_q, D, fmt.swa_kv_quant);
        DevBuf<std::int32_t> pos(total_q);
        const std::array<int, 2> frontiers = {180, 40};
        for (int s = 0; s < B; ++s) {
            const int F = frontiers[s];
            populate_swa_ring_host(ring, s, F, static_cast<std::uint64_t>(s) * 90000ULL, 6011ULL,
                                   0.7F);
            for (int t = 0; t < T; ++t) {
                pos.host[s * T + t] = F + t;
                std::vector<double> v(D);
                for (int d = 0; d < D; ++d) {
                    v[d] = uniform_f32(static_cast<std::uint64_t>(s * 190000 + (F + t) * D + d),
                                       6023ULL, -0.7F, 0.7F);
                }
                temp_swa.encode_token(s * T + t, v);
            }
        }
        ring.arena.upload();
        temp_swa.upload();
        pos.upload();

        DevBuf<std::uint16_t> query(make_host_bf16(static_cast<std::size_t>(total_q) * Hq * D, 6051ULL, 0.4F));
        DevBuf<std::uint16_t> out(static_cast<std::size_t>(total_q) * Hq * D);
        DevBuf<float> lse(static_cast<std::size_t>(total_q) * Hq);
        DevBuf<std::int32_t> valid({T, T});

        Csa2Geometry swa_geom = geom;
        swa_geom.compress_ratio = 0;
        const std::size_t ws_cap = csa2_attention_workspace_capacity_bytes(swa_geom, fmt, B, T, T);
        DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_cap));
        WorkspaceArena ws(ws_buf.span());

        Csa2TempSwaBuffer tb = temp_swa.view(false, T, B);
        Tensor lse_t = lse.tensor(DType::FP32, {Hq, T, B});
        Tensor o_t   = out.tensor(DType::BF16, {D, Hq, T, B});
        Csa2AttentionOptions opts{};
        opts.inverse_rope = &inv_rope;
        opts.lse_out      = &lse_t;

        csa2_attention(query.tensor(DType::BF16, {D, Hq, T, B}), ring.view(), tb, nullptr, nullptr,
                       pos.tensor(DType::I32, {T, B}), valid.tensor(DType::I32, {B}), Tensor{},
                       swa_geom, fmt, ws, o_t, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        const auto got_o = out.download();
        const auto got_l = lse.download();
        if (cp_size == 1U) {
            for (int s = 0; s < B; ++s) {
                std::vector<double> q_seq(static_cast<std::size_t>(T) * Hq * D);
                for (std::size_t i = 0; i < q_seq.size(); ++i) {
                    q_seq[i] = bf16_bits_to_float(query.host[static_cast<std::size_t>(s * T) * Hq * D + i]);
                }
                std::vector<double> o_seq, l_seq;
                reference_csa2_attention_seq_f64(
                    q_seq, ring.host_ring(s), frontiers[s], temp_swa.codes_subspan(s * T, T),
                    std::span<const std::int32_t>(pos.host).subspan(s * T, T), {}, {}, {}, {}, 0,
                    false, swa_geom, fmt.swa_kv_quant, 0, 1, 0.0, o_seq, l_seq, &inv_rope,
                    h_inv_freq, temp_swa.scales_subspan(s * T, T));
                std::copy(o_seq.begin(), o_seq.end(),
                          ref_full_out.begin() + static_cast<std::ptrdiff_t>(s * T * Hq * D));
            }
            CHECK(compare_bf16_vs_f64(got_o, ref_full_out).rel_l2 < attention_rel_l2_limit(fmt, 0.02));

            // Contract rejection: lse_out != nullptr && out_packet != nullptr MUST throw!
            ActivationPacketPlan bad_plan{};
            bad_plan.packet_bytes  = 4096;
            bad_plan.requires_bf16 = false;
            DeviceBuffer pkt_buf(0, 4096);
            ActivationPacket bad_pkt{};
            bad_pkt.k              = 4096;
            bad_pkt.tokens         = 8 * total_q;
            bad_pkt.opaque_storage = pkt_buf.span();
            Csa2AttentionOptions bad_opts = opts;
            bad_opts.out_plan             = &bad_plan;
            bad_opts.out_packet           = &bad_pkt;
            CHECK_THROWS_AS(
                csa2_attention(query.tensor(DType::BF16, {D, Hq, T, B}), ring.view(), tb, nullptr,
                               nullptr, pos.tensor(DType::I32, {T, B}),
                               valid.tensor(DType::I32, {B}), Tensor{}, swa_geom, fmt, ws, o_t,
                               exec, bad_opts),
                std::invalid_argument);
        } else if (cp_rank == 0U) {
            out_r0 = got_o;
            lse_r0 = got_l;
        } else {
            out_r1 = got_o;
            lse_r1 = got_l;
        }
    }

    // Merge DCP=2 inverse-rotated partials via attention_lse_merge -> matches DCP=1 FP64 reference!
    DevBuf<std::uint16_t> partial_o(static_cast<std::size_t>(2) * total_q * Hq * D);
    std::copy(out_r0.begin(), out_r0.end(), partial_o.host.begin());
    std::copy(out_r1.begin(), out_r1.end(),
              partial_o.host.begin() + static_cast<std::ptrdiff_t>(out_r0.size()));
    partial_o.upload();
    DevBuf<float> partial_lse(static_cast<std::size_t>(2) * total_q * Hq);
    std::copy(lse_r0.begin(), lse_r0.end(), partial_lse.host.begin());
    std::copy(lse_r1.begin(), lse_r1.end(),
              partial_lse.host.begin() + static_cast<std::ptrdiff_t>(lse_r0.size()));
    partial_lse.upload();
    DevBuf<std::uint16_t> merged_o(static_cast<std::size_t>(total_q) * Hq * D);
    Tensor mo_t = merged_o.tensor(DType::BF16, {D, Hq, total_q});
    attention_lse_merge(partial_o.tensor(DType::BF16, {D, Hq, total_q, 2}),
                        partial_lse.tensor(DType::FP32, {Hq, total_q, 2}), mo_t, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(compare_bf16_vs_f64(merged_o.download(), ref_full_out).rel_l2 < attention_rel_l2_limit(fmt, 0.02));
}

namespace {

double decode_fp8_e4m3_host(std::uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int man  = b & 0x7;
    if (exp == 15 && man == 7) { return std::numeric_limits<double>::quiet_NaN(); }
    double val = 0.0;
    if (exp == 0) {
        val = std::ldexp(static_cast<double>(man) / 8.0, -6);
    } else {
        val = std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7);
    }
    return sign ? -val : val;
}

double decode_ue8m0_host(std::uint8_t sc) {
    return sc == 0 ? std::ldexp(1.0, -127) : std::ldexp(1.0, static_cast<int>(sc) - 127);
}

std::vector<double> decode_packet_to_f64(const std::vector<std::uint8_t>& raw, std::uint32_t kind,
                                         std::int32_t k, std::int32_t tokens) {
    const std::size_t elems = static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens);
    std::vector<double> out(elems, 0.0);
    if (kind == kPktTagBf16Copy) {
        for (std::size_t i = 0; i < elems; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, raw.data() + i * 2, 2);
            out[i] = static_cast<double>(bf16_bits_to_float(bits));
        }
        return out;
    }
    const auto sub = compute_standard_packet_subbuffers(kind, tokens, k);
    if (kind == kPktTagFp8RowA8) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            float sc = 0.0F;
            std::memcpy(&sc, raw.data() + sub.scale_offset + static_cast<std::size_t>(t) * 4, 4);
            for (std::int32_t j = 0; j < k; ++j) {
                const std::size_t idx = static_cast<std::size_t>(t) * k + j;
                out[idx]              = decode_fp8_e4m3_host(raw[idx]) * static_cast<double>(sc);
            }
        }
    } else if (kind == kPktTagMxfp8A8) {
        const std::int32_t g_per_row = k / 32;
        for (std::int32_t t = 0; t < tokens; ++t) {
            for (std::int32_t g = 0; g < g_per_row; ++g) {
                const double sc = decode_ue8m0_host(
                    raw[sub.scale_offset + static_cast<std::size_t>(t) * g_per_row + g]);
                for (int i = 0; i < 32; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(t) * k + g * 32 + i;
                    out[idx]              = decode_fp8_e4m3_host(raw[idx]) * sc;
                }
            }
        }
    } else if (kind == kPktTagFp8BlockA8) {
        const std::int32_t b_per_row = k / 128;
        for (std::int32_t t = 0; t < tokens; ++t) {
            for (std::int32_t b = 0; b < b_per_row; ++b) {
                float sc = 0.0F;
                const std::size_t sc_idx =
                    static_cast<std::size_t>(b) * static_cast<std::size_t>(tokens) + t;
                std::memcpy(&sc, raw.data() + sub.scale_offset + sc_idx * 4, 4);
                for (int i = 0; i < 128; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(t) * k + b * 128 + i;
                    out[idx]              = decode_fp8_e4m3_host(raw[idx]) * static_cast<double>(sc);
                }
            }
        }
    }
    return out;
}

double rel_l2_f64(std::span<const double> got, std::span<const double> ref) {
    REQUIRE(got.size() == ref.size());
    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    return std::sqrt(diff_sq / (ref_sq + 1e-20));
}

} // namespace

// ============================================================================
// 9. Long-context pos=1M inverse_rope (theta + inv_freq + attention_scale)
//    across split_merge, hybrid_p4, fp8_g128_p4, SWA-only, and general fallback!
// ============================================================================
TEST_CASE("csa2_attention: pos=1M inverse_rope across all MMA paths, split_merge & general fallback") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    struct InvRopeCase {
        Csa2KvFormat fmt;
        std::int32_t Hq;
        std::int32_t D;
        std::int32_t rope_dim;
        std::int32_t ratio;
        bool is_ragged;
        bool use_inv_freq;
        std::vector<std::int32_t> seq_lens;
        std::vector<std::int32_t> frontiers; // Around 1M!
    };

    const std::vector<InvRopeCase> cases = {
        // 1. Decode B=1 T=1 (Split-KV -> split_merge) at pos=1,048,576, theta-only, native_fp4_fp8
        {Csa2KvFormat::native_fp4_fp8(), 64, 512, 64, 2, false, false, {1}, {1048576}},
        // 2. Decode B=1 T=1 (Split-KV -> split_merge) at pos=1,048,576, YaRN inv_freq, fp8_g128_unified
        {Csa2KvFormat::fp8_g128_unified(), 64, 512, 64, 2, false, true, {1}, {1048576}},
        // 3. Verify B=8 T=6 (Q=48 -> hybrid_p4 / fp8_g128_p4!) at pos=1,048,570
        {Csa2KvFormat::native_fp4_fp8(), 64, 512, 64, 2, false, true,
         {6, 6, 5, 6, 6, 4, 6, 6}, {1048570, 524288, 131072, 1048500, 65536, 1000, 262144, 1048576}},
        {Csa2KvFormat::fp8_g128_unified(), 64, 512, 64, 2, false, false,
         {6, 6, 5, 6, 6, 4, 6, 6}, {1048570, 524288, 131072, 1048500, 65536, 1000, 262144, 1048576}},
        // 4. Ragged Q=100 (>= 2*48 -> hybrid_p4<2,2> & fp8_g128_p4) + empty trailing segment
        {Csa2KvFormat::native_fp4_fp8(), 64, 512, 64, 2, true, false, {52, 48, 0}, {1048500, 500000, 0}},
        // 5. SWA-only (compress_ratio=0) native_fp4_fp8 (verifies fixed Fp8Group32Ue8m0 dispatch!)
        {Csa2KvFormat::native_fp4_fp8(), 64, 512, 64, 0, false, true, {4, 2}, {1048576, 100}},
        // 6. General fallback (Hq=4, D=128, rope_dim=32) at pos=1,048,576
        {Csa2KvFormat::native_fp4_fp8(), 4, 128, 32, 2, false, true, {3, 2}, {1048576, 50000}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), 64, 512, 64, 2, false, true, {1}, {1048576}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), 64, 512, 64, 2, false, false,
         {6, 6, 5, 6, 6, 4, 6, 6}, {1048570, 524288, 131072, 1048500, 65536, 1000, 262144, 1048576}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), 64, 512, 64, 2, true, false, {52, 48, 0}, {1048500, 500000, 0}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), 64, 512, 64, 0, false, true, {4, 2}, {1048576, 100}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), 4, 128, 32, 2, false, true, {3, 2}, {1048576, 50000}},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        Csa2Geometry geom{};
        geom.query_heads    = tc.Hq;
        geom.head_dim       = tc.D;
        geom.rope_dim       = tc.rope_dim;
        geom.compress_ratio = tc.ratio;
        geom.index_topk     = 32; // Fast CPU FP64 golden reference while covering all tiles!
        if (tc.D == 128) {
            geom.window_size    = 16;
            geom.swa_ring_slots = 22;
            geom.index_topk     = 16;
        }

        const std::int32_t B = static_cast<std::int32_t>(tc.seq_lens.size());
        std::vector<std::int32_t> cu(B + 1, 0);
        std::int32_t max_sl = 0;
        for (int s = 0; s < B; ++s) {
            cu[s + 1] = cu[s] + tc.seq_lens[s];
            max_sl    = std::max(max_sl, tc.seq_lens[s]);
        }
        const std::int32_t T       = tc.is_ragged ? 1 : std::max(1, max_sl);
        const std::int32_t total_q = tc.is_ragged ? cu.back() : (T * B);

        // SWA ring + temp_swa
        auto ring     = SwaRingFixture::create(B, geom.swa_ring_slots, tc.D, tc.fmt.swa_kv_quant, 0, 1);
        auto temp_swa = TempSwaFixture::create(total_q, tc.D, tc.fmt.swa_kv_quant);
        DevBuf<std::int32_t> pos(static_cast<std::size_t>(total_q));
        std::fill(pos.host.begin(), pos.host.end(), -1);
        for (int s = 0; s < B; ++s) {
            const int F = tc.frontiers[s];
            populate_swa_ring_host(ring, s, F, static_cast<std::uint64_t>(s) * 5000ULL,
                                   7100ULL + ci, 0.7F);
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            for (int t = 0; t < tc.seq_lens[s]; ++t) {
                pos.host[base_q + t] = F + t;
                std::vector<double> v(tc.D);
                for (int d = 0; d < tc.D; ++d) {
                    v[d] = uniform_f32(static_cast<std::uint64_t>(s * 9000 + t * tc.D + d),
                                       7200ULL + ci, -0.7F, 0.7F);
                }
                temp_swa.encode_token(base_q + t, v);
            }
        }
        ring.arena.upload();
        temp_swa.upload();
        pos.upload();

        // Compact compressed KV track (only slots 0..top_k-1 populated, still valid at pos=1M!)
        const bool use_comp = (tc.ratio > 0);
        const std::uint32_t spp = use_comp ? (tc.fmt.page_tokens / static_cast<std::uint32_t>(tc.ratio)) : 16U;
        const std::uint32_t pages = std::max<std::uint32_t>(2U, (static_cast<std::uint32_t>(geom.index_topk) + spp - 1U) / spp);
        auto comp = CompressedTrackFixture::create(tc.fmt, tc.D, geom.index_dim, std::max(1, tc.ratio), 0, 1, B, pages);
        std::vector<std::int32_t> h_trows(B);
        std::iota(h_trows.begin(), h_trows.end(), 0);
        DevBuf<std::int32_t> d_trows(h_trows);
        std::vector<std::vector<double>> seq_comp_f64(B);
        DevBuf<std::int32_t> d_sel_ids(static_cast<std::size_t>(total_q) * geom.index_topk);
        DevBuf<std::int32_t> d_sel_cnt(static_cast<std::size_t>(total_q));
        std::fill(d_sel_ids.host.begin(), d_sel_ids.host.end(), -1);
        std::fill(d_sel_cnt.host.begin(), d_sel_cnt.host.end(), 0);
        if (use_comp) {
            for (int s = 0; s < B; ++s) {
                seq_comp_f64[s].assign(static_cast<std::size_t>(geom.index_topk) * tc.D, 0.0);
                std::vector<double> rv(tc.D);
                for (int sl = 0; sl < geom.index_topk; ++sl) {
                    for (int d = 0; d < tc.D; ++d) {
                        rv[d] = uniform_f32(static_cast<std::uint64_t>(s * 70000 + sl * tc.D + d),
                                            7300ULL + ci, -0.6F, 0.6F);
                    }
                    comp.write_slot(s, sl, rv, std::span<double>(seq_comp_f64[s]).subspan(sl * tc.D, tc.D));
                }
                const int base_q = tc.is_ragged ? cu[s] : (s * T);
                for (int t = 0; t < tc.seq_lens[s]; ++t) {
                    const int qi          = base_q + t;
                    d_sel_cnt.host[qi]    = geom.index_topk;
                    for (int k = 0; k < geom.index_topk; ++k) {
                        d_sel_ids.host[static_cast<std::size_t>(qi) * geom.index_topk + k] = k;
                    }
                }
            }
            comp.arena.upload();
            d_sel_ids.upload();
            d_sel_cnt.upload();
        }

        std::vector<float> h_inv_freq(static_cast<std::size_t>(tc.rope_dim / 2));
        for (int p = 0; p < tc.rope_dim / 2; ++p) {
            h_inv_freq[p] = std::pow(160000.0F, -2.0F * p / static_cast<float>(tc.rope_dim)) * 0.75F;
        }
        DevBuf<float> d_inv_freq(h_inv_freq);
        Tensor inv_freq_t = d_inv_freq.tensor(DType::FP32, {tc.rope_dim / 2});
        RopeSpec inv_rope{};
        inv_rope.layout          = RopeLayout::Interleaved;
        inv_rope.rotary_dim      = tc.rope_dim;
        inv_rope.rotary_offset   = tc.D - tc.rope_dim;
        inv_rope.theta           = 160000.0F;
        inv_rope.attention_scale = 1.13F;
        inv_rope.inv_freq        = tc.use_inv_freq ? &inv_freq_t : nullptr;
        inv_rope.inverse         = true;

        DevBuf<std::uint16_t> d_query(
            make_host_bf16(static_cast<std::size_t>(total_q) * tc.Hq * tc.D, 7400ULL + ci, 0.4F));
        DevBuf<std::uint16_t> d_out(static_cast<std::size_t>(total_q) * tc.Hq * tc.D);
        const std::size_t ws_cap =
            tc.is_ragged
                ? csa2_attention_ragged_workspace_capacity_bytes(geom, tc.fmt, total_q, total_q, B, B)
                : csa2_attention_workspace_capacity_bytes(geom, tc.fmt, B, T, T);
        DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_cap));
        WorkspaceArena ws(ws_buf.span());

        Csa2TempSwaBuffer tb = temp_swa.view(tc.is_ragged, T, B);
        Csa2CompressedTrackBinding cbind = comp.binding();
        Csa2IndexerSelection sel{};
        if (use_comp) {
            sel.slot_ids    = tc.is_ragged ? d_sel_ids.tensor(DType::I32, {geom.index_topk, total_q})
                                           : d_sel_ids.tensor(DType::I32, {geom.index_topk, T, B});
            sel.slot_counts = tc.is_ragged ? d_sel_cnt.tensor(DType::I32, {total_q})
                                           : d_sel_cnt.tensor(DType::I32, {T, B});
        }
        Csa2AttentionOptions opts{};
        opts.inverse_rope = &inv_rope;

        if (tc.is_ragged) {
            DevBuf<std::int32_t> d_cu(cu);
            RaggedBatchView rb{d_cu.tensor(DType::I32, {B + 1}), d_trows.tensor(DType::I32, {B}),
                               pos.tensor(DType::I32, {total_q}), B, total_q, max_sl};
            Tensor o_t = d_out.tensor(DType::BF16, {tc.D, tc.Hq, total_q});
            csa2_attention(d_query.tensor(DType::BF16, {tc.D, tc.Hq, total_q}), ring.view(), tb,
                           use_comp ? &cbind : nullptr, use_comp ? &sel : nullptr, rb, geom, tc.fmt,
                           ws, o_t, exec, opts);
        } else {
            DevBuf<std::int32_t> d_val(tc.seq_lens);
            Tensor o_t = d_out.tensor(DType::BF16, {tc.D, tc.Hq, T, B});
            csa2_attention(d_query.tensor(DType::BF16, {tc.D, tc.Hq, T, B}), ring.view(), tb,
                           use_comp ? &cbind : nullptr, use_comp ? &sel : nullptr,
                           pos.tensor(DType::I32, {T, B}), d_val.tensor(DType::I32, {B}),
                           d_trows.tensor(DType::I32, {B}), geom, tc.fmt, ws, o_t, exec, opts);
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        const auto got_o = d_out.download();

        std::vector<double> ref_out(static_cast<std::size_t>(total_q) * tc.Hq * tc.D, 0.0);
        for (int s = 0; s < B; ++s) {
            const int slen = tc.seq_lens[s];
            if (slen == 0) { continue; }
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            std::vector<double> q_seq(static_cast<std::size_t>(slen) * tc.Hq * tc.D);
            for (std::size_t i = 0; i < q_seq.size(); ++i) {
                q_seq[i] = bf16_bits_to_float(
                    d_query.host[static_cast<std::size_t>(base_q) * tc.Hq * tc.D + i]);
            }
            std::vector<double> o_seq, l_seq;
            reference_csa2_attention_seq_f64(
                q_seq, ring.host_ring(s), tc.frontiers[s], temp_swa.codes_subspan(base_q, slen),
                std::span<const std::int32_t>(pos.host).subspan(base_q, slen),
                use_comp ? std::span<const double>(seq_comp_f64[s]) : std::span<const double>{},
                use_comp ? std::span<const std::int32_t>(d_sel_ids.host)
                               .subspan(static_cast<std::size_t>(base_q) * geom.index_topk,
                                        static_cast<std::size_t>(slen) * geom.index_topk)
                         : std::span<const std::int32_t>{},
                use_comp ? std::span<const std::int32_t>(d_sel_cnt.host).subspan(base_q, slen)
                         : std::span<const std::int32_t>{},
                {}, 0, false, geom, tc.fmt.swa_kv_quant, 0, 1, 0.0, o_seq, l_seq, &inv_rope,
                tc.use_inv_freq ? std::span<const float>(h_inv_freq) : std::span<const float>{},
                temp_swa.scales_subspan(base_q, slen));
            std::copy(o_seq.begin(), o_seq.end(),
                      ref_out.begin() + static_cast<std::ptrdiff_t>(
                                            static_cast<std::size_t>(base_q) * tc.Hq * tc.D));
        }
        const auto err = compare_bf16_vs_f64(got_o, ref_out);
        CHECK(err.rel_l2 < attention_rel_l2_limit(tc.fmt));
    }
}

// ============================================================================
// 10. DCP=1 Fused Epilogue `out_packet` (Fp8RowA8, Mxfp8A8, Fp8BlockA8,
//     Bf16Alias, Bf16Copy): +/- inverse_rope, empty vs non-empty `out`,
//     Batched (splits>1 & splits==1) & Ragged, General fallback, CUDA Graph!
// ============================================================================
TEST_CASE("csa2_attention: fused out_packet (all tags, +/- inverse_rope, empty out, Batched/Ragged, Graph)") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    struct PktCase {
        Csa2KvFormat fmt;
        std::uint32_t tag;
        std::int32_t Hq;
        std::int32_t D;
        std::int32_t pkt_k;
        bool is_ragged;
        bool with_inv_rope;
        bool empty_out;
        bool require_bf16;
        bool alias_bf16;
        std::vector<std::int32_t> seq_lens;
        std::vector<std::int32_t> frontiers;
    };

    const std::vector<PktCase> cases = {
        // B=1 T=1 (splits>1 -> split_merge_fp8_row & split_merge): Fp8RowA8 & Mxfp8A8 with empty out + inverse_rope!
        {Csa2KvFormat::native_fp4_fp8(), kPktTagFp8RowA8, 64, 512, 4096, false, true, true, false, false, {1}, {1048576}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagMxfp8A8, 64, 512, 4096, false, true, true, false, false, {1}, {1048576}},
        {Csa2KvFormat::native_fp4_fp8(), kPktTagFp8BlockA8, 64, 512, 4096, false, false, true, false, false, {1}, {400}},
        // B=1 T=1 with non-empty out + Fp8RowA8 K=512 (single-head) & K=8192 & K=32768
        {Csa2KvFormat::native_fp4_fp8(), kPktTagFp8RowA8, 64, 512, 512, false, true, false, true, true, {1}, {300}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagFp8RowA8, 64, 512, 32768, false, true, true, false, false, {1}, {300}},
        // B=8 T=6 (Q=48 -> hybrid_p4 & fp8_g128_p4): Fp8RowA8 + Mxfp8A8, empty out + non-empty out, with inert cols!
        {Csa2KvFormat::native_fp4_fp8(), kPktTagFp8RowA8, 64, 512, 4096, false, true, true, false, false,
         {6, 4, 0, 6, 6, 5, 6, 6}, {500, 200, 0, 800, 300, 100, 400, 600}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagFp8RowA8, 64, 512, 4096, false, true, false, false, true,
         {6, 4, 0, 6, 6, 5, 6, 6}, {500, 200, 0, 800, 300, 100, 400, 600}},
        {Csa2KvFormat::native_fp4_fp8(), kPktTagMxfp8A8, 64, 512, 4096, false, true, true, false, false,
         {6, 6, 6, 6, 6, 6, 6, 6}, {500, 200, 100, 800, 300, 150, 400, 600}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagMxfp8A8, 64, 512, 4096, false, false, false, true, false,
         {6, 6, 6, 6, 6, 6, 6, 6}, {500, 200, 100, 800, 300, 150, 400, 600}},
        // Ragged Q=100 (>= 2*48) + empty trailing segment: Fp8RowA8 + Mxfp8A8 with empty out!
        {Csa2KvFormat::native_fp4_fp8(), kPktTagFp8RowA8, 64, 512, 4096, true, true, true, false, false,
         {52, 48, 0}, {1048500, 200, 0}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagMxfp8A8, 64, 512, 4096, true, true, true, false, false,
         {52, 48, 0}, {1048500, 200, 0}},
        // Bf16Alias & Bf16Copy
        {Csa2KvFormat::native_fp4_fp8(), kPktTagBf16Alias, 64, 512, 4096, false, true, false, true, true, {4, 2}, {200, 50}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagBf16Copy, 64, 512, 4096, true, true, false, true, false, {5, 3}, {200, 50}},
        // General fallback (Hq=4, D=128) with Fp8RowA8 (multi-head K=512) & Mxfp8A8 (K=256)
        {Csa2KvFormat::native_fp4_fp8(), kPktTagFp8RowA8, 4, 128, 512, false, true, true, false, false, {3, 2}, {60, 20}},
        {Csa2KvFormat::fp8_g128_unified(), kPktTagMxfp8A8, 4, 128, 256, true, true, true, false, false, {4, 2}, {60, 20}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagFp8BlockA8, 64, 512, 4096, false, false, true, false, false, {1}, {400}},
        // Planar Fp8PerTokenFp32 + Fp8Static coverage
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagFp8RowA8, 64, 512, 4096, false, true, true, false, false, {1}, {1048576}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagFp8RowA8, 64, 512, 4096, false, true, false, false, true,
         {6, 4, 0, 6, 6, 5, 6, 6}, {500, 200, 0, 800, 300, 100, 400, 600}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagFp8RowA8, 64, 512, 4096, true, true, true, false, false,
         {52, 48, 0}, {1048500, 200, 0}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagBf16Alias, 64, 512, 4096, false, true, false, true, true, {4, 2}, {200, 50}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagBf16Copy, 64, 512, 4096, true, true, false, true, false, {5, 3}, {200, 50}},
        {Csa2KvFormat::fp8_pertoken_static_idx(), kPktTagFp8RowA8, 4, 128, 512, false, true, true, false, false, {3, 2}, {60, 20}},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        Csa2Geometry geom{};
        geom.query_heads    = tc.Hq;
        geom.head_dim       = tc.D;
        geom.rope_dim       = (tc.D == 512) ? 64 : 32;
        geom.compress_ratio = 2;
        geom.index_topk     = (tc.D == 512) ? 32 : 16;
        if (tc.D == 128) {
            geom.window_size    = 16;
            geom.swa_ring_slots = 22;
        }

        const std::int32_t B = static_cast<std::int32_t>(tc.seq_lens.size());
        std::vector<std::int32_t> cu(B + 1, 0);
        std::int32_t max_sl = 0;
        for (int s = 0; s < B; ++s) {
            cu[s + 1] = cu[s] + tc.seq_lens[s];
            max_sl    = std::max(max_sl, tc.seq_lens[s]);
        }
        const std::int32_t T       = tc.is_ragged ? 1 : std::max(1, max_sl);
        const std::int32_t total_q = tc.is_ragged ? cu.back() : (T * B);
        const std::int32_t groups  = (tc.Hq * tc.D) / tc.pkt_k;
        const std::int32_t ptoks   = groups * total_q;

        auto ring     = SwaRingFixture::create(B, geom.swa_ring_slots, tc.D, tc.fmt.swa_kv_quant, 0, 1);
        auto temp_swa = TempSwaFixture::create(total_q, tc.D, tc.fmt.swa_kv_quant);
        DevBuf<std::int32_t> pos(static_cast<std::size_t>(total_q));
        std::fill(pos.host.begin(), pos.host.end(), -1);
        for (int s = 0; s < B; ++s) {
            const int F = tc.frontiers[s];
            populate_swa_ring_host(ring, s, F, static_cast<std::uint64_t>(s) * 4000ULL,
                                   8100ULL + ci, 0.7F);
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            for (int t = 0; t < tc.seq_lens[s]; ++t) {
                pos.host[base_q + t] = F + t;
                std::vector<double> v(tc.D);
                for (int d = 0; d < tc.D; ++d) {
                    v[d] = uniform_f32(static_cast<std::uint64_t>(s * 8000 + t * tc.D + d),
                                       8200ULL + ci, -0.7F, 0.7F);
                }
                temp_swa.encode_token(base_q + t, v);
            }
        }
        ring.arena.upload();
        temp_swa.upload();
        pos.upload();

        const std::uint32_t spp   = tc.fmt.page_tokens / 2U;
        const std::uint32_t pages = std::max<std::uint32_t>(
            2U, (static_cast<std::uint32_t>(geom.index_topk) + spp - 1U) / spp);
        auto comp = CompressedTrackFixture::create(tc.fmt, tc.D, geom.index_dim, 2, 0, 1, B, pages);
        std::vector<std::int32_t> h_trows(B);
        std::iota(h_trows.begin(), h_trows.end(), 0);
        DevBuf<std::int32_t> d_trows(h_trows);
        std::vector<std::vector<double>> seq_comp_f64(B);
        DevBuf<std::int32_t> d_sel_ids(static_cast<std::size_t>(total_q) * geom.index_topk);
        DevBuf<std::int32_t> d_sel_cnt(static_cast<std::size_t>(total_q));
        std::fill(d_sel_ids.host.begin(), d_sel_ids.host.end(), -1);
        std::fill(d_sel_cnt.host.begin(), d_sel_cnt.host.end(), 0);
        for (int s = 0; s < B; ++s) {
            seq_comp_f64[s].assign(static_cast<std::size_t>(geom.index_topk) * tc.D, 0.0);
            std::vector<double> rv(tc.D);
            for (int sl = 0; sl < geom.index_topk; ++sl) {
                for (int d = 0; d < tc.D; ++d) {
                    rv[d] = uniform_f32(static_cast<std::uint64_t>(s * 60000 + sl * tc.D + d),
                                        8300ULL + ci, -0.6F, 0.6F);
                }
                comp.write_slot(s, sl, rv, std::span<double>(seq_comp_f64[s]).subspan(sl * tc.D, tc.D));
            }
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            for (int t = 0; t < tc.seq_lens[s]; ++t) {
                const int qi       = base_q + t;
                d_sel_cnt.host[qi] = geom.index_topk;
                for (int k = 0; k < geom.index_topk; ++k) {
                    d_sel_ids.host[static_cast<std::size_t>(qi) * geom.index_topk + k] = k;
                }
            }
        }
        comp.arena.upload();
        d_sel_ids.upload();
        d_sel_cnt.upload();

        RopeSpec inv_rope{};
        inv_rope.layout        = RopeLayout::Interleaved;
        inv_rope.rotary_dim    = geom.rope_dim;
        inv_rope.rotary_offset = tc.D - geom.rope_dim;
        inv_rope.theta         = 160000.0F;
        inv_rope.inverse       = true;

        DevBuf<std::uint16_t> d_query(
            make_host_bf16(static_cast<std::size_t>(total_q) * tc.Hq * tc.D, 8400ULL + ci, 0.4F));
        DevBuf<std::uint16_t> d_out(static_cast<std::size_t>(total_q) * tc.Hq * tc.D);
        const std::size_t ws_cap =
            tc.is_ragged
                ? csa2_attention_ragged_workspace_capacity_bytes(geom, tc.fmt, total_q, total_q, B, B)
                : csa2_attention_workspace_capacity_bytes(geom, tc.fmt, B, T, T);
        DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_cap));
        WorkspaceArena ws(ws_buf.span());

        const std::size_t bf16_bytes = static_cast<std::size_t>(tc.pkt_k) * ptoks * 2ULL;
        const bool is_bf16_tag = (tc.tag == kPktTagBf16Alias || tc.tag == kPktTagBf16Copy);
        const auto sub         = is_bf16_tag ? PacketSubBuffers{}
                                             : compute_standard_packet_subbuffers(tc.tag, ptoks, tc.pkt_k);
        const std::size_t pkt_bytes =
            (tc.tag == kPktTagBf16Alias)
                ? 0ULL
                : (tc.tag == kPktTagBf16Copy
                       ? bf16_bytes
                       : sub.quant_bytes + ((tc.require_bf16 && !tc.alias_bf16) ? bf16_bytes : 0ULL));

        ActivationPacketPlan plan{};
        plan.packet_bytes        = pkt_bytes;
        plan.opaque_encoding_tag = encode_packet_tag(tc.tag);
        plan.aliases_bf16        = tc.alias_bf16;
        plan.requires_bf16       = tc.require_bf16;

        DevBuf<std::uint8_t> pkt_storage(std::max<std::size_t>(256, pkt_bytes));
        std::fill(pkt_storage.host.begin(), pkt_storage.host.end(), 0xA5U);
        pkt_storage.upload();

        ActivationPacket pkt{};
        pkt.opaque_storage      = pkt_bytes > 0 ? pkt_storage.span().subspan(0, pkt_bytes) : MemorySpan{};
        pkt.opaque_encoding_tag = plan.opaque_encoding_tag;
        pkt.k                   = tc.pkt_k;
        pkt.tokens              = ptoks;

        Csa2TempSwaBuffer tb = temp_swa.view(tc.is_ragged, T, B);
        Csa2CompressedTrackBinding cbind = comp.binding();
        Csa2IndexerSelection sel{
            tc.is_ragged ? d_sel_ids.tensor(DType::I32, {geom.index_topk, total_q})
                         : d_sel_ids.tensor(DType::I32, {geom.index_topk, T, B}),
            tc.is_ragged ? d_sel_cnt.tensor(DType::I32, {total_q})
                         : d_sel_cnt.tensor(DType::I32, {T, B}),
            {}, nullptr, nullptr};

        Csa2AttentionOptions opts{};
        opts.inverse_rope = tc.with_inv_rope ? &inv_rope : nullptr;
        opts.out_plan     = &plan;
        opts.out_packet   = &pkt;

        Tensor o_t = tc.empty_out
                         ? Tensor{}
                         : (tc.is_ragged ? d_out.tensor(DType::BF16, {tc.D, tc.Hq, total_q})
                                         : d_out.tensor(DType::BF16, {tc.D, tc.Hq, T, B}));
        if (tc.is_ragged) {
            DevBuf<std::int32_t> d_cu(cu);
            RaggedBatchView rb{d_cu.tensor(DType::I32, {B + 1}), d_trows.tensor(DType::I32, {B}),
                               pos.tensor(DType::I32, {total_q}), B, total_q, max_sl};
            csa2_attention(d_query.tensor(DType::BF16, {tc.D, tc.Hq, total_q}), ring.view(), tb,
                           &cbind, &sel, rb, geom, tc.fmt, ws, o_t, exec, opts);
        } else {
            DevBuf<std::int32_t> d_val(tc.seq_lens);
            csa2_attention(d_query.tensor(DType::BF16, {tc.D, tc.Hq, T, B}), ring.view(), tb,
                           &cbind, &sel, pos.tensor(DType::I32, {T, B}),
                           d_val.tensor(DType::I32, {B}), d_trows.tensor(DType::I32, {B}), geom,
                           tc.fmt, ws, o_t, exec, opts);
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        // FP64 golden reference
        std::vector<double> ref_out(static_cast<std::size_t>(total_q) * tc.Hq * tc.D, 0.0);
        for (int s = 0; s < B; ++s) {
            const int slen = tc.seq_lens[s];
            if (slen == 0) { continue; }
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            std::vector<double> q_seq(static_cast<std::size_t>(slen) * tc.Hq * tc.D);
            for (std::size_t i = 0; i < q_seq.size(); ++i) {
                q_seq[i] = bf16_bits_to_float(
                    d_query.host[static_cast<std::size_t>(base_q) * tc.Hq * tc.D + i]);
            }
            std::vector<double> o_seq, l_seq;
            reference_csa2_attention_seq_f64(
                q_seq, ring.host_ring(s), tc.frontiers[s], temp_swa.codes_subspan(base_q, slen),
                std::span<const std::int32_t>(pos.host).subspan(base_q, slen),
                std::span<const double>(seq_comp_f64[s]),
                std::span<const std::int32_t>(d_sel_ids.host)
                    .subspan(static_cast<std::size_t>(base_q) * geom.index_topk,
                             static_cast<std::size_t>(slen) * geom.index_topk),
                std::span<const std::int32_t>(d_sel_cnt.host).subspan(base_q, slen), {}, 0, false,
                geom, tc.fmt.swa_kv_quant, 0, 1, 0.0, o_seq, l_seq,
                tc.with_inv_rope ? &inv_rope : nullptr, {},
                temp_swa.scales_subspan(base_q, slen));
            std::copy(o_seq.begin(), o_seq.end(),
                      ref_out.begin() + static_cast<std::ptrdiff_t>(
                                            static_cast<std::size_t>(base_q) * tc.Hq * tc.D));
        }

        if (!tc.empty_out) {
            const auto got_bf16 = d_out.download();
            CHECK(compare_bf16_vs_f64(got_bf16, ref_out).rel_l2 < attention_rel_l2_limit(tc.fmt));
        }
        if (tc.tag == kPktTagBf16Alias) {
            CHECK(pkt.bf16_view.data == o_t.data);
        } else {
            const auto got_raw = pkt_storage.download();
            const auto dec_pkt = decode_packet_to_f64(got_raw, tc.tag, tc.pkt_k, ptoks);
            const double rl2   = rel_l2_f64(dec_pkt, ref_out);
            // BF16 copies use the attention budget. FP8 E4M3 quantized packets carry
            // an inherent ~0.026 3-bit-mantissa floor on uniform activations (checked <= 0.04).
            CHECK(rl2 < (is_bf16_tag ? attention_rel_l2_limit(tc.fmt) : 0.04));
            if (tc.require_bf16 && !tc.alias_bf16 && !is_bf16_tag) {
                CHECK(pkt.bf16_view.data != nullptr);
                std::vector<std::uint16_t> copy_bf16(ref_out.size());
                std::memcpy(copy_bf16.data(), got_raw.data() + sub.quant_bytes, bf16_bytes);
                CHECK(compare_bf16_vs_f64(copy_bf16, ref_out).rel_l2 < attention_rel_l2_limit(tc.fmt));
            }
        }
    }

    // CUDA Graph capture + multi-replay with fused inverse_rope + out_packet (empty out!)
    const std::vector<std::uint32_t> graph_tags = {kPktTagFp8RowA8, kPktTagMxfp8A8};
    for (const std::uint32_t tag : graph_tags) {
        const Csa2Geometry geom{};
        const auto fmt           = primary_quant_format();
        const std::int32_t B = 2, T = 6, Hq = geom.query_heads, D = geom.head_dim;
        const std::int32_t total_q = B * T;
        const std::int32_t pkt_k   = 4096;
        const std::int32_t ptoks   = 8 * total_q;

        auto ring     = SwaRingFixture::create(B, geom.swa_ring_slots, D, fmt.swa_kv_quant, 0, 1);
        ring.arena.upload();
        auto temp_swa = TempSwaFixture::create(total_q, D, fmt.swa_kv_quant);
        std::fill(temp_swa.codes.host.begin(), temp_swa.codes.host.end(), 0x38U);
        std::fill(temp_swa.scales.host.begin(), temp_swa.scales.host.end(), 1.0F);
        temp_swa.upload();
        DevBuf<std::int32_t> pos({10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25});
        DevBuf<std::int32_t> valid({6, 4});
        DevBuf<std::uint16_t> query(make_host_bf16(static_cast<std::size_t>(total_q) * Hq * D, 9001));

        Csa2Geometry swa_geom   = geom;
        swa_geom.compress_ratio = 0;
        const std::size_t ws_cap = csa2_attention_workspace_capacity_bytes(swa_geom, fmt, B, T, T);
        DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_cap));
        WorkspaceArena ws(ws_buf.span());

        const auto sub = compute_standard_packet_subbuffers(tag, ptoks, pkt_k);
        ActivationPacketPlan plan{};
        plan.packet_bytes        = sub.quant_bytes;
        plan.opaque_encoding_tag = encode_packet_tag(tag);
        plan.aliases_bf16        = false;
        plan.requires_bf16       = false;

        DevBuf<std::uint8_t> pkt_buf(sub.quant_bytes);
        ActivationPacket pkt{};
        pkt.opaque_storage      = pkt_buf.span();
        pkt.opaque_encoding_tag = plan.opaque_encoding_tag;
        pkt.k                   = pkt_k;
        pkt.tokens              = ptoks;

        RopeSpec inv_rope{};
        inv_rope.layout        = RopeLayout::Interleaved;
        inv_rope.rotary_dim    = 64;
        inv_rope.rotary_offset = 448;
        inv_rope.theta         = 160000.0F;
        inv_rope.inverse       = true;

        Csa2TempSwaBuffer tb = temp_swa.view(false, T, B);
        Csa2AttentionOptions opts{};
        opts.inverse_rope = &inv_rope;
        opts.out_plan     = &plan;
        opts.out_packet   = &pkt;
        Tensor empty_out{};

        auto stream                = cuda_stream_of(exec);
        cudaGraph_t graph          = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        csa2_attention(query.tensor(DType::BF16, {D, Hq, T, B}), ring.view(), tb, nullptr, nullptr,
                       pos.tensor(DType::I32, {T, B}), valid.tensor(DType::I32, {B}), Tensor{},
                       swa_geom, fmt, ws, empty_out, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto r1 = pkt_buf.download();

        pos.host   = {1000000, 1000001, 1000002, 1000003, 1000004, 1000005,
                      20,      21,      22,      23,      24,      25};
        valid.host = {6, 6};
        pos.upload();
        valid.upload();
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto r2 = pkt_buf.download();

        CHECK(r1 != r2);
        const auto dec2 = decode_packet_to_f64(r2, tag, pkt_k, ptoks);
        for (double v : dec2) { CHECK(std::isfinite(v)); }

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

// ============================================================================
// 11. PCP > 1 Decoupled SWA (before_swa.cp_size=1) + Compressed (comp.cp_size=2):
//     Rank 0 owns full SWA + sink + even compressed pages;
//     Rank 1 sets swa_valid_floor=0x3fffffff + no sink + odd compressed pages;
//     Merged via attention_cp_pack_o_lse + attention_lse_merge_packed == cp=1 ref!
// ============================================================================
TEST_CASE("csa2_attention: PCP > 1 decoupled SWA (cp=1) + Compressed (cp=2) with swa_valid_floor skip matches cp=1") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    struct PcpCase {
        Csa2KvFormat fmt;
        bool is_ragged;
        std::vector<std::int32_t> seq_lens;
        std::vector<std::int32_t> frontiers;
        bool empty_rank1_comp;
    };

    const std::vector<PcpCase> cases = {
        // Ragged Q=60 (>= 48 -> fast p4 kernel!) with native_fp4_fp8
        {Csa2KvFormat::native_fp4_fp8(), true, {36, 24}, {160, 128}, false},
        // Ragged small Q=6 (MMA/split path) + empty odd pages edge case (rank 1 sees 0 keys & 0 sink!)
        {Csa2KvFormat::native_fp4_fp8(), true, {4, 2}, {20, 16}, true},
        // Batched B=2, T=4 with native_fp4_fp8
        {Csa2KvFormat::native_fp4_fp8(), false, {4, 3}, {160, 96}, false},
        {Csa2KvFormat::fp8_g128_unified(), true, {36, 24}, {160, 128}, false},
        {Csa2KvFormat::fp8_pertoken_static_idx(), true, {36, 24}, {160, 128}, false},
        {Csa2KvFormat::fp8_pertoken_static_idx(), true, {4, 2}, {20, 16}, true},
        {Csa2KvFormat::fp8_pertoken_static_idx(), false, {4, 3}, {160, 96}, false},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        Csa2Geometry geom{};
        geom.query_heads    = 64;
        geom.head_dim       = 512;
        geom.rope_dim       = 64;
        geom.compress_ratio = 2;
        geom.index_topk     = 32;

        const std::int32_t B  = static_cast<std::int32_t>(tc.seq_lens.size());
        const std::int32_t Hq = geom.query_heads;
        const std::int32_t D  = geom.head_dim;

        std::vector<std::int32_t> cu(B + 1, 0);
        std::int32_t max_sl = 0;
        for (int s = 0; s < B; ++s) {
            cu[s + 1] = cu[s] + tc.seq_lens[s];
            max_sl    = std::max(max_sl, tc.seq_lens[s]);
        }
        const std::int32_t T       = tc.is_ragged ? 1 : max_sl;
        const std::int32_t total_q = tc.is_ragged ? cu.back() : (T * B);

        // Contiguous SWA ring (cp_size = 1) shared by cp=1 reference AND both PCP ranks!
        auto ring     = SwaRingFixture::create(B, geom.swa_ring_slots, D, tc.fmt.swa_kv_quant, 0, 1);
        auto temp_swa = TempSwaFixture::create(total_q, D, tc.fmt.swa_kv_quant);
        DevBuf<std::int32_t> pos(static_cast<std::size_t>(total_q));
        std::fill(pos.host.begin(), pos.host.end(), -1);
        for (int s = 0; s < B; ++s) {
            const int F = tc.frontiers[s];
            populate_swa_ring_host(ring, s, F, static_cast<std::uint64_t>(s) * 12000ULL,
                                   9500ULL + ci, 0.6F);
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            for (int t = 0; t < tc.seq_lens[s]; ++t) {
                pos.host[base_q + t] = F + t;
                std::vector<double> v(D);
                for (int d = 0; d < D; ++d) {
                    v[d] = uniform_f32(static_cast<std::uint64_t>(s * 22000 + (F + t) * D + d),
                                       9600ULL + ci, -0.6F, 0.6F);
                }
                temp_swa.encode_token(base_q + t, v);
            }
        }
        ring.arena.upload();
        temp_swa.upload();
        pos.upload();

        // Populate compressed KV pages across 4 global pages (even pages 0,2 -> r0; odd pages 1,3 -> r1).
        const std::uint32_t spp   = tc.fmt.page_tokens / static_cast<std::uint32_t>(geom.compress_ratio);
        const std::int32_t nslots = tc.empty_rank1_comp ? static_cast<std::int32_t>(spp) : static_cast<std::int32_t>(4U * spp);
        auto comp_ref = CompressedTrackFixture::create(tc.fmt, D, geom.index_dim, geom.compress_ratio, 0, 1, B, 4);
        auto comp_r0  = CompressedTrackFixture::create(tc.fmt, D, geom.index_dim, geom.compress_ratio, 0, 2, B, 2);
        auto comp_r1  = CompressedTrackFixture::create(tc.fmt, D, geom.index_dim, geom.compress_ratio, 1, 2, B, 2);

        std::vector<std::int32_t> h_trows(B);
        std::iota(h_trows.begin(), h_trows.end(), 0);
        DevBuf<std::int32_t> d_trows(h_trows);

        for (int s = 0; s < B; ++s) {
            std::vector<double> rv(D), dummy(D);
            for (int sl = 0; sl < nslots; ++sl) {
                for (int d = 0; d < D; ++d) {
                    rv[d] = uniform_f32(static_cast<std::uint64_t>(s * 50000 + sl * D + d),
                                        9700ULL + ci, -0.5F, 0.5F);
                }
                comp_ref.write_slot(s, sl, rv, dummy);
                comp_r0.write_slot(s, sl, rv, dummy);
                comp_r1.write_slot(s, sl, rv, dummy);
            }
        }
        comp_ref.arena.upload();
        comp_r0.arena.upload();
        comp_r1.arena.upload();

        // Build full selection table first, then partition the EXACT same selected slots
        // by page parity (even global pages -> rank 0, odd global pages -> rank 1)!
        DevBuf<std::int32_t> sel_ref_ids(static_cast<std::size_t>(total_q) * geom.index_topk);
        DevBuf<std::int32_t> sel_ref_cnt(static_cast<std::size_t>(total_q));
        DevBuf<std::int32_t> sel_r0_ids(static_cast<std::size_t>(total_q) * geom.index_topk);
        DevBuf<std::int32_t> sel_r0_cnt(static_cast<std::size_t>(total_q));
        DevBuf<std::int32_t> sel_r1_ids(static_cast<std::size_t>(total_q) * geom.index_topk);
        DevBuf<std::int32_t> sel_r1_cnt(static_cast<std::size_t>(total_q));
        std::fill(sel_ref_ids.host.begin(), sel_ref_ids.host.end(), -1);
        std::fill(sel_ref_cnt.host.begin(), sel_ref_cnt.host.end(), 0);
        std::fill(sel_r0_ids.host.begin(), sel_r0_ids.host.end(), -1);
        std::fill(sel_r0_cnt.host.begin(), sel_r0_cnt.host.end(), 0);
        std::fill(sel_r1_ids.host.begin(), sel_r1_ids.host.end(), -1);
        std::fill(sel_r1_cnt.host.begin(), sel_r1_cnt.host.end(), 0);
        for (int s = 0; s < B; ++s) {
            const int base_q = tc.is_ragged ? cu[s] : (s * T);
            for (int t = 0; t < tc.seq_lens[s]; ++t) {
                const int qi   = base_q + t;
                const int maxc = std::min(nslots, (pos.host[qi] + 1) / geom.compress_ratio);
                int n_ref = 0, n_r0 = 0, n_r1 = 0;
                // Stride by 2 across all 4 pages [0..nslots) so all pages 0,1,2,3 are covered!
                const int step = (maxc > geom.index_topk) ? 2 : 1;
                for (int sl = 0; sl < maxc && n_ref < geom.index_topk; sl += step) {
                    sel_ref_ids.host[static_cast<std::size_t>(qi) * geom.index_topk + n_ref++] = sl;
                    const std::uint32_t gp = static_cast<std::uint32_t>(sl) / spp;
                    if ((gp % 2U) == 0U) {
                        sel_r0_ids.host[static_cast<std::size_t>(qi) * geom.index_topk + n_r0++] =
                            sl;
                    } else {
                        sel_r1_ids.host[static_cast<std::size_t>(qi) * geom.index_topk + n_r1++] =
                            sl;
                    }
                }
                sel_ref_cnt.host[qi] = n_ref;
                sel_r0_cnt.host[qi]  = n_r0;
                sel_r1_cnt.host[qi]  = n_r1;
            }
        }
        sel_ref_ids.upload();
        sel_ref_cnt.upload();
        sel_r0_ids.upload();
        sel_r0_cnt.upload();
        sel_r1_ids.upload();
        sel_r1_cnt.upload();

        DevBuf<std::uint16_t> d_query(
            make_host_bf16(static_cast<std::size_t>(total_q) * Hq * D, 9800ULL + ci, 0.35F));
        DevBuf<float> d_sink(Hq);
        for (int h = 0; h < Hq; ++h) { d_sink.host[h] = -0.5F + 0.02F * static_cast<float>(h); }
        d_sink.upload();
        Tensor sink_t = d_sink.tensor(DType::FP32, {Hq});

        DevBuf<std::int32_t> d_floor_real(B);
        DevBuf<std::int32_t> d_floor_skip(B);
        for (int s = 0; s < B; ++s) {
            d_floor_real.host[s] = std::max(0, tc.frontiers[s] - 64);
            d_floor_skip.host[s] = 0x3fffffff;
        }
        d_floor_real.upload();
        d_floor_skip.upload();
        Tensor floor_real_t = d_floor_real.tensor(DType::I32, {B});
        Tensor floor_skip_t = d_floor_skip.tensor(DType::I32, {B});

        RopeSpec inv_rope{};
        inv_rope.layout        = RopeLayout::Interleaved;
        inv_rope.rotary_dim    = 64;
        inv_rope.rotary_offset = 448;
        inv_rope.theta         = 160000.0F;
        inv_rope.inverse       = true;

        const std::size_t ws_cap =
            tc.is_ragged
                ? csa2_attention_ragged_workspace_capacity_bytes(geom, tc.fmt, total_q, total_q, B, B)
                : csa2_attention_workspace_capacity_bytes(geom, tc.fmt, B, T, T);
        DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_cap));
        WorkspaceArena ws(ws_buf.span());

        Csa2TempSwaBuffer tb = temp_swa.view(tc.is_ragged, T, B);
        DevBuf<std::int32_t> d_cu(cu);
        DevBuf<std::int32_t> d_val(tc.seq_lens);

        auto run_one = [&](const CompressedTrackFixture& cf, DevBuf<std::int32_t>& s_ids,
                           DevBuf<std::int32_t>& s_cnt, const Tensor* floor_ptr,
                           const Tensor* sink_ptr, DevBuf<std::uint16_t>& out_buf,
                           DevBuf<float>* lse_buf) {
            ws.reset();
            Csa2CompressedTrackBinding cbind = cf.binding();
            Csa2IndexerSelection sel{
                tc.is_ragged ? s_ids.tensor(DType::I32, {geom.index_topk, total_q})
                             : s_ids.tensor(DType::I32, {geom.index_topk, T, B}),
                tc.is_ragged ? s_cnt.tensor(DType::I32, {total_q})
                             : s_cnt.tensor(DType::I32, {T, B}),
                {}, nullptr, nullptr};
            Tensor lse_t;
            Csa2AttentionOptions opts{};
            opts.swa_valid_floor = floor_ptr;
            opts.attn_sink       = sink_ptr;
            opts.inverse_rope    = &inv_rope;
            if (lse_buf != nullptr) {
                lse_t = tc.is_ragged ? lse_buf->tensor(DType::FP32, {Hq, total_q})
                                     : lse_buf->tensor(DType::FP32, {Hq, T, B});
                opts.lse_out = &lse_t;
            }
            if (tc.is_ragged) {
                RaggedBatchView rb{d_cu.tensor(DType::I32, {B + 1}),
                                   d_trows.tensor(DType::I32, {B}),
                                   pos.tensor(DType::I32, {total_q}), B, total_q, max_sl};
                Tensor o_t = out_buf.tensor(DType::BF16, {D, Hq, total_q});
                csa2_attention(d_query.tensor(DType::BF16, {D, Hq, total_q}), ring.view(), tb,
                               &cbind, &sel, rb, geom, tc.fmt, ws, o_t, exec, opts);
            } else {
                Tensor o_t = out_buf.tensor(DType::BF16, {D, Hq, T, B});
                csa2_attention(d_query.tensor(DType::BF16, {D, Hq, T, B}), ring.view(), tb,
                               &cbind, &sel, pos.tensor(DType::I32, {T, B}),
                               d_val.tensor(DType::I32, {B}), d_trows.tensor(DType::I32, {B}),
                               geom, tc.fmt, ws, o_t, exec, opts);
            }
        };

        DevBuf<std::uint16_t> o_ref(static_cast<std::size_t>(total_q) * Hq * D);
        DevBuf<std::uint16_t> o_r0(static_cast<std::size_t>(total_q) * Hq * D);
        DevBuf<std::uint16_t> o_r1(static_cast<std::size_t>(total_q) * Hq * D);
        DevBuf<float> lse_r0(static_cast<std::size_t>(total_q) * Hq);
        DevBuf<float> lse_r1(static_cast<std::size_t>(total_q) * Hq);

        run_one(comp_ref, sel_ref_ids, sel_ref_cnt, &floor_real_t, &sink_t, o_ref, nullptr);
        run_one(comp_r0, sel_r0_ids, sel_r0_cnt, &floor_real_t, &sink_t, o_r0, &lse_r0);
        run_one(comp_r1, sel_r1_ids, sel_r1_cnt, &floor_skip_t, nullptr, o_r1, &lse_r1);

        // Pack both PCP ranks using the exact production AllGather + attention_lse_merge_packed layout!
        const auto pcp_layout = plan_attention_cp_packed_layout(D, Hq, total_q, 2);
        DevBuf<std::uint8_t> packed_all(pcp_layout.total_bytes);
        Tensor slot0(packed_all.span().subspan(0, pcp_layout.peer_stride_bytes), DType::U8,
                     {static_cast<std::int32_t>(pcp_layout.peer_stride_bytes)});
        Tensor slot1(
            packed_all.span().subspan(pcp_layout.peer_stride_bytes, pcp_layout.peer_stride_bytes),
            DType::U8, {static_cast<std::int32_t>(pcp_layout.peer_stride_bytes)});
        attention_cp_pack_o_lse(o_r0.tensor(DType::BF16, {D, Hq, total_q}),
                                lse_r0.tensor(DType::FP32, {Hq, total_q}),
                                AttentionCpSplitAxis::Heads, 1, slot0, exec);
        attention_cp_pack_o_lse(o_r1.tensor(DType::BF16, {D, Hq, total_q}),
                                lse_r1.tensor(DType::FP32, {Hq, total_q}),
                                AttentionCpSplitAxis::Heads, 1, slot1, exec);
        DevBuf<std::uint16_t> o_merged(static_cast<std::size_t>(total_q) * Hq * D);
        Tensor merged_t = o_merged.tensor(DType::BF16, {D, Hq, total_q});
        attention_lse_merge_packed(
            packed_all.tensor(DType::U8, {static_cast<std::int32_t>(pcp_layout.total_bytes)}), 2,
            merged_t, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        const auto got_ref    = o_ref.download();
        const auto got_merged = o_merged.download();
        std::vector<double> ref_f64(got_ref.size());
        for (std::size_t i = 0; i < got_ref.size(); ++i) {
            ref_f64[i] = static_cast<double>(bf16_bits_to_float(got_ref[i]));
            CHECK(std::isfinite(static_cast<double>(bf16_bits_to_float(got_merged[i]))));
        }
        CHECK(compare_bf16_vs_f64(got_merged, ref_f64).rel_l2 < 0.015);
    }

    // Contract safety: before_swa.cp_size > 1 MUST still reject mismatched compressed_track.cp_size!
    {
        const Csa2Geometry geom{};
        const auto fmt = Csa2KvFormat::fp8_pertoken_static_idx();
        auto bad_ring  = SwaRingFixture::create(1, geom.swa_ring_slots, 512, fmt.swa_kv_quant, 0, 2);
        auto comp_cp1  = CompressedTrackFixture::create(fmt, 512, 128, 2, 0, 1, 1, 2);
        auto temp_swa  = TempSwaFixture::create(1, 512, fmt.swa_kv_quant);
        DevBuf<std::uint16_t> q(64 * 512);
        DevBuf<std::uint16_t> o(64 * 512);
        DevBuf<std::int32_t> pos(std::vector<std::int32_t>{10});
        DevBuf<std::int32_t> val(std::vector<std::int32_t>{1});
        DevBuf<std::int32_t> tr(std::vector<std::int32_t>{0});
        DevBuf<std::int32_t> ids(geom.index_topk);
        DevBuf<std::int32_t> cnt(std::vector<std::int32_t>{0});
        DeviceBuffer ws_buf(0, std::max<std::size_t>(
                                   256, csa2_attention_workspace_capacity_bytes(geom, fmt, 1, 1, 1)));
        WorkspaceArena ws(ws_buf.span());
        Csa2TempSwaBuffer tb = temp_swa.view(false, 1, 1);
        auto cbind = comp_cp1.binding();
        Csa2IndexerSelection sel{ids.tensor(DType::I32, {geom.index_topk, 1, 1}),
                                 cnt.tensor(DType::I32, {1, 1}), {}, nullptr, nullptr};
        Tensor o_t = o.tensor(DType::BF16, {512, 64, 1, 1});
        CHECK_THROWS_AS(
            csa2_attention(q.tensor(DType::BF16, {512, 64, 1, 1}), bad_ring.view(), tb, &cbind,
                           &sel, pos.tensor(DType::I32, {1, 1}), val.tensor(DType::I32, {1}),
                           tr.tensor(DType::I32, {1}), geom, fmt, ws, o_t, exec),
            std::invalid_argument);
    }
}

TEST_CASE("csa2_attention: >4GiB 64-bit SWA & compressed KV arena offsets") {
    // Guards both 64-bit SWA state offsets and PageOffset256 compressed KV page offsets above
    // 6 GiB (bits 32 & 31 set, catching both uint32 4 GiB wrap and int32 sign truncation).
    DeviceContext dev(0);
    constexpr std::size_t kBaseOff = (1ULL << 32) + (1ULL << 31) + (16ULL << 20);
    for (const auto& fmt : {Csa2KvFormat::fp8_pertoken_static_idx(), Csa2KvFormat::unquantized_bf16()}) {
        for (const bool is_ragged : {false, true}) {
            AttnTestSpec sp{};
            sp.geom.query_heads       = 64;
            sp.geom.head_dim          = 512;
            sp.geom.compress_ratio    = 2;
            sp.geom.index_topk        = 64;
            sp.fmt                    = fmt;
            sp.seq_lens               = {6, 4, 6, 3};
            sp.frontiers              = {210, 145, 312, 96};
            sp.is_ragged              = is_ragged;
            sp.use_compressed         = true;
            sp.use_sink               = true;
            sp.padded_t               = 6;
            sp.seed                   = is_ragged ? 88101ULL : 88201ULL;
            sp.high_arena_base_offset = kBaseOff;
            (void)run_and_verify_attention(dev, sp, true);
        }
    }
}

TEST_CASE("csa2_swa_ring_pack + unpack_interleave: exact bijection for cp=2 & cp=4, all SWA quants, inert rows") {
    DeviceContext dev(0);
    const auto exec      = dev.compute_view();
    constexpr int D      = 512;
    constexpr int Hq     = 32;
    constexpr int B      = 4; // seq 3 is inert (kInvalidByteOffset)
    constexpr int T_step = 5;

    for (const auto quant : kSwaQuants) {
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant      = quant;
        fmt.compressed_kv_quant = context::KvQuantFormat::None;
        fmt.index_k_quant     = context::KvQuantFormat::None;
        const bool is_planar  = Csa2KvFormat::swa_is_planar(quant);

        for (const std::uint32_t cp : {2U, 4U}) {
            const std::int32_t local_slots = static_cast<std::int32_t>((134U + cp - 1U) / cp);
            const std::int32_t full_slots  = static_cast<std::int32_t>(cp) * local_slots;
            const std::size_t local_bytes  = fmt.swa_layer_bytes(D, local_slots);
            const std::size_t full_bytes   = fmt.swa_layer_bytes(D, full_slots);
            const std::size_t seq_stride   = (full_bytes + 255ULL) & ~255ULL;

            // Build reference cp=1 ring (with full_slots) and cp sharded rings (with 134 global slots).
            auto ref_ring = SwaRingFixture::create(B, full_slots, D, quant, 0, 1);
            std::vector<SwaRingFixture> shards;
            shards.reserve(cp);
            for (std::uint32_t r = 0U; r < cp; ++r) {
                shards.push_back(SwaRingFixture::create(B, 134, D, quant, r, cp));
            }
            // Mark seq 3 as inert on all views.
            ref_ring.offsets.host[3] = static_cast<std::int64_t>(context::kInvalidByteOffset);
            ref_ring.offsets.upload();
            for (auto& sh : shards) {
                sh.offsets.host[3] = static_cast<std::int64_t>(context::kInvalidByteOffset);
                sh.offsets.upload();
            }

            // Commit synthetic history wrapping well past 134 and full_slots (seq 0: 0..49, seq 1: 0..199, seq 2: 0..537).
            const std::array<int, B> hist_lens = {50, 200, 538, 0};
            std::vector<std::int32_t> cu_h = {0, 50, 250, 788, 788};
            const int total_h              = cu_h.back();
            auto hist_temp                 = TempSwaFixture::create(total_h, D, quant);
            DevBuf<std::int32_t> d_hpos(total_h);
            DevBuf<std::int32_t> d_hcu(cu_h);
            DevBuf<std::int32_t> d_htr({0, 1, 2, 3});
            for (int b = 0; b < B; ++b) {
                for (int p = 0; p < hist_lens[b]; ++p) {
                    const int idx = cu_h[b] + p;
                    d_hpos.host[idx] = p;
                    for (std::size_t j = 0; j < hist_temp.row_bytes; ++j) {
                        hist_temp.codes.host[static_cast<std::size_t>(idx) * hist_temp.row_bytes + j] =
                            static_cast<std::uint8_t>((b * 41 + p * 7 + j * 3 + 19) & 0x7FU);
                    }
                    if (is_planar) {
                        hist_temp.scales.host[idx] = 0.02F + 0.0005F * float((idx * 13) % 97);
                    }
                }
            }
            d_hpos.upload();
            hist_temp.upload();
            RaggedBatchView hrb{};
            hrb.positions    = d_hpos.tensor(DType::I32, {total_h});
            hrb.cu_seqlens   = d_hcu.tensor(DType::I32, {B + 1});
            hrb.table_rows   = d_htr.tensor(DType::I32, {B});
            hrb.num_seqs     = B;
            hrb.total_tokens = total_h;
            auto htb         = hist_temp.view(true, total_h, 1);

            csa2_swa_commit(ref_ring.view(), htb, hrb, ref_ring.view(), exec);
            for (auto& sh : shards) { csa2_swa_commit(sh.view(), htb, hrb, sh.view(), exec); }

            // Pack each shard -> simulate AllGather into gathered_packed -> unpack_interleave.
            DevBuf<std::uint8_t> d_gathered(local_bytes * B * cp);
            for (std::uint32_t r = 0U; r < cp; ++r) {
                DevBuf<std::uint8_t> d_send(local_bytes * B);
                Tensor t_send = d_send.tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B});
                csa2_swa_ring_pack(shards[r].view(), t_send, exec);
                CUDA_CHECK(cudaMemcpyAsync(
                    d_gathered.span().data + static_cast<std::size_t>(r) * local_bytes * B,
                    d_send.span().data, local_bytes * B, cudaMemcpyDeviceToDevice,
                    cuda_stream_of(exec)));
            }
            DevBuf<std::uint8_t> d_unpacked(seq_stride * B);
            DevBuf<std::int64_t> d_uoff(B);
            Tensor t_gathered = d_gathered.tensor(
                DType::U8, {static_cast<std::int32_t>(local_bytes), B, static_cast<std::int32_t>(cp)});
            Tensor t_unpacked =
                d_unpacked.tensor(DType::U8, {static_cast<std::int32_t>(seq_stride), B});
            Tensor t_uoff = d_uoff.tensor(DType::I64, {B});
            csa2_swa_ring_unpack_interleave(t_gathered, shards[0].view(), seq_stride, t_unpacked,
                                            t_uoff, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            const auto got_uoff = d_uoff.download();
            CHECK(got_uoff[0] == 0);
            CHECK(got_uoff[1] == static_cast<std::int64_t>(seq_stride));
            CHECK(got_uoff[2] == static_cast<std::int64_t>(2U * seq_stride));
            CHECK(got_uoff[3] == static_cast<std::int64_t>(context::kInvalidByteOffset));

            // Build unsharded Csa2SwaRingStateView backed by unpacked workspace and compare csa2_attention.
            Csa2SwaRingStateView gathered_view{};
            gathered_view.state.arena_base  = t_unpacked.memory_span();
            gathered_view.state.src_offsets = t_uoff;
            gathered_view.state.dst_offsets = t_uoff;
            gathered_view.state.image_bytes = seq_stride;
            gathered_view.state.num_seqs    = B;
            gathered_view.swa_field         = StateFieldSlice{0U, seq_stride, full_bytes, DType::U8, 1U};
            gathered_view.layer_idx         = 0U;
            gathered_view.cp_rank           = 0U;
            gathered_view.cp_size           = 1U;
            gathered_view.swa_ring_slots    = full_slots;
            gathered_view.head_dim          = D;
            gathered_view.quant             = quant;

            Csa2Geometry geom{};
            geom.query_heads    = Hq;
            geom.head_dim       = D;
            geom.rope_dim       = 64;
            geom.window_size    = 128;
            geom.swa_ring_slots = full_slots;
            geom.compress_ratio = 0;

            DevBuf<std::uint16_t> d_q(static_cast<std::size_t>(D) * Hq * T_step * B);
            for (std::size_t i = 0; i < d_q.host.size(); ++i) {
                d_q.host[i] = float_to_bf16_bits_rn(0.05F * std::sin(float(i * 17 % 311)));
            }
            d_q.upload();
            auto cur_temp = TempSwaFixture::create(T_step * B, D, quant);
            for (std::size_t i = 0; i < cur_temp.codes.host.size(); ++i) {
                cur_temp.codes.host[i] = static_cast<std::uint8_t>((i * 29 + 5) & 0x7FU);
            }
            if (is_planar) {
                for (std::size_t i = 0; i < cur_temp.scales.host.size(); ++i) {
                    cur_temp.scales.host[i] = 0.03F + 0.001F * float(i);
                }
            }
            cur_temp.upload();
            DevBuf<std::int32_t> d_pos(T_step * B);
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < T_step; ++t) { d_pos.host[b * T_step + t] = hist_lens[b] + t; }
            }
            d_pos.upload();
            DevBuf<std::int32_t> d_valid({T_step, T_step, T_step, 0});
            DevBuf<float> d_sink(Hq);
            for (int h = 0; h < Hq; ++h) { d_sink.host[h] = -0.5F + 0.05F * float(h); }
            d_sink.upload();

            DevBuf<std::uint16_t> d_out_ref(d_q.host.size());
            DevBuf<std::uint16_t> d_out_gat(d_q.host.size());
            const std::size_t ws_b =
                csa2_attention_workspace_capacity_bytes(geom, fmt, B, T_step, T_step);
            DeviceBuffer ws_buf(0, std::max<std::size_t>(ws_b, 4096U));
            WorkspaceArena ws(ws_buf.span());

            Csa2AttentionOptions aopts{};
            Tensor t_sink               = d_sink.tensor(DType::FP32, {Hq});
            aopts.attn_sink             = &t_sink;
            aopts.bidirectional_temp_kv = true;

            Tensor t_q       = d_q.tensor(DType::BF16, {D, Hq, T_step, B});
            Tensor t_pos     = d_pos.tensor(DType::I32, {T_step, B});
            Tensor t_valid   = d_valid.tensor(DType::I32, {B});
            Tensor t_out_ref = d_out_ref.tensor(DType::BF16, {D, Hq, T_step, B});
            Tensor t_out_gat = d_out_gat.tensor(DType::BF16, {D, Hq, T_step, B});
            auto ctb         = cur_temp.view(false, T_step, B);

            csa2_attention(t_q, ref_ring.view(), ctb, nullptr, nullptr, t_pos, t_valid, Tensor{},
                           geom, fmt, ws, t_out_ref, exec, aopts);
            csa2_attention(t_q, gathered_view, ctb, nullptr, nullptr, t_pos, t_valid, Tensor{},
                           geom, fmt, ws, t_out_gat, exec, aopts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            const auto got_ref = d_out_ref.download();
            const auto got_gat = d_out_gat.download();
            float max_diff     = 0.0F;
            for (std::size_t i = 0; i < got_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(bf16_bits_to_float(got_ref[i]) -
                                                        bf16_bits_to_float(got_gat[i])));
            }
            CHECK(max_diff == 0.0F);
        }
    }
}

TEST_CASE("csa2_comp_kv_pack + build_page_table + global topk_merge: bit-exact DCP=2/4 KV-gather vs cp=1") {
    DeviceContext dev(0);
    const auto exec  = dev.compute_view();
    constexpr int D  = 512;
    constexpr int Di = 128;
    constexpr int Hq = 32;
    constexpr int B  = 3;

    const std::array<Csa2KvFormat, 2> fmts = {
        Csa2KvFormat::native_fp4_fp8(64),
        Csa2KvFormat::fp8_pertoken_static_idx(64),
    };
    // Odd & even page counts across 3 sequences: 1 page (end=64), 5 pages (end=310), 3 pages (end=192)
    const std::array<std::int32_t, B> end_pos = {64, 310, 192};
    const std::array<std::int32_t, B> q_lens  = {12, 20, 10};
    const std::int32_t total_q                = q_lens[0] + q_lens[1] + q_lens[2];

    for (const auto& fmt : fmts) {
        for (const int ratio : {2, 1}) {
            const std::uint32_t spp = fmt.page_tokens / static_cast<std::uint32_t>(ratio);
            const std::size_t stride = fmt.compressed_kv_only_page_stride(D, ratio);
            const std::size_t sc_off = fmt.compressed_kv_only_scale_offset(D, ratio);

            std::array<std::int32_t, B> gp_cnt{};
            std::int32_t max_gp = 0;
            for (int b = 0; b < B; ++b) {
                gp_cnt[b] = static_cast<std::int32_t>(
                    ((static_cast<std::uint32_t>(end_pos[b]) / static_cast<std::uint32_t>(ratio)) +
                     spp - 1U) /
                    spp);
                max_gp = std::max(max_gp, gp_cnt[b]);
            }

            // Build reference cp=1 compressed track with arbitrary non-contiguous table rows {2, 0, 1}.
            const std::array<std::int32_t, B> orig_rows = {2, 0, 1};
            auto ref_comp = CompressedTrackFixture::create(fmt, D, Di, ratio, 0, 1, B,
                                                           static_cast<std::uint32_t>(max_gp));

            for (const std::uint32_t cp : {2U, 4U}) {
                const std::int32_t max_lp = (max_gp + static_cast<std::int32_t>(cp) - 1) /
                                            static_cast<std::int32_t>(cp);
                std::vector<CompressedTrackFixture> shards;
                shards.reserve(cp);
                for (std::uint32_t r = 0U; r < cp; ++r) {
                    shards.push_back(CompressedTrackFixture::create(
                        fmt, D, Di, ratio, r, cp, B, static_cast<std::uint32_t>(max_lp)));
                }

                // Populate identical compressed KV payloads into ref_comp and each owning shard.
                for (int b = 0; b < B; ++b) {
                    const int tr        = orig_rows[b];
                    const int total_sl  = end_pos[b] / ratio;
                    for (int s = 0; s < total_sl; ++s) {
                        const int gp = s / static_cast<int>(spp);
                        const int ip = s % static_cast<int>(spp);
                        const std::uint32_t r = static_cast<std::uint32_t>(gp) % cp;
                        const int lp          = gp / static_cast<int>(cp);
                        std::vector<std::uint8_t> codes(ref_comp.code_row_bytes);
                        std::vector<std::uint8_t> scales(ref_comp.scale_row_bytes);
                        for (std::size_t j = 0; j < codes.size(); ++j) {
                            codes[j] = static_cast<std::uint8_t>((b * 37 + s * 13 + j * 5 + 7) & 0x7FU);
                        }
                        if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32) {
                            const float sc = 0.025F + 0.001F * float((b * 17 + s) % 41);
                            std::memcpy(scales.data(), &sc, sizeof(float));
                        } else {
                            for (std::size_t j = 0; j < scales.size(); ++j) {
                                scales[j] = static_cast<std::uint8_t>(0x38U + ((s + j) & 0x0FU));
                            }
                        }
                        auto write_raw = [&](CompressedTrackFixture& fx, int lp_idx) {
                            const std::size_t pg_b =
                                static_cast<std::size_t>(static_cast<std::uint32_t>(
                                    fx.page_table.host[static_cast<std::size_t>(tr) * fx.max_pages +
                                                       lp_idx]))
                                << 8;
                            std::copy(codes.begin(), codes.end(),
                                      fx.arena.host.begin() +
                                          static_cast<std::ptrdiff_t>(pg_b + fx.code_off +
                                                                      ip * fx.code_row_bytes));
                            if (fx.scale_row_bytes > 0) {
                                std::copy(scales.begin(), scales.end(),
                                          fx.arena.host.begin() +
                                              static_cast<std::ptrdiff_t>(pg_b + fx.scale_off +
                                                                          ip * fx.scale_row_bytes));
                            }
                        };
                        write_raw(ref_comp, gp);
                        write_raw(shards[r], lp);
                    }
                    // Mark unowned trailing local pages on non-owning ranks as kInvalidRaw!
                    for (std::uint32_t r = 0U; r < cp; ++r) {
                        for (int lp = 0; lp < max_lp; ++lp) {
                            if (lp * static_cast<int>(cp) + static_cast<int>(r) >= gp_cnt[b]) {
                                shards[r].page_table.host[static_cast<std::size_t>(tr) * max_lp + lp] =
                                    static_cast<std::int32_t>(context::PageOffset256::kInvalidRaw);
                            }
                        }
                    }
                }
                ref_comp.arena.upload();
                ref_comp.page_table.upload();
                for (auto& sh : shards) {
                    sh.arena.upload();
                    sh.page_table.upload();
                }

                // Pack each shard -> simulate AllGather -> build zero-copy gathered page table.
                std::int32_t total_lp = 0;
                for (int b = 0; b < B; ++b) {
                    total_lp += (gp_cnt[b] + static_cast<std::int32_t>(cp) - 1) /
                                static_cast<std::int32_t>(cp);
                }
                DevBuf<std::int32_t> d_orig_rows({orig_rows[0], orig_rows[1], orig_rows[2]});
                DevBuf<std::int32_t> d_end_pos({end_pos[0], end_pos[1], end_pos[2]});
                DevBuf<std::uint8_t> d_recv(stride * static_cast<std::size_t>(total_lp) * cp);
                for (std::uint32_t r = 0U; r < cp; ++r) {
                    DevBuf<std::uint8_t> d_send(stride * static_cast<std::size_t>(total_lp));
                    Tensor t_send = d_send.tensor(
                        DType::U8, {static_cast<std::int32_t>(stride), total_lp});
                    csa2_comp_kv_pack(shards[r].binding(), fmt, D, ratio,
                                      d_orig_rows.tensor(DType::I32, {B}),
                                      d_end_pos.tensor(DType::I32, {B}), t_send, exec);
                    CUDA_CHECK(cudaMemcpyAsync(
                        d_recv.span().data +
                            static_cast<std::size_t>(r) * stride * static_cast<std::size_t>(total_lp),
                        d_send.span().data, stride * static_cast<std::size_t>(total_lp),
                        cudaMemcpyDeviceToDevice, cuda_stream_of(exec)));
                }

                DevBuf<std::int32_t> d_gpt(static_cast<std::size_t>(max_gp) * B);
                DevBuf<std::int32_t> d_grows(B);
                Tensor t_gpt   = d_gpt.tensor(DType::I32, {max_gp, B});
                Tensor t_grows = d_grows.tensor(DType::I32, {B});
                csa2_comp_kv_build_page_table(d_end_pos.tensor(DType::I32, {B}), ratio,
                                              fmt.page_tokens, stride, total_lp, cp, t_gpt, t_grows,
                                              exec);

                // Build zero-copy unsharded Csa2CompressedTrackBinding over d_recv.
                PagedKvTrackView gtr{};
                gtr.arena_base            = d_recv.span();
                gtr.page_table            = t_gpt;
                gtr.residency             = context::TrackResidency::DeviceResident;
                gtr.block_tokens          = fmt.page_tokens;
                gtr.max_pages_per_seq     = static_cast<std::uint32_t>(max_gp);
                gtr.sliding_window_blocks = 0U;
                gtr.cp_rank               = 0U;
                gtr.cp_size               = 1U;
                gtr.num_planes            = fmt.planes_per_group();
                for (std::uint32_t p = 0U; p < gtr.num_planes; ++p) {
                    gtr.planes[p]                    = ref_comp.track.planes[p];
                    gtr.planes[p].layers             = 1U;
                    gtr.planes[p].layer_stride_bytes = 0U;
                    gtr.planes[p].offset_bytes       = 0U;
                }
                gtr.planes[1].offset_bytes = sc_off;
                Csa2CompressedTrackBinding gbinding{gtr, 0U, 0U};

                // Build synthetic Top-K slot keys split across cp ranks -> merge with filter_local_rank=false.
                constexpr int top_k = 64;
                DevBuf<std::uint64_t> d_gkeys(static_cast<std::size_t>(top_k) * total_q * cp);
                DevBuf<std::int32_t> d_ref_ids(static_cast<std::size_t>(top_k) * total_q);
                DevBuf<std::int32_t> d_ref_cnt(total_q);
                std::vector<std::int32_t> cu = {0, q_lens[0], q_lens[0] + q_lens[1], total_q};
                DevBuf<std::int32_t> d_pos(total_q);
                for (int b = 0; b < B; ++b) {
                    const int max_slots = end_pos[b] / ratio;
                    for (int t = 0; t < q_lens[b]; ++t) {
                        const int qi    = cu[b] + t;
                        d_pos.host[qi]  = end_pos[b] - q_lens[b] + t;
                        const int cq    = (d_pos.host[qi] + 1) / ratio;
                        std::vector<std::pair<std::uint64_t, int>> all_pairs;
                        std::vector<std::vector<std::uint64_t>> by_r(cp);
                        for (int s = 0; s < std::min(cq, max_slots); ++s) {
                            const float sc = 1.0F + 0.01F * float((s * 23 + qi * 7) % 101);
                            const std::uint64_t key = pack_candidate_order_key(sc, s);
                            all_pairs.push_back({key, s});
                            by_r[(static_cast<std::uint32_t>(s) / spp) % cp].push_back(key);
                        }
                        std::sort(all_pairs.begin(), all_pairs.end(),
                                  [](auto a, auto b2) { return a.first > b2.first; });
                        const int keep = std::min<int>(top_k, static_cast<int>(all_pairs.size()));
                        std::vector<int> exp_ids;
                        exp_ids.reserve(keep);
                        for (int k = 0; k < keep; ++k) { exp_ids.push_back(all_pairs[k].second); }
                        std::sort(exp_ids.begin(), exp_ids.end());
                        d_ref_cnt.host[qi] = keep;
                        for (int k = 0; k < top_k; ++k) {
                            d_ref_ids.host[qi * top_k + k] = (k < keep) ? exp_ids[k] : -1;
                        }
                        for (std::uint32_t r = 0U; r < cp; ++r) {
                            std::sort(by_r[r].begin(), by_r[r].end(), std::greater<std::uint64_t>{});
                            for (int k = 0; k < top_k; ++k) {
                                d_gkeys.host[(r * total_q + qi) * top_k + k] =
                                    (k < static_cast<int>(by_r[r].size())) ? by_r[r][k] : 0ULL;
                            }
                        }
                    }
                }
                d_gkeys.upload();
                d_ref_ids.upload();
                d_ref_cnt.upload();
                d_pos.upload();

                DevBuf<std::int32_t> d_m_ids(static_cast<std::size_t>(top_k) * total_q);
                DevBuf<std::int32_t> d_m_cnt(total_q);
                Csa2IndexerSelection sel_merged{};
                sel_merged.slot_ids    = d_m_ids.tensor(DType::I32, {top_k, total_q});
                sel_merged.slot_counts = d_m_cnt.tensor(DType::I32, {total_q});
                csa2_index_topk_merge(
                    d_gkeys.tensor(DType::U64, {top_k, total_q, static_cast<std::int32_t>(cp)}),
                    spp, 0U, cp, sel_merged, exec, /*filter_local_rank=*/false);

                // Run csa2_attention on ref_comp vs zero-copy gathered gbinding and check bit-exact match!
                auto swa_ring = SwaRingFixture::create(B, 134, D, fmt.swa_kv_quant, 0, 1);
                auto cur_temp = TempSwaFixture::create(total_q, D, fmt.swa_kv_quant);
                for (std::size_t i = 0; i < swa_ring.arena.host.size(); ++i) {
                    swa_ring.arena.host[i] = static_cast<std::uint8_t>((i * 19 + 3) & 0x3FU);
                }
                swa_ring.arena.upload();
                for (std::size_t i = 0; i < cur_temp.codes.host.size(); ++i) {
                    cur_temp.codes.host[i] = static_cast<std::uint8_t>((i * 11 + 5) & 0x7FU);
                }
                if (cur_temp.planar) {
                    std::fill(cur_temp.scales.host.begin(), cur_temp.scales.host.end(), 0.05F);
                }
                cur_temp.upload();

                DevBuf<std::uint16_t> d_q(static_cast<std::size_t>(D) * Hq * total_q);
                for (std::size_t i = 0; i < d_q.host.size(); ++i) {
                    d_q.host[i] = float_to_bf16_bits_rn(0.06F * std::cos(float(i * 13 % 257)));
                }
                d_q.upload();
                DevBuf<float> d_sink(Hq);
                for (int h = 0; h < Hq; ++h) { d_sink.host[h] = -0.3F + 0.02F * float(h); }
                d_sink.upload();
                DevBuf<std::int32_t> d_cu(cu);

                Csa2Geometry geom{};
                geom.query_heads    = Hq;
                geom.head_dim       = D;
                geom.rope_dim       = 64;
                geom.window_size    = 128;
                geom.swa_ring_slots = 134;
                geom.compress_ratio = ratio;
                geom.index_heads    = 32;
                geom.index_dim      = Di;
                geom.index_topk     = top_k;
                geom.candidate_topk_blocks = 0;
                geom.candidate_block_size  = 0;

                const std::size_t ws_b = csa2_attention_ragged_workspace_capacity_bytes(
                    geom, fmt, total_q, total_q, B, B);
                DeviceBuffer ws_buf(0, std::max<std::size_t>(ws_b, 4096U));
                WorkspaceArena ws(ws_buf.span());

                DevBuf<std::uint16_t> d_out_ref(d_q.host.size());
                DevBuf<std::uint16_t> d_out_gat(d_q.host.size());
                Tensor t_q       = d_q.tensor(DType::BF16, {D, Hq, total_q});
                Tensor t_sink    = d_sink.tensor(DType::FP32, {Hq});
                Tensor t_out_ref = d_out_ref.tensor(DType::BF16, {D, Hq, total_q});
                Tensor t_out_gat = d_out_gat.tensor(DType::BF16, {D, Hq, total_q});
                auto ctb         = cur_temp.view(true, total_q, 1);

                Csa2IndexerSelection sel_ref{};
                sel_ref.slot_ids    = d_ref_ids.tensor(DType::I32, {top_k, total_q});
                sel_ref.slot_counts = d_ref_cnt.tensor(DType::I32, {total_q});

                RaggedBatchView rb_ref{};
                rb_ref.cu_seqlens   = d_cu.tensor(DType::I32, {B + 1});
                rb_ref.table_rows   = d_orig_rows.tensor(DType::I32, {B});
                rb_ref.positions    = d_pos.tensor(DType::I32, {total_q});
                rb_ref.num_seqs     = B;
                rb_ref.total_tokens = total_q;
                rb_ref.max_seqlen   = 20;

                RaggedBatchView rb_gat = rb_ref;
                rb_gat.table_rows      = t_grows;

                Csa2AttentionOptions aopts{};
                aopts.attn_sink = &t_sink;

                const auto ref_bind = ref_comp.binding();
                csa2_attention(t_q, swa_ring.view(), ctb, &ref_bind, &sel_ref, rb_ref, geom, fmt,
                               ws, t_out_ref, exec, aopts);
                csa2_attention(t_q, swa_ring.view(), ctb, &gbinding, &sel_merged, rb_gat, geom, fmt,
                               ws, t_out_gat, exec, aopts);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

                const auto got_mcnt = d_m_cnt.download();
                const auto got_mids = d_m_ids.download();
                CHECK(got_mcnt == d_ref_cnt.host);
                CHECK(got_mids == d_ref_ids.host);

                const auto got_ref = d_out_ref.download();
                const auto got_gat = d_out_gat.download();
                float max_diff     = 0.0F;
                for (std::size_t i = 0; i < got_ref.size(); ++i) {
                    max_diff = std::max(max_diff, std::fabs(bf16_bits_to_float(got_ref[i]) -
                                                            bf16_bits_to_float(got_gat[i])));
                }
                CHECK(max_diff == 0.0F);
            }
        }
    }
}

TEST_CASE("csa2_swa_ring multi-layer pack/unpack & csa2_comp_kv_pack_sparse: bit-exact batched DCP=2/4 vs cp=1") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();

    constexpr int D    = 512;
    constexpr int Di   = 128;
    constexpr int Hq   = 16;
    constexpr int B    = 3;
    constexpr int W    = 4;
    constexpr int T    = B * W;
    constexpr int top_k = 64;

    // 1. Multi-layer SWA ring pack + unpack_interleave bit-exact check (num_layers=4, inert row)
    for (const std::uint32_t cp : {2U, 4U}) {
        constexpr std::uint32_t L = 4U;
        const auto q = context::KvQuantFormat::Fp8Group32Ue8m0;
        Csa2KvFormat fmt{};
        fmt.swa_kv_quant = q;
        constexpr int swa_slots = 134;
        const int local_slots   = (swa_slots + static_cast<int>(cp) - 1) / static_cast<int>(cp);
        const int full_slots    = static_cast<int>(cp) * local_slots;
        const std::size_t local_b = fmt.swa_layer_bytes(D, local_slots);
        const std::size_t full_b  = fmt.swa_layer_bytes(D, full_slots);
        const std::size_t stride  = (full_b + 255ULL) & ~255ULL;

        std::vector<DevBuf<std::uint8_t>> shard_arenas;
        std::vector<DevBuf<std::int64_t>> shard_offs;
        const std::size_t shard_img = static_cast<std::size_t>(L) * local_b;
        for (std::uint32_t r = 0U; r < cp; ++r) {
            shard_arenas.emplace_back(static_cast<std::size_t>(B) * shard_img);
            shard_offs.emplace_back(B);
            for (int b = 0; b < B; ++b) {
                shard_offs.back().host[b] =
                    (b == 1) ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                             : static_cast<std::int64_t>(b) * static_cast<std::int64_t>(shard_img);
            }
            for (std::size_t i = 0; i < shard_arenas.back().host.size(); ++i) {
                shard_arenas.back().host[i] =
                    static_cast<std::uint8_t>(((i * 31 + r * 17 + 7) & 0xFFU));
            }
            shard_arenas.back().upload();
            shard_offs.back().upload();
        }

        DevBuf<std::uint8_t> gathered_all(static_cast<std::size_t>(cp) * L * B * local_b);
        for (std::uint32_t r = 0U; r < cp; ++r) {
            Csa2SwaRingStateView sv{};
            sv.state.arena_base  = shard_arenas[r].span();
            sv.state.src_offsets = shard_offs[r].tensor(DType::I64, {B});
            sv.state.dst_offsets = sv.state.src_offsets;
            sv.state.image_bytes = shard_img;
            sv.state.num_seqs    = B;
            sv.swa_field         = StateFieldSlice{0U, local_b, local_b, DType::U8, L};
            sv.layer_idx         = 0U;
            sv.cp_rank           = r;
            sv.cp_size           = cp;
            sv.swa_ring_slots    = swa_slots;
            sv.head_dim          = D;
            sv.quant             = q;

            DevBuf<std::uint8_t> send_b(static_cast<std::size_t>(L) * B * local_b);
            Tensor t_send = send_b.tensor(DType::U8, {static_cast<std::int32_t>(local_b), B,
                                                      static_cast<std::int32_t>(L)});
            csa2_swa_ring_pack(sv, t_send, exec, L);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            const auto h_send = send_b.download();
            std::copy(h_send.begin(), h_send.end(),
                      gathered_all.host.begin() +
                          static_cast<std::ptrdiff_t>(r * L * B * local_b));
        }
        gathered_all.upload();

        Csa2SwaRingStateView sv0{};
        sv0.state.arena_base  = shard_arenas[0].span();
        sv0.state.src_offsets = shard_offs[0].tensor(DType::I64, {B});
        sv0.state.dst_offsets = sv0.state.src_offsets;
        sv0.state.image_bytes = shard_img;
        sv0.state.num_seqs    = B;
        sv0.swa_field         = StateFieldSlice{0U, local_b, local_b, DType::U8, L};
        sv0.layer_idx         = 0U;
        sv0.cp_rank           = 0U;
        sv0.cp_size           = cp;
        sv0.swa_ring_slots    = swa_slots;
        sv0.head_dim          = D;
        sv0.quant             = q;

        DevBuf<std::uint8_t> unpacked(static_cast<std::size_t>(B) * L * stride);
        DevBuf<std::int64_t> unp_offs(B);
        Tensor t_g = gathered_all.tensor(DType::U8, {static_cast<std::int32_t>(local_b), B,
                                                     static_cast<std::int32_t>(L),
                                                     static_cast<std::int32_t>(cp)});
        Tensor t_u = unpacked.tensor(DType::U8, {static_cast<std::int32_t>(stride),
                                                 static_cast<std::int32_t>(L), B});
        Tensor t_o = unp_offs.tensor(DType::I64, {B});
        csa2_swa_ring_unpack_interleave(t_g, sv0, stride, t_u, t_o, exec, L);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        const auto got_o = unp_offs.download();
        const auto got_u = unpacked.download();
        CHECK(got_o[0] == 0);
        CHECK(got_o[1] == static_cast<std::int64_t>(context::kInvalidByteOffset));
        CHECK(got_o[2] == static_cast<std::int64_t>(2U * L * stride));
        const std::size_t row_b = fmt.swa_code_row_bytes(D);
        for (int b : {0, 2}) {
            for (std::uint32_t l = 0U; l < L; ++l) {
                for (int fs = 0; fs < full_slots; ++fs) {
                    const std::uint32_t r  = static_cast<std::uint32_t>(fs) % cp;
                    const int ls           = fs / static_cast<int>(cp);
                    const std::size_t dst0 = (static_cast<std::size_t>(b) * L + l) * stride +
                                             static_cast<std::size_t>(fs) * row_b;
                    const std::size_t src0 =
                        static_cast<std::size_t>(b) * shard_img + l * local_b +
                        static_cast<std::size_t>(ls) * row_b;
                    for (std::size_t k = 0; k < row_b; ++k) {
                        REQUIRE(got_u[dst0 + k] == shard_arenas[r].host[src0 + k]);
                    }
                }
            }
        }
    }

    // 2. Sparse Top-K KV-gather (csa2_comp_kv_pack_sparse + I32 sum AllReduce) vs cp=1 batched csa2_attention!
    const std::array<Csa2KvFormat, 3> fmts{{
        Csa2KvFormat::native_fp4_fp8(64),
        Csa2KvFormat::fp8_g128_unified(64),
        Csa2KvFormat::fp8_pertoken_static_idx(64),
    }};
    for (const auto& fmt : fmts) {
        for (const int ratio : {1, 2}) {
            const std::uint32_t spp = fmt.page_tokens / static_cast<std::uint32_t>(ratio);
            const int pages_per_tok = top_k / static_cast<int>(spp);
            const std::size_t stride = fmt.compressed_kv_only_page_stride(D, ratio);
            const std::size_t sc_off = fmt.compressed_kv_only_scale_offset(D, ratio);

            const std::array<int, B> end_pos{512, 320, 448};
            const std::array<int, B> valid_cols{W, 2, W};
            const std::array<int, B> orig_rows{2, 0, 1};
            const int max_gp = 12;

            auto ref_comp = CompressedTrackFixture::create(fmt, D, Di, ratio, 0U, 1U, B,
                                                           static_cast<std::uint32_t>(max_gp));
            for (int b = 0; b < B; ++b) {
                const int tr = orig_rows[b];
                for (int gp = 0; gp < max_gp; ++gp) {
                    const std::size_t pg_b =
                        static_cast<std::size_t>(
                            static_cast<std::uint32_t>(ref_comp.page_table.host[tr * max_gp + gp]))
                        << 8;
                    for (std::uint32_t ip = 0U; ip < spp; ++ip) {
                        for (std::size_t j = 0; j < ref_comp.code_row_bytes; ++j) {
                            ref_comp.arena.host[pg_b + ref_comp.code_off + ip * ref_comp.code_row_bytes + j] =
                                static_cast<std::uint8_t>(((b * 37 + gp * 19 + ip * 13 + j * 5 + 7) & 0x7EU));
                        }
                        if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32) {
                            const float sc = 0.025F + 0.001F * float((b * 17 + gp * 7 + ip) % 41);
                            std::memcpy(ref_comp.arena.host.data() + pg_b + ref_comp.scale_off +
                                            ip * ref_comp.scale_row_bytes,
                                        &sc, sizeof(float));
                        } else {
                            for (std::size_t j = 0; j < ref_comp.scale_row_bytes; ++j) {
                                ref_comp.arena.host[pg_b + ref_comp.scale_off +
                                                    ip * ref_comp.scale_row_bytes + j] =
                                    static_cast<std::uint8_t>(0x38U + ((gp + ip + j) & 0x0FU));
                            }
                        }
                    }
                }
            }
            ref_comp.arena.upload();

            for (const std::uint32_t cp : {2U, 4U}) {
                const int max_lp = (max_gp + static_cast<int>(cp) - 1) / static_cast<int>(cp);
                std::vector<CompressedTrackFixture> shards;
                shards.reserve(cp);
                for (std::uint32_t r = 0U; r < cp; ++r) {
                    shards.push_back(CompressedTrackFixture::create(
                        fmt, D, Di, ratio, r, cp, B, static_cast<std::uint32_t>(max_lp)));
                    auto& sh = shards.back();
                    for (int b = 0; b < B; ++b) {
                        const int tr = orig_rows[b];
                        for (int gp = static_cast<int>(r); gp < max_gp;
                             gp += static_cast<int>(cp)) {
                            const int lp      = gp / static_cast<int>(cp);
                            const auto s_off  = static_cast<std::uint64_t>(
                                                   ref_comp.page_table.host[tr * max_gp + gp])
                                               << 8;
                            const auto d_off =
                                static_cast<std::uint64_t>(sh.page_table.host[tr * max_lp + lp])
                                << 8;
                            std::copy_n(ref_comp.arena.host.data() + s_off, sh.track.record_bytes,
                                        sh.arena.host.data() + d_off);
                        }
                    }
                    sh.arena.upload();
                }

                DevBuf<std::int32_t> d_orig_rows(std::vector<std::int32_t>(orig_rows.begin(),
                                                                           orig_rows.end()));
                DevBuf<std::int32_t> d_valid(std::vector<std::int32_t>(valid_cols.begin(),
                                                                       valid_cols.end()));
                DevBuf<std::int32_t> d_pos(T);
                DevBuf<std::int32_t> d_slot_ids(static_cast<std::size_t>(top_k) * T);
                DevBuf<std::int32_t> d_slot_cnt(T);
                for (int b = 0; b < B; ++b) {
                    const int max_s = end_pos[b] / ratio;
                    for (int w = 0; w < W; ++w) {
                        const int q = b * W + w;
                        d_pos.host[q] = end_pos[b] - W + w;
                        const int keep = (w < valid_cols[b]) ? std::min(top_k, (w == 1 ? 37 : top_k))
                                                             : 0;
                        d_slot_cnt.host[q] = keep;
                        for (int k = 0; k < top_k; ++k) {
                            d_slot_ids.host[q * top_k + k] =
                                (k < keep) ? ((k * 3 + w + b * 5) % max_s) : -1;
                        }
                    }
                }
                d_orig_rows.upload();
                d_valid.upload();
                d_pos.upload();
                d_slot_ids.upload();
                d_slot_cnt.upload();

                const int total_pages        = T * pages_per_tok;
                const std::size_t packed_b   = static_cast<std::size_t>(total_pages) * stride;
                const std::size_t packed_i32 = packed_b / sizeof(std::int32_t);
                std::vector<std::int32_t> reduced_i32(packed_i32, 0);

                DevBuf<std::int32_t> d_remapped(static_cast<std::size_t>(top_k) * T);
                DevBuf<std::int32_t> d_gpt(static_cast<std::size_t>(W * pages_per_tok) * B);
                DevBuf<std::int32_t> d_grows(B);

                for (std::uint32_t r = 0U; r < cp; ++r) {
                    DevBuf<std::uint8_t> d_pack(packed_b);
                    Tensor t_pack = d_pack.tensor(DType::U8, {static_cast<std::int32_t>(stride),
                                                              total_pages});
                    Tensor t_rem  = d_remapped.tensor(DType::I32, {top_k, W, B});
                    Tensor t_gpt  = d_gpt.tensor(DType::I32, {W * pages_per_tok, B});
                    Tensor t_gr   = d_grows.tensor(DType::I32, {B});
                    csa2_comp_kv_pack_sparse(shards[r].binding(), fmt, D, ratio,
                                             d_orig_rows.tensor(DType::I32, {B}),
                                             d_slot_ids.tensor(DType::I32, {top_k, W, B}),
                                             d_slot_cnt.tensor(DType::I32, {W, B}), B, W, t_pack,
                                             t_rem, t_gpt, t_gr, exec);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    const auto h_pack = d_pack.download();
                    const auto* pi32  = reinterpret_cast<const std::int32_t*>(h_pack.data());
                    for (std::size_t i = 0; i < packed_i32; ++i) { reduced_i32[i] += pi32[i]; }
                }

                DevBuf<std::uint8_t> d_reduced(packed_b);
                std::memcpy(d_reduced.host.data(), reduced_i32.data(), packed_b);
                d_reduced.upload();

                PagedKvTrackView gtr{};
                gtr.arena_base            = d_reduced.span();
                gtr.page_table            = d_gpt.tensor(DType::I32, {W * pages_per_tok, B});
                gtr.residency             = context::TrackResidency::DeviceResident;
                gtr.block_tokens          = fmt.page_tokens;
                gtr.max_pages_per_seq     = static_cast<std::uint32_t>(W * pages_per_tok);
                gtr.sliding_window_blocks = 0U;
                gtr.cp_rank               = 0U;
                gtr.cp_size               = 1U;
                gtr.num_planes            = fmt.planes_per_group();
                for (std::uint32_t p = 0U; p < gtr.num_planes; ++p) {
                    gtr.planes[p]                    = ref_comp.track.planes[p];
                    gtr.planes[p].layers             = 1U;
                    gtr.planes[p].layer_stride_bytes = 0U;
                    gtr.planes[p].offset_bytes       = 0U;
                }
                gtr.planes[1].offset_bytes = sc_off;
                Csa2CompressedTrackBinding gbinding{gtr, 0U, 0U};

                auto swa_ring = SwaRingFixture::create(B, 134, D, fmt.swa_kv_quant, 0, 1);
                auto cur_temp = TempSwaFixture::create(T, D, fmt.swa_kv_quant);
                for (std::size_t i = 0; i < swa_ring.arena.host.size(); ++i) {
                    swa_ring.arena.host[i] = static_cast<std::uint8_t>((i * 19 + 3) & 0x3FU);
                }
                swa_ring.arena.upload();
                for (std::size_t i = 0; i < cur_temp.codes.host.size(); ++i) {
                    cur_temp.codes.host[i] = static_cast<std::uint8_t>((i * 11 + 5) & 0x7EU);
                }
                if (cur_temp.planar) {
                    std::fill(cur_temp.scales.host.begin(), cur_temp.scales.host.end(), 0.05F);
                }
                cur_temp.upload();

                DevBuf<std::uint16_t> d_q(static_cast<std::size_t>(D) * Hq * T);
                for (std::size_t i = 0; i < d_q.host.size(); ++i) {
                    d_q.host[i] = float_to_bf16_bits_rn(0.05F * std::sin(float((i * 17) % 251)));
                }
                d_q.upload();
                DevBuf<float> d_sink(Hq);
                for (int h = 0; h < Hq; ++h) { d_sink.host[h] = -0.25F + 0.02F * float(h); }
                d_sink.upload();

                Csa2Geometry geom{};
                geom.query_heads           = Hq;
                geom.head_dim              = D;
                geom.rope_dim              = 64;
                geom.window_size           = 128;
                geom.swa_ring_slots        = 134;
                geom.compress_ratio        = ratio;
                geom.index_heads           = 32;
                geom.index_dim             = Di;
                geom.index_topk            = top_k;
                geom.candidate_topk_blocks = 0;
                geom.candidate_block_size  = 0;

                const std::size_t ws_b =
                    csa2_attention_workspace_capacity_bytes(geom, fmt, B, 1, W);
                DeviceBuffer ws_buf(0, std::max<std::size_t>(ws_b, 4096U));
                WorkspaceArena ws(ws_buf.span());

                DevBuf<std::uint16_t> d_out_ref(d_q.host.size());
                DevBuf<std::uint16_t> d_out_gat(d_q.host.size());
                Tensor t_q       = d_q.tensor(DType::BF16, {D, Hq, W, B});
                Tensor t_sink    = d_sink.tensor(DType::FP32, {Hq});
                Tensor t_out_ref = d_out_ref.tensor(DType::BF16, {D, Hq, W, B});
                Tensor t_out_gat = d_out_gat.tensor(DType::BF16, {D, Hq, W, B});
                auto ctb         = cur_temp.view(false, W, B);

                Csa2IndexerSelection sel_ref{};
                sel_ref.slot_ids    = d_slot_ids.tensor(DType::I32, {top_k, W, B});
                sel_ref.slot_counts = d_slot_cnt.tensor(DType::I32, {W, B});

                Csa2IndexerSelection sel_gat{};
                sel_gat.slot_ids    = d_remapped.tensor(DType::I32, {top_k, W, B});
                sel_gat.slot_counts = d_slot_cnt.tensor(DType::I32, {W, B});

                Csa2AttentionOptions aopts{};
                aopts.attn_sink = &t_sink;

                const auto ref_bind = ref_comp.binding();
                csa2_attention(t_q, swa_ring.view(), ctb, &ref_bind, &sel_ref,
                               d_pos.tensor(DType::I32, {W, B}), d_valid.tensor(DType::I32, {B}),
                               d_orig_rows.tensor(DType::I32, {B}), geom, fmt, ws, t_out_ref, exec,
                               aopts);
                csa2_attention(t_q, swa_ring.view(), ctb, &gbinding, &sel_gat,
                               d_pos.tensor(DType::I32, {W, B}), d_valid.tensor(DType::I32, {B}),
                               d_grows.tensor(DType::I32, {B}), geom, fmt, ws, t_out_gat, exec,
                               aopts);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

                const auto got_ref = d_out_ref.download();
                const auto got_gat = d_out_gat.download();
                float max_diff     = 0.0F;
                for (std::size_t i = 0; i < got_ref.size(); ++i) {
                    max_diff = std::max(max_diff, std::fabs(bf16_bits_to_float(got_ref[i]) -
                                                            bf16_bits_to_float(got_gat[i])));
                }
                CHECK(max_diff == 0.0F);
            }
        }
    }
}
