#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "models/common/parallel_weights.h"
#include "models/common/qwen/vision/encoder.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/model/topology.h"

#include <jpeglib.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>

namespace {

std::vector<std::uint8_t> encode_jpeg(int w, int h, int seed) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3;
            rgb[i + 0] = static_cast<std::uint8_t>((x * 7 + y * 3 + seed * 19) & 255);
            rgb[i + 1] = static_cast<std::uint8_t>((x * 5 + y * 11 + seed * 29) & 255);
            rgb[i + 2] = static_cast<std::uint8_t>((x * 13 + y * 2 + seed * 37) & 255);
        }
    }
    jpeg_compress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    unsigned char* mem = nullptr;
    unsigned long sz   = 0;
    jpeg_mem_dest(&cinfo, &mem, &sz);
    cinfo.image_width      = static_cast<JDIMENSION>(w);
    cinfo.image_height     = static_cast<JDIMENSION>(h);
    cinfo.input_components = 3;
    cinfo.in_color_space   = JCS_RGB;
    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, 95, TRUE);
    jpeg_start_compress(&cinfo, TRUE);
    while (cinfo.next_scanline < cinfo.image_height) {
        auto* row = const_cast<JSAMPROW>(rgb.data() + static_cast<std::size_t>(cinfo.next_scanline) * w * 3);
        jpeg_write_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_compress(&cinfo);
    std::vector<std::uint8_t> out(mem, mem + sz);
    jpeg_destroy_compress(&cinfo);
    std::free(mem);
    return out;
}

float bf16_to_f32(std::uint16_t b) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void run_artifact_vision_check(const std::filesystem::path& path, std::uint32_t expected_out_h) {
    REQUIRE(std::filesystem::exists(path));
    ninfer::artifact::Reader reader(path);
    const auto cfg  = ninfer::models::qwen::vision::parse_vision_config(reader, expected_out_h);
    const auto opts = ninfer::models::qwen::vision::parse_vision_preprocessor_options(reader);
    CHECK(cfg.depth == 27U);
    CHECK(cfg.hidden_size == 1152U);
    CHECK(cfg.head_dim() == 72U);

    // 1. Preprocess two images of DIFFERENT aspect ratios (tests both equal & unequal packed_attention!)
    auto jpg1 = encode_jpeg(224, 224, 1);
    auto jpg2 = encode_jpeg(320, 192, 2);
    auto item1 = ninfer::models::qwen::vision::preprocess_image_bytes(jpg1, cfg, opts);
    auto item2 = ninfer::models::qwen::vision::preprocess_image_bytes(jpg2, cfg, opts);
    CHECK(item1.feature_count > 0U);
    CHECK(item2.feature_count > 0U);

    // 2. Verify 3D M-RoPE positions
    const std::uint32_t total_seq = 5 + item1.feature_count + 3 + item2.feature_count + 2;
    const std::array<ninfer::models::qwen::vision::PreparedVisionItem, 2> items{item1, item2};
    const std::array<ninfer::models::qwen::vision::MediaTokenRun, 2> runs{{
        {5, item1.feature_count, 0, 0},
        {5 + item1.feature_count + 3, item2.feature_count, 1, 0},
    }};
    const auto mrope = ninfer::models::qwen::vision::compute_mrope_positions(total_seq, items, runs, cfg);
    CHECK(mrope.positions.size() == total_seq * 3U);

    // 3. Load REAL Vision weights via ParallelWeightLoader (Stage 0)
    ninfer::DeviceContext dev(0);
    auto exec = dev.compute_view();
    ninfer::model::ParallelConfig pcfg{};
    const auto topo = ninfer::model::build_topology(pcfg);

    std::vector<ninfer::model::WeightParamSpec> specs;
    ninfer::artifact::CompositeBindingMap composites;
    ninfer::models::qwen::vision::register_vision_weight_specs(reader, cfg, specs, composites);

    ninfer::models::common::ParallelWeightLoader loader;
    loader.load(reader, topo, 0, specs, ninfer::MemoryKind::Device, 0, &exec,
                ninfer::artifact::HostAccess::CpuOnly, {}, &composites);
    auto weights = ninfer::models::qwen::vision::bind_vision_weights(reader, loader, cfg);
    ninfer::models::qwen::vision::QwenVisionEncoder encoder(cfg, std::move(weights));

    // 4. Encode single image (equal-segment fast path) AND multi-image (varlen packed_attention path)
    auto single_batches = ninfer::models::qwen::vision::build_encoder_batches(
        std::span<const ninfer::models::qwen::vision::PreparedVisionItem>(&item1, 1), cfg);
    auto multi_batches = ninfer::models::qwen::vision::build_encoder_batches(items, cfg);
    REQUIRE(single_batches.size() == 1U);
    REQUIRE(multi_batches.size() == 1U);

    const std::uint32_t max_feat = multi_batches[0].features;
    const std::size_t ws_bytes   = encoder.workspace_bytes(max_feat);
    ninfer::DeviceBuffer ws_buf(0, ws_bytes);
    ninfer::WorkspaceArena ws(ws_buf.span());

    ninfer::DeviceBuffer out_single(
        0, static_cast<std::size_t>(expected_out_h) * single_batches[0].features * 2U);
    ninfer::Tensor t_single(out_single.span(), ninfer::DType::BF16,
                            {static_cast<std::int32_t>(expected_out_h),
                             static_cast<std::int32_t>(single_batches[0].features)});
    encoder.encode(single_batches[0], t_single, ws, exec);

    ninfer::DeviceBuffer out_multi(
        0, static_cast<std::size_t>(expected_out_h) * multi_batches[0].features * 2U);
    ninfer::Tensor t_multi(out_multi.span(), ninfer::DType::BF16,
                           {static_cast<std::int32_t>(expected_out_h),
                            static_cast<std::int32_t>(multi_batches[0].features)});
    encoder.encode(multi_batches[0], t_multi, ws, exec);
    dev.synchronize(ninfer::StreamDomain::Compute);

    std::vector<std::uint16_t> h_single(static_cast<std::size_t>(expected_out_h) *
                                        single_batches[0].features);
    std::vector<std::uint16_t> h_multi(static_cast<std::size_t>(expected_out_h) *
                                       multi_batches[0].features);
    out_single.copy_to_host(h_single.data(), h_single.size() * 2U);
    out_multi.copy_to_host(h_multi.data(), h_multi.size() * 2U);

    // Verify finite non-degenerate features AND that item1 in multi_batches matches single_batches!
    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
    for (std::size_t i = 0; i < h_single.size(); ++i) {
        const double a = bf16_to_f32(h_single[i]);
        const double b = bf16_to_f32(h_multi[i]);
        REQUIRE(std::isfinite(a));
        REQUIRE(std::isfinite(b));
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::cout << "[test_qwen_vision] " << path.filename()
              << " feat1=" << single_batches[0].features
              << " multi=" << multi_batches[0].features
              << " norm=" << std::sqrt(na / h_single.size())
              << " single-vs-multi cos=" << cos_sim << " max_diff=" << max_diff << "\n";
    CHECK(std::sqrt(na / h_single.size()) > 0.05);
    CHECK(cos_sim > 0.999);
}


std::filesystem::path resolve_artifact(std::string_view filename) {
    if (const char* env_dir = std::getenv("NINFER_ARTIFACT_DIR");
        env_dir != nullptr && *env_dir != '\0') {
        return std::filesystem::path(env_dir) / filename;
    }
    const std::filesystem::path primary = std::filesystem::path("/home/neroued/ninfer/out") / filename;
    if (std::filesystem::exists(primary)) {
        return primary;
    }
    return std::filesystem::path("/home/neroued/models/Qwen3.5-NInfer") / filename;
}

} // namespace

TEST_CASE("Qwen3.5 Vision real-artifact 27-layer ViT + Spatial Merger (27B & 35B-A3B)") {
    run_artifact_vision_check(resolve_artifact("qwen3_6_27b_nvfp4.ninfer").string(), 5120);
    run_artifact_vision_check(resolve_artifact("qwen3_6_35b_a3b.ninfer").string(), 2048);
}

TEST_CASE("Qwen3.5 Vision tiny_racecheck (64x64 4 features)") {
    const std::filesystem::path path = resolve_artifact("qwen3_6_27b_nvfp4.ninfer");
    REQUIRE(std::filesystem::exists(path));
    ninfer::artifact::Reader reader(path);
    const auto cfg  = ninfer::models::qwen::vision::parse_vision_config(reader, 5120);
    const auto opts = ninfer::models::qwen::vision::parse_vision_preprocessor_options(reader);
    auto jpg        = encode_jpeg(64, 64, 7);
    auto item       = ninfer::models::qwen::vision::preprocess_image_bytes(jpg, cfg, opts);
    auto batches    = ninfer::models::qwen::vision::build_encoder_batches(
        std::span<const ninfer::models::qwen::vision::PreparedVisionItem>(&item, 1), cfg);
    REQUIRE(batches.size() == 1U);

    ninfer::DeviceContext dev(0);
    auto exec = dev.compute_view();
    ninfer::model::ParallelConfig pcfg{};
    const auto topo = ninfer::model::build_topology(pcfg);
    std::vector<ninfer::model::WeightParamSpec> specs;
    ninfer::artifact::CompositeBindingMap composites;
    ninfer::models::qwen::vision::register_vision_weight_specs(reader, cfg, specs, composites);
    ninfer::models::common::ParallelWeightLoader loader;
    loader.load(reader, topo, 0, specs, ninfer::MemoryKind::Device, 0, &exec,
                ninfer::artifact::HostAccess::CpuOnly, {}, &composites);
    auto weights = ninfer::models::qwen::vision::bind_vision_weights(reader, loader, cfg);
    ninfer::models::qwen::vision::QwenVisionEncoder encoder(cfg, std::move(weights));

    ninfer::DeviceBuffer ws_buf(0, encoder.workspace_bytes(batches[0].features));
    ninfer::WorkspaceArena ws(ws_buf.span());
    ninfer::DeviceBuffer out_buf(0, static_cast<std::size_t>(5120) * batches[0].features * 2U);
    ninfer::Tensor out_t(out_buf.span(), ninfer::DType::BF16,
                         {5120, static_cast<std::int32_t>(batches[0].features)});
    encoder.encode(batches[0], out_t, ws, exec);
    dev.synchronize(ninfer::StreamDomain::Compute);
    CHECK(batches[0].features >= 4U);
}
