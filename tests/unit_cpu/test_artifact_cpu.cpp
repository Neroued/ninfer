#include <doctest.h>

#include "ninfer/artifact/binder.h"
#include "ninfer/artifact/layouts.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/artifact/views.h"
#include "ninfer/hash.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <unistd.h>
#include <vector>

namespace {

void write_u64_le(std::byte* dst, std::uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8 * i)) & 0xffu);
    }
}

struct SyntheticArtifact {
    std::filesystem::path dir;
    std::filesystem::path entry;
    std::vector<std::uint16_t> w_dense;   // [8, 16] BF16
    std::vector<std::uint16_t> w_experts; // [4, 4, 16] BF16
    std::vector<std::byte> w_fp4;         // [2, 32, 512] FP4_E2M1_G256_FP32 RowGroupScale
    std::vector<std::byte> res_bytes;

    SyntheticArtifact() {
        dir = std::filesystem::temp_directory_path() /
              ("ninfer_artifact_test_" + std::to_string(static_cast<long>(::getpid())));
        std::filesystem::create_directories(dir);
        entry = dir / "model.ninfer";

        w_dense.resize(8 * 16);
        for (std::size_t i = 0; i < w_dense.size(); ++i) {
            w_dense[i] = static_cast<std::uint16_t>(0x3f80u + (i & 0x7fu));
        }
        w_experts.resize(4 * 4 * 16);
        for (std::size_t i = 0; i < w_experts.size(); ++i) {
            w_experts[i] = static_cast<std::uint16_t>(0x4000u + (i & 0x1ffu));
        }

        const std::array<std::uint64_t, 3> fp4_shape{2, 32, 512};
        const auto fp4_geom = ninfer::weight_geometry(ninfer::QType::FP4_E2M1_G256_FP32,
                                                      ninfer::QuantLayout::RowGroupScale,
                                                      fp4_shape);
        w_fp4.resize(static_cast<std::size_t>(fp4_geom.bytes));
        for (std::size_t i = 0; i < w_fp4.size(); ++i) {
            w_fp4[i] = static_cast<std::byte>((i * 29u + 7u) & 0xffu);
        }

        res_bytes = {std::byte{'H'}, std::byte{'E'}, std::byte{'L'}, std::byte{'L'},
                     std::byte{'O'}};

        const std::uint64_t off0 = 0;
        const std::uint64_t sz0  = w_dense.size() * sizeof(std::uint16_t);
        const std::uint64_t off1 = ninfer::artifact::align_up(off0 + sz0, 256, "off1");
        const std::uint64_t sz1  = w_experts.size() * sizeof(std::uint16_t);
        const std::uint64_t off2 = ninfer::artifact::align_up(off1 + sz1, 256, "off2");
        const std::uint64_t sz2  = w_fp4.size();
        const std::uint64_t off3 = ninfer::artifact::align_up(off2 + sz2, 256, "off3");
        const std::uint64_t sz3  = res_bytes.size();
        const std::uint64_t payload_total = ninfer::artifact::align_up(off3 + sz3, 4096, "total");

        std::string json = "{";
        json += R"("files":[{"path":null,"payload_bytes":)" + std::to_string(payload_total) + "}],";
        json += R"("objects":[)";
        json += R"({"id":"w/dense","kind":"tensor","shape":[8,16],"format":"bf16","layout":"contiguous_le_v1","offset":)" +
                std::to_string(off0) + R"(,"bytes":)" + std::to_string(sz0) + "},";
        json += R"({"id":"w/experts","kind":"tensor","shape":[4,4,16],"format":"bf16","layout":"contiguous_le_v1","offset":)" +
                std::to_string(off1) + R"(,"bytes":)" + std::to_string(sz1) + "},";
        json += R"({"id":"w/fp4","kind":"tensor","shape":[2,32,512],"format":"fp4_e2m1_g256_fp32","layout":"row_group_scale_v1","offset":)" +
                std::to_string(off2) + R"(,"bytes":)" + std::to_string(sz2) + "},";
        json += R"({"id":"res/tok","kind":"resource","encoding":"raw_bytes_v1","offset":)" +
                std::to_string(off3) + R"(,"bytes":)" + std::to_string(sz3) + "}";
        json += "],";
        json += R"("components":{"text":{"config":{"arch":"synthetic","hidden":16},"resources":{"tokenizer":"res/tok"}}},)";
        json += R"("bindings":{"dense":{"object":"w/dense"},"experts":{"object":"w/experts"},"fp4_experts":{"object":"w/fp4"}},)";
        json += R"("uses":[],)";
        json += R"("metadata":{"name":"synthetic-test"})";
        json += "}";

        std::array<std::byte, 32> header{};
        std::copy(ninfer::artifact::kEntryMagic.begin(), ninfer::artifact::kEntryMagic.end(),
                  header.begin());
        write_u64_le(header.data() + 8, json.size());
        for (std::size_t i = 0; i < 16; ++i) {
            header[16 + i] = static_cast<std::byte>(0xa0u + i);
        }

        const auto payload_start =
            ninfer::artifact::align_up(32 + json.size(), ninfer::artifact::kPayloadAlignment, "ps");
        std::vector<std::byte> file_buf(static_cast<std::size_t>(payload_start + payload_total),
                                        std::byte{0});
        std::memcpy(file_buf.data(), header.data(), header.size());
        std::memcpy(file_buf.data() + 32, json.data(), json.size());
        std::memcpy(file_buf.data() + payload_start + off0, w_dense.data(), sz0);
        std::memcpy(file_buf.data() + payload_start + off1, w_experts.data(), sz1);
        std::memcpy(file_buf.data() + payload_start + off2, w_fp4.data(), sz2);
        std::memcpy(file_buf.data() + payload_start + off3, res_bytes.data(), sz3);

        std::ofstream ofs(entry, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_buf.data()),
                  static_cast<std::streamsize>(file_buf.size()));
    }

    ~SyntheticArtifact() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST_CASE("Artifact v3 JSON duplicate rejection and Reader/Binder/Materializer CPU roundtrip") {
    CHECK_THROWS_AS((void)ninfer::artifact::parse_json(R"({"a":1,"a":2})", "dup"),
                    ninfer::artifact::ArtifactError);

    SyntheticArtifact art;
    ninfer::artifact::Reader reader(art.entry);
    CHECK(reader.directory().metadata.at("name").as_string() == "synthetic-test");
    CHECK(reader.directory().component("text").config.at("hidden").as_u64() == 16);

    ninfer::artifact::Binder binder(reader);
    auto tok_handle = binder.resource("text", "tokenizer");
    auto tok_bytes  = binder.resource_bytes(tok_handle);
    CHECK(tok_bytes.size() == 5);
    CHECK(std::memcmp(tok_bytes.data(), "HELLO", 5) == 0);

    auto p_dense  = binder.parameter("dense", {8, 16}, ninfer::QType::BF16);
    auto prepared = std::move(binder).finish();

    std::array<ninfer::artifact::PlacementRequest, 1> reqs{
        ninfer::artifact::PlacementRequest{p_dense.binding.parts[0].object,
                                           ninfer::MemoryKind::Cpu, -1}};
    auto plan_buf = ninfer::artifact::plan_materialization(reader, reqs, std::move(prepared));
    ninfer::artifact::MaterializeOptions opts_buf;
    opts_buf.read_mode_override = ninfer::io::ReadMode::Buffered;
    auto mat_buf = ninfer::artifact::materialize(reader, std::move(plan_buf), nullptr, opts_buf);
    CHECK(mat_buf.stats().read_mode == ninfer::io::ReadMode::Buffered);

    auto plan_dir = ninfer::artifact::plan_materialization(reader, reqs);
    ninfer::artifact::MaterializeOptions opts_dir;
    opts_dir.read_mode_override = ninfer::io::ReadMode::Direct;
    auto mat_dir = ninfer::artifact::materialize(reader, std::move(plan_dir), nullptr, opts_dir);
    CHECK(mat_dir.stats().read_mode == ninfer::io::ReadMode::Direct);

    const auto& h_buf   = mat_buf.host_parent(p_dense.binding.parts[0].object);
    const auto& h_dir   = mat_dir.host_parent(p_dense.binding.parts[0].object);
    const auto hash_ref = ninfer::hash128(std::as_bytes(std::span(art.w_dense)));
    const auto hash_buf = ninfer::hash128({h_buf.data, static_cast<std::size_t>(h_buf.geometry.bytes)});
    const auto hash_dir = ninfer::hash128({h_dir.data, static_cast<std::size_t>(h_dir.geometry.bytes)});
    CHECK(hash_buf == hash_ref);
    CHECK(hash_dir == hash_ref);

    auto view = ninfer::artifact::bind_view(p_dense, mat_buf, ninfer::MemoryKind::Cpu, -1);
    CHECK(view.shape == std::vector<std::uint64_t>{8, 16});
    CHECK(mat_buf.host_bytes(tok_handle).size() == 5);
}

TEST_CASE("ShardingAdapter compiles RowSharded, ColSharded, Expert, FP4_G256, and Omitted zero-IO") {
    SyntheticArtifact art;
    ninfer::artifact::Reader reader(art.entry);

    ninfer::model::ParallelConfig pcfg;
    pcfg.dp_size      = 2;
    pcfg.tp_size      = 2;
    pcfg.pp_size      = 2;
    pcfg.ep_size      = 4;
    pcfg.stage_layers = {{0, 1}, {1, 2}};
    const auto topo   = ninfer::model::build_topology(pcfg);

    ninfer::model::ShardingRule r_row;
    r_row.kind = ninfer::model::ShardingKind::RowSharded;

    ninfer::model::ShardingRule r_expert;
    r_expert.kind        = ninfer::model::ShardingKind::ExpertSharded;
    r_expert.num_experts = 4;

    ninfer::model::ShardingRule r_omitted;
    r_omitted.kind       = ninfer::model::ShardingKind::StageOwned;
    r_omitted.stage_role = ninfer::model::StageRole::Layer;
    r_omitted.layer_idx  = 1;

    ninfer::model::ShardingRule r_fp4;
    r_fp4.kind              = ninfer::model::ShardingKind::ExpertSharded;
    r_fp4.num_experts       = 2;
    r_fp4.expert_inner_kind = ninfer::model::ShardingKind::ColSharded;
    r_fp4.expert_inner_axis = ninfer::model::ParallelAxis::Tp;

    std::vector<ninfer::model::WeightParamSpec> specs = {
        {0, "dense", {8, 16}, r_row, ninfer::WeightUsage::LinearMatrix},
        {1, "experts", {4, 4, 16}, r_expert, ninfer::WeightUsage::ExpertBank},
        {2, "nonexistent_stage1_param", {8, 16}, r_omitted},
        {3, "fp4_experts", {2, 32, 512}, r_fp4, ninfer::WeightUsage::ExpertBank},
    };

    const auto rank0_plan = ninfer::model::plan_rank_weights(specs, topo, 0);
    CHECK(rank0_plan.omitted_count == 1);
    CHECK(rank0_plan.assignments[0].usage == ninfer::WeightUsage::LinearMatrix);
    CHECK(rank0_plan.assignments[1].usage == ninfer::WeightUsage::ExpertBank);

    auto built = ninfer::artifact::build_rank_tensor_requests(reader, rank0_plan,
                                                              ninfer::MemoryKind::Cpu, -1);
    CHECK(built.omitted_count == 1);
    CHECK(built.requests.size() == 3);
    CHECK(built.requests[0].usage == ninfer::WeightUsage::LinearMatrix);
    CHECK(built.requests[1].usage == ninfer::WeightUsage::ExpertBank);
    CHECK_FALSE(built.assignment_request_index[2].has_value());

    auto mat_plan       = ninfer::artifact::plan_materialization(reader, built.requests);
    const auto dense_id = mat_plan.requests.at(0);
    const auto fp4_id   = mat_plan.requests.at(2);
    auto mat            = ninfer::artifact::materialize(reader, std::move(mat_plan));

    const auto& dense_p = mat.parent(dense_id, ninfer::MemoryKind::Cpu, -1);
    CHECK(dense_p.geometry.shape == std::vector<std::uint64_t>{4, 16});
    CHECK(std::memcmp(dense_p.data, art.w_dense.data(), 4 * 16 * sizeof(std::uint16_t)) == 0);

    const auto& fp4_p = mat.parent(fp4_id, ninfer::MemoryKind::Cpu, -1);
    CHECK(fp4_p.geometry.shape == std::vector<std::uint64_t>{1, 32, 256});

    // Verify all-Omitted plan performs literally 0 payload reads!
    std::vector<ninfer::model::WeightParamSpec> only_omitted = {
        {0, "nonexistent_stage1_param", {8, 16}, r_omitted},
    };
    const auto omitted_plan = ninfer::model::plan_rank_weights(only_omitted, topo, 0);
    auto omitted_req        = ninfer::artifact::build_rank_tensor_requests(reader, omitted_plan,
                                                                           ninfer::MemoryKind::Cpu, -1);
    CHECK(omitted_req.requests.empty());
    CHECK(omitted_req.omitted_count == 1);
    auto mp0 = ninfer::artifact::plan_materialization(reader, omitted_req.requests);
    auto m0  = ninfer::artifact::materialize(reader, std::move(mp0));
    CHECK(m0.stats().read_bytes == 0);
    CHECK(m0.stats().host_capacity_bytes == 0);
    CHECK(m0.stats().device_capacity_bytes == 0);
}

TEST_CASE("MaterializationPlan reserves alignment padding for >256B device tensors") {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("ninfer_device_align_test_" + std::to_string(static_cast<long>(::getpid())));
    std::filesystem::create_directories(dir);
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } guard{dir};

    const auto entry = dir / "paged.ninfer";
    const std::array<std::uint64_t, 2> q8_shape{4, 128};
    const auto q8_geom = ninfer::weight_geometry(ninfer::QType::Q8_G32_FP16,
                                                 ninfer::QuantLayout::RowPagedG32_4K, q8_shape);
    REQUIRE(q8_geom.alignment == 4096U);
    const std::array<std::uint64_t, 2> bf16_shape{8, 16};
    const auto bf16_geom = ninfer::weight_geometry(ninfer::QType::BF16,
                                                   ninfer::QuantLayout::Contiguous, bf16_shape);
    REQUIRE(bf16_geom.alignment == 256U);

    const std::uint64_t off0 = 0;
    const std::uint64_t off1 = ninfer::artifact::align_up(off0 + bf16_geom.bytes, 4096, "off1");
    const std::uint64_t payload_total =
        ninfer::artifact::align_up(off1 + q8_geom.bytes, 4096, "total");

    std::string json = "{";
    json += R"("files":[{"path":null,"payload_bytes":)" + std::to_string(payload_total) + "}],";
    json += R"("objects":[)";
    json += R"({"id":"w/bf16","kind":"tensor","shape":[8,16],"format":"bf16","layout":"contiguous_le_v1","offset":)" +
            std::to_string(off0) + R"(,"bytes":)" + std::to_string(bf16_geom.bytes) + "},";
    json += R"({"id":"w/q8","kind":"tensor","shape":[4,128],"format":"q8_g32_fp16","layout":"row_paged_g32_4k_v1","offset":)" +
            std::to_string(off1) + R"(,"bytes":)" + std::to_string(q8_geom.bytes) + "}";
    json += "],";
    json += R"("components":{"text":{"config":{},"resources":{}}},)";
    json += R"("bindings":{"bf16":{"object":"w/bf16"},"q8":{"object":"w/q8"}},)";
    json += R"("uses":[],)";
    json += R"("metadata":{"name":"align-test"})";
    json += "}";

    std::array<std::byte, 32> header{};
    std::copy(ninfer::artifact::kEntryMagic.begin(), ninfer::artifact::kEntryMagic.end(),
              header.begin());
    write_u64_le(header.data() + 8, json.size());
    for (std::size_t i = 0; i < 16; ++i) { header[16 + i] = static_cast<std::byte>(0xb0u + i); }
    const auto payload_start =
        ninfer::artifact::align_up(32 + json.size(), ninfer::artifact::kPayloadAlignment, "ps");
    std::vector<std::byte> buf(static_cast<std::size_t>(payload_start + payload_total),
                               std::byte{0});
    std::memcpy(buf.data(), header.data(), header.size());
    std::memcpy(buf.data() + 32, json.data(), json.size());
    std::ofstream ofs(entry, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.close();

    ninfer::artifact::Reader reader(entry);
    const auto bf16_obj = reader.directory().bindings.at("bf16").parts.at(0).object;
    const auto q8_obj   = reader.directory().bindings.at("q8").parts.at(0).object;

    // 256B-aligned device tensor needs no extra base padding.
    const std::array<ninfer::artifact::PlacementRequest, 1> r256{
        ninfer::artifact::PlacementRequest{bf16_obj, ninfer::MemoryKind::Device, 0}};
    const auto p256 = ninfer::artifact::plan_materialization(reader, r256);
    CHECK(p256.device_alignment == 256U);
    CHECK(p256.device_capacity_bytes == bf16_geom.bytes);

    // 4096B-aligned device tensor reserves align - 1 bytes to guarantee 4 KiB base alignment.
    const std::array<ninfer::artifact::PlacementRequest, 1> r4k{
        ninfer::artifact::PlacementRequest{q8_obj, ninfer::MemoryKind::Device, 0}};
    const auto p4k = ninfer::artifact::plan_materialization(reader, r4k);
    CHECK(p4k.device_alignment == 4096U);
    CHECK(p4k.device_capacity_bytes == q8_geom.bytes + 4095U);
}

TEST_CASE("Tensor layout_parameters parse generically and validate lazily in describe_tensor") {
    const std::string dir_json =
        R"({"files":[{"path":null,"payload_bytes":4096}],)"
        R"("objects":[)"
        R"({"id":"w/future","kind":"tensor","shape":[32,32],"format":"future_codec","layout":"future_layout_v1","offset":0,"bytes":512,"layout_parameters":{"block_k":64,"codebook_entries":16}},)"
        R"({"id":"w/empty","kind":"tensor","shape":[8,16],"format":"bf16","layout":"contiguous_le_v1","offset":512,"bytes":256,"layout_parameters":{}})"
        R"(],)"
        R"("components":{"text":{"config":{}}},)"
        R"("bindings":{"empty":{"object":"w/empty"}},)"
        R"("uses":[]})";
    auto doc = std::make_shared<const ninfer::json::Doc>(
        ninfer::artifact::parse_json(dir_json, "layout_parameters"));
    const auto dir = ninfer::artifact::parse_directory(std::move(doc), "test.ninfer");
    const auto& future_obj = dir.tensor(dir.object_index.at("w/future"));
    REQUIRE(future_obj.layout_parameters.size() == 2U);
    CHECK(future_obj.layout_parameters.at("block_k") == 64U);
    CHECK(future_obj.layout_parameters.at("codebook_entries") == 16U);

    // Empty layout_parameters on non-CSF tensor is accepted; non-empty is rejected on describe.
    const auto& empty_obj = dir.tensor(dir.object_index.at("w/empty"));
    CHECK(empty_obj.layout_parameters.empty());
    CHECK(ninfer::artifact::describe_tensor(empty_obj).bytes == 256U);

    auto bad_non_csf = empty_obj;
    bad_non_csf.layout_parameters.emplace("block_k", 64U);
    CHECK_THROWS_AS((void)ninfer::artifact::describe_tensor(bad_non_csf),
                    ninfer::artifact::ArtifactError);

    // CSF32 requires exactly {"exception_count": N}.
    const auto csf_geom = ninfer::weight_geometry(
        ninfer::QType::NVFP4_MUL, ninfer::QuantLayout::Csf32, std::array<std::uint64_t, 2>{32, 64},
        ninfer::WeightLayoutParameters{7U});
    ninfer::artifact::TensorObject csf_obj{
        "w/csf", {32, 64}, "nvfp4_mul", "csf_32x2_v1", 0, csf_geom.bytes, {{"exception_count", 7U}}};
    CHECK(ninfer::artifact::describe_tensor(csf_obj).csf.exception_count == 7U);

    auto csf_missing = csf_obj;
    csf_missing.layout_parameters.clear();
    CHECK_THROWS_AS((void)ninfer::artifact::describe_tensor(csf_missing),
                    ninfer::artifact::ArtifactError);

    auto csf_extra = csf_obj;
    csf_extra.layout_parameters.emplace("extra", 1U);
    CHECK_THROWS_AS((void)ninfer::artifact::describe_tensor(csf_extra),
                    ninfer::artifact::ArtifactError);

    // Malformed layout_parameters values fail at parse_directory time.
    const std::string bad_type_json =
        R"({"files":[{"path":null,"payload_bytes":4096}],)"
        R"("objects":[{"id":"w/a","kind":"tensor","shape":[8,16],"format":"bf16","layout":"contiguous_le_v1","offset":0,"bytes":256,"layout_parameters":123}],)"
        R"("components":{"text":{"config":{}}},"bindings":{},"uses":[]})";
    auto bad_type_doc = std::make_shared<const ninfer::json::Doc>(
        ninfer::artifact::parse_json(bad_type_json, "bad_type"));
    CHECK_THROWS_AS((void)ninfer::artifact::parse_directory(std::move(bad_type_doc), "test.ninfer"),
                    ninfer::artifact::ArtifactError);

    const std::string bad_val_json =
        R"({"files":[{"path":null,"payload_bytes":4096}],)"
        R"("objects":[{"id":"w/a","kind":"tensor","shape":[8,16],"format":"bf16","layout":"contiguous_le_v1","offset":0,"bytes":256,"layout_parameters":{"k":-1}}],)"
        R"("components":{"text":{"config":{}}},"bindings":{},"uses":[]})";
    auto bad_val_doc = std::make_shared<const ninfer::json::Doc>(
        ninfer::artifact::parse_json(bad_val_json, "bad_val"));
    CHECK_THROWS_AS((void)ninfer::artifact::parse_directory(std::move(bad_val_doc), "test.ninfer"),
                    ninfer::artifact::ArtifactError);
}

TEST_CASE("resolve_weight_read_mode honors overrides, env, and unified memory default") {
    struct EnvGuard {
        std::optional<std::string> saved;
        EnvGuard() {
            if (const char* v = std::getenv("NINFER_WEIGHT_IO")) { saved = v; }
            ::unsetenv("NINFER_WEIGHT_IO");
        }
        ~EnvGuard() {
            if (saved) {
                ::setenv("NINFER_WEIGHT_IO", saved->c_str(), 1);
            } else {
                ::unsetenv("NINFER_WEIGHT_IO");
            }
        }
    } guard;

    CHECK(ninfer::artifact::resolve_weight_read_mode(4096, std::nullopt, true) ==
          ninfer::io::ReadMode::Direct);
    CHECK(ninfer::artifact::resolve_weight_read_mode(4096, ninfer::io::ReadMode::Buffered, true) ==
          ninfer::io::ReadMode::Buffered);

    ::setenv("NINFER_WEIGHT_IO", "buffered", 1);
    CHECK(ninfer::artifact::resolve_weight_read_mode(4096, std::nullopt, true) ==
          ninfer::io::ReadMode::Buffered);

    ::setenv("NINFER_WEIGHT_IO", "direct", 1);
    CHECK(ninfer::artifact::resolve_weight_read_mode(4096, std::nullopt, false) ==
          ninfer::io::ReadMode::Direct);

    ::setenv("NINFER_WEIGHT_IO", "auto", 1);
    CHECK(ninfer::artifact::resolve_weight_read_mode(4096, std::nullopt, true) ==
          ninfer::io::ReadMode::Direct);

    ::setenv("NINFER_WEIGHT_IO", "invalid", 1);
    CHECK_THROWS_AS((void)ninfer::artifact::resolve_weight_read_mode(4096, std::nullopt, true),
                    ninfer::artifact::ArtifactError);
}
