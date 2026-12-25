#include <doctest.h>

#include "ninfer/artifact/binder.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "cuda_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/hash.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void write_u64_le(std::byte* dst, std::uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8 * i)) & 0xffu);
    }
}

__global__ void stamp_first_byte_kernel(std::byte* ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        reinterpret_cast<unsigned char*>(ptr)[0] ^= 0x5au;
    }
}

struct TestStoragePreparer final : ninfer::artifact::WeightStoragePreparer {
    mutable std::atomic<int> call_count{0};
    mutable std::vector<std::uint64_t> seen_bytes;

    void prepare_device_weight(const ninfer::WeightParent& parent,
                               const ninfer::artifact::WeightPrepRequest&,
                               ninfer::MemorySpan mutable_device_bytes, ninfer::MemorySpan,
                               const ninfer::ExecutionView& upload_stream) const override {
        CHECK(parent.memory_kind == ninfer::MemoryKind::Device);
        CHECK(mutable_device_bytes.data == const_cast<std::byte*>(parent.data));
        CHECK(mutable_device_bytes.bytes == parent.geometry.bytes);
        CHECK(upload_stream.valid());
        call_count.fetch_add(1, std::memory_order_relaxed);
        seen_bytes.push_back(parent.geometry.bytes);
        if (mutable_device_bytes.bytes > 0) {
            stamp_first_byte_kernel<<<1, 1, 0, cuda_stream_of(upload_stream)>>>(mutable_device_bytes.data);
            CUDA_CHECK(cudaGetLastError());
        }
    }
};

struct PaddedPanelPreparer final : ninfer::artifact::WeightStoragePreparer {
    mutable std::atomic<int> linear_calls{0};

    ninfer::artifact::WeightPrepPlan
    plan_device_weight(const ninfer::artifact::WeightPrepRequest& req) const override {
        const auto& g = req.geometry;
        if (req.usage != ninfer::WeightUsage::LinearMatrix || g.shape.size() != 2U) {
            return {g.bytes, g.alignment, 0U, {}};
        }
        // Raw fallback when the caller requires row slices finer than the 128-row block.
        if (req.row_slice_alignment > 0U && (req.row_slice_alignment % 128U) != 0U) {
            return {g.bytes, g.alignment, 0U, {}};
        }
        const std::uint64_t slice_rows  = 128U;
        const std::uint64_t padded_rows = ((g.shape[0] + slice_rows - 1U) / slice_rows) * slice_rows;
        const std::uint64_t code_bytes  = padded_rows * g.shape[1] * 2U;
        const std::uint64_t total_bytes = code_bytes + 512U;
        ninfer::PreparedWeightMeta meta{};
        meta.storage_tag      = 1U;
        meta.slice_kind       = ninfer::PreparedSliceKind::RowBlocked;
        meta.slice_rows       = static_cast<std::uint32_t>(slice_rows);
        meta.padded_rows      = static_cast<std::uint32_t>(padded_rows);
        meta.padded_cols      = static_cast<std::uint32_t>(g.shape[1]);
        meta.leading_rows     = static_cast<std::uint32_t>(padded_rows);
        meta.total_bytes      = total_bytes;
        meta.code_offset      = 0U;
        meta.code_bytes       = code_bytes;
        meta.block_code_bytes = slice_rows * g.shape[1] * 2U;
        return {total_bytes, 256U, 4096U, meta};
    }

    void prepare_device_weight(const ninfer::WeightParent& parent,
                               const ninfer::artifact::WeightPrepRequest& req,
                               ninfer::MemorySpan mutable_device_bytes, ninfer::MemorySpan scratch,
                               const ninfer::ExecutionView& upload_stream) const override {
        if (req.usage != ninfer::WeightUsage::LinearMatrix) { return; }
        if (req.row_slice_alignment > 0U && (req.row_slice_alignment % 128U) != 0U) { return; }
        CHECK(mutable_device_bytes.bytes >= parent.geometry.bytes + 512U);
        CHECK(scratch.bytes == 4096U);
        CHECK(scratch.data != nullptr);
        linear_calls.fetch_add(1, std::memory_order_relaxed);
        stamp_first_byte_kernel<<<1, 1, 0, cuda_stream_of(upload_stream)>>>(
            mutable_device_bytes.data);
        CUDA_CHECK(cudaGetLastError());
    }
};

std::vector<std::byte> readback_device(const ninfer::WeightParent& parent,
                                       const ninfer::DeviceContext& ctx) {
    std::vector<std::byte> host(static_cast<std::size_t>(parent.geometry.bytes));
    ninfer::copy_bytes(ninfer::MemorySpan{host.data(), host.size(), ninfer::MemoryKind::Cpu, -1},
                       ninfer::ConstMemorySpan{parent.data, host.size(), ninfer::MemoryKind::Device,
                                               parent.device_id},
                       ctx.transfer_view());
    return host;
}

// Self-contained v3 .ninfer artifact on temp storage so GPU materialization tests run
// deterministically across RTX 5090, DGX Spark, CI, and container hosts without external weights.
struct SyntheticGpuArtifact {
    std::filesystem::path dir;
    std::filesystem::path entry;
    std::vector<float> expected_expert_scales;

    explicit SyntheticGpuArtifact(const char* tag) {
        static std::atomic<std::uint64_t> seq{0};
        dir = std::filesystem::temp_directory_path() /
              ("ninfer_artifact_gpu_" + std::string(tag) + "_" +
               std::to_string(static_cast<long>(::getpid())) + "_" +
               std::to_string(seq.fetch_add(1, std::memory_order_relaxed)));
        std::filesystem::create_directories(dir);
        entry = dir / "model.ninfer";

        const std::array<std::uint64_t, 1> norm_shape{256};
        const auto g_norm = ninfer::weight_geometry(ninfer::QType::BF16,
                                                    ninfer::QuantLayout::Contiguous, norm_shape);

        const std::array<std::uint64_t, 2> q4_shape{256, 512};
        const auto g_q4 = ninfer::weight_geometry(ninfer::QType::Q4_G64_FP16,
                                                  ninfer::QuantLayout::RowSplit, q4_shape);

        const std::array<std::uint64_t, 3> moe_shape{16, 256, 256};
        const auto g_moe = ninfer::weight_geometry(
            ninfer::QType::NVFP4, ninfer::QuantLayout::BatchedBlockScaleK16M128x4, moe_shape);

        const std::array<std::uint64_t, 2> fp8_shape{256, 256};
        const auto g_fp8 = ninfer::weight_geometry(ninfer::QType::FP8_E4M3FN_ROW_BF16,
                                                   ninfer::QuantLayout::RowScale, fp8_shape);

        auto make_pattern = [](std::uint64_t bytes, std::uint32_t seed) {
            std::vector<std::byte> buf(static_cast<std::size_t>(bytes));
            for (std::size_t i = 0; i < buf.size(); ++i) {
                buf[i] = static_cast<std::byte>((i * 31u + seed * 17u + 13u) & 0xffu);
            }
            return buf;
        };

        auto b_norm = make_pattern(g_norm.bytes, 1);
        auto b_q4   = make_pattern(g_q4.bytes, 2);
        auto b_moe  = make_pattern(g_moe.bytes, 3);
        auto b_fp8  = make_pattern(g_fp8.bytes, 4);

        REQUIRE(g_moe.matrix_scale_count == 16);
        expected_expert_scales.resize(16);
        for (std::uint64_t e = 0; e < 16; ++e) {
            const float s = 0.25f + 0.05f * static_cast<float>(e);
            expected_expert_scales[static_cast<std::size_t>(e)] = s;
            std::memcpy(b_moe.data() + g_moe.matrix_scale_offset + e * sizeof(float), &s,
                        sizeof(float));
        }

        const std::uint64_t off0 = 0;
        const std::uint64_t off1 = ninfer::artifact::align_up(off0 + b_norm.size(), 4096, "off1");
        const std::uint64_t off2 = ninfer::artifact::align_up(off1 + b_q4.size(), 4096, "off2");
        const std::uint64_t off3 = ninfer::artifact::align_up(off2 + b_moe.size(), 4096, "off3");
        const std::uint64_t payload_total =
            ninfer::artifact::align_up(off3 + b_fp8.size(), 4096, "total");

        std::string json = "{";
        json += R"("files":[{"path":null,"payload_bytes":)" + std::to_string(payload_total) + "}],";
        json += R"("objects":[)";
        json += R"({"id":"weight/norm","kind":"tensor","shape":[256],"format":"bf16","layout":"contiguous_le_v1","offset":)" +
                std::to_string(off0) + R"(,"bytes":)" + std::to_string(b_norm.size()) + "},";
        json += R"({"id":"weight/q4_down","kind":"tensor","shape":[256,512],"format":"q4_g64_fp16","layout":"row_split_k128_v1","offset":)" +
                std::to_string(off1) + R"(,"bytes":)" + std::to_string(b_q4.size()) + "},";
        json += R"({"id":"weight/moe_nvfp4","kind":"tensor","shape":[16,256,256],"format":"nvfp4","layout":"batched_block_scale_k16_m128x4_v1","offset":)" +
                std::to_string(off2) + R"(,"bytes":)" + std::to_string(b_moe.size()) + "},";
        json += R"({"id":"weight/fp8_row","kind":"tensor","shape":[256,256],"format":"fp8_e4m3fn_row_bf16","layout":"row_scale_v1","offset":)" +
                std::to_string(off3) + R"(,"bytes":)" + std::to_string(b_fp8.size()) + "}";
        json += "],";
        json += R"("components":{"text":{"config":{"arch":"synthetic-gpu","hidden":256}}},)";
        json += R"("bindings":{)"
                R"("text/final_norm":{"object":"weight/norm"},)"
                R"("text/layers/0/mlp/down":{"object":"weight/q4_down"},)"
                R"("text/layers/1/mlp/down":{"object":"weight/q4_down"},)"
                R"("text/layers/0/moe/experts/down":{"object":"weight/moe_nvfp4"},)"
                R"("text/layers/0/proj/fp8":{"object":"weight/fp8_row"})"
                "},";
        json += R"("uses":[],)";
        json += R"("metadata":{"name":"synthetic-gpu-artifact"})";
        json += "}";

        std::array<std::byte, 32> header{};
        std::copy(ninfer::artifact::kEntryMagic.begin(), ninfer::artifact::kEntryMagic.end(),
                  header.begin());
        write_u64_le(header.data() + 8, json.size());
        for (std::size_t i = 0; i < 16; ++i) {
            header[16 + i] = static_cast<std::byte>(0xb0u + i);
        }

        const auto payload_start =
            ninfer::artifact::align_up(32 + json.size(), ninfer::artifact::kPayloadAlignment, "ps");
        std::vector<std::byte> file_buf(static_cast<std::size_t>(payload_start + payload_total),
                                        std::byte{0});
        std::memcpy(file_buf.data(), header.data(), header.size());
        std::memcpy(file_buf.data() + 32, json.data(), json.size());
        std::memcpy(file_buf.data() + payload_start + off0, b_norm.data(), b_norm.size());
        std::memcpy(file_buf.data() + payload_start + off1, b_q4.data(), b_q4.size());
        std::memcpy(file_buf.data() + payload_start + off2, b_moe.data(), b_moe.size());
        std::memcpy(file_buf.data() + payload_start + off3, b_fp8.data(), b_fp8.size());

        std::ofstream ofs(entry, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_buf.data()),
                  static_cast<std::streamsize>(file_buf.size()));
        REQUIRE(ofs.good());
    }

    ~SyntheticGpuArtifact() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST_CASE("Artifact v3 GPU materialization: Buffered vs Direct XXH3 parity, ColSharded Q4, Omitted zero-IO, and WeightStoragePreparer") {
    SyntheticGpuArtifact art("dense");
    ninfer::DeviceContext ctx(0);
    ninfer::artifact::Reader reader(art.entry);
    CHECK(reader.directory().objects.size() == 4);
    CHECK(reader.directory().bindings.size() == 5);
    CHECK(reader.directory().component("text").config.is_object());

    const auto h_norm = reader.directory().bindings.at("text/final_norm").parts.at(0).object;
    const auto h_q4   = reader.find("weight/q4_down");
    const auto& g_q4  = reader.geometry(h_q4);
    CHECK(g_q4.format == ninfer::QType::Q4_G64_FP16);

    const std::vector<ninfer::artifact::PlacementRequest> reqs = {
        {h_norm, ninfer::MemoryKind::Device, 0},
        {h_q4, ninfer::MemoryKind::Device, 0},
        {h_norm, ninfer::MemoryKind::Cpu, -1, ninfer::artifact::HostAccess::DeviceTransfer},
    };

    auto exec_view = ctx.transfer_view();

    // 1. Buffered mode GPU upload.
    ninfer::artifact::MaterializeOptions opts_buf;
    opts_buf.read_mode_override = ninfer::io::ReadMode::Buffered;
    auto mat_buf = ninfer::artifact::materialize(
        reader, ninfer::artifact::plan_materialization(reader, reqs), &exec_view, opts_buf);
    CHECK(mat_buf.stats().read_mode == ninfer::io::ReadMode::Buffered);
    CHECK(mat_buf.stats().h2d_bytes == reader.geometry(h_norm).bytes + g_q4.bytes);

    // Registered Host transfer view works for offload path.
    auto transfer_view = mat_buf.host_transfer_view(h_norm);
    CHECK(transfer_view.device_address != nullptr);
    CHECK(transfer_view.host.bytes == reader.geometry(h_norm).bytes);

    // 2. Direct mode GPU upload.
    ninfer::artifact::MaterializeOptions opts_dir;
    opts_dir.read_mode_override = ninfer::io::ReadMode::Direct;
    auto mat_dir = ninfer::artifact::materialize(
        reader, ninfer::artifact::plan_materialization(reader, reqs), &exec_view, opts_dir);
    CHECK(mat_dir.stats().read_mode == ninfer::io::ReadMode::Direct);

    // Compare XXH3-128 hashes of Buffered GPU readback, Direct GPU readback, and raw disk read.
    const auto rb_buf_q4 = readback_device(mat_buf.device_parent(h_q4), ctx);
    const auto rb_dir_q4 = readback_device(mat_dir.device_parent(h_q4), ctx);
    const auto raw_q4    = reader.read_object(h_q4);
    CHECK(ninfer::hash128(rb_buf_q4) == ninfer::hash128(raw_q4));
    CHECK(ninfer::hash128(rb_dir_q4) == ninfer::hash128(raw_q4));

    const auto rb_buf_norm = readback_device(mat_buf.device_parent(h_norm), ctx);
    const auto rb_dir_norm = readback_device(mat_dir.device_parent(h_norm), ctx);
    CHECK(ninfer::hash128(rb_buf_norm) == ninfer::hash128(rb_dir_norm));
    CHECK(std::memcmp(rb_buf_norm.data(), mat_buf.host_parent(h_norm).data, rb_buf_norm.size()) == 0);

    // 3. WeightStoragePreparer hook invoked on each device tensor and mutates in-place on stream.
    TestStoragePreparer preparer;
    ninfer::artifact::MaterializeOptions opts_prep;
    opts_prep.read_mode_override = ninfer::io::ReadMode::Buffered;
    opts_prep.storage_preparer   = &preparer;
    auto mat_prep = ninfer::artifact::materialize(
        reader, ninfer::artifact::plan_materialization(reader, reqs), &exec_view, opts_prep);
    CHECK(preparer.call_count.load() == 2);
    const auto rb_prep_norm = readback_device(mat_prep.device_parent(h_norm), ctx);
    CHECK(rb_prep_norm[0] ==
          static_cast<std::byte>(std::to_integer<unsigned>(rb_buf_norm[0]) ^ 0x5au));
    CHECK(std::memcmp(rb_prep_norm.data() + 1, rb_buf_norm.data() + 1, rb_prep_norm.size() - 1) == 0);

    // 4. ShardingRule ColSharded & StageOwned Omitted on Q4_G64_FP16 via RankWeightPlan.
    ninfer::model::ParallelConfig tspec;
    tspec.tp_size      = 2;
    tspec.pp_size      = 2;
    tspec.stage_layers = {{0, 1}, {1, 2}};
    const auto topo    = ninfer::model::build_topology(tspec);

    const auto& down_binding = reader.directory().bindings.at("text/layers/0/mlp/down");
    REQUIRE(down_binding.whole_object);
    const auto down_obj   = down_binding.parts.at(0).object;
    const auto down_shape = reader.directory().tensor(down_obj).shape;
    REQUIRE(down_shape == std::vector<std::uint64_t>{256, 512});

    ninfer::model::ShardingRule col_rule;
    col_rule.kind             = ninfer::model::ShardingKind::ColSharded;
    col_rule.quant_group_size = 128;

    ninfer::model::ShardingRule omit_rule;
    omit_rule.kind       = ninfer::model::ShardingKind::StageOwned;
    omit_rule.stage_role = ninfer::model::StageRole::Layer;
    omit_rule.layer_idx  = 1;

    std::vector<ninfer::model::WeightParamSpec> specs = {
        {0, "text/layers/0/mlp/down", down_shape, col_rule},
        {1, "text/layers/1/mlp/down", down_shape, omit_rule},
    };
    const auto r0_plan = ninfer::model::plan_rank_weights(specs, topo, 0);
    CHECK(r0_plan.sliced_count == 1);
    CHECK(r0_plan.omitted_count == 1);

    auto built = ninfer::artifact::build_rank_tensor_requests(reader, r0_plan,
                                                              ninfer::MemoryKind::Device, 0);
    CHECK(built.requests.size() == 1);
    CHECK(built.omitted_count == 1);
    auto mplan = ninfer::artifact::plan_materialization(reader, built.requests);
    const auto sid = mplan.requests.at(0);
    auto mat_shard = ninfer::artifact::materialize(reader, std::move(mplan), &exec_view);
    const auto& sliced_p = mat_shard.parent(sid, ninfer::MemoryKind::Device, 0);
    CHECK(sliced_p.geometry.shape == std::vector<std::uint64_t>{256, 256});

    // Verify all-Omitted plan performs 0 disk reads and 0 device allocations.
    std::vector<ninfer::model::WeightParamSpec> omit_only = {
        {0, "text/layers/1/mlp/down", down_shape, omit_rule},
    };
    const auto omit_plan = ninfer::model::plan_rank_weights(omit_only, topo, 0);
    auto omit_built = ninfer::artifact::build_rank_tensor_requests(reader, omit_plan,
                                                                   ninfer::MemoryKind::Device, 0);
    auto omit_mat = ninfer::artifact::materialize(
        reader, ninfer::artifact::plan_materialization(reader, omit_built.requests), &exec_view);
    CHECK(omit_mat.stats().read_bytes == 0);
    CHECK(omit_mat.stats().h2d_bytes == 0);
    CHECK(omit_mat.stats().device_capacity_bytes == 0);
}

TEST_CASE("Artifact v3 GPU materialization: 3D NVFP4 ExpertSharded + FP8 RowSharded Buffered/Direct parity") {
    SyntheticGpuArtifact art("moe");
    ninfer::DeviceContext ctx(0);
    auto exec_view = ctx.transfer_view();
    ninfer::artifact::Reader reader(art.entry);

    const auto& moe_binding = reader.directory().bindings.at("text/layers/0/moe/experts/down");
    REQUIRE(moe_binding.whole_object);
    const auto moe_obj   = moe_binding.parts.at(0).object;
    const auto moe_shape = reader.directory().tensor(moe_obj).shape;
    REQUIRE(moe_shape == std::vector<std::uint64_t>{16, 256, 256});
    CHECK(reader.geometry(moe_obj).format == ninfer::QType::NVFP4);

    const auto fp8_obj   = reader.find("weight/fp8_row");
    const auto& fp8_geom = reader.geometry(fp8_obj);
    CHECK(fp8_geom.format == ninfer::QType::FP8_E4M3FN_ROW_BF16);

    ninfer::model::ParallelConfig ep_spec;
    ep_spec.dp_size    = 4;
    ep_spec.ep_size    = 4;
    const auto ep_topo = ninfer::model::build_topology(ep_spec);

    ninfer::model::ShardingRule ep_rule;
    ep_rule.kind        = ninfer::model::ShardingKind::ExpertSharded;
    ep_rule.num_experts = 16;

    std::vector<ninfer::model::WeightParamSpec> ep_params = {
        {0, "text/layers/0/moe/experts/down", moe_shape, ep_rule},
    };
    const auto r1_plan = ninfer::model::plan_rank_weights(ep_params, ep_topo, 1);
    REQUIRE(r1_plan.expert_count == 1);
    CHECK(r1_plan.assignments[0].expert_ids == std::vector<std::uint32_t>{4, 5, 6, 7});

    auto built_ep = ninfer::artifact::build_rank_tensor_requests(reader, r1_plan,
                                                                 ninfer::MemoryKind::Device, 0);
    // Add a RowSharded slice of the FP8 tensor (second half of rows).
    const std::uint64_t half_rows = fp8_geom.shape[0] / 2;
    const std::array<std::uint64_t, 2> fp8_slice_shape{half_rows, fp8_geom.shape[1]};
    const std::array<ninfer::artifact::MatrixSlice, 1> fp8_slices{
        ninfer::artifact::MatrixSlice{fp8_obj, half_rows, 0, half_rows, fp8_geom.shape[1], 0, 0}};
    built_ep.requests.push_back(
        {ninfer::artifact::slice_tensor(reader, fp8_slice_shape, fp8_slices),
         ninfer::MemoryKind::Device, 0});

    // Materialize in both Buffered and Direct modes and assert exact XXH3-128 parity.
    auto plan_b = ninfer::artifact::plan_materialization(reader, built_ep.requests);
    const auto sid_moe = plan_b.requests[0];
    const auto sid_fp8 = plan_b.requests[1];
    ninfer::artifact::MaterializeOptions opt_b;
    opt_b.read_mode_override = ninfer::io::ReadMode::Buffered;
    auto mat_b = ninfer::artifact::materialize(reader, std::move(plan_b), &exec_view, opt_b);

    auto plan_d = ninfer::artifact::plan_materialization(reader, built_ep.requests);
    ninfer::artifact::MaterializeOptions opt_d;
    opt_d.read_mode_override = ninfer::io::ReadMode::Direct;
    auto mat_d = ninfer::artifact::materialize(reader, std::move(plan_d), &exec_view, opt_d);

    const auto& moe_p_b = mat_b.parent(sid_moe, ninfer::MemoryKind::Device, 0);
    const auto& moe_p_d = mat_d.parent(sid_moe, ninfer::MemoryKind::Device, 0);
    CHECK(moe_p_b.geometry.shape == std::vector<std::uint64_t>{4, 256, 256});
    REQUIRE(moe_p_b.matrix_scales.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(std::abs(moe_p_b.matrix_scales[i] - art.expected_expert_scales[4 + i]) < 1e-6f);
    }
    CHECK(ninfer::hash128(readback_device(moe_p_b, ctx)) ==
          ninfer::hash128(readback_device(moe_p_d, ctx)));

    // Verify FP8 RowSharded slice matches raw disk codes & row scales byte-for-byte.
    const auto& fp8_p_b = mat_b.parent(sid_fp8, ninfer::MemoryKind::Device, 0);
    const auto rb_fp8   = readback_device(fp8_p_b, ctx);
    const auto raw_fp8  = reader.read_object(fp8_obj);
    const auto code_bytes_half = static_cast<std::size_t>(half_rows * fp8_geom.shape[1]);
    CHECK(std::memcmp(rb_fp8.data(), raw_fp8.data() + code_bytes_half, code_bytes_half) == 0);
    CHECK(std::memcmp(rb_fp8.data() + fp8_p_b.geometry.scale_offset,
                      raw_fp8.data() + fp8_geom.scale_offset + half_rows * 2,
                      static_cast<std::size_t>(half_rows * 2)) == 0);

    // Verify 2-phase WeightStoragePreparer:
    //  - LookupTable (Raw) and LinearMatrix with row_slice_alignment=4 (fallback Raw) deduplicate zero-copy;
    //  - LinearMatrix with row_slice_alignment=0 splits into RowBlocked (storage_tag=1, slice_rows=128)
    //    with padded capacity + transient scratch and enforces slice_rows alignment on native_weight slices.
    PaddedPanelPreparer panel_prep;
    const auto h_fp8_tensor = ninfer::artifact::whole_tensor(reader, fp8_obj);
    const std::vector<ninfer::artifact::TensorRequest> split_reqs = {
        {h_fp8_tensor, ninfer::MemoryKind::Device, 0, ninfer::artifact::HostAccess::CpuOnly, 0U,
         ninfer::WeightUsage::LookupTable, 0U, 0U},
        {h_fp8_tensor, ninfer::MemoryKind::Device, 0, ninfer::artifact::HostAccess::CpuOnly, 0U,
         ninfer::WeightUsage::LinearMatrix, 0U, 0U},
        {h_fp8_tensor, ninfer::MemoryKind::Device, 0, ninfer::artifact::HostAccess::CpuOnly, 0U,
         ninfer::WeightUsage::LinearMatrix, 0U, 4U},
    };
    auto split_plan = ninfer::artifact::plan_materialization(reader, split_reqs, {}, &panel_prep);
    CHECK(split_plan.requests[0] != split_plan.requests[1]);
    CHECK(split_plan.requests[0] == split_plan.requests[2]);
    CHECK(split_plan.max_prep_scratch_bytes == 4096U);
    const auto sid_lut = split_plan.requests[0];
    const auto sid_lin = split_plan.requests[1];
    ninfer::artifact::MaterializeOptions opts_panel;
    opts_panel.read_mode_override = ninfer::io::ReadMode::Buffered;
    opts_panel.storage_preparer   = &panel_prep;
    auto mat_panel =
        ninfer::artifact::materialize(reader, std::move(split_plan), &exec_view, opts_panel);
    CHECK(panel_prep.linear_calls.load() == 1);
    const auto& p_lut = mat_panel.parent(sid_lut, ninfer::MemoryKind::Device, 0);
    const auto& p_lin = mat_panel.parent(sid_lin, ninfer::MemoryKind::Device, 0);
    CHECK(p_lut.prepared.storage_tag == 0U);
    CHECK(p_lin.prepared.storage_tag == 1U);
    CHECK(p_lin.prepared.slice_kind == ninfer::PreparedSliceKind::RowBlocked);
    CHECK(p_lin.prepared.slice_rows == 128U);
    CHECK(p_lut.data != p_lin.data);
    // Aligned row slice [128, 256) advances qdata by 1 block; unaligned slice [64, 192) throws.
    ninfer::WeightView ok_slice{{128U, 256U}, {{&p_lin, 128U * 256U, 256U * 256U}}};
    const auto w_ok = ninfer::native_weight(ok_slice);
    CHECK(w_ok.qdata == p_lin.data + p_lin.prepared.block_code_bytes);
    CHECK(w_ok.prepared.storage_tag == 1U);
    CHECK(w_ok.prepared.leading_rows == 128U);
    ninfer::WeightView bad_slice{{128U, 256U}, {{&p_lin, 64U * 256U, 192U * 256U}}};
    CHECK_THROWS_AS((void)ninfer::native_weight(bad_slice), std::invalid_argument);
}
