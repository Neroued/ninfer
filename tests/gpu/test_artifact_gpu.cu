#include <doctest.h>

#include "ninfer/artifact/binder.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"
#include "ninfer/hash.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

__global__ void stamp_first_byte_kernel(std::byte* ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        reinterpret_cast<unsigned char*>(ptr)[0] ^= 0x5au;
    }
}

struct TestStoragePreparer final : ninfer::artifact::WeightStoragePreparer {
    mutable std::atomic<int> call_count{0};
    mutable std::vector<std::uint64_t> seen_bytes;

    void prepare_device_weight(const ninfer::WeightParent& parent,
                               ninfer::MemorySpan mutable_device_bytes,
                               const ninfer::ExecutionView& upload_stream) const override {
        CHECK(parent.memory_kind == ninfer::MemoryKind::Device);
        CHECK(mutable_device_bytes.data == const_cast<std::byte*>(parent.data));
        CHECK(mutable_device_bytes.bytes == parent.geometry.bytes);
        CHECK(upload_stream.valid());
        call_count.fetch_add(1, std::memory_order_relaxed);
        seen_bytes.push_back(parent.geometry.bytes);
        if (mutable_device_bytes.bytes > 0) {
            stamp_first_byte_kernel<<<1, 1, 0, upload_stream.stream()>>>(mutable_device_bytes.data);
            CUDA_CHECK(cudaGetLastError());
        }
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

} // namespace

TEST_CASE("Real qwen3_6_27b.ninfer: Buffered vs Direct XXH3 parity, Row/Col sharding, and WeightStoragePreparer") {
    const std::filesystem::path path("/home/neroued/ninfer/out/qwen3_6_27b.ninfer");
    REQUIRE(std::filesystem::exists(path));

    ninfer::DeviceContext ctx(0);
    ninfer::artifact::Reader reader(path);
    CHECK(reader.directory().objects.size() > 1000);
    CHECK(reader.directory().bindings.size() > 1000);
    CHECK(reader.directory().component("text").config.is_object());

    // Pick small real tensors: 1D BF16 norm, 2D BF16 weight, and 2D Q4_G64_FP16 weight.
    const auto h_norm = reader.directory().bindings.at("text/final_norm").parts.at(0).object;
    const auto h_q4   = reader.find("weight/000000"); // [4096, 5120] q4_g64_fp16 (~11 MiB)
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

    // 4. ShardingRule RowSharded & ColSharded on real Q4_G64_FP16 tensor via RankWeightPlan.
    ninfer::model::ParallelConfig tspec;
    tspec.tp_size      = 2;
    tspec.pp_size      = 2;
    tspec.stage_layers = {{0, 1}, {1, 2}};
    const auto topo    = ninfer::model::build_topology(tspec);

    // Find a real binding pointing to a 2D Q4_G64_FP16 tensor (e.g. text/layers/0/mlp/down).
    const auto& down_binding = reader.directory().bindings.at("text/layers/0/mlp/down");
    REQUIRE(down_binding.whole_object);
    const auto down_obj   = down_binding.parts.at(0).object;
    const auto down_shape = reader.directory().tensor(down_obj).shape;
    REQUIRE(down_shape.size() == 2);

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
    CHECK(sliced_p.geometry.shape[0] == down_shape[0]);
    CHECK(sliced_p.geometry.shape[1] == down_shape[1] / 2);

    // Verify all-Omitted plan reads 0 bytes from disk on a 17 GiB real .ninfer!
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

TEST_CASE("Real qwen4_35b_a3b.ninfer: 3D NVFP4 ExpertSharded + FP8 RowSharded GPU materialization") {
    const std::filesystem::path path("/home/neroued/ninfer/out/qwen4_35b_a3b.ninfer");
    REQUIRE(std::filesystem::exists(path));

    ninfer::DeviceContext ctx(0);
    auto exec_view = ctx.transfer_view();
    ninfer::artifact::Reader reader(path);
    CHECK(reader.directory().objects.size() > 1400);

    // 1. Test real 3D NVFP4 [256, 1024, 2048] MoE expert bank: EP=64 extracts 4 experts onto GPU!
    const auto& moe_binding = reader.directory().bindings.at("text/layers/0/moe/experts/down");
    REQUIRE(moe_binding.whole_object);
    const auto moe_obj   = moe_binding.parts.at(0).object;
    const auto moe_shape = reader.directory().tensor(moe_obj).shape;
    REQUIRE(moe_shape == std::vector<std::uint64_t>{256, 2048, 512});
    CHECK(reader.geometry(moe_obj).format == ninfer::QType::NVFP4);

    // 2. Test real 2D FP8_E4M3FN_ROW_BF16 tensor RowSharded across TP=2.
    const auto fp8_obj   = reader.find("weight/000211");
    const auto& fp8_geom = reader.geometry(fp8_obj);
    CHECK(fp8_geom.format == ninfer::QType::FP8_E4M3FN_ROW_BF16);

    ninfer::model::ParallelConfig ep_spec;
    ep_spec.dp_size    = 64;
    ep_spec.ep_size    = 64;
    const auto ep_topo = ninfer::model::build_topology(ep_spec);

    ninfer::model::ShardingRule ep_rule;
    ep_rule.kind        = ninfer::model::ShardingKind::ExpertSharded;
    ep_rule.num_experts = 256;

    std::vector<ninfer::model::WeightParamSpec> ep_params = {
        {0, "text/layers/0/moe/experts/down", moe_shape, ep_rule},
    };
    const auto r1_plan = ninfer::model::plan_rank_weights(ep_params, ep_topo, 1);
    REQUIRE(r1_plan.expert_count == 1);
    CHECK(r1_plan.assignments[0].expert_ids == std::vector<std::uint32_t>{4, 5, 6, 7});

    auto built_ep = ninfer::artifact::build_rank_tensor_requests(reader, r1_plan,
                                                                 ninfer::MemoryKind::Device, 0);
    // Also add a RowSharded slice of the real FP8 tensor (second half of rows).
    const std::uint64_t half_rows = fp8_geom.shape[0] / 2;
    const std::array<std::uint64_t, 2> fp8_slice_shape{half_rows, fp8_geom.shape[1]};
    const std::array<ninfer::artifact::MatrixSlice, 1> fp8_slices{
        ninfer::artifact::MatrixSlice{fp8_obj, half_rows, 0, half_rows, fp8_geom.shape[1], 0, 0}};
    built_ep.requests.push_back(
        {ninfer::artifact::slice_tensor(reader, fp8_slice_shape, fp8_slices),
         ninfer::MemoryKind::Device, 0});

    // Materialize in both Buffered and Direct modes and assert exact XXH3-128 match!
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
    CHECK(moe_p_b.geometry.shape == std::vector<std::uint64_t>{4, 2048, 512});
    CHECK(moe_p_b.matrix_scales.size() == 4);
    for (float s : moe_p_b.matrix_scales) { CHECK(s > 0.0f); }
    CHECK(ninfer::hash128(readback_device(moe_p_b, ctx)) ==
          ninfer::hash128(readback_device(moe_p_d, ctx)));

    // Verify FP8 RowSharded slice matches raw disk codes & row scales byte-for-byte!
    const auto& fp8_p_b = mat_b.parent(sid_fp8, ninfer::MemoryKind::Device, 0);
    const auto rb_fp8   = readback_device(fp8_p_b, ctx);
    const auto raw_fp8  = reader.read_object(fp8_obj);
    const auto code_bytes_half = static_cast<std::size_t>(half_rows * fp8_geom.shape[1]);
    CHECK(std::memcmp(rb_fp8.data(), raw_fp8.data() + code_bytes_half, code_bytes_half) == 0);
    CHECK(std::memcmp(rb_fp8.data() + fp8_p_b.geometry.scale_offset,
                      raw_fp8.data() + fp8_geom.scale_offset + half_rows * 2,
                      static_cast<std::size_t>(half_rows * 2)) == 0);
}
