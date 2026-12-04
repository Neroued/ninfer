#include "artifact/fixture.h"
#include "models/qwen4/startup.h"
#include "models/qwen4/execution/ffn.h"
#include "models/qwen4/program/internal.h"

#include <iostream>

using namespace ninfer;
namespace q4 = models::qwen4;
using test::artifact_fixture::require;

namespace {
int check_dense_gpu(const artifact::Reader& reader, std::shared_ptr<const q4::ModelDefinition> def,
                    std::shared_ptr<const q4::execution::ModelProfile> profile) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    DeviceContext device;
    auto shard = q4::materialize_model(q4::resolve_load(reader, def, device.device()), device);
    require(std::holds_alternative<std::monostate>(shard->ple_table()),
            "unexpected Dense PLE backing");
    q4::execution::Parameters p(*shard, profile);
    const int hidden = q4::dimension(def->config().text.hidden);
    std::vector<std::uint16_t> input(2 * hidden), output(input.size());
    input[0]          = 0x4200; // 32
    input[1]          = 0x4040; // 3
    input[hidden]     = 0x4200;
    input[hidden + 1] = 0xbf80; // -1
    DeviceBuffer x(device.device(), 2 * input.size()), y(device.device(), x.size());
    x.copy_from_host(input.data(), x.size());
    auto input_view = Tensor(x.span(), DType::BF16, {hidden, 2});
    auto result     = Tensor(y.span(), DType::BF16, {hidden, 2});
    DeviceBuffer scratch(device.device(),
                         q4::execution::feed_forward_workspace_bytes(profile->mtp->layer, 2, 2));
    MemoryArena arena(scratch.span());
    for (const auto* layer : {&p.text.layers.front(), &p.mtp->layer}) {
        q4::execution::feed_forward(input_view, *layer, result, {}, arena, device.execution_view());
        device.synchronize();
        y.copy_to_host(output.data(), y.size());
        // Column 7 is -2 * BF16(SiLU(32) * up). SiLU(32) rounds to 32 in both products.
        for (int i = 0; i < 2 * hidden; ++i) {
            const unsigned expected = i == 7 ? 0xc340 : i == hidden + 7 ? 0x4280 : 0;
            require(output[i] == expected,
                    "Dense SwiGLU differs from sparse mathematical reference");
        }
    }
    EngineOptions o;
    o.max_context = o.prefill_chunk = 128;
    o.max_concurrency               = 1;
    o.use_cuda_graph                = true;
    o.enable_vision                 = false;
    o.speculative                   = {SpeculativeBackend::Mtp, 3};
    auto batches                    = std::make_shared<const models::BatchExecutionPlan>(
        models::make_batch_execution_spec(1, 1, true));
    auto plan = q4::plan_graph_probe(profile, {}, o, batches, device, {});
    require(!plan.ple && !plan.moe && !plan.ple_prepare_bytes && !plan.ple_upload.device_bytes &&
                !plan.pinned_ple_handoff_bytes,
            "Dense execution reserved unused producers");
    q4::detail::RankProgramImpl program(p, std::move(plan), device);
    {
        q4::detail::GraphInputs inputs(program);
        inputs.prepare();
        const auto& frame = *program.resources.buffers().mtp;
        const auto call   = program.resources.mtp_batch(frame.draft_steps[0], 1, 1, 1);
        inputs.batch(call, 1);
        const int streams = q4::dimension(def->config().text.hc.streams);
        std::vector<std::uint16_t> conditioning(hidden * streams, 0);
        // Place 2.0 in one stream of four so global RMS across all streams is 1.0 (output 2.0),
        // whereas per-stream grouped RMSNorm would normalize that stream to 1.0.
        std::fill_n(conditioning.begin() + (streams - 1) * hidden, hidden, std::uint16_t{0x4000});
        DeviceBuffer source(device.device(), 2 * conditioning.size()),
            dest(device.device(), source.size());
        source.copy_from_host(conditioning.data(), source.size());
        Tensor residual(source.span(), DType::BF16, {hidden * streams, 1});
        Tensor result(dest.span(), DType::BF16, {hidden * streams, 1});
        q4::execution::mtp_forward(def->config().text, profile->local.qsa, *p.mtp, residual, call,
                                   program.mtp_working_tail(0, 1), program.mtp_working_tail(1, 1),
                                   program.resources.mtp->layer(0),
                                   {program.resources.tensor(frame.sample), result},
                                   program.resources.workspace, program.cuda);
        device.synchronize();
        dest.copy_to_host(conditioning.data(), dest.size());
        // Global RMSNorm across all streams leaves the nonzero stream at 2.0; only fc_hidden[0,0]
        // is nonzero.
        for (std::size_t i = 0; i < conditioning.size(); ++i)
            require(conditioning[i] == (i == std::size_t(streams - 1) * hidden ? 0x4000 : 0),
                    "MTP global conditioning projection");
    }
    program.initialize_graphs();
    require(program.graphs->topology() == models::ProposalTopology::FusedGatedMtp,
            "no-PLE Dense MTP graph topology");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) return 1;
        artifact::Reader reader(argv[1]);
        EngineOptions o;
        o.max_context     = 1536;
        o.max_concurrency = 1;
        const bool dense  = std::string_view(argv[2]).starts_with("dense");
        if (dense) o.speculative = {SpeculativeBackend::Mtp, 3};
        o.enable_vision = false;
        auto def        = q4::read_definition(reader, models::load_options(o));
        const auto& c   = def->config().text;
        if (std::string_view(argv[2]) == "exp-state") {
            const auto state = q4::plan_state_image(def->config(), c.gdn);
            require(c.is_moe() && c.ple && state.ple_history && state.gdn.spec.layers == 1 &&
                        !state.mtp_qsa,
                    "legacy hybrid PLE state");
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
            DeviceContext device;
            auto model = q4::materialize_model(
                q4::resolve_load(reader, def, device.device(), {}, q4::ple::Placement::Device),
                device);
            const auto& table = std::get<q4::DevicePleTable>(model->ple_table());
            require(table.shards.size() == c.ple->shards &&
                        table.shards.front().rows == c.ple->rows_per_shard &&
                        table.shards.front().row_begin == 0 &&
                        table.shards.front().pages.device == device.device(),
                    "single rank Device PLE materialization");
            return 0;
        }
        if (!dense) {
            require(c.is_moe() && c.ple && def->expert_banks().size() == c.layers.size() &&
                        !def->ple_parameters().shards.empty(),
                    "legacy MoE/PLE binding");
            return 0;
        }
        require(!c.is_moe() && !c.ple && !def->weights().text.ple && def->expert_banks().empty(),
                "Dense definition retained optional components");
        const auto profile = q4::execution::describe_model(*def);
        require(profile->mtp && !profile->text.ple && !q4::describe_moe_plan(*profile, {}) &&
                    std::holds_alternative<q4::execution::DenseFfnProfile>(profile->mtp->layer.ffn),
                "Dense MTP profile");
        if (std::string_view(argv[2]) == "dense-gpu") return check_dense_gpu(reader, def, profile);
        const auto shape = q4::describe_execution_shape(*profile, o);
        require(shape.prefill_chunk == 1024, "Dense chunk default");
        const auto workspace = q4::execution::plan_workspace(*profile, o, 128, 128, nullptr);
        require(workspace.prefill && workspace.mtp && workspace.verify && workspace.history,
                "Dense workspace");
        const auto state = q4::plan_state_image(def->config(), c.gdn);
        require(!state.ple_history && state.mtp_qsa && state.conditioning, "no-PLE state with MTP");
        LayoutBuilder layout;
        const auto buffers = q4::plan_buffers(layout, def->config(), o, 128, profile->public_tokens,
                                              c.gdn, c.vocabulary, 1, false);
        require(!buffers.ple_records && !buffers.ple_embedding && !buffers.batch.raw_tail &&
                    !buffers.packed_main->raw_tail && buffers.mtp,
                "no-PLE frame");
        DeploymentOptions d;
        d.control_host = "127.0.0.1";
        d.parallel     = {2, 1, 1, 1};
        d.nodes        = {{0, {}, "/worker", "/model", {}}, {1, "rank1", "/worker", "/model", {}}};
        d.ranks        = {{0, 0, 0}, {1, 1, 0}};
        const auto tp  = q4::plan_parallel(*def, d);
        for (const auto& rank : tp.ranks) {
            require(rank.experts.empty() && !rank.ple_shards.size,
                    "unexpected TP expert or PLE assignment");
            const auto check = [&](const q4::BlockWeights& block) {
                const auto& f    = std::get<models::DenseWeights>(block.ffn);
                const auto width = c.dense_ffn().intermediate / 2;
                unsigned seen    = 0;
                for (const auto& a : rank.assemblies) {
                    for (const auto& s : a.slices) {
                        if (s.parameter == f.gate || s.parameter == f.up) {
                            require(s.row == rank.rank * width && s.rows == width &&
                                        s.destination_row == (s.parameter == f.up ? width : 0) &&
                                        a.shape == artifact::Shape{2 * width, c.hidden},
                                    "SwiGLU half partition");
                            ++seen;
                        }
                        if (s.parameter == f.down) {
                            require(s.column == rank.rank * width && s.columns == width &&
                                        s.rows == c.hidden,
                                    "Dense down projection partition");
                            ++seen;
                        }
                    }
                }
                require(seen == 3, "incomplete Dense TP assembly");
            };
            for (const auto& b : def->weights().text.layers) check(b);
            check(def->weights().mtp->layer);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
