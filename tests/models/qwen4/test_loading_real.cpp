#include "models/qwen4/load.h"
#include "models/qwen4/startup.h"
#include "models/qwen4/ple/placement.h"
#include "models/qwen4/program/resources.h"
#include "models/qwen4/program/ple_driver.h"
#include "artifact/fixture.h"
#include "core/transfer.h"
#include "core/platform.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <sys/resource.h>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4;
using test::artifact_fixture::require;
constexpr std::size_t GiB = 1024ULL * 1024 * 1024;

void ple_budget(const artifact::Reader& reader, DeviceContext& device) {
    using namespace q4::ple;
    EngineOptions options;
    options.enable_vision                     = false;
    options.use_cuda_graph                    = false;
    options.max_context                       = 512;
    options.prefill_chunk                     = 256;
    options.context_cache.host_capacity_bytes = 0;
    options.context_capacity = ContextCapacityPolicy::explicit_capacity(512ULL << 20);
    const q4::Startup startup(reader, reader, options, device.device());

    // Startup receives the memory offer after charging the candidate's ordinary weights.
    constexpr auto gpu_offer = 8 * GiB;
    constexpr auto resident  = models::WeightPlacement::Resident;
    const auto device_plan   = startup.plan(device, options, resident, 96 * GiB, 64 * GiB);
    require(device_plan && device_plan->preparation.ple_placement == Placement::Device,
            "Auto Device PLE");
#if NINFER_SHARED_PHYSICAL_MEMORY
    require(!device_plan->sequence.ple_upload.device_bytes &&
                !device_plan->sequence.pinned_ple_handoff_bytes,
            "Device PLE reserved handoff resources");
    const auto disk = startup.plan(device, options, resident, gpu_offer, 64 * GiB);
    require(disk && disk->preparation.ple_placement == Placement::Disk, "Auto Disk PLE");
    options.ple_placement    = PlePlacement::Disk;
    const auto explicit_disk = startup.plan(device, options, resident, 96 * GiB, 64 * GiB);
    require(explicit_disk && explicit_disk->preparation.ple_placement == Placement::Disk,
            "explicit Disk PLE");
    options.ple_placement   = PlePlacement::Host;
    const auto rejects_host = [](auto&& action) {
        try {
            action();
        } catch (const std::invalid_argument& error) {
            require(std::string_view(error.what()).find("unified-memory") != std::string_view::npos,
                    "Host rejection lacked the unified-memory diagnostic");
            return;
        }
        throw std::runtime_error("explicit Host accepted on unified memory");
    };
    rejects_host([&] { (void)startup.plan(device, options, resident, 96 * GiB, 64 * GiB); });
    rejects_host([&] { startup.check_host_weight_budget(options, 0, 64 * GiB); });
    auto host_profile =
        std::make_shared<q4::execution::ModelProfile>(*device_plan->sequence.profile);
    host_profile->ple_placement = Placement::Host;
    rejects_host([&] {
        (void)q4::plan_execution(host_profile, {}, options, device_plan->sequence.batches, device,
                                 96 * GiB);
    });
    std::cout
        << "Qwen4 PLE startup: Auto Device, Auto Disk, explicit Disk and Host rejection passed\n";
#else
    constexpr auto tight = 9 * GiB;
    const auto ample     = startup.plan(device, options, resident, gpu_offer, 64 * GiB);
    require(ample && ample->preparation.ple_placement == Placement::Host,
            "Auto did not choose Host with an ample offer");
    const auto disk = startup.plan(device, options, resident, gpu_offer, tight);
    require(disk && disk->preparation.ple_placement == Placement::Disk,
            "Auto did not choose Disk with a tight offer");

    // The same tight offer now describes memory after a successful Host table allocation.
    const auto after =
        startup.plan(device, options, resident, gpu_offer, tight, &ample->preparation);
    require(after && after->preparation.ple_placement == Placement::Host &&
                after->sequence.ple_upload.device_bytes == ample->sequence.ple_upload.device_bytes,
            "post-materialization plan charged the Host table twice or changed placement");

    options.ple_placement = PlePlacement::Host;
    try {
        (void)startup.plan(device, options, resident, gpu_offer, tight);
        throw std::runtime_error("explicit Host accepted an insufficient offer");
    } catch (const HostRamBudgetError& error) {
        require(std::string_view(error.what()).find("PLE Host RAM budget") !=
                    std::string_view::npos,
                "Host rejection lacked the PLE RAM diagnostic");
    }
    std::cout << "Qwen4 PLE startup: Auto Host, Auto Disk, explicit rejection and locked Host "
                 "replan passed\n";
#endif
}

void rank_loading(const artifact::Reader& reader, DeviceContext& device, std::uint32_t rank,
                  bool load, std::uint32_t ep) {
    EngineOptions options;
    options.use_cuda_graph   = false;
    options.enable_vision    = true;
    options.max_context      = 4096;
    options.prefill_chunk    = 4096;
    options.max_concurrency  = 1;
    options.context_capacity = ContextCapacityPolicy::explicit_capacity(512ULL << 20);
    options.context_cache.host_capacity_bytes = 0;
    options.speculative = {.backend = SpeculativeBackend::Mtp, .draft_tokens = 3};
    auto definition     = q4::read_definition(reader, models::load_options(options));
    DeploymentOptions deployment;
    deployment.control_host = "127.0.0.1";
    deployment.parallel     = {2, ep, 1, 1};
    deployment.nodes        = {{0, {}, "/worker", "/model.ninfer", {}},
                               {1, "rank1", "/worker", "/model.ninfer", {}}};
    deployment.ranks        = {{0, 0, 0}, {1, 1, 0}};
    const auto parallel     = q4::plan_parallel(*definition, deployment);
    const auto& r           = parallel.ranks.at(rank);
    auto selected           = q4::resolve_rank_load(reader, definition, r, device.device());
    auto profile            = q4::execution::describe_model(*definition, selected.weight_data(),
                                                            selected.expert_data(), r);
    const auto& g           = std::get<q4::execution::GdnProfile>(profile->text.layers[0].mixer);
    require(
        g.output.n == 2560 && g.output.k == 3072 && profile->local.gdn.key_heads == 8 &&
            profile->local.gdn.value_heads == 24 && profile->local.qsa.query_heads == 12 &&
            profile->local.qsa.kv_heads == 1 && profile->text.head.n == 124160 &&
            std::get<q4::execution::MoeProfile>(profile->text.layers[0].ffn).math.routed.experts ==
                512,
        "rank-local geometry or global routing domain differs");
    for (std::size_t b = 0; b < r.experts.size(); ++b) {
        std::vector<int> owners(512);
        for (const auto& p : parallel.ranks) {
            require(p.experts[b].ids.size() == 512 / ep, "expert partition size");
            for (const auto e : p.experts[b].ids) ++owners.at(e);
        }
        require(std::all_of(owners.begin(), owners.end(),
                            [&](int n) { return n == (ep == 1 ? 2 : 1); }),
                "expert ID coverage");
    }
    require(
        std::get<q4::execution::MoeProfile>(profile->text.layers[0].ffn)
                    .math.routed.ffn.intermediate == (ep == 1 ? 320 : 640) &&
            std::get<q4::execution::MoeProfile>(profile->mtp->layer.ffn)
                    .math.routed.ffn.intermediate == (ep == 1 ? 320 : 640) &&
            std::get<q4::execution::MoeProfile>(profile->mtp->layer.ffn)
                    .math.routed.ffn.gate_up_type ==
                (ep == 1 ? QType::FP8_E4M3FN_BLOCK64X64_BF16 : QType::FP8_E4M3FN_BLOCK128X128_BF16),
        "local expert geometry or FP8 refinement differs");
    const auto weight_bytes = selected.materialization().device_capacity_bytes;
    auto plan               = q4::plan_execution(
        profile, {}, options,
        std::make_shared<const models::BatchExecutionPlan>(models::make_batch_execution_spec(
            options.max_concurrency, 1,
            options.use_cuda_graph && options.purpose == EnginePurpose::Generation)),
        device, 16 * GiB);
    require(plan && !plan->ple_prepare_bytes && !plan->ple_upload.device_bytes &&
                plan->profile->local.gdn.value_heads == 24,
            "rank state/PLE planning differs");
    std::cout << "rank=" << rank << " weights=" << weight_bytes
              << " runtime=" << plan->device_reservation_bytes()
              << " state_stride=" << plan->persistent.state.images.image_bytes
              << " workspace=" << plan->workspace.bytes << std::endl;
    if (!load) return;
    auto model = q4::materialize_model(std::move(selected), device);
    q4::execution::Parameters parameters(*model, profile);
    require(parameters.mtp->head.weight.qdata == parameters.text.head.weight.qdata &&
                parameters.mtp->embedding.qdata == parameters.text.embedding.qdata,
            "rank Main/MTP physical sharing");
    for (std::size_t b = 0; b < r.experts.size(); ++b) {
        const auto* bank = model->resident_experts({static_cast<std::uint32_t>(b)});
        require(bank && bank->view().count == 512, "resident global domain");
        std::vector<std::uint64_t> offsets(512);
        if (ep == 2) {
            CUDA_CHECK(cudaMemcpy(offsets.data(), bank->view().gate_up.offsets, offsets.size() * 8,
                                  cudaMemcpyDeviceToHost));
            for (std::uint32_t e = 0; e < 512; ++e)
                require((offsets[e] != kExpertAbsentOffset) ==
                            std::binary_search(r.experts[b].ids.begin(), r.experts[b].ids.end(), e),
                        "indexed bank ownership");
        } else {
            require(!bank->view().gate_up.offsets &&
                        bank->subset().kind == ops::ExpertSubsetKind::All,
                    "TP expert bank is not affine");
            for (std::uint32_t e = 0; e < 512; ++e)
                offsets[e] = e * bank->view().gate_up.code_stride;
        }
        const auto e        = r.experts[b].ids[r.experts[b].ids.size() / 2];
        const auto& source  = definition->expert_banks()[b].gate_up;
        const auto& object  = reader.directory().tensor(source.object);
        const auto expected = reader.read_range(
            object.offset + source.layout.codes.offset + e * source.layout.codes.expert_stride +
                r.experts[b].intermediate.begin * source.layout.codes.expert_bytes /
                    source.layout.region.rows,
            64);
        std::array<std::byte, 64> actual;
        CUDA_CHECK(cudaMemcpy(actual.data(), bank->view().gate_up.codes + offsets[e], 64,
                              cudaMemcpyDeviceToHost));
        require(std::equal(actual.begin(), actual.end(), expected.begin()),
                "resident expert source words");
    }
    require(std::get<q4::DevicePleTable>(model->ple_table()).shards.size() == 64 &&
                model->storage_stats().host_capacity_bytes == 0,
            "rank PLE residency or unexpected Host weight backing");
    q4::Resources resources(parameters, std::move(*plan), device);
    q4::PleDriver ple(parameters, resources, device);
    require(!ple.requires_handoff() && !resources.experts, "rank created Host producers/cache");
    const auto& stats = model->storage_stats();
    std::cout << "loaded rank=" << rank << " read=" << stats.read_bytes
              << " h2d=" << stats.h2d_bytes << " staging=" << stats.peak_staging_bytes
              << " seconds=" << stats.upload_seconds << " metadata=" << model->metadata_bytes()
              << std::endl;
}

void placement(const q4::ResolvedLoadPlan& load, bool host) {
    const auto& plan = load.materialization();
    require(load.definition().ple_parameters().rows == 320001536, "PLE table extent");
    if (!host) {
        require(plan.registered_host_objects.empty() && plan.registered_host_bytes == 0,
                "resident weights retained Host expert backing");
        require(plan.device_capacity_bytes > 63 * GiB && plan.device_capacity_bytes < 76 * GiB,
                "resident weight capacity differs");
        return;
    }
    require(plan.registered_host_objects.size() == 96,
            "Main banks must have one Host backing per parent");
    require(plan.registered_host_bytes >= 67947921408ULL &&
                plan.registered_host_bytes < 67947921408ULL + 2 * 1024 * 1024,
            "Main Host bank capacity differs");
    require(plan.device_capacity_bytes < 11 * GiB, "PLE or Main banks were placed on GPU");
}

void payloads(const artifact::Reader& reader, const q4::ModelShard& model) {
    const auto& w = model.definition().weights();
    const auto& g = std::get<q4::GdnWeights>(w.text.layers[0].mixer);
    const auto& q = std::get<q4::QsaWeights>(w.text.layers[3].mixer);
    for (const auto id :
         {w.text.embedding, w.text.head, g.convolution, g.query, q.key, q.gate,
          std::get<q4::MoeWeights>(w.text.layers.back().ffn).gate,
          std::get<q4::MoeWeights>(w.mtp->layer.ffn).down, w.vision->layers[0].fc1}) {
        const auto& weight = model.weight(id);
        const auto& parent = *weight.view.parts.front().parent;
        const auto& object = reader.directory().tensor(
            reader.directory().object_index.at(weight.source_objects.front()));
        for (const auto offset : {std::uint64_t{0}, parent.geometry.bytes - 64}) {
            std::array<std::byte, 64> expected{}, actual{};
            reader.read_into(object.offset + offset, expected);
            if (parent.device == Device::cpu())
                std::memcpy(actual.data(), parent.data + offset, 64);
            else
                CUDA_CHECK(
                    cudaMemcpy(actual.data(), parent.data + offset, 64, cudaMemcpyDeviceToHost));
            require(expected == actual, "materialized words differ from the artifact");
        }
    }
}

void check_parameters(const q4::ModelShard& model, const q4::execution::Parameters& p, bool host) {
    require(model.expert_banks().size() == 49, "Main/MTP bank count");
    for (std::size_t l = 0; l < 48; ++l) {
        const auto& source = model.expert_banks()[l];
        if (host) {
            require(source.gate_up.parent->device == Device::cpu() &&
                        source.gate_up_upload.device_address,
                    "Main source must remain registered Host memory");
            require(!std::get<models::moe::Parameters>(p.text.layers[l].ffn).resident.count,
                    "Host Main Parameters acquired mutable GPU cache");
        } else {
            require(source.gate_up.parent->device.type() == DeviceType::CUDA &&
                        std::get<models::moe::Parameters>(p.text.layers[l].ffn).resident.count ==
                            512,
                    "Main resident bank was not bound");
        }
        for (std::uint32_t e : {0U, 17U, 511U}) {
            const auto gu   = matrix_weight(source.gate_up, e);
            const auto down = matrix_weight(source.down, e);
            require(gu.n == 1280 && gu.k == 2560 && down.n == 2560 && down.k == 640,
                    "expert native geometry");
            require(gu.weight_scale == source.gate_up.matrix_scale(e) &&
                        down.weight_scale == source.down.matrix_scale(e),
                    "expert divisor addressing");
        }
    }
    require(p.mtp && p.vision && p.mtp->embedding.qdata == p.text.embedding.qdata &&
                p.mtp->head.weight.qdata == p.text.head.weight.qdata,
            "MTP shared matrices");
    require(
        std::get<models::moe::Parameters>(p.mtp->layer.ffn).resident.count == 512 &&
            std::get<models::moe::Parameters>(p.mtp->layer.ffn).profile.routed.ffn.gate_up_policy ==
                ops::LinearPolicy::AllowA8,
        "MTP resident FP8 bank");
    const auto& gdn = std::get<q4::execution::GdnParameters>(p.text.layers[0].mixer);
    require(gdn.convolution.ne[0] == 10240 && gdn.convolution.ne[1] == 4 &&
                p.text.ple->convolution.ne[0] == 10240,
            "stored convolution layout");
}

void ple_window(const q4::ModelShard& model, DeviceContext& device) {
    const std::array<std::int32_t, 3> ids{123, 456, 789};
    const auto eos    = model.definition().config().text.eos;
    const auto& table = *std::get<std::shared_ptr<const q4::ple::disk::Table>>(model.ple_table());
    q4::ple::UploadSlots upload(device, 3, 1, table.parameters().row);
    q4::ple::PrepareService prepare(table, eos, {.max_positions = 3, .max_rows = 1},
                                    upload.host_slots());
    const q4::ple::InputRow row{{1, 1, 0, {eos, eos}}, ids};
    const auto ticket = prepare.prepare(3, 1, {&row, 1});
    require(ticket.has_value(), "PLE slot unavailable");
    const std::array<std::uint32_t, 1> valid{3};
    prepare.seal(*ticket, valid);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        const auto status = prepare.poll(*ticket);
        if (status.error) std::rethrow_exception(status.error);
        if (status.status == q4::ple::PrepareStatus::HostReady && status.drained) break;
        require(std::chrono::steady_clock::now() < deadline, "PLE timed out");
        std::this_thread::yield();
    }
    const auto host = prepare.embedding(*ticket);
    upload.upload(host, device.execution_view());
    auto binding = upload.acquire(*ticket, device.execution_view());
    binding.ready.wait(device.stream());
    auto e = binding.values;
    DeviceBuffer copy(device.device(), e.bytes());
    copy_bytes_async(copy.span(), {e.data, e.bytes(), device.device()}, device.execution_view());
    binding.consumed.record(device.stream());
    upload.consumer_submitted(*ticket, device.execution_view());
    device.synchronize();
    std::vector<std::byte> bytes(e.bytes());
    copy.copy_to_host(bytes.data(), bytes.size());
    require(std::memcmp(bytes.data(), host.values.data, bytes.size()) == 0,
            "PLE upload changed words");
    require(upload.try_release(*ticket), "PLE consumer did not retire");
    prepare.release(*ticket);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 77;
    try {
        DeviceContext device;
        if (argc == 3 && std::string_view(argv[2]) == "--ple-budget") {
            const artifact::Reader reader(argv[1]);
            ple_budget(reader, device);
            return 0;
        }
        bool materialize = false, host = false;
        int rank         = -1;
        std::uint32_t ep = 2;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--materialize")
                materialize = true;
            else if (arg == "--host-experts")
                host = true;
            else if (arg == "--ep" && i + 1 < argc)
                ep = std::stoul(argv[++i]);
            else if (arg == "--rank" && i + 1 < argc)
                rank = std::stoi(argv[++i]);
            else
                throw std::invalid_argument(
                    "expected --materialize, --host-experts, --rank N, or --ep N");
        }
        if (rank >= 0) {
            artifact::Reader reader(argv[1]);
            rank_loading(reader, device, rank, materialize, ep);
            return 0;
        }
        const auto plan_for = [&](const auto& profile, const auto& geometry,
                                  const EngineOptions& options, std::size_t available) {
            auto prototype = host ? q4::describe_moe_plan(*profile, options.moe) : nullptr;
            require(!host || prototype != nullptr, "target does not provide expert offload");
            return q4::plan_execution(
                profile, geometry, options,
                std::make_shared<const models::BatchExecutionPlan>(
                    models::make_batch_execution_spec(
                        options.max_concurrency, 1,
                        options.use_cuda_graph && options.purpose == EnginePurpose::Generation)),
                device, available, prototype);
        };
        std::unique_ptr<q4::ModelShard> model;
        std::shared_ptr<const q4::execution::ModelProfile> profile;
        std::optional<q4::ExecutionPlan> selected;
        {
            artifact::Reader reader(argv[1]);
            {
                auto scoring             = EngineOptions{};
                scoring.purpose          = EnginePurpose::CausalScoring;
                scoring.use_cuda_graph   = false;
                scoring.enable_vision    = false;
                scoring.max_context      = 4096;
                scoring.prefill_chunk    = 4096;
                scoring.context_capacity = ContextCapacityPolicy::explicit_capacity(512ULL << 20);
                scoring.context_cache    = {.enabled = false, .host_capacity_bytes = 0};
                auto definition = q4::read_definition(reader, models::load_options(scoring));
                auto load       = q4::resolve_load(reader, definition, device.device(),
                                             host ? Device::cpu() : device.device());
                auto p          = q4::execution::describe_model(*definition);
                const auto plan = plan_for(p, load.disk_ple_table().geometry(), scoring, 8 * GiB);
                require(plan && !plan->persistent.buffers.logits &&
                            !plan->persistent.buffers.token_counts &&
                            plan->pinned_output_bytes == 4096 &&
                            plan->workspace.finish >= 248320ULL * 1024 * 2 + 8192,
                        "scoring resource lifetime");
            }
            for (const bool vision : {false, true})
                for (const bool mtp : {false, true}) {
                    EngineOptions options;
                    options.use_cuda_graph  = false;
                    options.enable_vision   = vision;
                    options.max_context     = 4096;
                    options.prefill_chunk   = 4096;
                    options.max_concurrency = 1;
                    options.context_capacity =
                        ContextCapacityPolicy::explicit_capacity(512ULL << 20);
                    options.context_cache.host_capacity_bytes =
                        NINFER_SHARED_PHYSICAL_MEMORY ? 0 : 256 * 1024 * 1024;
                    if (mtp) {
                        options.speculative.backend      = SpeculativeBackend::Mtp;
                        options.speculative.draft_tokens = 5;
                    }
                    auto definition = q4::read_definition(reader, models::load_options(options));
                    auto load       = q4::resolve_load(reader, definition, device.device(),
                                                 host ? Device::cpu() : device.device());
                    profile         = q4::execution::describe_model(*definition);
                    placement(load, host);
                    const auto weights   = load.materialization().device_capacity_bytes;
                    const auto available = host ? 16 * GiB - weights - 256 * 1024 * 1024 : 16 * GiB;
                    selected =
                        plan_for(profile, load.disk_ple_table().geometry(), options, available);
                    require(selected.has_value(), "runtime plan must fit the supplied capacity");
                    require(selected->ple->max_positions == 4096,
                            "PLE Mmax differs from actual call capacity");
                    require(selected->profile->mtp.has_value() == mtp &&
                                selected->persistent.mtp.has_value() == mtp,
                            "MTP selection leaked resources");
                    if (vision) {
                        auto long_context        = options;
                        long_context.max_context = 65536;
                        const auto workspace     = q4::execution::plan_workspace(
                            *profile, long_context, 4096, device.multiprocessor_count(), nullptr);
                        require(workspace.vision->max_features > 0 &&
                                    workspace.vision->device_bytes() <=
                                        long_context.vision_memory_budget_bytes,
                                "Vision execution exceeded its configured budget");
                    }
                    std::cout << "vision=" << vision << " mtp=" << mtp << " weights=" << weights
                              << " state_stride=" << selected->persistent.state.images.image_bytes
                              << " persistent=" << selected->persistent.bytes
                              << " workspace=" << selected->workspace.bytes << " cache="
                              << (selected->moe ? selected->moe->description().cache_bytes : 0)
                              << " windows="
                              << (selected->moe ? selected->moe->description().window_count : 0)
                              << " runtime=" << selected->device_bytes()
                              << " ple_host=" << selected->ple_prepare_bytes << '\n';
                    if (vision == mtp) {
                        auto multi             = options;
                        multi.max_concurrency  = 8;
                        multi.context_capacity = ContextCapacityPolicy::automatic();
                        for (const auto format :
                             {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                              KvCacheStorage::Fp8E4m3fnGroup128Ue8m0, KvCacheStorage::Nvfp4Group16,
                              KvCacheStorage::Fp8KeyNvfp4Value}) {
                            multi.kv_cache = format;
                            auto plan = plan_for(profile, load.disk_ple_table().geometry(), multi,
                                                 available);
                            require(plan &&
                                        plan->capacity.device_bytes >=
                                            plan->capacity.minimum_device_bytes &&
                                        plan->ple->max_positions == 4096,
                                    "mixed-batch automatic capacity");
                            require(plan->device_reservation_bytes() <= available,
                                    "execution exceeds Device budget");
                        }
                        require(!plan_for(profile, load.disk_ple_table().geometry(), options, 1),
                                "insufficient Device budget admitted");
                    }
                    if (vision && mtp && materialize) {
                        model = q4::materialize_model(std::move(load), device);
                        payloads(reader, *model);
                    }
                }
        }
        if (materialize) {
            const q4::execution::Parameters parameters(*model, profile);
            check_parameters(*model, parameters, host);
            q4::Resources resources(parameters, std::move(*selected), device);
            ple_window(*model, device);

            struct rusage usage {};

            getrusage(RUSAGE_SELF, &usage);
            const auto& s = model->storage_stats();
            std::cout << "loaded host=" << s.host_capacity_bytes
                      << " registered=" << s.registered_host_bytes
                      << " gpu=" << s.device_capacity_bytes << " staging=" << s.peak_staging_bytes
                      << " read=" << s.read_bytes << " rss_kib=" << usage.ru_maxrss << '\n';
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
