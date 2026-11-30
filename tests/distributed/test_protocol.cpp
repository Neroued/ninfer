#include "distributed/transport.h"
#include "distributed/startup.h"
#include "distributed/communication/preparation.h"
#include "distributed/communication/selection.h"
#include "models/common/qwen/vision/control.h"
#include "models/qwen4_exp/wire.h"
#include "models/qwen4_exp/parallel/wire.h"
#include "models/glm5next/parallel/wire.h"
#include "runtime/executor/protocol.h"
#include "runtime/executor/preparation.h"
#include "runtime/executor/input.h"
#include "models/common/parallel_wire.h"

#include <sys/socket.h>

#include <algorithm>
#include <iostream>
#include <thread>

namespace {
using namespace ninfer;
namespace dist = distributed;
namespace wire = distributed::wire;
namespace q    = models::qwen4_exp;
namespace ctx  = models::context;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void batch_plans() {
    for (const bool graph : {false, true}) {
        const auto source = models::make_batch_execution_spec(128, 3, graph);
        wire::Encoder out;
        models::encode_batch_execution_spec(out, source);
        const auto payload = std::move(out).take();
        wire::Decoder in(payload);
        const auto decoded = models::decode_batch_execution_spec(in);
        in.finish();
        require(decoded == source, "rank preparation changed the batch execution specification");
        const models::BatchExecutionPlan plan(decoded);
        require(plan.decode(17, 6) == models::PhysicalBatchShape{graph ? 20U : 17U, 6},
                "worker interpreted different physical batch geometry");
    }
}

void communication_preparation() {
    dist::ExecutionTopology topology;
    topology.ranks.resize(2);
    topology.ranks[1].rank = 1;
    topology.groups        = {{0, {0, 1}}};
    const dist::CollectiveRequirement sum{dist::Collective::AllReduce, DType::BF16, 4096, 4096 * 32,
                                          4096};
    std::array<dist::CommunicationPreparation, 2> ranks{
        dist::CommunicationPreparation{
            0, {{{0, {sum}, {{1, 64, 128}}}, {{CommunicationBackend::Nccl, {std::byte{7}}}}}}},
        dist::CommunicationPreparation{
            1, {{{0, {sum}, {{0, 128, 64}}}, {{CommunicationBackend::Nccl, {}}}}}}};
    require(ranks[0].policy == dist::CommunicationPolicy::Auto,
            "communication does not default to automatic selection");
    ranks[0].groups[0].connections.push_back({CommunicationBackend::Native, {std::byte{3}}});
    dist::validate_communication_preparation(topology, ranks);
    wire::Encoder out;
    dist::encode_communication_preparation(out, ranks[0]);
    const auto bytes = std::move(out).take();
    wire::Decoder in(bytes);
    const auto decoded = dist::decode_communication_preparation(in);
    in.finish();
    require(decoded.rank == 0 && decoded.policy == dist::CommunicationPolicy::Auto &&
                decoded.groups.front().requirements.collectives ==
                    ranks[0].groups.front().requirements.collectives &&
                decoded.groups.front().requirements.peers ==
                    ranks[0].groups.front().requirements.peers &&
                decoded.groups.front().connections.front().data ==
                    std::vector<std::byte>{std::byte{7}},
            "communication preparation lost requirements or opaque backend data");
    require(sum.contains({dist::Collective::AllReduce, DType::BF16, 4096 * 3}) &&
                !sum.contains({dist::Collective::AllReduce, DType::BF16, 4097}) &&
                !sum.contains({dist::Collective::AllReduce, DType::BF16, 4096 * 33}),
            "communication count domain lost its step or capacity");
    ranks[1].policy = dist::CommunicationPolicy::Nccl;
    bool mismatched = false;
    try {
        dist::validate_communication_preparation(topology, ranks);
    } catch (const std::invalid_argument&) { mismatched = true; }
    require(mismatched, "different backend policies were accepted");
    for (auto& rank : ranks) rank.policy = dist::CommunicationPolicy::Native;
    bool unavailable = false;
    try {
        dist::validate_communication_preparation(topology, ranks);
    } catch (const std::invalid_argument&) { unavailable = true; }
    require(unavailable, "forced native accepted an unavailable rank");
    for (auto& rank : ranks) rank.policy = dist::CommunicationPolicy::Auto;
    for (auto& rank : ranks)
        rank.groups[0].routing = {{{sum, CommunicationBackend::Nccl}}, CommunicationBackend::Nccl};
    dist::validate_communication_preparation(topology, ranks);
    wire::Encoder selected_out;
    dist::encode_communication_preparation(selected_out, ranks[0]);
    const auto selected_bytes = std::move(selected_out).take();
    wire::Decoder selected_in(selected_bytes);
    require(dist::decode_communication_preparation(selected_in).groups[0].routing ==
                ranks[0].groups[0].routing,
            "communication selection lost its frozen routes");
    selected_in.finish();
    ranks[1].groups[0].routing.collectives[0].backend = CommunicationBackend::Native;
    bool different_routes                             = false;
    try {
        dist::validate_communication_preparation(topology, ranks);
    } catch (const std::invalid_argument&) { different_routes = true; }
    require(different_routes, "different communication routes were accepted");
    ranks[1].groups[0].routing = ranks[0].groups[0].routing;
    ranks[1].groups[0].requirements.collectives[0].max_count += 4096;
    bool rejected = false;
    try {
        dist::validate_communication_preparation(topology, ranks);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "different collective requirements were accepted");

    // Verify VariableAllToAllRequirement wire roundtrip and budget validation on 8-GPU topology.
    ranks[1].groups[0].requirements.collectives[0].max_count -= 4096;
    for (auto& rank : ranks) {
        rank.groups[0].requirements.variable_all_to_all =
            dist::VariableAllToAllRequirement{65536, 65536};
        rank.groups[0].routing.variable_all_to_all = CommunicationBackend::Nccl;
    }
    dist::validate_communication_preparation(topology, ranks);
    {
        wire::Encoder vout;
        dist::encode_communication_preparation(vout, ranks[0]);
        const auto vbytes = std::move(vout).take();
        wire::Decoder vin(vbytes);
        const auto vdec = dist::decode_communication_preparation(vin);
        vin.finish();
        require(vdec.groups[0].requirements.variable_all_to_all ==
                        ranks[0].groups[0].requirements.variable_all_to_all &&
                    vdec.groups[0].routing.variable_all_to_all == CommunicationBackend::Nccl,
                "variable_all_to_all preparation lost requirement or routing");
    }
    // Verify upfront CommunicationBudget check on dp4+tp2+adp2+ep8 with lazy empty group skipping.
    {
        DeploymentOptions dep;
        dep.control_host = "127.0.0.1";
        dep.parallel     = {.tp = 2, .ep = 8, .dp = 4, .pp = 1, .adp = 2};
        dep.nodes        = {{0, {}, "/worker", "/model.ninfer", {}}};
        for (std::uint32_t r = 0; r < 8; ++r) dep.ranks.push_back({r, 0, static_cast<int>(r)});
        auto cluster = dist::build_cluster_topology(dep);
        dist::add_standard_roles(cluster, {.include_tensor  = true,
                                           .include_expert  = true,
                                           .include_context = true});
        std::vector<dist::GroupRequirements> reqs;
        for (const auto& g : cluster.groups) {
            if (g.stream_domain == dist::StreamDomain::Transfer) {
                // Leave context groups empty -> must be lazily skipped in budget count!
                reqs.push_back({g.id, {}, {}});
            } else {
                reqs.push_back({g.id, {sum}, {}, dist::VariableAllToAllRequirement{4096, 4096}});
            }
        }
        const auto reports = dist::validate_communication_budget(
            cluster, reqs, {.max_active_groups_per_rank = 2});
        require(reports.size() == 8, "budget report count mismatch");
        for (const auto& rep : reports) {
            require(rep.active_groups == 2 && rep.compute_groups == 2 && rep.transfer_groups == 0,
                    "lazy empty groups must not consume communicator budget");
        }
        bool over_budget = false;
        try {
            (void)dist::validate_communication_budget(cluster, reqs,
                                                      {.max_active_groups_per_rank = 1});
        } catch (const std::invalid_argument&) { over_budget = true; }
        require(over_budget, "exceeding communicator budget must be rejected upfront");
    }
}

class SelectionBackend final : public dist::detail::Backend {
public:
    SelectionBackend(CommunicationBackend kind, std::size_t capacity)
        : kind_(kind), capacity_(capacity) {}

    CommunicationBackend kind() const noexcept override { return kind_; }

    dist::BackendConnection prepare(const dist::GroupRequirements&) override { return {kind_, {}}; }

    dist::BackendConnection configure(const dist::GroupRequirements&) override {
        return {kind_, {}};
    }

    bool supports(const dist::CollectiveCall& call) const noexcept override {
        return call.count <= capacity_;
    }

    bool supports_peers(std::span<const dist::PeerRequirement>) const noexcept override {
        return true;
    }

    bool supports_graph_gating() const noexcept override {
        return kind_ == CommunicationBackend::Native;
    }

    std::size_t warmup_bytes() const noexcept override { return 0; }

    void warmup(MemorySpan, CudaExecutionView) override {}

    void enqueue(const dist::CollectiveCall&, const void*, void*, CudaExecutionView,
                 dist::CommExecutionHint) override {}

    void exchange(std::span<const dist::PeerTransfer>, CudaExecutionView,
                  dist::CommExecutionHint) override {}

    void check() override {}

    void abort() noexcept override {}

    void close(std::chrono::steady_clock::time_point) override {}

    CommunicationMemory memory() const override { return {}; }
private:
    CommunicationBackend kind_;
    std::size_t capacity_;
};

void communication_selection() {
    using Backend = CommunicationBackend;
    SelectionBackend native(Backend::Native, 60), nccl(Backend::Nccl, SIZE_MAX);
    std::array<dist::detail::Backend*, 2> candidates{&nccl, &native};
    const auto range = [](std::size_t first, std::size_t last, Backend backend) {
        return dist::CollectiveRoute{{dist::Collective::AllReduce, DType::BF16, first, last, 10},
                                     backend};
    };
    const std::array preferences{range(10, 20, Backend::Native), range(30, 40, Backend::Nccl),
                                 range(50, 80, Backend::Native)};
    const std::vector expected{range(10, 20, Backend::Native), range(30, 40, Backend::Nccl),
                               range(50, 60, Backend::Native), range(70, 80, Backend::Nccl)};
    require(dist::detail::select_collectives(preferences, candidates) == expected,
            "measured preference bands were confused with capability limits or candidate order");
    const std::array<dist::detail::Backend*, 1> nccl_only{&nccl}, native_only{&native};
    const auto gate = [&](std::vector<dist::CollectiveRoute> routes, std::optional<Backend> peers) {
        return dist::detail::supports_graph_gating({std::move(routes), peers}, candidates);
    };
    require(gate({range(10, 20, Backend::Native)}, Backend::Native) &&
                !gate({range(10, 20, Backend::Nccl)}, {}) && !gate(expected, {}) &&
                !gate({range(10, 20, Backend::Native)}, Backend::Nccl),
            "graph gating must include every selected collective and peer backend");
    auto fallback = std::vector(preferences.begin(), preferences.end());
    for (auto& route : fallback) route.backend = Backend::Nccl;
    require(dist::detail::select_collectives(preferences, nccl_only) == fallback,
            "unavailable preferred backend did not use a supported candidate");
    bool rejected = false;
    try {
        (void)dist::detail::select_collectives(preferences, native_only);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "forced backend accepted an uncovered count range");
}

std::optional<dist::IncomingMessage> poll_message(dist::Transport& transport) {
    if (auto event = transport.poll()) {
        if (auto* message = std::get_if<dist::IncomingMessage>(&*event)) return std::move(*message);
        throw std::runtime_error(std::get<dist::PeerStatus>(*event).error);
    }
    return {};
}

dist::TransportEvent next_event(dist::Transport& transport) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
        if (auto event = transport.poll()) return std::move(*event);
        require(std::chrono::steady_clock::now() < until, "transport event timed out");
        std::this_thread::yield();
    }
}

void cache_profiles_roundtrip() {
    for (auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                         KvCacheStorage::Fp8E4m3fnGroup128Ue8m0, KvCacheStorage::Nvfp4Group16,
                         KvCacheStorage::Fp8KeyNvfp4Value}) {
        q::RankLoadRequest request{};
        request.options.kv_cache                  = storage;
        request.options.linear_state_dtype        = LinearStateDType::BFloat16;
        request.options.speculative.length_policy = SpeculativeLengthPolicy::Fixed;
        request.batches = models::make_batch_execution_spec(request.options.max_concurrency, 1,
                                                            request.options.use_cuda_graph);
        wire::Encoder load_out;
        q::encode_rank_load(load_out, request);
        const auto load_bytes = std::move(load_out).take();
        wire::Decoder load_in(load_bytes);
        const auto loaded = q::decode_rank_load(load_in);
        load_in.finish();
        require(loaded.options.kv_cache == storage &&
                    loaded.options.linear_state_dtype == LinearStateDType::BFloat16 &&
                    loaded.options.speculative.length_policy == SpeculativeLengthPolicy::Fixed,
                "rank load changed the KV profile, linear state dtype, or length policy");

        q::RankExecutionDescription execution{};
        execution.session.shape.kv_storage         = storage;
        execution.session.shape.linear_state_dtype = LinearStateDType::BFloat16;
        execution.session.shape.max_concurrency    = request.options.max_concurrency;
        execution.session.shape.cuda_graph      = request.options.use_cuda_graph;
        execution.session.shape.length_policy   = request.options.speculative.length_policy;
        execution.session.batches =
            std::make_shared<const models::BatchExecutionPlan>(request.batches);
        wire::Encoder execution_out;
        q::encode(execution_out, execution);
        const auto execution_bytes = std::move(execution_out).take();
        wire::Decoder execution_in(execution_bytes);
        const auto decoded = q::decode_rank_execution(execution_in);
        execution_in.finish();
        require(decoded.session.shape == execution.session.shape &&
                    decoded.session.batches->spec() == request.batches,
                "rank execution changed the shape or batch plan");
    }
}

template <class F>
void rejects(F function) {
    try {
        function();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid protocol input was accepted");
}

void topology_identity() {
    DeploymentOptions deployment;
    deployment.control_host = "127.0.0.1";
    deployment.parallel     = {.tp = 2, .ep = 2, .adp = 2};
    deployment.nodes        = {{.id = 0, .worker = "/worker", .artifact = "/model"}};
    deployment.ranks        = {{0, 0, 0}, {1, 0, 1}};
    dist::ExecutionTopology topology;
    topology.plan   = 7;
    topology.ranks  = {{0, 0, 0, 0, {0, 2}, {0, 2}, {}, {}, {0, 2}, {0, 2}},
                       {1, 0, 1, 1, {1, 2}, {1, 2}, {}, {}, {1, 2}, {1, 2}}};
    topology.groups = {{0, {0, 1}}};
    topology.roles  = {{"tensor", 0}, {"expert", 0}, {"vocabulary", 0}};
    topology.validate(deployment);

    wire::Encoder out;
    wire::encode(out, topology);
    const auto bytes = std::move(out).take();
    wire::Decoder in(bytes);
    auto decoded = wire::decode_topology(in);
    in.finish();
    decoded.validate(deployment);
    const auto& rank = decoded.rank(1);
    require(rank.adp.rank == 1 && rank.adp.size == 2 && rank.dp.rank == 0 && rank.dp.size == 1 &&
                dist::process_name(rank) == "ninfer-worker [r1 tp1 adp1 ep1]" &&
                dist::rank_description(rank).find("ADP=1/2") != std::string::npos,
            "topology lost independent attention ownership");
    {
        dist::RankIdentity coupled{3, 0, 3, 3, {0, 1}, {3, 8}, {3, 8}, {0, 1}, {0, 1}, {3, 8}};
        require(dist::process_name(coupled) == "ninfer-worker [r3 dp3 ep3 vtp3]",
                "coupled DP/EP/VTP worker process name mismatch");
        dist::RankIdentity single{};
        require(dist::process_name(single) == "ninfer-worker [r0]",
                "single-rank worker process name mismatch");
    }
    decoded.ranks[1].adp.rank = 2;
    rejects([&] { decoded.validate(deployment); });
    decoded.ranks[1].adp = {0, 1};
    rejects([&] { decoded.validate(deployment); });
}

void model_preparation() {
    namespace glm = models::glm5next;
    runtime::RankPreparationReport report;
    report.capacity.plan.reference  = {1048576, 2, 9ULL << 30};
    report.capacity.available_bytes = 30ULL << 30;
    report.capacity.host_context_bytes = 4ULL << 30;
    wire::Encoder capacity_out;
    runtime::encode_preparation_report(capacity_out, report);
    const auto capacity_bytes = std::move(capacity_out).take();
    wire::Decoder capacity_in(capacity_bytes);
    const auto reported = runtime::decode_preparation_report(capacity_in);
    capacity_in.finish();
    require(reported.capacity.plan.reference == report.capacity.plan.reference &&
                reported.capacity.available_bytes == report.capacity.available_bytes &&
                reported.capacity.host_context_bytes == report.capacity.host_context_bytes,
            "preparation report lost the model's capacity reference or host_context_bytes");

    // Verify optional host_capacity_bytes preserves nullopt vs 0 vs >0 faithfully over the wire.
    for (const std::optional<std::size_t> val :
         {std::optional<std::size_t>{}, std::optional<std::size_t>{0},
          std::optional<std::size_t>{2ULL << 30}}) {
        EngineOptions opt;
        opt.context_cache.host_capacity_bytes = val;
        wire::Encoder enc;
        models::encode_rank_options(enc, opt);
        const auto raw = std::move(enc).take();
        wire::Decoder dec(raw);
        const auto roundtrip = models::decode_rank_options(dec);
        dec.finish();
        require(roundtrip.context_cache.host_capacity_bytes == val,
                "rank options mangled optional host_capacity_bytes over the wire");
    }

    glm::RankLoadRequest request;
    request.artifact[3]              = std::byte{17};
    request.rank.rank                = 1;
    request.rank.size                = 2;
    request.rank.ep_size             = 2;
    request.rank.kda_heads           = {32, 32};
    request.rank.vocabulary          = {77440, 77440};
    request.rank.dense_intermediate  = {6144, 6144};
    request.rank.shared_intermediate = {1024, 1024};
    request.rank.experts             = {{{0, 7, 31}, {0, 2048}}, {{2, 9}, {0, 2048}}};
    request.rank.assemblies          = {
        {{256, 128}, {{{5}, 128, 64, 128, 128, 128, 0}}, {{{5}, {128, 128}, 16384, 32768}}}};
    auto& o                             = request.options;
    o.max_concurrency                   = 8;
    o.max_context                       = 1048576;
    o.prefill_chunk                     = 4096;
    o.linear_state_dtype                = LinearStateDType::BFloat16;
    o.use_cuda_graph                    = false;
    o.enable_vision                     = true;
    o.vision_memory_budget_bytes        = 256ULL << 20;
    o.speculative                       = {SpeculativeBackend::Mtp, 3, ProposalHead::Optimized,
                                           SpeculativeLengthPolicy::Fixed};
    o.context_cache.host_capacity_bytes = 0;
    request.host_reservation_bytes      = 2ULL << 30;
    request.control_owner               = false;
    request.index_format                = KvCacheVectorFormat::BFloat16;
    request.batches = models::make_batch_execution_spec(o.max_concurrency, 2, o.use_cuda_graph);
    wire::Encoder out;
    glm::encode_rank_load(out, request);
    const auto bytes = std::move(out).take();
    wire::Decoder in(bytes);
    const auto decoded = glm::decode_rank_load(in);
    in.finish();
    for (const std::size_t headroom : {0ULL, 256ULL << 20}) {
        wire::Encoder prepare;
        runtime::encode_preparation_request(prepare, {42, headroom, bytes});
        const auto message = std::move(prepare).take();
        wire::Decoder request_in(message);
        const auto received = runtime::decode_preparation_request(request_in);
        request_in.finish();
        require(received.plan == 42 && received.memory_headroom_bytes == headroom &&
                    std::equal(received.model_payload.begin(), received.model_payload.end(),
                               bytes.begin(), bytes.end()),
                "rank preparation changed headroom or the native model payload");
    }
    wire::Encoder roundtrip;
    glm::encode_rank_load(roundtrip, decoded);
    require(std::move(roundtrip).take() == bytes && decoded.rank.kda_heads.begin == 32 &&
                decoded.options.linear_state_dtype == LinearStateDType::BFloat16 &&
                decoded.options.speculative.proposal_head == ProposalHead::Optimized &&
                decoded.options.speculative.length_policy == SpeculativeLengthPolicy::Fixed &&
                decoded.index_format == request.index_format &&
                decoded.batches == request.batches &&
                decoded.host_reservation_bytes == request.host_reservation_bytes,
            "GLM preparation lost partition, assembly, execution policy or Host reservation");

    request.rank.draft          = {{2048, 2048}, {16, 16}, {4, 4}, {6144, 6144}};
    request.options.speculative = {SpeculativeBackend::DFlash2, 7, ProposalHead::Optimized};
    wire::Encoder draft_out;
    glm::encode_rank_load(draft_out, request);
    const auto draft_bytes = std::move(draft_out).take();
    wire::Decoder draft_in(draft_bytes);
    const auto draft = glm::decode_rank_load(draft_in);
    draft_in.finish();
    require(draft.rank.draft && draft.rank.draft->features == request.rank.draft->features &&
                draft.rank.draft->query_heads == request.rank.draft->query_heads &&
                draft.rank.draft->key_value_heads == request.rank.draft->key_value_heads &&
                draft.rank.draft->intermediate == request.rank.draft->intermediate &&
                draft.options.speculative.backend == SpeculativeBackend::DFlash2,
            "GLM preparation lost the selected draft partition");

    q::RankLoadRequest qwen;
    qwen.options         = o;
    qwen.rank.assemblies = request.rank.assemblies;
    qwen.rank.rank       = 1;
    qwen.rank.size       = 2;
    qwen.rank.experts    = {{{0, 1, 2}, {320, 320}}};
    qwen.batches = models::make_batch_execution_spec(o.max_concurrency, 1, o.use_cuda_graph);
    wire::Encoder qw;
    q::encode_rank_load(qw, qwen);
    const auto qb = std::move(qw).take();
    wire::Decoder qi(qb);
    const auto qd = q::decode_rank_load(qi);
    qi.finish();
    wire::Encoder qr;
    q::encode_rank_load(qr, qd);
    require(std::move(qr).take() == qb, "shared rank serialization changed Qwen preparation");

    glm::RankResourceDescription r{};
    r.rank                          = 1;
    r.shape                         = {1048576,
                                       8,
                                       4096,
                                       3,
                                       KvCacheStorage::BFloat16,
                                       KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0,
                                       EnginePurpose::Generation,
                                       true,
                                       false};
    r.shape.length_policy           = SpeculativeLengthPolicy::Fixed;
    r.shape.linear_state_dtype      = LinearStateDType::BFloat16;
    r.state                         = {{1024, 256}, {1536, 256}, {1024, 512, 256}};
    r.batches                       = request.batches;
    r.context.ranks                 = {{1, 2ULL << 30, 0}};
    r.context.state                 = {100, {{0, {{1, 1024, 256}}}, {1, {{1, 1536, 256}}}}};
    r.context.pools                 = {{0, 4096, 100, 16384, 8, {{1, {8192, 256}}}},
                                       {1, 4096, 100, 16384, 16, {{1, {1024, 256}}}}};
    r.context.metadata_budget_bytes = 1ULL << 20;
    r.budget.context_capacity_bytes = 2ULL << 30;
    r.observation.rank              = 1;
    r.observation.memory.allocations.device_weights_bytes = 91ULL << 30;
    r.vision_max_features                                 = 4096;
    wire::Encoder resources;
    glm::encode(resources, r);
    const auto rb = std::move(resources).take();
    wire::Decoder ri(rb);
    const auto rd = glm::decode_rank_resources(ri);
    ri.finish();
    require(rd.shape == r.shape && rd.batches == r.batches && rd.state == r.state &&
                rd.context == r.context &&
                rd.budget.context_capacity_bytes == r.budget.context_capacity_bytes &&
                rd.observation.memory.allocations.device_weights_bytes == 91ULL << 30 &&
                rd.vision_max_features == r.vision_max_features,
            "GLM resource description lost ADP layouts, capacity or observations");
}

q::WorkRow row() {
    q::WorkRow r;
    r.member            = {{41, 7}, {{1}, 9}};
    r.states            = {{0, {2048, 4096}}, {1, {8192, 16384}}};
    r.main_table        = {0, 2, 4};
    r.mtp_table         = {1, 2, 5};
    r.main_frontier     = 21;
    r.mtp_frontier      = 20;
    r.rope_delta        = -3;
    r.ple_raw_tail      = {13, 17};
    r.ids               = {23};
    r.rope_positions    = {7, 8, 9};
    r.previous_rope     = {6, 7, 8};
    r.sampling          = {0.7F, 7, 0.9F, 0.1F, -0.2F, 0.3F, UINT64_MAX};
    r.sampling_position = 4;
    r.constrained       = true;
    return r;
}

void native_work() {
    q::VisionInputBindings bindings;
    q::WorkContract contract{
        {128, 2, 32, 3, KvCacheStorage::BFloat16, EnginePurpose::Generation}, 256, 250, true, true};
    contract.batches = std::make_shared<const models::BatchExecutionPlan>(
        models::make_batch_execution_spec(2, 1, false));
    const auto original = row();
    auto geometry       = std::make_shared<SpeculativeExecutionGeometry>(
        SpeculativeExecutionGeometry{.physical_rows       = 1,
                                           .owner_rows          = 1,
                                           .verify_width        = 3,
                                           .mtp_steps           = 2,
                                           .valid_target_tokens = 3,
                                           .path                = ExecutionPath::Eager,
                                           .owner_target_tokens = {3}});
    q::Work work{{}, q::MtpWork{{original}, {2}, {}, geometry}};
    q::plan_work_batch(work, *contract.batches);
    work.actions[0].operations = {ctx::RecordClear{{ctx::ContextMemory::Device, 16384, 1024}},
                                  ctx::RecordCopy{{ctx::ContextMemory::Device, 2176, 256},
                                                  {ctx::ContextMemory::Device, 4224, 256},
                                                  {},
                                                  1,
                                                  0},
                                  ctx::RecordCopy{{ctx::ContextMemory::Device, 32768, 1024},
                                                  {ctx::ContextMemory::Device, 65536, 1024},
                                                  {runtime::KvPoolId{0}},
                                                  0,
                                                  1},
                                  ctx::MappingUpdate{0, 2, 9, {65536}}};
    contract.validate(work, runtime::FrameKind::Compute);
    wire::Encoder encoded;
    q::encode_work(encoded, work, bindings, 0);
    const auto bytes = std::move(encoded).take();
    wire::Decoder input(bytes);
    const auto decoded = q::decode_work(input, bindings);
    input.finish();
    contract.validate(decoded, runtime::FrameKind::Compute);
    const auto& mtp = std::get<q::MtpWork>(decoded.operation);
    const auto& r   = mtp.rows.at(0);
    require(
        mtp.draft_extents == std::vector<std::uint32_t>{2} && mtp.speculative->verify_width == 3 &&
            mtp.speculative->mtp_steps == 2 && r.member.sequence == original.member.sequence &&
            r.member.residency == original.member.residency && r.states.size() == 1 &&
            r.states.at(0).destination == 4096 && r.main_table.generation == 4 &&
            r.mtp_table.pool_id == 1 && r.mtp_frontier == 20 && r.main_frontier == 21 &&
            r.ple_raw_tail == original.ple_raw_tail && r.ids == original.ids &&
            r.rope_delta == -3 && r.rope_positions == original.rope_positions &&
            r.previous_rope == original.previous_rope &&
            r.control_last_token == original.control_last_token && r.sampling.temperature == 0.7F &&
            r.sampling.seed == UINT64_MAX && r.sampling_position == 4 && r.constrained,
        "native work values changed in transit");
    const auto& actions = decoded.actions.at(0).operations;
    require(actions.size() == 4 &&
                std::get<ctx::RecordClear>(actions[0]).destination.offset == 16384 &&
                std::get<ctx::RecordCopy>(actions[1]).source.offset == 2176 &&
                std::get<ctx::RecordCopy>(actions[2]).destination.offset == 65536 &&
                std::get<ctx::MappingUpdate>(actions[3]).logical_begin == 9,
            "context action values changed in transit");
    wire::Encoder rank_one_out;
    q::encode_work(rank_one_out, work, bindings, 1);
    const auto rank_one_bytes = std::move(rank_one_out).take();
    wire::Decoder rank_one_in(rank_one_bytes);
    const auto rank_one_work = q::decode_work(rank_one_in, bindings);
    rank_one_in.finish();
    const auto& rank_one_row = std::get<q::MtpWork>(rank_one_work.operation).rows.at(0);
    require(rank_one_row.states.size() == 1 && rank_one_row.states.at(1).source == 8192 &&
                rank_one_row.states.at(1).destination == 16384 &&
                rank_one_work.actions.at(1).empty(),
            "rank encoding reused another rank's physical bindings");
    wire::Decoder truncated{std::span(bytes).first(bytes.size() - 1)};
    rejects([&] { (void)q::decode_work(truncated, bindings); });

    auto window         = std::make_shared<models::vision::WindowPlan>();
    window->features    = 2;
    window->consume_end = 23;
    window->outputs     = {{0, 0, {21, 22}}};
    auto input_owner    = std::make_shared<models::qwen::VisionWindowInput>();
    const models::vision::WindowUse use{91, original.member, window, true};
    bindings.install({use, input_owner});
    q::ForwardWork producer;
    producer.rows   = {original};
    producer.visual = models::qwen::VisionWork{use, input_owner};
    q::Work producing{{}, producer};
    q::plan_work_batch(producing, *contract.batches);
    wire::Encoder encoded_producer;
    q::encode_work(encoded_producer, producing, bindings, 0);
    const auto producer_bytes = std::move(encoded_producer).take();
    wire::Decoder producer_input(producer_bytes);
    const auto produced = q::decode_work(producer_input, bindings);
    producer_input.finish();
    require(std::get<q::ForwardWork>(produced.operation).visual->input == input_owner,
            "producing ticket must retain its raw input owner");
    bindings.release_payload(91);
    const auto continuation = bindings.get(91, false);
    require(!continuation.input && continuation.window.plan == window,
            "input retirement must retain the frozen output mapping");
    rejects([&] { (void)bindings.get(91, true); });

    auto prefill_row           = original;
    prefill_row.ids            = {23, 24};
    prefill_row.rope_positions = {7, 8, 9, 10, 11, 12};
    prefill_row.sample         = true;
    q::Work forward{{},
                    q::ForwardWork{q::ForwardKind::Prefill,
                                   q::SampleKind::FirstToken,
                                   {prefill_row},
                                   q::PlePrefetch{original.member, 23, {23, 24}, {31, 32}}}};
    q::plan_work_batch(forward, *contract.batches);
    wire::Encoder forward_out;
    q::encode_work(forward_out, forward, bindings, 0);
    const auto forward_bytes = std::move(forward_out).take();
    wire::Decoder forward_in(forward_bytes);
    const auto forward_copy = q::decode_work(forward_in, bindings);
    contract.validate(forward_copy, runtime::FrameKind::Compute);
    const auto& f = std::get<q::ForwardWork>(forward_copy.operation);
    require(f.prefetch->ids == std::vector<TokenId>{31, 32} && f.prefetch->frontier == 23,
            "prefill window or PLE prefetch changed in transit");

    auto scoring_contract          = contract;
    scoring_contract.shape.purpose = EnginePurpose::CausalScoring;
    prefill_row.constrained        = false;
    q::Work score{{}, q::ScoreWork{prefill_row, {24}, 1}};
    q::plan_work_batch(score, *contract.batches);
    wire::Encoder score_out;
    q::encode_work(score_out, score, bindings, 0);
    const auto score_bytes = std::move(score_out).take();
    wire::Decoder score_in(score_bytes);
    const auto score_copy = q::decode_work(score_in, bindings);
    scoring_contract.validate(score_copy, runtime::FrameKind::Compute);
    require(std::get<q::ScoreWork>(score_copy.operation).first_target_column == 1 &&
                std::get<q::ScoreWork>(score_copy.operation).targets == std::vector<TokenId>{24},
            "scoring columns changed in transit");

    // Constrained rows retain their logical member indices, including a zero-draft anchor.
    wire::Encoder ragged;
    runtime::protocol::encode(ragged, runtime::DecisionRequest{1, 64, {{2, {}}, {0, {9, 10}}}});
    runtime::protocol::encode(
        ragged, runtime::DecisionInput{1, {{2, 1, 0, {3, 7}}, {0, 3, 0, {1, 2, 3, 4, 5, 6}}}});
    const auto ragged_bytes = std::move(ragged).take();
    wire::Decoder ragged_in(ragged_bytes);
    const auto lookahead = runtime::protocol::decision_request(ragged_in);
    const auto supplied  = runtime::protocol::decision_input(ragged_in);
    ragged_in.finish();
    require(lookahead.rows.size() == 2 && supplied.rows.size() == 2 &&
                lookahead.rows[0].member == 2 && lookahead.rows[0].drafts.empty() &&
                lookahead.rows[1].drafts == std::vector<TokenId>{9, 10} &&
                supplied.rows[0].member == 2 && supplied.rows[0].positions == 1 &&
                supplied.rows[1].member == 0 && supplied.rows[1].positions == 3 &&
                supplied.rows[1].words == std::vector<std::uint32_t>{1, 2, 3, 4, 5, 6},
            "ragged speculative decisions lost member identity or valid columns");
    runtime::DecisionRequest request{0, 250, {{0, {5, 6}}}};
    runtime::DecisionInput masks{0, {{0, 3, 0, std::vector<std::uint32_t>(24, UINT32_MAX)}}};
    contract.validate(work, request, masks);
    auto extra = request;
    extra.rows[0].drafts.push_back(7);
    rejects([&] { contract.validate(work, extra, masks); });
    masks.rows[0].words.pop_back();
    rejects([&] { contract.validate(work, request, masks); });
    q::ComputeResult result{{{.drafts            = 2,
                              .accepted_drafts   = 1,
                              .tokens            = {5, 6},
                              .draft_confidences = {0.875f, 0.125f}}}};
    q::Commit commit{
        {{original.member, {{0, {2048, 6144}}, {1, {8192, 24576}}}, 2, false, false, false}}, {}};
    contract.validate(work, q::Result{result}, commit);
    auto invalid_result = result;
    invalid_result.rows[0].draft_confidences.pop_back();
    rejects([&] { contract.validate(work, q::Result{invalid_result}, commit); });
    commit.rows[0].accepted = 1;
    rejects([&] { contract.validate(work, q::Result{result}, commit); });
    commit.rows[0].terminal = true;
    contract.validate(work, q::Result{result}, commit);
    wire::Encoder encoded_commit;
    q::encode_commit(encoded_commit, commit, 0);
    const auto commit_bytes = std::move(encoded_commit).take();
    wire::Decoder commit_input(commit_bytes);
    const auto received_commit = q::decode_commit(commit_input);
    require(received_commit.rows[0].accepted == 1 && received_commit.rows[0].terminal &&
                received_commit.rows[0].states.at(0).destination == 6144,
            "commit changed in transit");
    q::ComputeResult prefill;
    prefill.rows.resize(1);
    prefill.rows[0].processed = 128;
    wire::Encoder encoded_prefill;
    q::encode_result(encoded_prefill, q::Result{prefill});
    const auto prefill_bytes = std::move(encoded_prefill).take();
    wire::Decoder prefill_input(prefill_bytes);
    const auto received_prefill = std::get<q::ComputeResult>(q::decode_result(prefill_input));
    prefill_input.finish();
    require(received_prefill.rows.size() == 1 && received_prefill.rows[0].processed == 128 &&
                received_prefill.rows[0].tokens.empty(),
            "a non-sampling prefill result must decode without optional token payloads");
    wire::Encoder encoded_result;
    q::encode_result(encoded_result, q::Result{result});
    const auto result_bytes = std::move(encoded_result).take();
    wire::Decoder result_input(result_bytes);
    const auto received_result = std::get<q::ComputeResult>(q::decode_result(result_input));
    result_input.finish();
    require(received_result.rows[0].tokens == result.rows[0].tokens &&
                received_result.rows[0].accepted_drafts == result.rows[0].accepted_drafts &&
                received_result.rows[0].draft_confidences == result.rows[0].draft_confidences &&
                !received_result.rows[0].target_top1_probability,
            "result changed in transit");
}

void context_observations() {
    q::ContextResult result;
    result.transfers = {{.direction   = runtime::ContextTransferDirection::PeerDeviceToDevice,
                         .image_count = 1,
                         .work        = {4096, 2},
                         .elapsed_ns  = 7000,
                         .rank        = 1,
                         .peer        = runtime::ContextPeerTransfer{0, 1}},
                        {.resource    = {.pool = runtime::KvPoolId{2}},
                         .direction   = runtime::ContextTransferDirection::DeviceToDevice,
                         .page_groups = 3,
                         .work        = {512, 1},
                         .elapsed_ns  = 2000,
                         .rank        = 1}};
    wire::Encoder out;
    q::encode_result(out, result);
    const auto bytes = std::move(out).take();
    wire::Decoder in(bytes);
    const auto decoded = std::get<q::ContextResult>(q::decode_result(in));
    in.finish();
    require(decoded.transfers.size() == 2 &&
                decoded.transfers[0].direction ==
                    runtime::ContextTransferDirection::PeerDeviceToDevice &&
                decoded.transfers[0].peer == runtime::ContextPeerTransfer{0, 1} &&
                decoded.transfers[0].rank == 1 && decoded.transfers[0].elapsed_ns == 7000 &&
                decoded.transfers[0].work.payload_bytes == 4096 && !decoded.transfers[1].peer &&
                decoded.transfers[1].direction == runtime::ContextTransferDirection::DeviceToDevice,
            "context observations lost peer endpoints or conflated local and remote copies");
}

void queues() {
    int sockets[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) == 0,
            "socketpair failed");
    const dist::TransportLimits limits{256, 280, 1, 128, 2};
    dist::Transport source(limits), target(limits);
    source.add(1, dist::Socket(sockets[0]));
    target.add(0, dist::Socket(sockets[1]));
    const auto message = [](wire::Kind kind, std::size_t count) {
        return std::make_shared<wire::Message>(
            wire::Message{kind, 11, wire::Bytes(count, std::byte{42})});
    };
    const std::array normal{dist::OutgoingMessage{1, message(wire::Kind::Submit, 256)}};
    const std::array continuation{dist::OutgoingMessage{1, message(wire::Kind::Discard, 16)}};
    require(source.try_send(normal) && !source.try_send(normal), "normal queue has no bound");
    require(source.try_send(continuation, ninfer::distributed::Traffic::Continuation),
            "normal input consumed continuation capacity");
    source.start();
    target.start();
    std::size_t received = 0;
    const auto until     = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (received != 2) {
        require(std::chrono::steady_clock::now() < until, "control transport stalled");
        if (auto value = poll_message(target)) {
            require(value->message.epoch == 11 &&
                        value->message.kind ==
                            (received ? wire::Kind::Discard : wire::Kind::Submit) &&
                        value->message.payload.back() == std::byte{42},
                    "transport changed frame order or payload");
            ++received;
        } else
            std::this_thread::yield();
    }
    source.close();
    const auto event   = next_event(target);
    const auto& closed = std::get<dist::PeerStatus>(event);
    require(closed.receive_closed && !closed.stopped && target.failure().empty(),
            "peer termination was not separated from transport failure");
}

void compact_payloads() {
    models::TokenCountBuilder builder;
    for (const std::vector<TokenId> history :
         {std::vector<TokenId>{}, {2, 2, 2}, {0, 1, 2, 3, 4, 5, 6, 7, 2}}) {
        auto counts = builder.build(history, 8);
        wire::Encoder encoded;
        models::encode_token_counts(encoded, counts);
        const auto bytes = std::move(encoded).take();
        require(bytes.size() <= models::TokenCounts::encoded_capacity(8),
                "count encoding exceeded its vocabulary bound");
        wire::Decoder in(bytes);
        auto restored = models::decode_token_counts(in);
        in.finish();
        restored.validate(8, history.size());
        std::vector<std::int32_t> actual(8), expected(8);
        restored.restore(actual);
        for (auto token : history) ++expected[token];
        require(actual == expected, "count snapshot changed across ranks");
    }
    q::WorkContract contract{
        {1048576, 8, 4096, 3, KvCacheStorage::BFloat16, EnginePurpose::Generation},
        248320,
        248320,
        true,
        true,
        64};
    contract.batches = std::make_shared<const models::BatchExecutionPlan>(
        models::make_batch_execution_spec(8, 1, false));
    auto control               = row();
    control.ids                = {23, 5};
    control.control_last_token = 8;
    control.rope_positions.clear();
    q::Work work{{}, q::ForwardWork{q::ForwardKind::Control, q::SampleKind::None, {control}}};
    q::plan_work_batch(work, *contract.batches);
    contract.validate(work, runtime::FrameKind::Compute);
    q::VisionInputBindings bindings;
    wire::Encoder encoded;
    q::encode_work(encoded, work, bindings, 0);
    const auto bytes = std::move(encoded).take();
    wire::Decoder input(bytes);
    const auto decoded = q::decode_work(input, bindings);
    input.finish();
    contract.validate(decoded, runtime::FrameKind::Compute);
    const auto& r = q::work_rows(decoded).front();
    std::array<TokenId, 2> forced{};
    models::ControlTokens{r.ids, *r.control_last_token}.copy(forced);
    require(forced == std::array<TokenId, 2>{5, 8}, "Control lost its committed token sequence");
    const auto p      = contract.payload_capacity(2);
    const auto limits = runtime::protocol::control_transport_limits(
        {p.compute_work, p.context_work, p.decision, p.commit, 4096, 4096}, {1, 1}, 2, true);
    require(limits.message_bytes >= p.decision && limits.continuation_bytes >= 2 * p.decision,
            "prepared control capacity cannot carry a full decision");
    require(limits.heartbeat_interval_ms == 5'000 && limits.lease_timeout_ms == 30'000,
            "control_transport_limits did not activate production heartbeat/lease defaults");
    contract.vocabulary += 8;
    auto& control_row  = std::get<q::ForwardWork>(work.operation).rows[0];
    control_row.ids[1] = contract.public_tokens;
    rejects([&] { contract.validate(work, runtime::FrameKind::Compute); });
    control_row.ids[1] = 5;
    std::get<q::ForwardWork>(work.operation).rows[0].ids.resize(65, 5);
    rejects([&] { contract.validate(work, runtime::FrameKind::Compute); });
}

void prepared_control_capacity() {
    const runtime::protocol::ControlBudget budget{1024, 1024, 72ULL << 20, 2048, 4096, 4096};
    int sockets[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) == 0,
            "control capacity socketpair failed");
    dist::Transport source, target;
    source.add(1, dist::Socket(sockets[0]));
    target.add(0, dist::Socket(sockets[1]));
    source.start();
    target.start();
    source.reserve_capacity(runtime::protocol::control_transport_limits(budget, {1, 1}, 2, true));
    target.reserve_capacity(runtime::protocol::control_transport_limits(budget, {1, 1}, 2, false));
    const auto message = std::make_shared<wire::Message>(
        wire::Message{wire::Kind::Supply, 1, wire::Bytes(budget.decision, std::byte{37})});
    const std::array messages{dist::OutgoingMessage{1, message}};
    require(source.try_send(messages, dist::Traffic::Continuation),
            "prepared continuation did not fit its queue");
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        if (auto received = poll_message(target)) {
            const auto& payload = received->message.payload;
            require(payload.size() == budget.decision && payload.data()[0] == std::byte{37} &&
                        payload.back() == std::byte{37},
                    "large continuation was truncated");
            break;
        }
        require(std::chrono::steady_clock::now() < until, "large continuation stalled");
        std::this_thread::yield();
    }
    source.close();
    target.close();
}

void retained_payload() {
    wire::Payload retained;
    {
        int sockets[2];
        require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) == 0,
                "socketpair failed");
        const dist::TransportLimits limits{64, 84, 1, 0, 0, 0, 0};
        dist::Transport source(limits), target(limits);
        source.add(1, dist::Socket(sockets[0]));
        target.add(0, dist::Socket(sockets[1]));
        source.start();
        target.start();
        const std::array messages{
            dist::OutgoingMessage{1, std::make_shared<wire::Message>(wire::Message{
                                         wire::Kind::Submit, 1, wire::Bytes(64, std::byte{42})})}};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        const auto receive  = [&] {
            for (;;) {
                if (auto incoming = poll_message(target))
                    return std::move(incoming->message.payload);
                require(std::chrono::steady_clock::now() < deadline, "retained payload stalled");
                std::this_thread::yield();
            }
        };
        require(source.try_send(messages), "initial send failed");
        retained = receive();
        while (source.sending()) {
            require(std::chrono::steady_clock::now() < deadline, "send did not drain");
            std::this_thread::yield();
        }
        require(source.try_send(messages), "second send failed");
        const auto held_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
        while (std::chrono::steady_clock::now() < held_until) {
            require(!poll_message(target),
                    "poll released credit while the payload was still retained");
            std::this_thread::yield();
        }
        retained = {};
        retained = receive();
        source.close();
        target.close();
    }
    require(retained.back() == std::byte{42}, "closing transport invalidated retained bytes");
    retained = {};
}

void inputs() {
    int sockets[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) == 0,
            "input socketpair failed");
    dist::TransportLimits limits;
    limits.input_bytes    = (256ULL << 10) + 128;
    limits.input_messages = 1;
    dist::Transport source(limits), target(limits);
    source.add(1, dist::Socket(sockets[0]));
    target.add(0, dist::Socket(sockets[1]));
    auto data = std::make_shared<wire::Bytes>(600ULL << 10);
    for (std::size_t i = 0; i < data->size(); ++i) (*data)[i] = std::byte(i % 251);
    const auto expected                    = *data;
    std::weak_ptr<const wire::Bytes> owner = data;
    runtime::InputTransfers transfers;
    const auto keys = transfers.begin({{1, 7, {std::byte{19}}, {*data}, data}});
    data.reset();
    require(!owner.expired() && !transfers.ready(keys), "input owner was released before upload");
    transfers.progress(source, 11);
    const auto control = std::make_shared<wire::Message>(
        wire::Message{wire::Kind::Commit, 11, wire::Bytes{std::byte{23}}});
    const dist::OutgoingMessage message{1, control};
    require(source.try_send({&message, 1}, dist::Traffic::Continuation),
            "bulk input consumed continuation capacity");
    source.start();
    target.start();
    wire::Bytes received;
    bool began = false, ended = false, control_received = false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ended) {
        require(std::chrono::steady_clock::now() < until, "bounded input transfer stalled");
        transfers.progress(source, 11);
        auto value = poll_message(target);
        if (!value) {
            std::this_thread::yield();
            continue;
        }
        if (value->message.kind == wire::Kind::Commit) {
            require(!began, "queued bulk input blocked a control continuation");
            control_received = true;
            continue;
        }
        wire::Decoder in(value->message.payload);
        require(in.u64() == 7, "input identity changed");
        if (value->message.kind == wire::Kind::InputBegin) {
            const auto metadata = in.bytes();
            require(!began && metadata.size() == 1 && metadata[0] == std::byte{19},
                    "input metadata changed");
            began = true;
        } else if (value->message.kind == wire::Kind::InputChunk) {
            require(began && in.u64() == 0 && in.u64() == received.size(),
                    "input chunk ordering changed");
            const auto bytes = in.bytes();
            received.insert(received.end(), bytes.begin(), bytes.end());
        } else {
            require(value->message.kind == wire::Kind::InputEnd && received == expected,
                    "input was sealed without its complete payload");
            ended = true;
        }
        in.finish();
    }
    require(control_received && !transfers.ready(keys), "input bypassed receiver readiness");
    transfers.complete(1, 7);
    require(transfers.ready(keys) && owner.expired(), "ready input retained its source payload");
    transfers.release(7);
}

void startup_diagnostics() {
    std::vector<wire::Bytes> sent;
    dist::StartupReporter reporter([&](wire::Bytes bytes) {
        sent.push_back(std::move(bytes));
        return true;
    });
    const auto observer = reporter.observer();
    {
        StartupPhaseScope phase(observer, StartupPhase::WeightsMaterialize,
                                StartupProgressUnit::Bytes, 100);
        for (std::uint64_t i = 1; i <= 100; ++i) phase.progress(i, 100);
        phase.complete(100, 100);
    }
    require(sent.size() < 10, "startup progress was not coalesced");
    auto snapshot = dist::decode_startup(reporter.snapshot());
    require(snapshot.size() == 1 && snapshot[0].status == StartupStatus::Complete &&
                snapshot[0].current == 100 && snapshot[0].elapsed_ns > 0,
            "startup final snapshot lost producer timing or completion");
    reporter.attempt(1);
    {
        StartupPhaseScope phase(observer, StartupPhase::ProgramInitialize);
        phase.fail();
    }
    const auto failure = dist::decode_failure(
        dist::encode_failure({"allocation rejected", reporter.failure_context(), true}));
    require(failure.reason == "allocation rejected" && failure.device_allocation &&
                failure.startup && failure.startup->attempt == 1 &&
                failure.startup->phase == StartupPhase::ProgramInitialize,
            "failure lost its startup attempt or phase");
    reporter.close();
    const auto count = sent.size();
    observer.callback({.phase = StartupPhase::CudaGraphPrepare});
    require(sent.size() == count && reporter.snapshot().empty(),
            "retained startup observer remained connected after Ready");
    StartupObserver throwing{[](const StartupEvent&) { throw std::runtime_error("log failed"); }};
    StartupPhaseScope phase(throwing, StartupPhase::TargetPlan);
    phase.complete();
}

void terminal_messages() {
    for (bool truncated : {false, true}) {
        int sockets[2], healthy[2];
        require(
            ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) == 0 &&
                ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, healthy) == 0,
            "terminal socketpair failed");
        dist::Socket sender(sockets[0]), other(healthy[0]);
        dist::Transport target;
        target.add(1, dist::Socket(sockets[1]));
        target.add(2, dist::Socket(healthy[1]));
        target.start();
        wire::Message failed{wire::Kind::Failed, 11,
                             dist::encode_failure({"missing /models/example.ninfer", {}})};
        auto frame = wire::encode_header(failed);
        frame.insert(frame.end(), failed.payload.begin(), failed.payload.end());
        if (truncated) frame.pop_back();
        // Fragment both header and payload; EOF immediately follows the final byte.
        for (const auto byte : frame)
            require(::send(sender.fd(), &byte, 1, MSG_NOSIGNAL) == 1, "fragment send failed");
        sender.close();
        if (!truncated) {
            auto event           = next_event(target);
            const auto& incoming = std::get<dist::IncomingMessage>(event);
            require(incoming.peer == 1 && incoming.message.kind == wire::Kind::Failed &&
                        dist::decode_failure(incoming.message.payload).reason ==
                            "missing /models/example.ninfer",
                    "complete failure was lost before EOF");
        }
        const auto event   = next_event(target);
        const auto& closed = std::get<dist::PeerStatus>(event);
        require(closed.peer == 1 && closed.receive_closed && !closed.stopped &&
                    (!truncated || closed.error.find("inside a message") != std::string::npos),
                "EOF did not distinguish a complete failure from a truncated frame");
        dist::send_message(other, {wire::Kind::Ready, 11, {}},
                           std::chrono::steady_clock::now() + std::chrono::seconds(2));
        const auto next = next_event(target);
        require(std::get<dist::IncomingMessage>(next).peer == 2 && target.failure().empty() &&
                    target.failure_signal()->load(),
                "one failed peer stopped reception from another peer");
    }
}

void diagnostic_backpressure() {
    int sockets[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) == 0,
            "diagnostic socketpair failed");
    dist::Socket sender(sockets[0]);
    dist::TransportLimits limits;
    limits.diagnostic_messages = 1;
    dist::Transport target(limits);
    target.add(0, dist::Socket(sockets[1]));
    target.start();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    dist::send_message(sender, {wire::Kind::StartupProgress, 11, wire::Bytes(64)}, until);
    auto retained = next_event(target);
    dist::send_message(sender, {wire::Kind::StartupProgress, 11, wire::Bytes(64)}, until);
    dist::send_message(sender, {wire::Kind::Stopped, 11, {}}, until);
    sender.close();
    const auto stopped = next_event(target);
    require(std::get<dist::IncomingMessage>(stopped).message.kind == wire::Kind::Stopped,
            "full diagnostic credit blocked a control response");
    const auto closed = std::get<dist::PeerStatus>(next_event(target));
    require(closed.stopped && closed.receive_closed && closed.error.empty() &&
                !target.failure_signal()->load(),
            "normal shutdown was reported as transport failure");
}

} // namespace

int main() {
    try {
        batch_plans();
        topology_identity();
        communication_preparation();
        communication_selection();
        model_preparation();
        cache_profiles_roundtrip();
        native_work();
        context_observations();
        queues();
        startup_diagnostics();
        terminal_messages();
        diagnostic_backpressure();
        retained_payload();
        prepared_control_capacity();
        compact_payloads();
        inputs();
        RankSnapshot memory;
        memory.rank                                             = 1;
        memory.node                                             = 3;
        memory.memory.workspace                                 = {64, 96, 80};
        memory.memory.experts.emplace().fixed_experts_per_layer = {1, 7, 3};
        RankMemoryBudget budget;
        budget.headroom_bytes         = 512;
        budget.host_reservation_bytes = 1024;
        budget.planned_slack_bytes    = 7;
        budget.graphs                 = GraphMemorySummary{.rebuild_estimate_bytes      = 42,
                                                           .warmup_increment_bytes      = -8,
                                                           .preparation_increment_bytes = -12,
                                                           .preparation_peak_bytes      = 23,
                                                           .calibration_increment_bytes = 5};
        memory.communication.push_back(
            {.group    = 1,
             .size     = 2,
             .backends = {{.backend = CommunicationBackend::Nccl,
                           .memory  = {.owned_host_bytes      = 64,
                                       .registered_host_bytes = 64,
                                       .library = LibraryCommunicationMemory{100, 20, 80}}}}});
        wire::Encoder out;
        runtime::protocol::encode(out, memory);
        runtime::protocol::encode(out, budget);
        const auto bytes = std::move(out).take();
        wire::Decoder in(bytes);
        const auto report   = runtime::protocol::rank_snapshot(in);
        const auto planning = runtime::protocol::memory_budget(in);
        in.finish();
        require(
            report.rank == 1 && report.node == 3 &&
                report.memory.workspace.required_peak_bytes == 96 &&
                planning.headroom_bytes == 512 && planning.host_reservation_bytes == 1024 &&
                planning.planned_slack_bytes == 7 &&
                planning.graphs->preparation_increment_bytes == -12 &&
                planning.graphs->preparation_peak_bytes == 23 &&
                report.communication.at(0).backends.at(0).memory.library->tracked_device_bytes ==
                    100 &&
                report.communication.at(0).backends.at(0).memory.owned_host_bytes == 64 &&
                report.memory.experts->fixed_experts_per_layer ==
                    std::vector<std::uint32_t>{1, 7, 3},
            "resource observation lost rank identity, values or signed calibration");
        wire::Encoder snapshot;
        runtime::protocol::encode(snapshot, memory);
        const auto snapshot_bytes = std::move(snapshot).take().size();
        auto model_snapshot       = memory;
        model_snapshot.communication.clear();
        wire::Encoder model_report;
        runtime::protocol::encode(model_report, model_snapshot);
        const auto model_bytes   = std::move(model_report).take().size();
        const auto report_budget = runtime::protocol::with_communication_capacity(
            {0, 0, 0, 0, 0, model_bytes}, memory.communication);
        require(report_budget.report == snapshot_bytes,
                "communication report capacity differs from the prepared snapshot");
        for (const auto& error :
             {std::string{}, std::string(runtime::protocol::kMeasurementErrorBytes + 1, 'x')}) {
            wire::Encoder boundary;
            runtime::protocol::encode_measurement_report(boundary, 17, error, memory);
            const auto payload = std::move(boundary).take();
            require(payload.size() <=
                        runtime::protocol::measurement_report_capacity(snapshot_bytes),
                    "measurement envelope exceeds its reserved report capacity");
            wire::Decoder input(payload);
            require(input.u64() == 17, "measurement query identity changed");
            const auto detail = input.string();
            require(detail.size() <= runtime::protocol::kMeasurementErrorBytes &&
                        detail.empty() == error.empty(),
                    "measurement error exceeded its bound or lost success status");
            const auto measured = runtime::protocol::rank_snapshot(input);
            input.finish();
            require(measured.rank == memory.rank &&
                        measured.memory.workspace.measurement_peak_bytes == 80,
                    "measurement framing changed the resource snapshot");
        }
        RankExecutionObservation completion;
        completion.path                                 = ExecutionPath::Graph;
        completion.gpu                                  = {123, {}, 456, {}, 45, 67};
        completion.attention                            = {ExecutionKind::Decode, {1, 3, 10, 16}};
        completion.communication_graph.calls[0]         = 37;
        completion.communication_graph.payload_bytes[0] = 8192;
        wire::Encoder observed;
        runtime::protocol::encode(observed, completion);
        const auto observed_bytes = std::move(observed).take();
        wire::Decoder completed_input(observed_bytes);
        const auto completed = runtime::protocol::rank_execution_observation(completed_input);
        completed_input.finish();
        require(completed.path == ExecutionPath::Graph && completed.gpu.result_stream_ns == 123 &&
                    !completed.gpu.commit_stream_ns && completed.gpu.draft_stream_ns == 45 &&
                    completed.gpu.target_stream_ns == 67 && completed.attention &&
                    completed.attention->kind == ExecutionKind::Decode &&
                    completed.attention->work.rows == 3 &&
                    completed.attention->work.valid_positions == 10 &&
                    completed.attention->work.scheduled_positions == 16 &&
                    completed.communication_graph.calls[0] == 37 &&
                    completed.communication_graph.payload_bytes[0] == 8192,
                "completion observations lost GPU coverage or replayed communication work");
        std::cout << "native work, decision/commit contract and control queues passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
