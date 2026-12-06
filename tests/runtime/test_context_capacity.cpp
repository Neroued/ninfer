#include "runtime/engine/context_capacity.h"
#include "runtime/engine/startup_memory.h"
#include "runtime/engine/context_cache/capture_policy.h"

#ifdef NINFER_ENABLE_DISTRIBUTED
#    include "runtime/executor/preparation.h"
#endif

#include <iostream>
#include <array>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

using namespace ninfer;
using namespace ninfer::runtime;

std::uint64_t estimate(const ContextCapacityPlan& plan, std::size_t bytes) {
    const auto rank =
        resolve_context_capacity(ContextCapacityPolicy::explicit_capacity(bytes), plan,
                                 bytes + plan.fixed_device_bytes, SIZE_MAX, false);
    return estimate_context_token_capacity(std::span(&rank, 1));
}

int hybrid_model_capacities() {
    int failures = 0;
    // Qwen4-35B-A3B with FP32 recurrent State, ten Main QSA layers and one MTP QSA layer.
    // Each 64-token page includes its key, value, any scales, and the compressed index.
    constexpr std::size_t state = 64568320;

    struct Profile {
        std::size_t page_per_layer;
        unsigned full_8k;
        std::uint64_t tokens_256k;
    };

    constexpr std::array<Profile, 4> profiles{{
        {135168, 36, 391864}, // BF16
        {70144, 57, 760217},  // FP8
        {55552, 65, 952669},  // K8V4
        {40960, 76, 1283601}, // NVFP4
    }};
    for (const auto length : {8192U, 262144U}) {
        std::uint64_t previous = 0;
        for (const auto& profile : profiles) {
            const std::vector<RecordRequest> demand{
                {{0}, 1}, {{1}, length / 64}, {{2}, length / 64}};
            const ContextCapacityPlan plan{
                .records      = {{state, 256},
                                 {10 * profile.page_per_layer, 256},
                                 {profile.page_per_layer, 256}},
                .working_sets = {{"maximum context", demand}},
                .reference    = {length, 1, demand},
            };
            const auto tokens = estimate(plan, 146 * state);
            failures +=
                check(tokens > previous, "Qwen4 KV formats did not increase token capacity");
            failures += check(length == 8192 ? tokens / length == profile.full_8k
                                             : tokens == profile.tokens_256k,
                              "Qwen4 estimate disagrees with packed State, Main and MTP blocks");
            previous = tokens;
        }
    }

    // Inkling2-Mini, BF16 SWA and FP8 Main, without DSpark. Its 48 logical layers
    // include eight full-attention layers. A reference retains both state copies and a COW page.
    constexpr std::size_t inkling_state = 169693696, main_page = 8 * 2 * 129 * 64 * 8;
    for (const auto length : {8192U, 327680U}) {
        const std::vector<RecordRequest> demand{{{0}, 2}, {{1}, length / 64 + 1}};
        const ContextCapacityPlan plan{.records      = {{inkling_state, 256}, {main_page, 256}},
                                       .working_sets = {{"maximum owner context", demand}},
                                       .reference    = {length, 1, demand}};
        // 160 Main pages per block. At 8K, groups 25/26 cost 71/73 blocks.
        // At 320K, groups 2/3 cost 69/103 blocks.
        failures += check(estimate(plan, 72 * inkling_state) == (length == 8192 ? 208896 : 684272),
                          "Inkling2 estimate lost State copies or rounded Main per request");
    }
    return failures;
}

int balanced_owner_capacities() {
    int failures                = 0;
    constexpr std::size_t block = 65536;
    std::array<RankCapacityOffer, 2> offers;
    for (unsigned rank = 0; rank < offers.size(); ++rank) {
        auto& offer                = offers[rank];
        offer.available_bytes      = (rank == 0 ? 19 : 12) * block;
        offer.available_host_bytes = SIZE_MAX;
        auto& plan                 = offer.plan;
        // Each rank holds two local StateImages, two smaller remote KDA shards, and only
        // the local owner's Main and MTP pages. The owner order reverses on rank one.
        plan.records = {{block, 256}, {block / 2, 256}, {block / 4, 256}, {block / 8, 256}};
        if (rank) std::swap(plan.records[0], plan.records[1]);
        plan.working_sets = {{"maximum owner context", {{{rank}, 2}, {{2}, 5}, {{3}, 3}}}};
        plan.reference    = {1024, 2, plan.working_sets.front().records};
        plan.reference.records.push_back({{1 - rank}, 2});

#ifdef NINFER_ENABLE_DISTRIBUTED
        distributed::wire::Encoder out;
        encode_preparation_report(out, {.capacity = offer});
        const auto bytes = std::move(out).take();
        distributed::wire::Decoder in(bytes);
        auto decoded = decode_preparation_report(in);
        in.finish();
        failures += check(decoded.capacity.plan.reference == plan.reference,
                          "rank preparation lost reference record classes or counts");
        offer = std::move(decoded.capacity);
#endif
    }
    const auto group =
        resolve_group_context_capacity(ContextCapacityPolicy::automatic(), offers, 0);
    // Balanced groups 2, 3 and 4 use 10, 15 and 19 blocks on each rank.
    failures += check(group[0].token_capacity_estimate == 8192 &&
                          estimate_context_token_capacity(group) == 4915,
                      "ADP estimate lost request multiplicity, remote state, or limiting rank");
    // The local startup set fits in five blocks. One balanced group needs six.
    failures += check(estimate(offers[0].plan, 6 * block - 1) == 1706,
                      "sub-reference estimate lost fractional group or used a partial slab");
    offers[1].plan.reference.request_count = 1;
    try {
        (void)resolve_group_context_capacity(ContextCapacityPolicy::automatic(), offers, 0);
        failures += check(false, "incompatible rank reference workloads were accepted");
    } catch (const std::invalid_argument&) {}
    return failures;
}

} // namespace

int main() {
    int failures = hybrid_model_capacities() + balanced_owner_capacities();
    using namespace ninfer;
    using namespace ninfer::runtime;
    constexpr std::size_t block = 1ULL << 20;
    const ContextCapacityPlan plan{
        .records            = {{block, 256}, {block / 4, 256}},
        .working_sets       = {{"long request", {{{0}, 1}, {{1}, 5}}},
                               {"concurrent short requests", {{{0}, 2}, {{1}, 1}}}},
        .fixed_device_bytes = 100,
        .metadata           = {80, 8, {2, 4}},
        .reference          = {1024, 1, {{{0}, 1}, {{1}, 5}}},
    };
    const auto geometry = describe_context_pool(plan.records);
    const auto metadata = [&](std::size_t blocks) {
        return geometry.metadata_bytes(blocks * block) + 80 + 24 * blocks;
    };
    failures += check(plan.minimum_capacity().device_bytes == 3 * block,
                      "startup worksets did not use independent slab packing peaks");
    const auto budget_bytes = 10 * block + 100;
    const auto automatic    = resolve_context_capacity(ContextCapacityPolicy::automatic(), plan,
                                                       budget_bytes, SIZE_MAX, true);
    failures += check(automatic.device_bytes == 9 * block && automatic.block_bytes == block &&
                          automatic.runtime_reservation_bytes == 9 * block + 100 &&
                          automatic.metadata_budget_bytes == metadata(9) &&
                          automatic.control_reservation_bytes == metadata(9) &&
                          automatic.planned_slack_bytes == block - metadata(9),
                      "shared-memory capacity omitted directory budget or slab rounding");
    const auto discrete = resolve_context_capacity(ContextCapacityPolicy::automatic(), plan,
                                                   budget_bytes, SIZE_MAX, false);
    failures += check(discrete.device_bytes == 10 * block &&
                          discrete.metadata_budget_bytes == metadata(10) &&
                          discrete.control_reservation_bytes == metadata(10),
                      "discrete Device budget charged Host directory bytes");
    const auto graph_capacity = [&](std::size_t reserve) {
        return resolve_context_capacity(ContextCapacityPolicy::automatic(), plan,
                                        100 + 198 * block / 10 - reserve, SIZE_MAX, false)
            .device_bytes;
    };
    const auto narrow   = graph_capacity(9 * block / 10);
    const auto baseline = graph_capacity(block / 10);
    failures += check(narrow == 18 * block && baseline == 19 * block &&
                          !keeps_context_capacity(narrow, graph_capacity(0)) &&
                          !keeps_context_capacity(narrow, baseline) &&
                          keeps_context_capacity(19 * block, 20 * block),
                      "narrow graph gate missed a block-rounded loss above 5% or rejected 5%");
    const auto explicit_bytes = 3 * block + 500;
    const auto explicit_capacity =
        resolve_context_capacity(ContextCapacityPolicy::explicit_capacity(explicit_bytes), plan,
                                 explicit_bytes + 100 + metadata(3), SIZE_MAX, true);
    failures += check(explicit_capacity.device_bytes == explicit_bytes &&
                          explicit_capacity.control_reservation_bytes == metadata(3),
                      "explicit byte capacity was silently rounded or repartitioned");

    auto remote_plan               = plan;
    remote_plan.fixed_device_bytes = 500;
    const std::array offers{RankCapacityOffer{plan, budget_bytes, SIZE_MAX, true},
                            RankCapacityOffer{remote_plan, 13 * block + 500, SIZE_MAX, true}};
    const auto group =
        resolve_group_context_capacity(ContextCapacityPolicy::automatic(), offers, 0);
    failures += check(group[0].device_bytes == 9 * block && group[1].device_bytes == 13 * block &&
                          group[0].control_reservation_bytes == metadata(9) + metadata(13) &&
                          group[1].control_reservation_bytes == 0,
                      "rank budgets did not keep independent backings and one metadata owner");
    failures += check(estimate_context_token_capacity(group) == 4096,
                      "TP estimate did not use the limiting rank's packed capacity");
    failures += check(estimate(plan, 6 * block) == 2560,
                      "smaller corrected backing did not update the Context estimate");
    failures += check(estimate(plan, 4 * block - 1) == 1024,
                      "Context estimate counted an unusable partial block");

    auto large_reference              = plan;
    large_reference.reference.records = {{{0}, 2}, {{1}, 12}};
    failures += check(estimate(large_reference, 4 * block - 1) == 614,
                      "capacity below one full request lost its fractional token estimate");

    auto same_class = plan;
    same_class.records.push_back(same_class.records[1]);
    const auto merged            = describe_context_pool(same_class.records).spec_classes;
    same_class.reference.records = {{merged[1], 1}, {merged[2], 1}};
    failures += check(estimate(same_class, 3 * block) == 6144,
                      "equal record classes did not share blocks across reference groups");
    bool explicit_rejected = false;
    try {
        (void)resolve_group_context_capacity(ContextCapacityPolicy::explicit_capacity(11 * block),
                                             offers, 0);
    } catch (const std::invalid_argument&) { explicit_rejected = true; }
    failures += check(explicit_rejected, "group capacity silently reduced explicit backing bytes");
    bool insufficient_rejected = false;
    try {
        (void)resolve_context_capacity(ContextCapacityPolicy::explicit_capacity(3 * block - 1),
                                       plan, budget_bytes, SIZE_MAX, true);
    } catch (const std::invalid_argument& error) {
        insufficient_rejected = std::string(error.what()).find("long request") != std::string::npos;
    }
    failures += check(insufficient_rejected,
                      "undersized Context did not identify its failed startup working set");

    auto costly_metadata                      = plan;
    costly_metadata.metadata.bytes_per_record = {64, 64};
    const auto minimum_metadata               = 2 * geometry.metadata_bytes(3 * block) + 1024;
    const std::array constrained{
        RankCapacityOffer{plan, 100 + 3 * block + minimum_metadata, SIZE_MAX, true},
        RankCapacityOffer{costly_metadata, 20 * block, SIZE_MAX, true}};
    const auto bounded =
        resolve_group_context_capacity(ContextCapacityPolicy::automatic(), constrained, 0);
    failures +=
        check(bounded[0].device_bytes == 3 * block && bounded[1].device_bytes == 3 * block &&
                  bounded[0].control_reservation_bytes == minimum_metadata,
              "remote growth spent the coordinator metadata needed by minimum worksets");

    auto host_plan             = plan;
    host_plan.fixed_host_bytes = 400;
    const auto host_limited    = resolve_context_capacity(
        ContextCapacityPolicy::automatic(), host_plan, budget_bytes, 400 + metadata(9), false);
    failures += check(host_limited.device_bytes == 9 * block &&
                          host_limited.control_reservation_bytes == metadata(9),
                      "Host directory budget did not constrain an otherwise fitting Device pool");
    bool host_rejected = false;
    try {
        (void)resolve_context_capacity(ContextCapacityPolicy::explicit_capacity(10 * block),
                                       host_plan, budget_bytes, 400 + metadata(9), false);
    } catch (const std::invalid_argument&) { host_rejected = true; }
    failures += check(host_rejected, "explicit Context capacity ignored available Host RAM");

    const std::array boundaries{11000U};
    failures += check(
        ninfer::runtime::intermediate_capture(8192, 12288, 4096, {}, boundaries, 8192) == 11000,
        "intermediate capture did not prefer a nearby semantic boundary");
    failures +=
        check(ninfer::runtime::intermediate_capture(8192, 12288, 4096, {}, {}, 8192) == 12288,
              "intermediate capture split a natural window solely for spacing");
    failures += check(!ninfer::runtime::intermediate_capture(8192, 12288, 4096, 13000, {}, 8192) &&
                          !ninfer::runtime::intermediate_capture(0, 4096, 0, {}, {}, 8192),
                      "capture density ignored a nearby required point or a short interval");

    // The probe left 200 bytes in the driver; the new free snapshot already includes it.
    const ninfer::runtime::StartupMemoryBudget budget({10000, 12000}, 8000, 500, 0);
    failures += check(budget.planning_available({7800, 12000}) == 5300,
                      "startup retained allocation was not charged exactly once");
    failures += check(budget.planning_available({9800, 12000}) == 7300,
                      "destroyed candidate backing was not returned to the budget");
    failures += check(budget.retained({7800, 12000}, 2000) == 200,
                      "owned weights were included in opaque retained storage");
    failures += check(ninfer::device_memory_growth({8000, 12000}, {8100, 12000}) == -100,
                      "negative memory growth wrapped to a large unsigned estimate");
    failures += check(budget.fits({2100, 12000}) && !budget.fits({1900, 12000}),
                      "actual startup footprint did not obey the Device budget");
    failures +=
        check(budget.shortfall({1900, 12000}) == 100 && budget.shortfall({2100, 12000}) == 0,
              "startup correction did not measure the forward budget shortfall");
    failures += check(budget.corrected_runtime_limit({1900, 12000}, 2000) == 1900,
                      "runtime correction did not reclaim the observed Device deficit");
    const ninfer::runtime::StartupMemoryBudget physical({3000, 12000}, 8000, 500, 0);
    failures += check(physical.planning_available({2000, 12000}) == 1500,
                      "physical availability did not bound the configured budget");

    const auto unified = [](std::size_t available) {
        return DeviceMemorySnapshot{available, 12000, available, 12000, true};
    };
    for (const std::size_t headroom : {0, 256}) {
        const StartupMemoryBudget discrete({10000, 12000}, 8000, headroom, 0);
        failures += check(discrete.planning_available({7800, 12000}) == 5800 - headroom &&
                              discrete.allocation_available({7800, 12000}) == 5800 &&
                              discrete.fits({2000, 12000}),
                          "configured headroom was raised or became an allocation requirement");
        const StartupMemoryBudget unified_budget(unified(10000), 8000, headroom, 1000);
        failures += check(unified_budget.planning_available(unified(7800)) == 4800 - headroom &&
                              unified_budget.allocation_available(unified(7800)) == 4800 &&
                              !unified_budget.fits(unified(2999)),
                          "lower headroom consumed mandatory shared Host capacity");
    }
    const StartupMemoryBudget shared(unified(10000), 8000, 500, 1000);
    failures += check(shared.planning_available(unified(7800)) == 4300 &&
                          shared.headroom() == 500 && shared.host_reservation() == 1000,
                      "shared Host payload capacity was not reserved");
    failures += check(shared.fits(unified(3000)) && !shared.fits(unified(2999)),
                      "startup consumed the shared Host payload reservation");
    failures += check(shared.shortfall(unified(2999)) == 1,
                      "shared Host reservation was counted twice in the shortfall");
    failures += check(shared.corrected_runtime_limit(unified(2999), 2000) == 1999,
                      "shared physical shortage cannot reclaim runtime capacity");
    // Plan against a net allowance, then consume part of the headroom without changing capacity.
    for (bool shared_memory : {false, true}) {
        constexpr auto headroom = block, host_reserve = 2 * block, graph = block / 2;
        constexpr std::size_t slack = 128, drift = block / 4;
        const auto snapshot = [&](std::size_t free) {
            return DeviceMemorySnapshot{free, 32 * block, shared_memory ? free : 32 * block,
                                        32 * block, shared_memory};
        };
        const StartupMemoryBudget envelope(snapshot(32 * block), 24 * block, headroom,
                                           host_reserve);
        const auto required = 10 * block + 100 + (shared_memory ? metadata(10) : 0);
        const auto free_before =
            required + graph + headroom + (shared_memory ? host_reserve : 0) + slack + 8 * block;
        const auto before   = snapshot(free_before);
        const auto selected = resolve_context_capacity(
            ContextCapacityPolicy::automatic(), plan, envelope.planning_available(before) - graph,
            envelope.available_host(before), shared_memory);
        const auto observed = snapshot(free_before - drift);
        failures +=
            check(selected.device_bytes == 10 * block && selected.planned_slack_bytes == slack,
                  "startup headroom was charged twice during capacity selection");
        failures += check(envelope.planning_available(observed) < required + graph &&
                              envelope.allocation_available(observed) >= required + graph &&
                              envelope.fits(snapshot(free_before - drift - required - graph)),
                          "normal startup drift rejected a plan that fits the allocation budget");
        const auto exhausted = snapshot(free_before - headroom - slack - 1);
        failures +=
            check(envelope.allocation_available(exhausted) == required + graph - 1 &&
                      !envelope.fits(snapshot(exhausted.cuda_free_bytes - required - graph)),
                  "allocation allowance exceeded the hard budget or spent the Host reserve");
        const auto explicit_plan = resolve_context_capacity(
            ContextCapacityPolicy::explicit_capacity(selected.device_bytes), plan,
            envelope.allocation_available(observed) - graph, envelope.available_host(observed),
            shared_memory);
        failures += check(explicit_plan.device_bytes == selected.device_bytes,
                          "allocation replanned the selected Context capacity using headroom");
    }
    const DeviceMemorySnapshot discrete_start{10000, 12000, 5000, 6000, false};
    const StartupMemoryBudget host_media(discrete_start, 8000, 500, 1000);
    failures += check(host_media.planning_available({7800, 12000, 5000, 6000, false}) == 5300 &&
                          host_media.available_host(discrete_start) == 4000 &&
                          !host_media.fits({7800, 12000, 999, 6000, false}),
                      "discrete Host reservation was charged to VRAM or not protected in RAM");
    failures += check(host_media.shortfall({7800, 12000, 900, 6000, false}) == 100,
                      "Host-only shortage was omitted from startup correction");
    bool host_correction_rejected = false;
    try {
        (void)host_media.corrected_runtime_limit({7800, 12000, 900, 6000, false}, 2000);
    } catch (const std::runtime_error&) { host_correction_rejected = true; }
    failures += check(host_correction_rejected,
                      "separate Host shortage was treated as reclaimable Device capacity");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
