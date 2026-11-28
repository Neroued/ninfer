#include "artifact/reader.h"
#include "models/common/parallel.h"
#include "models/common/parallel_weights.h"
#include "../../artifact/fixture.h"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models;
using ninfer::test::artifact_fixture::Fixture;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

void test_vocabulary_128_alignment() {
    for (const std::uint32_t vocab : {151936U, 152000U, 248320U, 154880U, 32000U, 1025U}) {
        for (const std::uint32_t tp : {1U, 2U, 4U, 8U}) {
            std::vector<IndexRange> ranges;
            ranges.reserve(tp);
            std::uint64_t total = 0;
            for (std::uint32_t r = 0; r < tp; ++r) {
                const auto range = partition_vocabulary_range(vocab, tp, r, 128);
                if (tp > 1) {
                    require(range.begin % 128 == 0, "vocab shard begin is not 128-aligned");
                    if (r + 1 < tp)
                        require(range.size % 128 == 0,
                                "non-final vocab shard size is not 128-aligned");
                }
                total += range.size;
                ranges.push_back(range);
            }
            require(total == vocab, "vocab shards did not sum to full vocabulary");
            validate_vocabulary_partition(vocab, ranges, 128);
            if (tp > 1) {
                // Max size difference across non-final shards is at most 128.
                const auto first_sz = ranges.front().size;
                for (std::size_t i = 0; i + 1 < ranges.size(); ++i)
                    require(ranges[i].size <= first_sz && first_sz - ranges[i].size <= 128,
                            "vocab shard imbalance exceeded one 128-row alignment block");
            }
        }
    }

    // Invalid partitions must be rejected.
    rejects<std::invalid_argument>(
        [] {
            const std::array<IndexRange, 2> bad{{{0, 100}, {100, 156}}};
            validate_vocabulary_partition(256, bad, 128);
        },
        "misaligned vocab shard was accepted");
    rejects<std::invalid_argument>(
        [] {
            const std::array<IndexRange, 2> gap{{{0, 128}, {256, 128}}};
            validate_vocabulary_partition(384, gap, 128);
        },
        "non-contiguous vocab shards were accepted");
    rejects<std::invalid_argument>(
        [] {
            const std::array<IndexRange, 2> short_cover{{{0, 128}, {128, 128}}};
            validate_vocabulary_partition(512, short_cover, 128);
        },
        "incomplete vocab coverage was accepted");
}

void test_pipeline_layers_and_expert_placement() {
    // Uniform PP layer splits.
    {
        const auto s0 = partition_pipeline_layers(61, 4, 0);
        const auto s1 = partition_pipeline_layers(61, 4, 1);
        const auto s2 = partition_pipeline_layers(61, 4, 2);
        const auto s3 = partition_pipeline_layers(61, 4, 3);
        require(s0 == IndexRange{0, 16} && s1 == IndexRange{16, 15} && s2 == IndexRange{31, 15} &&
                    s3 == IndexRange{46, 15},
                "uniform PP layer partition mismatch");
    }
    // Explicit asymmetric PP stage counts (e.g. from SelectShards memory balancing).
    {
        const std::array<std::uint32_t, 4> counts{12, 18, 18, 13};
        require(partition_pipeline_layers(61, 4, 0, counts) == IndexRange{0, 12} &&
                    partition_pipeline_layers(61, 4, 1, counts) == IndexRange{12, 18} &&
                    partition_pipeline_layers(61, 4, 2, counts) == IndexRange{30, 18} &&
                    partition_pipeline_layers(61, 4, 3, counts) == IndexRange{48, 13},
                "explicit asymmetric PP layer partition mismatch");
        rejects<std::invalid_argument>(
            [&] { (void)partition_pipeline_layers(60, 4, 0, counts); },
            "mismatched explicit PP sum was accepted");
    }

    // Uniform EP8 placement.
    const auto uniform = make_uniform_expert_placement(256, 2048, 8);
    validate_expert_placement(uniform);
    for (std::uint32_t r = 0; r < 8; ++r) {
        const auto part = expert_partition_for_rank(uniform, r);
        require(part.ids.size() == 32 && part.ids.front() == r * 32 &&
                    part.ids.back() == (r + 1) * 32 - 1 && part.intermediate == IndexRange{0, 2048},
                "uniform EP8 expert partition mismatch");
    }

    // Asymmetric hot-expert replicated placement (EPLB readiness): expert 0 replicated on ranks 0
    // and 1, expert 1 on rank 0, expert 2 on rank 1, expert 3 on rank 1.
    ExpertPlacementTable asymmetric{4, 1024, 2, {}};
    asymmetric.entries = {{0, {0, 1024}, {0, 1}},
                          {1, {0, 1024}, {0}},
                          {2, {0, 1024}, {1}},
                          {3, {0, 1024}, {1}}};
    validate_expert_placement(asymmetric);
    const auto p0 = expert_partition_for_rank(asymmetric, 0);
    const auto p1 = expert_partition_for_rank(asymmetric, 1);
    require(p0.ids == std::vector<std::uint32_t>({0, 1}) &&
                p1.ids == std::vector<std::uint32_t>({0, 2, 3}),
            "asymmetric replicated expert placement mismatch");

    // Duplicate rank in one expert entry must be rejected.
    asymmetric.entries[0].ep_ranks = {0, 0};
    rejects<std::invalid_argument>([&] { validate_expert_placement(asymmetric); },
                                   "duplicate EP rank in expert placement was accepted");
}

void test_strict_three_state_weight_selection() {
    Fixture fixture;
    fixture.write();
    artifact::Reader reader(fixture.entry);
    const auto& dir = reader.directory();

    std::vector<artifact::ParameterReference> refs;
    std::vector<BoundWeight> desc;
    // Parameter 0: "matrix" (q5, shape [2, 130]) -> Sliced via ParameterAssembly
    // Parameter 1: "row"    (q5, shape [130])    -> Omitted (with calibration that MUST be skipped!)
    // Parameter 2: "values" (fp32, shape [2])    -> Whole
    const auto& b_matrix = dir.bindings.at("matrix");
    const auto& b_row    = dir.bindings.at("row");
    const auto& b_values = dir.bindings.at("values");

    refs.push_back(artifact::ParameterReference{"matrix", artifact::Shape{2, 130}, b_matrix});
    refs.push_back(artifact::ParameterReference{"row", artifact::Shape{1, 130}, b_row});
    refs.push_back(artifact::ParameterReference{"values", artifact::Shape{2}, b_values});

    desc.resize(3);
    desc[0].name = "matrix";
    desc[1].name = "row";
    // Attach multi-element activation calibration to omitted parameter 1 ("row") to prove
    // omitted weights skip calibration materialization as well!
    WeightUse omitted_use;
    omitted_use.calibration_source = std::make_shared<artifact::Binding>(b_values);
    omitted_use.calibration        = std::make_shared<ActivationCalibrationData>(
        ActivationCalibrationData{ops::ActivationScaleOperation::Divide, {2.0f, 3.0f}});
    desc[1].uses.push_back(std::move(omitted_use));
    desc[2].name = "values";

    ParameterAssembly sliced_matrix;
    sliced_matrix.shape = {1, 130};
    sliced_matrix.slices.push_back({{0}, 0, 0, 1, 130, 0, 0});
    sliced_matrix.bindings.push_back({{0}, {1, 130}, 0, 130});

    // Valid complete three-state plan: {0: Sliced, 1: Omitted, 2: Whole}.
    WeightSelectionPlan plan;
    plan.assemblies.push_back(sliced_matrix);
    plan.omitted.push_back({1});
    plan.whole.push_back({2});

    const auto selected = select_weights(reader, refs, desc, plan, Device::cpu());
    require(selected.ownership.size() == 3 &&
                selected.ownership[0] == WeightOwnership::Sliced &&
                selected.ownership[1] == WeightOwnership::Omitted &&
                selected.ownership[2] == WeightOwnership::Whole,
            "three-state ownership classification mismatch");
    // Only 2 requests: sliced matrix + whole values; omitted parameter 1 and its calibration must
    // produce ZERO requests!
    require(selected.requests.size() == 2 && selected.calibrations.empty() &&
                selected.bindings[1].parts.empty(),
            "omitted parameter produced storage or calibration requests");

    // Verify bind_selected_weights clears omitted weight views.
    std::vector<artifact::StorageId> storage_ids{{0}, {1}};
    std::vector<WeightParent> parents(2);
    desc[1].view = {{1, 130}, {{&parents[0], 0, 130}}};
    const auto bound = bind_selected_weights(desc, selected, storage_ids, parents);
    require(bound[1].view.parts.empty() && !bound[0].view.parts.empty() &&
                !bound[2].view.parts.empty(),
            "bind_selected_weights did not clear omitted weight view");

    // Unclassified parameter (omitting WeightId 1 from plan) MUST throw std::logic_error.
    {
        WeightSelectionPlan incomplete = plan;
        incomplete.omitted.clear();
        rejects<std::logic_error>(
            [&] { (void)select_weights(reader, refs, desc, incomplete, Device::cpu()); },
            "unclassified parameter was silently accepted");
    }

    // Duplicate classification across categories (WeightId 2 in both whole and omitted) MUST throw.
    {
        WeightSelectionPlan duplicate = plan;
        duplicate.omitted.push_back({2});
        rejects<std::logic_error>(
            [&] { (void)select_weights(reader, refs, desc, duplicate, Device::cpu()); },
            "parameter classified as both Whole and Omitted was accepted");
    }

    // Out-of-range WeightId MUST throw.
    {
        WeightSelectionPlan oob = plan;
        oob.omitted.push_back({99});
        rejects<std::logic_error>(
            [&] { (void)select_weights(reader, refs, desc, oob, Device::cpu()); },
            "out-of-range WeightId was accepted");
    }

    // make_default_whole_plan classifies remaining parameters as whole while preserving omitted.
    {
        const auto built = make_default_whole_plan(3, {sliced_matrix}, {}, {{1}});
        require(built.whole.size() == 1 && built.whole[0].index == 2 && built.omitted.size() == 1 &&
                    built.omitted[0].index == 1,
                "make_default_whole_plan classification mismatch");
        const auto sel2 = select_weights(reader, refs, desc, built, Device::cpu());
        require(sel2.ownership == selected.ownership && sel2.requests.size() == 2,
                "make_default_whole_plan produced inconsistent selection");
    }
}

} // namespace

int main() {
    try {
        test_vocabulary_128_alignment();
        test_pipeline_layers_and_expert_placement();
        test_strict_three_state_weight_selection();
        std::cout << "PASS parallel weights three-state, 128-aligned vocab, PP, and EP placement\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
