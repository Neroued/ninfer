#include <doctest.h>

#include "common/parallel_weights.h"
#include "common/step_meta.h"
#include "ninfer/core/memory_planner.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace {
using namespace ninfer;
using models::common::describe_eplb_bank;

struct BankFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("ninfer-bank-" + std::to_string(::getpid()) + ".ninfer");

    explicit BankFile(std::size_t experts = 4) {
        std::string json   = R"({
            "files":[{"path":null,"payload_bytes":4096}],
            "objects":[{"id":"bank","kind":"tensor","shape":[4,8,16],"format":"bf16",
                        "layout":"contiguous_le_v1","offset":0,"bytes":1024}],
            "components":{"text":{"config":{},"resources":{}}},
            "bindings":{"gate":{"object":"bank"}},"uses":[],"metadata":{}})";
        const auto payload = std::max<std::size_t>(4096, experts * 256);
        json.replace(json.find("4096"), 4, std::to_string(payload));
        json.replace(json.find("[4,8,16]") + 1, 1, std::to_string(experts));
        json.replace(json.find("1024"), 4, std::to_string(experts * 256));
        std::vector<std::byte> data(artifact::kPayloadAlignment + payload);
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), data.begin());
        const std::uint64_t size = json.size();
        std::memcpy(data.data() + 8, &size, sizeof(size));
        data[16] = std::byte{1};
        std::memcpy(data.data() + 32, json.data(), json.size());
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(data.data()),
                   static_cast<std::streamsize>(data.size()));
    }

    ~BankFile() { std::filesystem::remove(path); }
};

struct PanelPreparer final : artifact::WeightStoragePreparer {
    artifact::WeightPrepPlan
    plan_device_weight(const artifact::WeightPrepRequest& req) const override {
        const auto& g = req.geometry;
        if (req.usage != WeightUsage::ExpertBank) {
            throw std::invalid_argument("expected expert bank");
        }
        PreparedWeightMeta panel{};
        panel.storage_tag  = 23;
        panel.code_stride  = 512;
        panel.scale_stride = 64;
        panel.code_bytes   = panel.code_stride * g.shape[0];
        panel.scale_bytes  = panel.scale_stride * g.shape[0];
        panel.scale_offset = panel.code_bytes;
        panel.total_bytes  = panel.code_bytes + panel.scale_bytes;
        return {panel.total_bytes, 256, 0, panel};
    }

    void prepare_device_weight(const WeightParent&, const artifact::WeightPrepRequest&, MemorySpan,
                               MemorySpan, const ExecutionView&) const override {}
};

struct Matrix {
    std::vector<std::byte> bytes;
    std::vector<float> scales;
    WeightParent parent{};
    WeightBankView view{};

    Matrix(QType format, QuantLayout layout, std::uint64_t rows, std::uint64_t cols,
           PreparedWeightMeta panel = {}) {
        const auto g = weight_geometry(format, layout, std::array<std::uint64_t, 3>{4, rows, cols});
        bytes.resize(std::max(g.bytes, panel.total_bytes));
        scales.resize(g.matrix_scale_count, 1.0F);
        parent = {g, MemoryKind::Device, 0, bytes.data(), scales, panel};
        view   = bind_weight_bank(parent, describe_weight_bank(g, {0, 4, rows, rows}));
    }

    MemorySpan span() { return {bytes.data(), bytes.size(), MemoryKind::Device, 0}; }
};

TEST_CASE("Zone 1 charges reserved expert slots once and preserves primary-only reads") {
    BankFile file;
    artifact::Reader reader(file.path);
    model::RankWeightPlan weights;
    auto& m       = weights.assignments.emplace_back();
    m.name        = "gate";
    m.ownership   = model::WeightOwnership::Expert;
    m.local_shape = {2, 8, 16};
    m.expert_ids  = {0, 2};
    m.usage       = WeightUsage::ExpertBank;
    auto requests =
        artifact::build_rank_tensor_requests(reader, weights, MemoryKind::Device, 0,
                                             artifact::HostAccess::CpuOnly, nullptr, nullptr, 2)
            .requests;
    REQUIRE(requests.size() == 1);
    REQUIRE(requests[0].extra_leading_slices == 2);
    requests.push_back(requests.front());
    PanelPreparer panel;
    for (bool prepare : {false, true}) {
        CAPTURE(prepare);
        auto plan =
            artifact::plan_materialization(reader, requests, {}, prepare ? &panel : nullptr);
        REQUIRE(plan.device_objects.size() == 1);
        const auto per_slot = prepare ? 576U : 256U;
        CHECK(plan.device_capacity_bytes == 4 * per_slot);
        std::size_t reads = 0;
        for (const auto& c : plan.tensors.front().copies) reads += c.bytes * c.count;
        CHECK(reads == 512);
        StartupMemoryPlanner planner({1ULL << 30, 1ULL << 30, 1ULL << 32, 1ULL << 32, false}, {});
        planner.record_device_alloc(MemoryAllocCategory::Zone1Weights, plan.device_capacity_bytes);
        CHECK(planner.report().zone1_weights_device == 4 * per_slot);
        if (prepare) {
            const auto meta = plan.device_objects[0].prep.meta;
            Matrix gate(QType::BF16, QuantLayout::Contiguous, 8, 16, meta);
            Matrix down(QType::BF16, QuantLayout::Contiguous, 16, 4, meta);
            const auto bound = describe_eplb_bank(device_expert_bank(gate.view, down.view), 16, 4,
                                                  2, gate.span(), {}, down.span());
            CHECK(bound.signature.prepared_storage_tag == 23);
            CHECK(bound.slot_payload.slot_bytes == 2 * per_slot);
            CHECK(bound.slot_payload.planes[1].slot_ptr(3) == gate.bytes.data() + 2048 + 3 * 64);
        }
    }
    requests[1].extra_leading_slices = 0;
    auto mixed                       = artifact::plan_materialization(reader, requests);
    CHECK(mixed.requests[0] != mixed.requests[1]);
    CHECK(mixed.device_capacity_bytes == 1536);
    requests[0].tensor.geometry.layout = QuantLayout::Csf32;
    CHECK_THROWS_AS((void)artifact::plan_materialization(reader, requests), std::invalid_argument);
}

TEST_CASE("An EP rank without primaries allocates writable expert slots with zero payload reads") {
    BankFile file(128);
    artifact::Reader reader(file.path);
    model::ParallelConfig config;
    config.dp_size = config.ep_size = 144;
    model::WeightParamSpec param;
    param.name                   = "gate";
    param.global_shape           = {128, 8, 16};
    param.rule.kind              = model::ShardingKind::ExpertSharded;
    param.rule.num_experts       = 128;
    param.rule.allow_uneven_tail = true;
    param.usage                  = WeightUsage::ExpertBank;
    auto weights =
        model::plan_rank_weights(std::span(&param, 1), model::build_topology(config), 143);
    auto plan = artifact::build_rank_tensor_requests(reader, weights, MemoryKind::Device, 0);
    CHECK(plan.requests.empty());
    models::common::reserve_empty_expert_banks(reader, weights, plan, 2, 0);
    REQUIRE(plan.requests.size() == 1);
    CHECK(weights.assignments[0].ownership == model::WeightOwnership::Expert);
    CHECK(weights.assignments[0].expert_ids.empty());
    CHECK(weights.assignments[0].local_shape[0] == 0);
    const auto layout = artifact::plan_materialization(reader, plan.requests);
    REQUIRE(layout.device_objects.size() == 1);
    CHECK(layout.device_capacity_bytes == 512);
    CHECK(layout.tensors[0].copies.empty());
}

TEST_CASE("Peer sampling metadata packs full and sharded masks by active column") {
    using namespace models::common;
    using Row = ops::SamplingRowDesc;
    // Two physical peers per replica, with room for three columns per row.
    const auto layout = StepMetaLayout::build(2, 3, 193, 128, 128, 4);
    REQUIRE(layout.max_eff_batch == 8);
    CHECK(layout.sampling_descs_off % alignof(Row) == 0);
    CHECK(layout.decision_begin_off <= layout.sampling_descs_off);
    CHECK(layout.all_positions_off >= layout.sampling_descs_off + 8 * sizeof(Row));
    CHECK(layout.all_nonces_off >= layout.all_positions_off + 8 * sizeof(std::int32_t));
    CHECK(layout.all_live_rows_off >= layout.all_nonces_off + 8 * sizeof(std::uint64_t));
    CHECK(layout.all_valid_cols_off >= layout.all_live_rows_off + 8 * sizeof(std::int32_t));
    CHECK(layout.grammar_masks_off >= layout.all_valid_cols_off + 8 * sizeof(std::int32_t));
    REQUIRE(layout.total_bytes >= layout.grammar_masks_off + 24 * 4 * sizeof(std::uint32_t));

    std::vector<std::uint32_t> staging(layout.total_bytes / sizeof(std::uint32_t), 0xFFFFFFFFU);
    auto* base = reinterpret_cast<const std::byte*>(staging.data());
    MemorySpan storage{reinterpret_cast<std::byte*>(staging.data()), layout.total_bytes,
                       MemoryKind::Cpu, -1};
    const auto batch = layout.sampling_view(storage, 1, 2, {});
    CHECK(batch.rows_local_dev == batch.rows_all_dev + 2);
    CHECK(batch.positions_all.ne[0] == 4);
    CHECK(batch.positions_local.data == static_cast<std::int32_t*>(batch.positions_all.data) + 2);
    CHECK(batch.nonces_local.data == static_cast<std::uint64_t*>(batch.nonces_all.data) + 2);
    CHECK(batch.live_rows_local.data == static_cast<std::int32_t*>(batch.live_rows_all.data) + 2);
    CHECK(batch.valid_columns_all.ne[0] == 4);
    CHECK(batch.masks.total_cols == 24);
    const auto local = StepMetaLayout::build(2, 3, 193, 128, 128).sampling_view(storage, 2, 2, {});
    CHECK(local.rows_local_dev == local.rows_all_dev);
    CHECK(local.positions_all.ne[0] == 2);
    auto* words = staging.data() + layout.grammar_masks_off / sizeof(std::uint32_t);
    const std::array full{0U, 1U, 2U, 3U, 4U, 5U, 1U, 7U, 8U, 9U, 10U, 11U, 12U, 0U};
    const std::array sliced{15U, 16U, 1U, 0U};
    Row first{}, second{};
    std::int32_t cols = 0;
    pack_compact_grammar_mask_row(layout, first, full, 2, words, cols);
    CHECK(first.mask_slot == 0);
    CHECK((first.flags & Row::kFlagHasMask) != 0);
    pack_compact_grammar_mask_row(layout, second, sliced, 1, words, cols, 4);
    CHECK(second.mask_slot == 2);
    REQUIRE(cols == 3);
    const auto table = layout.mask_table(base, cols, 7);
    CHECK(table.device_id == 7);
    CHECK(table.total_cols == 3);
    CHECK(table.vocab_origin == 128);
    REQUIRE(table.stride_words == 4);
    REQUIRE(table.words == words);
    CHECK(std::ranges::equal(std::span(table.words, 12),
                             std::array{4U, 5U, 1U, 0U, 11U, 12U, 0U, 0U, 15U, 16U, 1U, 0U}));
    second.flags |= Row::kFlagWantLogprobs;
    pack_compact_grammar_mask_row(layout, second, {}, 1, words, cols);
    CHECK(second.mask_slot == -1);
    CHECK(second.flags == Row::kFlagWantLogprobs);
    CHECK(cols == 3);
    for (int i = 0; i < 7; ++i) {
        pack_compact_grammar_mask_row(layout, second, full, 2, words, cols);
        pack_compact_grammar_mask_row(layout, second, sliced, 1, words, cols, 4);
    }
    CHECK(cols == 24);
    CHECK(second.mask_slot == 23);
    CHECK_THROWS_AS(pack_compact_grammar_mask_row(layout, second, sliced, 1, words, cols, 4),
                    std::length_error);
    CHECK(layout.mask_table(base, 0, 7).empty());
}

TEST_CASE("Sharded prompt bitmap packing supports arbitrary non-32-aligned VTP shard offsets") {
    using namespace ninfer::models::common;
    // Covers GLM-5.3-Flash VTP16 geometry (154880 / 16 = 9680, odd ranks begin % 32 == 16)
    // as well as arbitrary unaligned offsets and non-multiple-of-32 shard lengths.
    for (const auto& [vocab, begin, rows] : std::array{
             std::tuple{154880, 9680, 9680},
             std::tuple{154880, 9680 * 15, 9680},
             std::tuple{256, 48, 48},
             std::tuple{256, 33, 61},
             std::tuple{256, 63, 17},
         }) {
        const auto full_words = static_cast<std::size_t>((vocab + 31) / 32);
        std::vector<std::uint32_t> full(full_words, 0U);
        auto set_bit = [&](int tok) { full[tok / 32] |= (1U << (tok & 31)); };
        const std::array probes{
            std::max(0, begin - 1),
            begin,
            begin + 1,
            begin + 15,
            begin + 16,
            begin + 31,
            begin + 32,
            begin + rows - 2,
            begin + rows - 1,
            std::min(vocab - 1, begin + rows),
        };
        for (int tok : probes) {
            if (tok >= 0 && tok < vocab) set_bit(tok);
        }

        const auto layout      = StepMetaLayout::build(1, 1, vocab, begin, rows, 1);
        const auto shard_words = static_cast<std::size_t>((rows + 31) / 32);
        std::vector<std::uint32_t> out_full(shard_words, 0xDEADBEEFU);
        CHECK(pack_sharded_prompt_bitmap_words(full, 0U, begin, rows, out_full));

        const std::size_t wire_begin = static_cast<std::size_t>(layout.shard_word_begin);
        const std::size_t wire_count = static_cast<std::size_t>(layout.wire_mask_words());
        std::vector<std::uint32_t> sliced(full.begin() + wire_begin,
                                          full.begin() + wire_begin + wire_count);
        std::vector<std::uint32_t> out_sliced(shard_words, 0xCAFEBABEU);
        CHECK(pack_sharded_prompt_bitmap_words(
            sliced, static_cast<std::uint32_t>(wire_begin), begin, rows, out_sliced));
        CHECK(out_full == out_sliced);

        for (int local = 0; local < rows; ++local) {
            const int global    = begin + local;
            const bool expected = ((full[global / 32] >> (global & 31)) & 1U) != 0U;
            const bool actual   = ((out_full[local / 32] >> (local & 31)) & 1U) != 0U;
            REQUIRE(actual == expected);
        }
        if (const unsigned rem = static_cast<unsigned>(rows & 31); rem != 0U) {
            CHECK((out_full.back() >> rem) == 0U);
        }
    }

    std::vector<std::uint32_t> empty_out(2, 0xFFFFFFFFU);
    CHECK_FALSE(pack_sharded_prompt_bitmap_words({}, 0U, 9680, 64, empty_out));
    CHECK(empty_out == std::vector<std::uint32_t>{0U, 0U});
}

TEST_CASE("EPLB complete matrix payloads include every fixed-stride plane") {
    constexpr std::size_t h = 512, i = 256, n = h * i;

    struct Case {
        QType format;
        QuantLayout layout;
        std::size_t matrix_planes, bytes;
        bool split   = false;
        bool scalars = false;
    };

    const Case cases[] = {
        {QType::BF16, QuantLayout::Contiguous, 1, 6 * n},
        {QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, 3, 3 * n * 9 / 16 + 8, false, true},
        {QType::NVFP4_MUL, QuantLayout::BatchedBlockScaleK16M128x4, 3, 3 * n * 9 / 16 + 8, false,
         true},
        {QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128, 2,
         3 * n + 3 * n / 8192},
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128, 2,
         3 * n + 3 * n / 4096},
        {QType::FP8_E4M3FN_BLOCK64X64_BF16, QuantLayout::BlockScaleM64K64, 2, 3 * n + 3 * n / 2048},
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 2, 3 * n + 2 * (2 * i + h)},
        {QType::MXFP8, QuantLayout::RowGroupScale, 2, 3 * n * 33 / 32},
        {QType::FP4_E2M1_G256_FP32, QuantLayout::RowGroupScale, 2, 3 * n / 2 + 3 * n / 64},
        {QType::INT4_ROW_FP32, QuantLayout::RowScale, 2, 3 * n / 2 + 4 * (2 * i + h)},
        {QType::Q4_G64_FP16, QuantLayout::RowSplit, 2, 3 * n / 2 + 3 * n / 32},
        {QType::Q5_G64_FP16, QuantLayout::RowSplit, 3, 3 * n / 2 + 3 * n / 8 + 3 * n / 32},
        {QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor, 3, 3 * (n / 4 + 2 * (h + i)), true},
        {QType::EXL3_MUL1_B3, QuantLayout::Exl3TileKMajor, 3, 3 * (3 * n / 8 + 2 * (h + i)), true},
        {QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor, 3, 3 * (n / 2 + 2 * (h + i)), true},
    };
    for (const auto& c : cases) {
        CAPTURE(c.format);
        Matrix gate(c.format, c.layout, c.split ? i : 2 * i, h);
        Matrix up(c.format, c.layout, i, h);
        Matrix down(c.format, c.layout, h, i);
        auto bank           = c.split ? device_expert_bank(gate.view, up.view, down.view)
                                      : device_expert_bank(gate.view, down.view);
        bank.count          = 8;
        const auto describe = [&] {
            return describe_eplb_bank(bank, h, i, 2, gate.span(), up.span(), down.span());
        };
        const auto r = describe();
        const eplb::MoeLayerSignature expected{c.format, c.layout, c.format,  c.layout, 0, h, i, 8,
                                               2,        c.split,  c.scalars, c.bytes};
        CHECK(r.signature == expected);
        CHECK(r.slot_payload.slot_count == 4);
        CHECK(r.slot_payload.plane_count == c.matrix_planes * (c.split ? 3 : 2));
        CHECK(r.slot_payload.slot_bytes == c.bytes);
        if (c.scalars) {
            CHECK(r.slot_payload.planes[2].exact_bytes == sizeof(float));
            CHECK(r.slot_payload.planes[2].slot_ptr(3) ==
                  gate.bytes.data() + gate.bytes.size() - 4);
        }
        std::uint64_t offsets[8]{};
        bank.down.offsets = offsets;
        CHECK_THROWS_AS((void)describe(), std::invalid_argument);
        bank.down.offsets                      = nullptr;
        (c.split ? bank.up : bank.down).layout = QuantLayout::Csf32;
        CHECK_THROWS_AS((void)describe(), std::invalid_argument);
    }
}

TEST_CASE("PreparedWeightMeta slice topologies: Raw, RowBlocked, ColPitched, WholeMatrixOnly, and row_slice_alignment") {
    constexpr std::uint64_t rows = 256, cols = 128;
    const auto g = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                   std::array<std::uint64_t, 2>{rows, cols});
    std::vector<std::byte> buf(static_cast<std::size_t>(g.bytes + 4096U));

    // 1. WholeMatrixOnly allows full bind, rejects partial row slice.
    {
        PreparedWeightMeta pm{};
        pm.storage_tag  = 7U;
        pm.slice_kind   = PreparedSliceKind::WholeMatrixOnly;
        pm.padded_rows  = static_cast<std::uint32_t>(rows);
        pm.padded_cols  = static_cast<std::uint32_t>(cols);
        pm.total_bytes  = g.bytes;
        pm.code_bytes   = g.bytes;
        WeightParent parent{g, MemoryKind::Device, 0, buf.data(), {}, pm};
        const auto whole = native_weight({{rows, cols}, {{&parent, 0U, rows * cols}}});
        CHECK(whole.prepared.storage_tag == 7U);
        CHECK(whole.prepared.leading_rows == rows);
        CHECK_THROWS_AS((void)native_weight({{128U, cols}, {{&parent, 0U, 128U * cols}}}),
                        std::invalid_argument);
    }

    // 2. ColPitched advances qdata/scales by block stride while preserving parent leading_rows.
    {
        PreparedWeightMeta pm{};
        pm.storage_tag       = 9U;
        pm.slice_kind        = PreparedSliceKind::ColPitched;
        pm.slice_rows        = 32U;
        pm.padded_rows       = static_cast<std::uint32_t>(rows);
        pm.padded_cols       = static_cast<std::uint32_t>(cols);
        pm.leading_rows      = static_cast<std::uint32_t>(rows);
        pm.total_bytes       = g.bytes + 1024U;
        pm.code_bytes        = g.bytes;
        pm.scale_offset      = g.bytes;
        pm.scale_bytes       = 1024U;
        pm.block_code_bytes  = 64U;
        pm.block_scale_bytes = 128U;
        WeightParent parent{g, MemoryKind::Device, 0, buf.data(), {}, pm};
        const auto slice =
            native_weight({{64U, cols}, {{&parent, 64U * cols, 128U * cols}}});
        CHECK(slice.qdata == buf.data() + 2U * 64U);
        CHECK(slice.scales == buf.data() + g.bytes + 2U * 128U);
        CHECK(slice.prepared.padded_rows == 64U);
        CHECK(slice.prepared.leading_rows == rows);
        CHECK(slice.prepared.code_bytes == g.bytes - 2U * 64U);
        CHECK_THROWS_AS((void)native_weight({{32U, cols}, {{&parent, 16U * cols, 48U * cols}}}),
                        std::invalid_argument);
    }

    // 3. row_slice_alignment flows from WeightParamSpec -> RankWeightAssignment -> TensorRequest.
    BankFile file;
    artifact::Reader reader(file.path);
    model::ParallelConfig pc;
    const auto topo = model::build_topology(pc);
    model::WeightParamSpec spec{};
    spec.param_id            = 0U;
    spec.name                = "gate";
    spec.global_shape        = {4U, 8U, 16U};
    spec.rule.kind           = model::ShardingKind::Replicated;
    spec.usage               = WeightUsage::LinearMatrix;
    spec.row_slice_alignment = 4U;
    const auto rplan = model::plan_rank_weights(std::span(&spec, 1), topo, 0);
    REQUIRE(rplan.assignments.size() == 1U);
    CHECK(rplan.assignments[0].row_slice_alignment == 4U);
    const auto treqs = artifact::build_rank_tensor_requests(reader, rplan, MemoryKind::Device, 0);
    REQUIRE(treqs.requests.size() == 1U);
    CHECK(treqs.requests[0].row_slice_alignment == 4U);
}
} // namespace
