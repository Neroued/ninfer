#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/file.h"
#include "ninfer/core/layout.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/core/weight_view.h"

#include <doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace ninfer;

TEST_CASE("Tensor view, slice, permute, and MemorySpan validation") {
    alignas(256) std::array<std::byte, 4096> storage{};
    MemorySpan span{storage.data(), storage.size(), MemoryKind::Cpu, -1};

    Tensor t(span, DType::FP32, {4, 8, 2});
    CHECK(t.numel() == 64);
    CHECK(t.bytes() == 256);
    CHECK(t.is_contiguous());
    CHECK(t.memory_span().bytes == 256);

    auto reshaped = t.reshape({8, 8});
    CHECK(reshaped.numel() == 64);
    CHECK(reshaped.is_contiguous());

    auto sliced = reshaped.slice(1, 2, 4);
    CHECK(sliced.ne[0] == 8);
    CHECK(sliced.ne[1] == 4);
    CHECK(sliced.is_contiguous());

    auto transposed = reshaped.permute({1, 0, 2, 3});
    CHECK(!transposed.is_contiguous());
    CHECK_THROWS_AS((void)transposed.view({64}), std::invalid_argument);
    CHECK_THROWS_AS((void)Tensor::metadata(DType::FP4_E2M1, {16}), std::invalid_argument);
    CHECK_THROWS_AS(validate_memory_span({storage.data(), 16, MemoryKind::Device, -1}),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate_memory_span({storage.data(), 16, MemoryKind::Cpu, 0}),
                    std::invalid_argument);
}

TEST_CASE("SizingArena and WorkspaceArena deterministic scopes and disjoint sub-arenas") {
    SizingArena sizing;
    {
        auto s1 = sizing.scope();
        auto t1 = sizing.alloc_tensor(DType::BF16, {16, 128}); // 4096 B
        CHECK(t1.bytes() == 4096);
        {
            auto s2 = sizing.scope();
            auto b2 = sizing.alloc_bytes(1000, 256); // +1000 -> peak 5096
            CHECK(b2.bytes == 1000);
        }
        auto b3 = sizing.alloc_bytes(512, 256); // reuses s2 space -> 4608
        CHECK(b3.bytes == 512);
    }
    const std::size_t peak = sizing.peak_bytes(256);
    CHECK(peak == 5120);

    alignas(256) std::vector<std::byte> backing_vec(peak * 2 + 512);
    auto base_ptr = reinterpret_cast<std::uintptr_t>(backing_vec.data());
    auto aligned_off = (256 - (base_ptr % 256)) % 256;
    MemorySpan backing{backing_vec.data() + aligned_off, peak * 2, MemoryKind::Cpu, -1};

    WorkspaceArena root(backing);
    auto bucket0 = root.sub_arena(peak, 256);
    auto bucket1 = root.sub_arena(peak, 256);
    CHECK(bucket0.backing().data + peak == bucket1.backing().data);

    {
        auto sc = bucket0.scope();
        auto t1 = bucket0.alloc_tensor(DType::BF16, {16, 128});
        CHECK(t1.data == bucket0.backing().data);
        auto b2 = bucket0.alloc_bytes(1000, 256);
        CHECK(b2.data == bucket0.backing().data + 4096);
    }
    CHECK(bucket0.used_bytes() == 0);
    CHECK(bucket0.peak_bytes() == 5096);
    CHECK_THROWS_AS((void)bucket0.alloc_bytes(peak + 1, 256), std::out_of_range);
}

TEST_CASE("FixedAuxPool lays out DevicePageTable, HostPageTable, and named row/global aux slots") {
    context::ContextSchema raw_schema;
    raw_schema.model_id = "test_hybrid";
    raw_schema.paged_tracks.push_back(context::PagedTrackSpec{
        .name = "main_kv",
        .residency = context::TrackResidency::DeviceResident,
        .block_tokens = 16,
        .explicit_record_bytes = 65536,
    });
    raw_schema.paged_tracks.push_back(context::PagedTrackSpec{
        .name = "cold_host_kv",
        .residency = context::TrackResidency::HostDirect,
        .block_tokens = 16,
        .explicit_record_bytes = 65536,
    });
    auto compiled = context::compile_schema(raw_schema);

    FixedAuxPoolSpec spec;
    spec.schema            = compiled;
    spec.max_active_seqs   = 8;
    spec.max_logical_pages = 32;
    spec.row_slots.push_back({"dflash_draft", 300, 256, false});
    spec.row_slots.push_back({"host_scratch", 128, 64, true});
    spec.global_slots.push_back({"sampling_scratch", 1024, 256, false});

    auto plan = plan_fixed_aux_pool(spec);
    CHECK(plan.device_bytes >= 8 * 32 * 4 + 8 * 512 + 1024);
    CHECK(plan.host_bytes >= 8 * 32 * 8 + 8 * 128);
    CHECK(plan.device_page_tables[0].bytes == 8 * 32 * sizeof(context::PageOffset256));
    CHECK(plan.device_page_tables[1].bytes == 0);
    CHECK(plan.host_page_tables[0].bytes == 0);
    CHECK(plan.host_page_tables[1].bytes == 8 * 32 * sizeof(std::uint64_t));

    // Align mock device/host backing buffers to 256B.
    std::vector<std::byte> dev_raw(plan.device_bytes + 256);
    std::vector<std::byte> host_raw(plan.host_bytes + 256);
    auto align256 = [](std::byte* p) {
        const auto a = reinterpret_cast<std::uintptr_t>(p);
        return p + ((256 - (a % 256)) % 256);
    };
    MemorySpan dev_span{align256(dev_raw.data()), plan.device_bytes, MemoryKind::Device, 0};
    MemorySpan host_span{align256(host_raw.data()), plan.host_bytes, MemoryKind::HostPinned, -1};

    FixedAuxPool pool(plan, dev_span, host_span);
    CHECK(pool.has_device_page_table(0));
    CHECK(!pool.has_device_page_table(1));
    CHECK(!pool.has_host_page_table(0));
    CHECK(pool.has_host_page_table(1));

    auto row3_dev = pool.device_page_table_row(0, 3);
    CHECK(row3_dev.bytes == 32 * sizeof(context::PageOffset256));
    CHECK(row3_dev.kind == MemoryKind::Device);

    auto row5_host = pool.host_page_table_row(1, 5);
    CHECK(row5_host.size() == 32);
    row5_host[7] = 0x12345678ULL;
    CHECK(pool.host_page_table(1)[5 * 32 + 7] == 0x12345678ULL);

    auto row2_aux = pool.row_aux_slice("dflash_draft", 2);
    CHECK(row2_aux.bytes == 512); // 300 aligned up to 256 -> 512
    CHECK(pool.global_aux_span("sampling_scratch").bytes == 1024);
    CHECK_THROWS_AS((void)pool.row_aux_slice("dflash_draft", 8), std::out_of_range);
}

TEST_CASE("plan_three_zone_memory enforces discrete vs unified memory budget and 2MiB alignment") {
    // Discrete 32 GiB GPU
    MemoryBudgetInputs disc;
    disc.total_usable_bytes     = std::size_t{32} << 30;
    disc.zone1_weight_bytes     = std::size_t{18} << 30;
    disc.zone2_workspace_bytes  = std::size_t{512} << 20;
    disc.zone2_fixed_aux_bytes  = std::size_t{64} << 20;
    disc.safety_margin_bytes    = std::size_t{256} << 20;
    disc.shared_physical_memory = false;

    auto b = plan_three_zone_memory(disc);
    CHECK(b.effective_usable_bytes == disc.total_usable_bytes);
    CHECK(b.zone3_device_bytes % context::kChunkBytes == 0);
    CHECK(b.zone1_weight_bytes + b.zone2_total_bytes + b.zone3_device_bytes +
              b.unallocated_tail_bytes + disc.safety_margin_bytes ==
          b.effective_usable_bytes);

    // Unified memory (Spark 128 GiB) deducts OS/CPU reservation
    MemoryBudgetInputs unified = disc;
    unified.total_usable_bytes     = std::size_t{128} << 30;
    unified.shared_physical_memory = true;
    unified.shared_os_cpu_reserve  = std::size_t{16} << 30;
    auto bu                        = plan_three_zone_memory(unified);
    CHECK(bu.effective_usable_bytes == (std::size_t{112} << 30));
    CHECK(bu.zone3_device_bytes > (std::size_t{90} << 30));

    // Overflow rejects cleanly
    MemoryBudgetInputs tiny = disc;
    tiny.total_usable_bytes = std::size_t{16} << 30;
    CHECK_THROWS_AS((void)plan_three_zone_memory(tiny), std::runtime_error);
}

TEST_CASE("WeightGeometry & WeightBankView cover NVFP4, Csf32, Ix30KMajorPack32, and FP8 odd-N") {
    // 1. NVFP4 batched expert bank
    std::array<std::uint64_t, 3> shape3{4, 256, 512};
    auto g_nvfp4 = weight_geometry(QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, shape3);
    CHECK(g_nvfp4.matrix_scale_count == 4);
    CHECK(g_nvfp4.code_bytes == (4ULL * 256 * 512) / 2);

    // 2. CSF32 NVFP4_MUL
    auto g_csf = weight_geometry(QType::NVFP4_MUL, QuantLayout::Csf32, shape3,
                                 WeightLayoutParameters{.exception_count = 64});
    CHECK(g_csf.csf.exception_count == 64);
    CHECK(g_csf.csf.blocks_per_matrix > 0);
    auto blk0 = csf32_block(g_csf, 0);
    CHECK(csf32_block_index(g_csf, blk0.row, blk0.column) == 0);

    // 3. TG-V300 Ix30KMajorPack32 (FP4_E2M1_G256_FP32)
    auto g_ix30 = weight_geometry(QType::FP4_E2M1_G256_FP32, QuantLayout::Ix30KMajorPack32, shape3);
    CHECK(g_ix30.group_size == 256);
    CHECK(g_ix30.scale_word_bytes == 4);
    CHECK(weight_scale_offset(g_ix30, 0, 0) == g_ix30.scale_offset);
    CHECK(weight_scale_offset(g_ix30, 256, 1) == g_ix30.scale_offset + ((1 * 2 + 1) * 256) * 4);

    std::vector<std::byte> ix30_buf(g_ix30.bytes);
    WeightParent ix30_parent{g_ix30, MemoryKind::Device, 0, ix30_buf.data(), {}};
    auto bank_layout = describe_weight_bank(g_ix30, {0, 4, 256, 256});
    auto bank_view   = bind_weight_bank(ix30_parent, bank_layout);
    auto dev_mat     = device_weight_bank(bank_view);
    CHECK(dev_mat.physical_count == 4);
    CHECK(dev_mat.layout == QuantLayout::Ix30KMajorPack32);
    auto w1 = matrix_weight(bank_view, 1);
    CHECK(w1.n == 256);
    CHECK(w1.k == 512);
    CHECK(w1.scale_dtype == DType::FP32);

    // 4. FP8_E4M3FN_BLOCK128X128_FP32 with non-128-multiple N (e.g. N=200 -> 2 scale rows)
    std::array<std::uint64_t, 2> odd_shape{200, 256};
    auto g_fp8_odd =
        weight_geometry(QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128, odd_shape);
    CHECK(g_fp8_odd.scale_bytes == 2 * (256 / 128) * 4);
    std::vector<std::byte> fp8_buf(g_fp8_odd.bytes);
    WeightParent fp8_parent{g_fp8_odd, MemoryKind::Cpu, -1, fp8_buf.data(), {}};
    auto w_odd = native_weight({{200, 256}, {{&fp8_parent, 0, 200ULL * 256}}});
    CHECK(w_odd.scale_ne[0] == 2);
    CHECK(w_odd.scale_ne[1] == 2);
    CHECK(w_odd.scale_dtype == DType::FP32);

    // 5. NF4 LUT & row decode
    auto lut = make_nf4_bf16_lut(1.0F);
    std::array<std::byte, 9> nf4_row{}; // K=16 -> 8 code bytes + 1 scale byte
    nf4_row[8] = std::byte{0x38};       // E4M3FN 1.0 = exp 7 (0111) mant 0 -> 0x38
    std::array<std::uint16_t, 16> decoded{};
    decode_nf4_row(nf4_row, lut, decoded);
    CHECK(decoded[0] == 0xbf80); // code 0 -> -1.0f in BF16

    // 6. page_cache_can_fit sanity
    CHECK(!io::page_cache_can_fit(std::uint64_t{1} << 55)); // 32 PiB cannot fit in RAM
}
