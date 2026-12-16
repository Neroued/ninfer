#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "core/buffer.h"
#include "core/q8_row.h"
#include "models/qwen4/load.h"
#include "models/qwen4/ple/disk/row_reader.h"
#include "models/qwen4/ple/disk/table.h"
#include "models/qwen4/ple/host/table.h"
#include "models/qwen4/ple/prepare.h"
#include "models/qwen4/startup.h"
#include "models/registry.h"
#include "ninfer/ops/ple.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4;
using test::artifact_fixture::require;

template <class F>
void rejects_any(F&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

std::vector<std::uint16_t> read_disk_rows(const q4::ple::disk::Table& table,
                                          std::span<const std::uint32_t> row_ids) {
    const auto geom  = table.geometry();
    const auto width = geom.row.elements;
    const auto count = static_cast<std::uint32_t>(row_ids.size());
    const auto expected_mem =
        q4::ple::disk::RowReader::memory_bytes(geom, 1, count, 4, 4096);
    q4::ple::disk::RowReader reader(table, 1, count, 4, 4096);
    require(reader.memory_bytes() == expected_mem,
            "RowReader::memory_bytes() differs from static estimate");
    std::vector<std::uint16_t> out(std::size_t(count) * width, 0);
    reader.begin(0, out, true);
    for (std::uint32_t i = 0; i < count; ++i) reader.request(0, i, row_ids[i]);
    while (reader.pending(0)) {
        reader.pump();
        if (reader.pending(0) && !reader.runnable()) reader.wait();
    }
    if (auto err = reader.error(0)) std::rethrow_exception(err);
    reader.release(0);
    return out;
}

void verify_override_host_disk(const std::filesystem::path& base_path,
                               const std::filesystem::path& override_path, QType expected_format,
                               QuantLayout expected_layout) {
    artifact::Reader base_reader(base_path);
    artifact::Reader override_reader(override_path);
    const auto filename = override_path.filename().string();

    auto base_def = q4::read_definition(base_reader);
    auto over_def = q4::read_definition(base_reader, {}, &override_reader, filename);

    require(!base_def->has_external_ple() && base_def->ple_source_name() == "embedded",
            "base definition external PLE state");
    require(over_def->has_external_ple() && over_def->ple_source_name() == filename &&
                over_def->ple_artifact_id() == override_reader.artifact_id(),
            "override definition metadata");
    const auto& params = over_def->ple_parameters();
    require(params.row.format == expected_format && params.row.layout == expected_layout,
            "override PLE format/layout mismatch");

    // Verify prefill_signature distinguishes override format from embedded NF4.
    const auto sig_base =
        q4::prefill_signature(*base_def, nullptr, 128, q4::ple::Placement::Host);
    const auto sig_over_host =
        q4::prefill_signature(*over_def, nullptr, 128, q4::ple::Placement::Host);
    const auto sig_over_disk =
        q4::prefill_signature(*over_def, nullptr, 128, q4::ple::Placement::Disk);
    require(sig_base != sig_over_host && sig_over_host != sig_over_disk,
            "prefill_signature did not distinguish PLE format or placement");

    // Host and Disk tables must decode identical BF16 words across all rows.
    q4::ple::host::Table host_table(override_reader, params);
    q4::ple::disk::Table disk_table(override_reader, params);
    const auto width = params.row.elements;
    std::vector<std::uint32_t> all_rows(static_cast<std::size_t>(params.rows));
    for (std::size_t i = 0; i < all_rows.size(); ++i) all_rows[i] = static_cast<std::uint32_t>(i);
    const auto disk_words = read_disk_rows(disk_table, all_rows);
    std::vector<std::uint16_t> host_row(width);
    for (std::uint32_t r : all_rows) {
        host_table.decode_row(r, host_row);
        const auto* disk_row = disk_words.data() + std::size_t(r) * width;
        require(std::equal(host_row.begin(), host_row.end(), disk_row),
                "Host and Disk decoded PLE rows differ");
    }

    // Read a second time via RowReader cache to exercise cache-hit decoding.
    const auto cached_disk = read_disk_rows(disk_table, all_rows);
    require(cached_disk == disk_words, "Disk cache-hit rows differ");

    // Passing wrong reader to resolve_load must be rejected.
    rejects_any(
        [&] {
            (void)q4::resolve_load(base_reader, over_def, Device::cuda(0), {},
                                   q4::ple::Placement::Host, {}, &base_reader);
        },
        "resolve_load accepted base reader for external PLE definition");
}

int verify_override_gpu(const std::filesystem::path& base_path,
                        const std::filesystem::path& override_path, QType expected_format) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    DeviceContext device;
    artifact::Reader base_reader(base_path);
    artifact::Reader override_reader(override_path);

    auto over_def =
        q4::read_definition(base_reader, {}, &override_reader, override_path.filename().string());
    const auto& params = over_def->ple_parameters();

    // Materialize Device PLE via external reader and verify merged storage_stats().
    auto base_only = q4::resolve_load(base_reader, over_def, device.device(), {},
                                      q4::ple::Placement::Disk, {}, &override_reader);
    auto with_dev  = q4::resolve_load(base_reader, over_def, device.device(), {},
                                      q4::ple::Placement::Device, {}, &override_reader);
    require(with_dev.device_capacity_bytes() > base_only.device_capacity_bytes(),
            "external Device PLE did not increase planned device capacity");

    auto shard = q4::materialize_model(std::move(with_dev), device);
    const auto* dev_table = std::get_if<q4::DevicePleTable>(&shard->ple_table());
    require(dev_table && dev_table->backing.has_value() && dev_table->format == expected_format,
            "DevicePleTable missing external backing or format");
    if (expected_format != QType::NF4_G16_E4M3FN) {
        require(dev_table->decode.size() == 0 && shard->metadata_bytes() == 0,
                "non-NF4 Device PLE unexpectedly allocated NF4 LUT");
    }
    require(shard->storage_stats().device_capacity_bytes >=
                dev_table->backing->stats().device_capacity_bytes,
            "ModelShard::storage_stats did not merge external Device PLE bytes");

    // Compare GPU ngram_embedding_lookup output bit-for-bit against Host table.
    q4::ple::host::Table host_table(override_reader, params);
    const int width = static_cast<int>(params.row.elements);
    const int emb   = width * 16;
    const std::array<int, 3> h_ids{5, 11, 256};
    const std::array<int, 1> h_valid{3};
    const std::array<int, 2> h_tail{256, 7};
    const std::array<std::int64_t, 1> h_offsets{0};

    DeviceBuffer d_ids(device.device(), sizeof(h_ids));
    DeviceBuffer d_valid(device.device(), sizeof(h_valid));
    DeviceBuffer d_tail(device.device(), sizeof(h_tail));
    DeviceBuffer d_offsets(device.device(), sizeof(h_offsets));
    DeviceBuffer d_out(device.device(), std::size_t(emb) * 3 * sizeof(std::uint16_t));
    d_ids.copy_from_host(h_ids.data(), sizeof(h_ids));
    d_valid.copy_from_host(h_valid.data(), sizeof(h_valid));
    d_tail.copy_from_host(h_tail.data(), sizeof(h_tail));
    d_offsets.copy_from_host(h_offsets.data(), sizeof(h_offsets));

    Tensor ids_t(d_ids.span(), DType::I32, {3, 1});
    Tensor valid_t(d_valid.span(), DType::I32, {1});
    Tensor out_t(d_out.span(), DType::BF16, {emb, 3, 1});
    ops::NgramTokenTailView tail_view{
        {{d_tail.span(), Tensor(d_offsets.span(), DType::I64, {1})},
         {{{0, 8, 4}, DType::I32, {2, 1, 1, 1}}, 1, 8}}};
    ops::NgramHashParameters hash{};
    std::copy(params.hash.multipliers.begin(), params.hash.multipliers.end(),
              hash.multipliers.begin());
    std::copy(params.hash.vocab_sizes.begin(), params.hash.vocab_sizes.end(),
              hash.vocab_sizes.begin());
    std::copy(params.hash.offsets.begin(), params.hash.offsets.end(), hash.offsets.begin());

    ops::ngram_embedding_lookup(ids_t, valid_t, tail_view, hash, 256, dev_table->shards, out_t,
                                device.execution_view());
    device.synchronize();

    std::vector<std::uint16_t> gpu_out(std::size_t(emb) * 3);
    d_out.copy_to_host(gpu_out.data(), gpu_out.size() * sizeof(std::uint16_t));

    // Compute exact host reference using Host table + hash controls.
    std::vector<std::uint16_t> host_row(width);
    for (int t = 0; t < 3; ++t) {
        const auto cur  = std::uint64_t(h_ids[t]);
        const auto prev = std::uint64_t(t ? h_ids[t - 1] : h_tail[1]);
        const auto old =
            std::uint64_t(prev == 256 ? 256 : t >= 2 ? h_ids[t - 2] : t == 1 ? h_tail[1] : h_tail[0]);
        for (int h = 0; h < 16; ++h) {
            auto w = cur * hash.multipliers[0] ^ prev * hash.multipliers[1];
            if (h >= 8) w ^= old * hash.multipliers[2];
            auto rem = std::bit_cast<std::int64_t>(w) % std::int64_t(hash.vocab_sizes[h]);
            if (rem < 0) rem += hash.vocab_sizes[h];
            const auto row = static_cast<std::uint32_t>(rem + hash.offsets[h]);
            host_table.decode_row(row, host_row);
            const auto* got = gpu_out.data() + std::size_t(t) * emb + std::size_t(h) * width;
            require(std::equal(host_row.begin(), host_row.end(), got),
                    "Device GPU lookup output differed from Host decode");
        }
    }
    return 0;
}

int verify_real_startup(const std::filesystem::path& base_path,
                        const std::filesystem::path& q8_path,
                        const std::filesystem::path& bf16_path) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    DeviceContext device;
    artifact::Reader base_reader(base_path);
    constexpr std::size_t GiB = 1024ULL * 1024 * 1024;
    constexpr auto resident   = models::WeightPlacement::Resident;

    for (const auto& [label, over_path, expected_fmt, expected_dev_min] :
         {std::tuple{"q8", q8_path, std::string("q8_g32_fp16"), 20 * GiB},
          std::tuple{"bf16", bf16_path, std::string("bf16"), 38 * GiB}}) {
        EngineOptions opts;
        opts.artifact_path                     = base_path;
        opts.ngram_table_path                  = over_path;
        opts.max_context                       = 512;
        opts.prefill_chunk                     = 256;
        opts.use_cuda_graph                    = false;
        opts.enable_vision                     = false;
        opts.context_cache.host_capacity_bytes = 0;
        opts.context_capacity                  = ContextCapacityPolicy::explicit_capacity(512ULL << 20);

        q4::Startup startup(base_reader, base_reader, opts, device.device());
        require(startup.definition()->has_external_ple() &&
                    startup.definition()->ple_source_name() == over_path.filename().string() &&
                    artifact::format_name(startup.definition()->ple_parameters().row.format) ==
                        expected_fmt,
                "real startup definition metadata mismatch");

        // Explicit Device placement must fail fast when VRAM offer < table size, and succeed when ample.
        opts.ple_placement = PlePlacement::Device;
        require(!startup.plan(device, opts, resident, expected_dev_min - 2 * GiB, 64 * GiB)
                     .has_value(),
                "explicit PlePlacement::Device silently fell back on insufficient VRAM");
        const auto dev_plan =
            startup.plan(device, opts, resident, expected_dev_min + 16 * GiB, 64 * GiB);
        require(dev_plan && dev_plan->preparation.ple_placement == q4::ple::Placement::Device,
                "explicit PlePlacement::Device failed with ample VRAM");

        // Auto placement: chooses Host when RAM ample (5090 non-UMA), falls back to Disk when tight.
        opts.ple_placement   = PlePlacement::Auto;
        const auto host_plan = startup.plan(device, opts, resident, 8 * GiB, 64 * GiB);
        require(host_plan && host_plan->preparation.ple_placement == q4::ple::Placement::Host,
                "Auto did not choose Host with ample RAM");
        const auto disk_plan = startup.plan(device, opts, resident, 8 * GiB, 10 * GiB);
        require(disk_plan && disk_plan->preparation.ple_placement == q4::ple::Placement::Disk,
                "Auto did not fall back to Disk with tight RAM");
        std::cout << "real startup budget verified for " << label << " (" << expected_fmt << ")\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) return 1;
        const std::string_view mode = argv[1];
        if (mode == "verify-q8") {
            verify_override_host_disk(argv[2], argv[3], QType::Q8_G32_FP16,
                                      QuantLayout::RowPagedG32_4K);
            return 0;
        }
        if (mode == "verify-bf16") {
            verify_override_host_disk(argv[2], argv[3], QType::BF16, QuantLayout::Contiguous);
            return 0;
        }
        if (mode == "verify-q8-gpu") {
            return verify_override_gpu(argv[2], argv[3], QType::Q8_G32_FP16);
        }
        if (mode == "verify-bf16-gpu") {
            return verify_override_gpu(argv[2], argv[3], QType::BF16);
        }
        if (mode == "verify-real-startup" && argc == 5) {
            return verify_real_startup(argv[2], argv[3], argv[4]);
        }
        if (mode == "reject-override") {
            artifact::Reader base(argv[2]);
            artifact::Reader over(argv[3]);
            rejects_any([&] { (void)q4::read_definition(base, {}, &over, "bad.ninfer"); },
                        "invalid override artifact was accepted");
            return 0;
        }
        if (mode == "reject-q8-bad-scale") {
            artifact::Reader base(argv[2]);
            artifact::Reader over(argv[3]);
            auto def = q4::read_definition(base, {}, &over, "bad_scale.ninfer");
            rejects_any([&] { (void)q4::ple::host::Table(over, def->ple_parameters()); },
                        "Host table accepted non-finite FP16 scale");
            q4::ple::disk::Table disk(over, def->ple_parameters());
            const std::array<std::uint32_t, 1> rows{0};
            rejects_any([&] { (void)read_disk_rows(disk, rows); },
                        "Disk RowReader accepted non-finite FP16 scale");
            return 0;
        }
        if (mode == "reject-as-base") {
            artifact::Reader over(argv[2]);
            rejects_any([&] { (void)models::resolve_architecture(over.directory()); },
                        "standalone override accepted as base model");
            return 0;
        }
        return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
