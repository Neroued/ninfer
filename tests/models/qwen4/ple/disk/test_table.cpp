#include "models/qwen4/ple/disk/table.h"
#include "models/qwen4/ple/host/table.h"
#include "models/qwen4/ple/placement.h"
#include "core/buffer.h"
#include "core/io/read_queue.h"

#include <cstring>
#include <iostream>
#include <memory>

namespace {
template <class T>
void write(const T& value) {
    std::cout.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void run(const char* path) {
    using namespace ninfer;
    using namespace ninfer::artifact;
    using namespace models::qwen4::ple;
    std::vector<std::uint32_t> starts;
    auto [source, resident] = [&] {
        Reader reader(path);
        const auto& binding = reader.directory().bindings.at("text/layers/1/ple/table");
        std::uint32_t begin = 0;
        for (const auto& part : binding.parts) {
            starts.push_back(begin);
            begin += reader.geometry(part.object).shape[0];
        }
        auto params = load_lookup_parameters(
            reader, binding,
            reader.read_object(
                reader.directory().component("text").resources.at("ple_hash_controls")),
            {3, 8});
        const auto rejects_geometry = [&](const LookupParameters& invalid) {
            try {
                (void)host::Table(reader, invalid);
            } catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("invalid PLE Host table geometry accepted");
        };
        auto invalid = params;
        invalid.shards.clear();
        rejects_geometry(invalid);
        invalid              = params;
        invalid.row.elements = 96;
        rejects_geometry(invalid);

        host::Table resident(reader, params);
        const auto bytes              = resident.memory_bytes();
        constexpr std::size_t runtime = 2ULL << 20;
        const auto before             = kHostReserveBytes + bytes + runtime;
        const auto after              = before - bytes;
        if (bytes != host::Table::memory_bytes(params) ||
            bytes <= params.rows * params.row.bytes() ||
            host_execution_budget(before, runtime, bytes) != runtime ||
            host_execution_budget(after, runtime, 0) != runtime)
            throw std::runtime_error("invalid PLE Host accounting");
        try {
            (void)host_execution_budget(before - 1, runtime, bytes);
            throw std::runtime_error("PLE Host table fit an insufficient budget");
        } catch (const HostRamBudgetError&) {}
        return std::pair{disk::Table(reader, std::move(params)), std::move(resident)};
    }();
    // Reader is gone. Preserve a borrowed row/LUT across an owner move.
    const auto first = source.row(0);
    auto table       = std::move(source);
    if (first.lut != table.row(0).lut) throw std::runtime_error("move invalidated PLE LUT");
    write(table.parameters().rows);
    const auto& controls = table.parameters().hash;
    for (const auto value : controls.multipliers) write(value);
    for (const auto value : controls.vocab_sizes) write(value);
    for (const auto value : controls.offsets) write(value);
    write(static_cast<std::uint32_t>(starts.size()));
    for (auto row : starts) write(*table.row(row).lut);

    std::vector<ReadSegment> segments(table.geometry().max_row_segments);
    std::vector<io::DirectReadWindow> windows(segments.size());
    HostBuffer slab(4096 * segments.size(), 4096);
    std::vector<MemorySpan> buffers;
    for (std::size_t i = 0; i < segments.size(); ++i)
        buffers.push_back(slab.span().subspan(i * 4096, 4096));
    io::DirectReadQueue queue(table.files(), buffers, buffers.size());
    std::vector<io::ReadCompletion> completions(buffers.size());
    const auto& params = table.parameters();
    const auto width   = params.row.elements;
    if (width == 128) {
        const auto& geometry = params.shards.front().geometry;
        if (geometry.rows_per_page != 56 || weight_paged_row_offset(geometry, 55) != 3960 ||
            weight_paged_row_offset(geometry, 56) != 4096 ||
            weight_paged_row_offset(geometry, 56) - (3960 + params.row.bytes()) != 64)
            throw std::runtime_error("width-128 NF4 page tail is wrong");
    }
    std::vector<std::byte> encoded(params.row.bytes());
    std::vector<std::uint16_t> output(width), actual(width);
    std::uint32_t id;
    while (std::cin.read(reinterpret_cast<char*>(&id), sizeof(id))) {
        const auto row   = table.row(id);
        const auto count = map_file_range(row.object, row.offset, encoded.size(), segments);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& s = segments[i];
            windows[i] =
                io::direct_read_window(table.files()[s.file_index], s.file_offset, s.bytes);
            if (windows[i].bytes > buffers[i].bytes)
                throw std::runtime_error("test I/O slot too small");
            if (queue.try_enqueue({std::uint32_t(s.file_index), std::uint32_t(i), windows[i].offset,
                                   std::uint32_t(windows[i].bytes), i}) !=
                io::ReadAdmission::Accepted)
                throw std::runtime_error("row read rejected");
        }
        queue.submit();
        while (queue.outstanding()) {
            const auto n = queue.poll(completions);
            if (!n) {
                (void)queue.wait();
                continue;
            }
            for (std::size_t i = 0; i < n; ++i) {
                const auto c  = completions[i];
                const auto& w = windows[c.tag];
                const auto& s = segments[c.tag];
                if (c.error || c.bytes < w.required)
                    throw std::runtime_error("row read failed or truncated");
                std::memcpy(encoded.data() + s.destination_offset,
                            static_cast<const std::byte*>(buffers[c.buffer_index].data) + w.prefix,
                            s.bytes);
            }
        }
        decode_nf4_row(encoded, *row.lut, output);
        resident.decode_row(id, actual);
        if (actual != output) throw std::runtime_error("Host and Disk BF16 words differ");
        std::cout.write(reinterpret_cast<const char*>(actual.data()), actual.size() * 2);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    try {
        run(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
