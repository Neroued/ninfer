#include <doctest.h>

#include "common/testing/moe/reference.h"
#include "ninfer/artifact/encoded_slice.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/layouts.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/weight_bank.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <unistd.h>

namespace {
using namespace ninfer;
using namespace ninfer::artifact;

struct Fixture {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("ninfer-slice-" + std::to_string(::getpid()) + ".ninfer");

    Fixture(QType format, QuantLayout layout, const Shape& shape, std::uint64_t bytes) {
        std::ostringstream json;
        json << R"({"files":[{"path":null,"payload_bytes":)" << bytes
             << R"(}],"objects":[{"id":"bank","kind":"tensor","shape":[)";
        for (std::size_t i = 0; i < shape.size(); ++i) json << (i ? "," : "") << shape[i];
        json
            << R"(],"format":")" << format_name(format) << R"(","layout":")" << layout_name(layout)
            << R"(","offset":0,"bytes":)" << bytes
            << R"(}],"components":{"text":{"config":{}}},"bindings":{"w":{"object":"bank"}},"uses":[]})";
        std::array<std::byte, 32> header{};
        std::copy(kEntryMagic.begin(), kEntryMagic.end(), header.begin());
        for (unsigned i = 0; i < 8; ++i)
            header[8 + i] = static_cast<std::byte>(json.view().size() >> (8 * i));
        header[16] = std::byte{1};
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(header.data()), header.size());
        file << json.view();
        file.seekp(align_up(header.size() + json.view().size(), kPayloadAlignment, "header") +
                   bytes - 1);
        file.put(0);
        REQUIRE(file.good());
    }

    ~Fixture() { std::filesystem::remove(path); }
};

std::vector<std::uint16_t> apply_copies(const EncodedTensor& plan,
                                        const std::vector<std::uint16_t>& source) {
    std::vector<std::uint16_t> out(plan.geometry.bytes / 2);
    std::uint64_t total = 0;
    for (const auto& copy : plan.copies) {
        for (std::uint64_t i = 0; i < copy.count; ++i) {
            const auto src = copy.source + i * copy.source_stride;
            const auto dst = copy.destination + i * copy.destination_stride;
            REQUIRE(src + copy.bytes <= source.size() * 2);
            REQUIRE(dst + copy.bytes <= out.size() * 2);
            std::memcpy(out.data() + dst / 2, source.data() + src / 2, copy.bytes);
            total += copy.bytes;
        }
    }
    CHECK(total == plan.geometry.bytes);
    return out;
}

std::vector<double> decode(const Weight& w, int bits) {
    std::vector<double> result;
    ops::common::decode_exl3_matrix_f64(
        static_cast<const std::uint16_t*>(w.qdata), static_cast<const std::uint16_t*>(w.qhigh),
        static_cast<const std::uint16_t*>(w.scales), w.k, w.n, bits, w.layout, result);
    return result;
}

TEST_CASE("EXL3 expert extraction and ETP halves preserve every tile and both transforms") {
    constexpr std::uint64_t n = 256, k = 512, e = 2;
    std::mt19937 rng(17);
    for (const auto& [format, bits] :
         {std::pair{QType::EXL3_MUL1_B2, 2}, std::pair{QType::EXL3_MUL1_B3, 3},
          std::pair{QType::EXL3_MUL1_B4, 4}}) {
        for (const auto layout : {QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor}) {
            const auto code_bytes = n * k / 8 * bits;
            Fixture fixture(format, layout, {e, n, k}, e * (code_bytes + (k + n) * 2));
            Reader reader(fixture.path);
            const auto h  = reader.find("bank");
            const auto& g = reader.geometry(h);
            REQUIRE(g.high_offset == e * code_bytes);
            REQUIRE(g.scale_offset == e * (code_bytes + k * 2));
            std::vector<std::uint16_t> words(g.bytes / 2);
            for (auto& v : words) v = static_cast<std::uint16_t>(rng());
            for (auto i = g.high_offset / 2; i < words.size(); ++i)
                words[i] = static_cast<std::uint16_t>(0x3800 + (rng() % 2048));
            WeightParent parent{
                g, MemoryKind::Cpu, -1, reinterpret_cast<const std::byte*>(words.data()), {}};
            const auto bank      = bind_weight_bank(parent, describe_weight_bank(g, {0, e, n, n}));
            const auto full      = matrix_weight(bank, 1);
            const auto reference = decode(full, bits);
            const auto whole =
                slice_tensor(reader, Shape{n, k}, std::array{MatrixSlice{h, n, 0, n, k}});
            const auto expert = apply_copies(whole, words);
            CHECK(std::memcmp(expert.data(), full.qdata, code_bytes) == 0);
            CHECK(std::memcmp(expert.data() + code_bytes / 2, full.qhigh, k * 2) == 0);
            CHECK(std::memcmp(expert.data() + code_bytes / 2 + k, full.scales, n * 2) == 0);
            const auto assembled =
                slice_tensor(reader, Shape{n, k},
                             std::array{MatrixSlice{h, n, 0, n / 2, k},
                                        MatrixSlice{h, n + n / 2, 0, n / 2, k, n / 2}});
            CHECK(apply_copies(assembled, words) == expert);
            const auto all =
                slice_tensor(reader, Shape{e, n, k}, std::array{MatrixSlice{h, 0, 0, e * n, k}});
            CHECK(apply_copies(all, words) == words);
            for (bool split_n : {false, true}) {
                const auto rows = split_n ? n / 2 : n;
                const auto cols = split_n ? k : k / 2;
                for (unsigned rank : {0U, 1U}) {
                    const auto r = rank * (n - rows);
                    const auto c = rank * (k - cols);
                    const auto plan =
                        slice_tensor(reader, Shape{e, rows, cols},
                                     std::array{MatrixSlice{h, r, c, rows, cols},
                                                MatrixSlice{h, n + r, c, rows, cols, rows}});
                    const auto sliced = apply_copies(plan, words);
                    WeightParent local{plan.geometry,
                                       MemoryKind::Cpu,
                                       -1,
                                       reinterpret_cast<const std::byte*>(sliced.data()),
                                       {}};
                    const auto view = bind_weight_bank(
                        local, describe_weight_bank(local.geometry, {0, e, rows, rows}));
                    const auto w = matrix_weight(view, 1);
                    CHECK(std::memcmp(w.qhigh, static_cast<const std::uint16_t*>(full.qhigh) + c,
                                      cols * 2) == 0);
                    CHECK(std::memcmp(w.scales, static_cast<const std::uint16_t*>(full.scales) + r,
                                      rows * 2) == 0);
                    // Compare opaque tile bytes independently of the decoder.
                    bool exact_tiles = true;
                    for (std::size_t y = 0; y < rows; y += 16) {
                        for (std::size_t x = 0; x < cols; x += 16) {
                            const auto tile = [layout, bits](const Weight& matrix, std::size_t row,
                                                             std::size_t col) {
                                const auto index = layout == QuantLayout::Exl3TileNMajor
                                                       ? row / 16 * (matrix.k / 16) + col / 16
                                                       : col / 16 * (matrix.n / 16) + row / 16;
                                return static_cast<const std::byte*>(matrix.qdata) +
                                       index * 32 * bits;
                            };
                            exact_tiles &= std::memcmp(tile(w, y, x), tile(full, r + y, c + x),
                                                       32 * bits) == 0;
                        }
                    }
                    CHECK(exact_tiles);
                    const auto actual = decode(w, bits);
                    bool equal        = true;
                    for (std::size_t i = 0; i < cols; ++i)
                        equal &= std::memcmp(actual.data() + i * rows,
                                             reference.data() + (i + c) * n + r,
                                             rows * sizeof(double)) == 0;
                    CHECK(equal);
                }
            }
            CHECK_THROWS_AS((void)slice_tensor(reader, Shape{128, k},
                                               std::array{MatrixSlice{h, 16, 0, 128, k}}),
                            ArtifactError);
            CHECK_THROWS_AS((void)slice_tensor(reader, Shape{n, 128},
                                               std::array{MatrixSlice{h, 0, 16, n, 128}}),
                            ArtifactError);
            CHECK_THROWS_AS((void)slice_tensor(reader, Shape{n, k},
                                               std::array{MatrixSlice{h, 0, 0, n / 2, k},
                                                          MatrixSlice{h, n, 0, n / 2, k, n / 2}}),
                            ArtifactError);
        }
    }
}

TEST_CASE("independent gate and up banks keep both input transforms under N sharding") {
    const auto g =
        weight_geometry(QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, Shape{3, 2304, 5120});
    const auto layout = describe_weight_bank(g, {1152, 3, 1152, 2304});
    LayoutBuilder builder;
    const auto entry = plan_expert_matrix(builder, layout);
    CHECK(entry.codes.bytes == 1152 * 5120 * 3 / 8);
    CHECK(entry.high.bytes == 2 * 5120);
    CHECK(entry.scales.bytes == 2 * 1152);
    std::vector<std::byte> gate(g.bytes), up(g.bytes);
    WeightParent w1{g, MemoryKind::Device, 0, gate.data(), {}};
    WeightParent w3{g, MemoryKind::Device, 0, up.data(), {}};
    for (const auto* p : {&w1, &w3}) {
        const auto bank = bind_weight_bank(*p, layout);
        const auto dev  = device_weight_bank(bank);
        CHECK(dev.high == p->data + g.code_bytes);
        CHECK(dev.high_stride == 5120 * 2);
        CHECK(dev.scale_stride == 2304 * 2);
        CHECK(dev.code_stride == 2304 * 5120 * 3 / 8);
        CHECK(dev.codes == p->data + entry.codes.bytes);
        CHECK(dev.scales == p->data + g.code_bytes + 3 * 5120 * 2 + 1152 * 2);
        const auto last = matrix_weight(bank, 2);
        CHECK(last.qhigh == dev.high + 2 * dev.high_stride);
        CHECK(last.qdata == dev.codes + 2 * dev.code_stride);
        CHECK(last.scales == dev.scales + 2 * dev.scale_stride);
    }
    CHECK_THROWS_AS((void)describe_weight_bank(g, {16, 2, 1152, 2304}), std::invalid_argument);
}

TEST_CASE("MXFP8 dense and paged tables use a 256-byte code prefix and eight UE8M0 bytes") {
    for (bool paged : {false, true}) {
        const std::string layout = paged ? "row_paged_g32_4k_v1" : "row_interleaved_mxfp8_v1";
        TensorObject table{"table", {31, 256}, "mxfp8", layout, 0, paged ? 3u * 4096 : 31u * 264,
                           {}};
        const auto g = describe_tensor(table);
        CHECK(g.row_bytes == 264);
        CHECK(g.rows_per_page == (paged ? 15 : 0));
        CHECK(weight_scale_offset(g, 14, 7) == 3959);
        CHECK(weight_scale_offset(g, 15, 0) == (paged ? 4096 : 3960) + 256);
        CHECK(weight_scale_offset(g, 30, 7) == (paged ? 8192 : 7920) + 263);
        if (paged) {
            CHECK(weight_paged_row_offset(g, 16) == 4096 + 264);
        } else {
            std::vector<std::byte> data(g.bytes);
            WeightParent p{g, MemoryKind::Cpu, -1, data.data(), {}};
            const auto w = native_weight({{2, 256}, {{&p, 15 * 256, 17 * 256}}});
            CHECK(w.qdata == data.data() + 15 * 264);
            CHECK(w.scales == data.data() + 15 * 264 + 256);
            CHECK(w.scale_nb[1] == 264);
        }
        table.bytes--;
        CHECK_THROWS_AS((void)describe_tensor(table), ArtifactError);
        table.bytes++;
        table.shape[1] = 264;
        CHECK_THROWS_AS((void)describe_tensor(table), ArtifactError);
    }
}

TEST_CASE("FP4 G256 rejects a 1152-column ETP split") {
    Fixture fixture(QType::FP4_E2M1_G256_FP32, QuantLayout::RowGroupScale, {128, 2304},
                    128 * (1152 + 9 * 4));
    Reader reader(fixture.path);
    CHECK_THROWS_WITH_AS(
        (void)slice_tensor(reader, Shape{128, 1152},
                           std::array{MatrixSlice{reader.find("bank"), 0, 0, 128, 1152}}),
        doctest::Contains("256"), ArtifactError);
}

TEST_CASE("v3 Reader validates every object in a converted artifact") {
    Fixture fixture(QType::MXFP8, QuantLayout::RowPagedG32_4K, {16, 256}, 8192);
    const auto* converted = std::getenv("NINFER_TEST_CONVERTED_ARTIFACT");
    Reader reader(converted ? std::filesystem::path(converted) : fixture.path);
    REQUIRE_FALSE(reader.directory().objects.empty());
    for (std::size_t i = 0; i < reader.directory().objects.size(); ++i) reader.validate_object({i});
    for (std::size_t i = 0; i < reader.directory().files.size(); ++i)
        (void)reader.open_file(i, io::ReadMode::Buffered);
}
} // namespace
