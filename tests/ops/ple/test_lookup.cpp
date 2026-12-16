#include "ops/suite.h"
#include "fixture.h"
#include "cuda_fixture.h"
#include "core/decode_graph.h"
#include "core/nf4.h"
#include "core/q8_row.h"
#include "ninfer/ops/ple.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <set>

namespace {
using namespace ninfer;
using namespace ninfer::test;

std::uint32_t row_id(const ops::NgramHashParameters& hash, int h, int x, int previous, int older,
                     int eos) {
    if (previous == eos) older = eos;
    auto word =
        std::uint64_t(x) * hash.multipliers[0] ^ std::uint64_t(previous) * hash.multipliers[1];
    if (h >= 8) word ^= std::uint64_t(older) * hash.multipliers[2];
    auto row = std::bit_cast<std::int64_t>(word) % std::int64_t(hash.vocab_sizes[h]);
    if (row < 0) row += hash.vocab_sizes[h];
    return std::uint32_t(row + hash.offsets[h]);
}

struct Shard {
    std::uint32_t first, rows;
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint16_t> lut;
    GuardedDeviceBuffer pages, decode;
    Tensor decode_view;
    int leading, width, row_bytes, rows_per_page;

    Shard(std::uint32_t begin, std::uint32_t count, int number, bool unaligned, int width)
        : first(begin), rows(count),
          bytes(((std::uint64_t(count) + 4096 / (width * 9 / 16) - 1) / (4096 / (width * 9 / 16))) *
                        4096 +
                    unaligned,
                0xa5),
          lut(2048 + unaligned, 0x3f80), pages(bytes.size()), decode(lut.size() * 2),
          leading(unaligned), width(width), row_bytes(width * 9 / 16),
          rows_per_page(4096 / row_bytes) {
        const auto table = make_nf4_bf16_lut(0.75F + number * 0.03125F);
        std::copy(table.words.begin(), table.words.end(), lut.begin() + leading);
        for (std::uint32_t r = 0; r < count; ++r) {
            auto* p = bytes.data() + leading + (r / rows_per_page) * 4096 +
                      (r % rows_per_page) * row_bytes;
            for (int c = 0; c < width / 2; ++c) p[c] = (r * 71 + c * 29 + number * 13) & 255;
            for (int g = 0; g < width / 16; ++g)
                p[width / 2 + g] = g ? (r * 17 + g * 13 + number) % 127 : 0;
            p[0] = 0x80; // The first word pair contains -0 and +0.
        }
        pages.copy_from_host(bytes.data(), bytes.size());
        decode.copy_from_host(lut.data(), lut.size() * 2);
        decode_view = Tensor(decode.span().subspan(leading * 2, 4096), DType::BF16, {16, 128});
    }

    ops::Nf4EmbeddingShard view() const {
        return {pages.span().subspan(leading), decode_view, first, rows};
    }

    std::uint16_t at(std::uint32_t row, int feature) const {
        const auto r      = row - first;
        const auto base   = leading + (r / rows_per_page) * 4096 + (r % rows_per_page) * row_bytes;
        const auto packed = bytes[base + feature / 2];
        const auto code   = (packed >> (4 * (feature % 2))) & 15;
        return lut[leading + bytes[base + width / 2 + feature / 16] * 16 + code];
    }

    int preserved() const {
        return verify_exact("lookup pages", from_device<std::uint8_t>(pages.data(), bytes.size()),
                            bytes) +
               verify_exact("lookup LUT", from_device<std::uint16_t>(decode.data(), lut.size()),
                            lut) +
               pages.verify_guards("lookup pages") + decode.verify_guards("lookup LUT");
    }
};

struct Fixture {
    int t, b, stride, tail_stride, slots, width, embedding, eos = 7;
    std::vector<int> ids, tail, valid, selected;
    GuardedDeviceBuffer d_ids, d_tail, d_valid, d_selected, output;
    Tensor input, counts, result;
    ops::NgramTokenTailView before;
    ops::NgramHashParameters hash;
    std::vector<std::unique_ptr<Shard>> table;

    Fixture(int tokens, int batch, bool padded, bool wide = false, int row_width = 160)
        : t(tokens), b(batch), stride(t + (padded ? 3 : 0)), tail_stride(padded ? 5 : 2),
          slots(b + 2), width(row_width), embedding(width * 16), ids(stride * b),
          tail(tail_stride * slots), valid(b), selected(b), d_ids(ids.size() * 4),
          d_tail(tail.size() * 4), d_valid(b * 4), d_selected(b * 8),
          output(std::size_t(embedding) * t * b * 2), input(d_ids.span(), DType::I32, {t, b}),
          counts(d_valid.span(), DType::I32, {b}),
          result(output.span(), DType::BF16, {embedding, t, b}),
          before{{{d_tail.span(), Tensor(d_selected.span(), DType::I64, {b})},
                  {{{0, 8, 4}, DType::I32, {2, 1, 1, 1}}, 1, 8}}} {
        input.nb[1]      = stride * 4;
        hash.multipliers = {0xd6e8feb86659fd93ULL, 0xa5a3564e27f8862bULL, 0x9e3779b97f4a7c15ULL};
        if (wide) {
            hash.multipliers = {UINT64_MAX, 1ULL << 63, 3};
            constexpr std::uint32_t moduli[]{1,     2,     UINT32_MAX, 1U << 31,
                                             65535, 65536, 65537,      1234567};
            for (int h = 0; h < 16; ++h) {
                hash.vocab_sizes[h] = moduli[h % 8];
                hash.offsets[h]     = h % 8 == 2 ? 1 : 0;
            }
            std::set<std::uint32_t> needed;
            for (int phase = 0; phase < 2; ++phase) {
                reset(phase, true);
                for (int col = 0; col < t; ++col)
                    for (int h = 0; h < 16; ++h) needed.insert(hash_for(h, col, 0));
            }
            int number = 0;
            for (auto row : needed)
                table.push_back(std::make_unique<Shard>(row, 1, number++, padded, width));
        } else {
            for (int h = 0; h < 16; ++h) {
                hash.vocab_sizes[h] = 701 - h * 2;
                hash.offsets[h]     = h * 744;
            }
            for (int i = 0; i < 128; ++i)
                table.push_back(std::make_unique<Shard>(i * 93, 93, i, padded, width));
        }
        reset(0, wide);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void reset(int phase, bool wide = false) {
        std::fill(ids.begin(), ids.end(), -777);
        std::fill(tail.begin(), tail.end(), -999);
        for (int s = 0; s < slots; ++s) {
            tail[s * tail_stride]     = (s * 13 + phase) % 251;
            tail[s * tail_stride + 1] = s % 2 ? eos : 19;
        }
        for (int row = 0; row < b; ++row) {
            valid[row]    = row == 0 && b > 1 && phase == 0 ? 0 : std::max(1, t - row % t);
            selected[row] = valid[row] ? (b - row + phase) % slots : -1;
            for (int col = 0; col < valid[row]; ++col)
                ids[row * stride + col] =
                    col % 4 == 1 ? eos : (col * 97 + row * 17 + phase * 33) % 251;
        }
        if (wide) {
            valid[0]    = t;
            selected[0] = 0;
            tail[0]     = phase ? INT32_MAX : 0;
            tail[1]     = phase ? 1 : 0;
            const int values[2][3]{{1, 0, INT32_MAX}, {INT32_MAX, 7, 1}};
            std::copy_n(values[phase], t, ids.begin());
        }
        d_ids.copy_from_host(ids.data(), ids.size() * 4);
        d_tail.copy_from_host(tail.data(), tail.size() * 4);
        d_valid.copy_from_host(valid.data(), valid.size() * 4);
        const auto offsets = selected_offsets();
        d_selected.copy_from_host(offsets.data(), offsets.size() * 8);
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    std::vector<std::int64_t> selected_offsets() const {
        std::vector<std::int64_t> offsets;
        for (int index : selected)
            offsets.push_back(index < 0 ? -1 : std::int64_t(index) * tail_stride * 4);
        return offsets;
    }

    std::uint32_t hash_for(int h, int col, int row) const {
        const int slot     = selected[row];
        const int previous = col ? ids[row * stride + col - 1] : tail[slot * tail_stride + 1];
        const int older =
            col > 1 ? ids[row * stride + col - 2] : tail[slot * tail_stride + (col == 1)];
        return row_id(hash, h, ids[row * stride + col], previous, older, eos);
    }

    std::vector<ops::Nf4EmbeddingShard> views(int partition) const {
        std::vector<ops::Nf4EmbeddingShard> out;
        for (std::size_t i = 0; i < table.size(); ++i) {
            const bool take = partition == 0 || (partition == 1 && i < table.size() / 2) ||
                              (partition == 2 && i >= table.size() / 2) ||
                              (partition == 3 && i % 2 == 0);
            if (take) out.push_back(table[i]->view());
        }
        return out;
    }

    std::vector<std::uint16_t> reference(std::span<const ops::Nf4EmbeddingShard> local) const {
        std::vector<std::uint16_t> out(std::size_t(embedding) * t * b);
        for (int row = 0; row < b; ++row)
            for (int col = 0; col < valid[row]; ++col)
                for (int h = 0; h < 16; ++h) {
                    const auto index   = hash_for(h, col, row);
                    const Shard* owner = nullptr;
                    for (const auto& shard : local)
                        if (std::uint64_t(index) >= shard.row_begin &&
                            std::uint64_t(index) < std::uint64_t(shard.row_begin) + shard.rows) {
                            for (const auto& candidate : table)
                                if (candidate->first == shard.row_begin) owner = candidate.get();
                            break;
                        }
                    if (owner)
                        for (int c = 0; c < width; ++c)
                            out[(std::size_t(row) * t + col) * embedding + h * width + c] =
                                owner->at(index, c);
                }
        return out;
    }

    int verify(std::span<const ops::Nf4EmbeddingShard> local) const {
        int failures =
            verify_exact("ngram embedding",
                         from_device<std::uint16_t>(output.data(), std::size_t(embedding) * t * b),
                         reference(local));
        failures += output.verify_guards("embedding") + d_ids.verify_guards("IDs") +
                    d_tail.verify_guards("tail") + d_valid.verify_guards("counts") +
                    d_selected.verify_guards("slots");
        failures += verify_exact("IDs preserved", from_device<int>(d_ids.data(), ids.size()), ids);
        failures +=
            verify_exact("tail preserved", from_device<int>(d_tail.data(), tail.size()), tail);
        failures +=
            verify_exact("counts preserved", from_device<int>(d_valid.data(), valid.size()), valid);
        failures += verify_exact("slots preserved",
                                 from_device<std::int64_t>(d_selected.data(), selected.size()),
                                 selected_offsets());
        for (const auto& shard : table) failures += shard->preserved();
        return failures;
    }

    void launch(std::span<const ops::Nf4EmbeddingShard> local, CudaExecutionView execution) {
        ops::ngram_embedding_lookup(input, counts, before, hash, eos, local, result, execution);
    }
};

int run(int tokens, int batch, int partition, bool padded, bool wide = false, int width = 160) {
    Fixture f(tokens, batch, padded, wide, width);
    auto& device     = cuda_environment().context;
    const auto local = f.views(partition);
    DecodeGraphDefinition definition;
    definition.capture(device.stream(), [&] { f.launch(local, device.execution_view()); });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    int failures = 0;
    for (int phase = 0; phase < 2; ++phase) {
        f.reset(phase, wide);
        graph.launch(device.stream());
        device.synchronize();
        failures += f.verify(local);
    }
    return failures;
}

int ragged_lookup(std::vector<int> lengths, bool graph, bool permuted_ids = false,
                  int width = 160) {
    RaggedFixture ragged(std::move(lengths));
    const int n = ragged.tokens(), rows = ragged.segments();
    Fixture f(*std::max_element(ragged.lengths.begin(), ragged.lengths.end()), rows, true, false,
              width);
    const auto local = f.views(3);
    GuardedDeviceBuffer ids(n * sizeof(int));
    GuardedDeviceBuffer output(f.embedding * n * 2ULL);
    const auto input = permuted_ids ? Tensor(ids.span(), DType::I32, {1, n}).permute({1, 0, 2, 3})
                                    : Tensor(ids.span(), DType::I32, {n});
    Tensor result(output.span(), DType::BF16, {f.embedding, n});
    auto& device      = cuda_environment().context;
    const auto launch = [&] {
        ops::ngram_embedding_lookup(input, ragged.view, f.before, f.hash, f.eos, local, result,
                                    device.execution_view());
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    int failures = 0;
    for (int phase = 0; phase < (graph ? 2 : 1); ++phase) {
        if (phase) ple::rotate_replay_partition(ragged);
        f.reset(phase);
        f.valid = ragged.lengths;
        for (int s = 0; s < rows; ++s) {
            // Permute the record order and share the first source with the final segment.
            f.selected[s] = (rows - 1 - s + phase) % f.slots;
            for (int t = 0; t < f.valid[s]; ++t)
                f.ids[s * f.stride + t] = t % 4 == (s + phase) % 2
                                              ? f.eos
                                              : INT32_MAX - ((t * 97 + s * 31 + phase) % 1009);
        }
        f.selected.back()     = f.selected.front();
        const auto offsets    = f.selected_offsets();
        const auto packed_ids = ragged.pack(f.ids, f.stride, 1);
        f.d_selected.copy_from_host(offsets.data(), offsets.size() * sizeof(std::int64_t));
        ids.copy_from_host(packed_ids.data(), packed_ids.size() * sizeof(int));
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        cuda_synchronize();
        if (graph && phase == 0) {
            definition.capture(device.stream(), launch);
            executable.instantiate(definition);
        }
        if (graph)
            executable.launch(device.stream());
        else
            launch();
        device.synchronize();
        const auto expected = ragged.pack(f.reference(local), f.t, f.embedding);
        failures += verify_exact(
            "ragged lookup", from_device<std::uint16_t>(output.data(), expected.size()), expected);
        bool hit = false, miss = false;
        for (std::size_t i = 0; i < expected.size(); i += width) {
            hit |= expected[i] == 0x8000;
            miss |= expected[i] == 0;
        }
        failures += !hit + !miss;
        failures += verify_exact("ragged lookup IDs", from_device<int>(ids.data(), n), packed_ids);
        failures += verify_exact("ragged lookup tails",
                                 from_device<int>(f.d_tail.data(), f.tail.size()), f.tail);
        failures += verify_exact("ragged lookup tail offsets",
                                 from_device<std::int64_t>(f.d_selected.data(), rows), offsets);
    }
    for (const auto& shard : f.table) failures += shard->preserved();
    return failures + output.verify_guards("ragged lookup") + ids.verify_guards("ragged IDs") +
           f.d_tail.verify_guards("token tails") + f.d_selected.verify_guards("tail offsets");
}

int combine() {
    Fixture f(6, 4, true);
    auto& device     = cuda_environment().context;
    const auto first = f.views(1), second = f.views(2);
    f.launch(first, device.execution_view());
    device.synchronize();
    auto a = from_device<std::uint16_t>(f.output.data(), std::size_t(2560) * f.t * f.b);
    f.launch(second, device.execution_view());
    device.synchronize();
    auto b              = from_device<std::uint16_t>(f.output.data(), a.size());
    const auto expected = f.reference(f.views(0));
    int failures = 0, signed_zeros = 0;
    for (std::size_t i = 0; i < a.size(); i += 2) {
        const auto pack = [i](const auto& words) {
            return std::uint32_t(words[i]) | (std::uint32_t(words[i + 1]) << 16);
        };
        failures += pack(a) + pack(b) != pack(expected);
        signed_zeros += expected[i] == 0x8000;
    }
    return failures + (signed_zeros == 0);
}

int invalid() {
    Fixture f(1, 1, false);
    auto local         = f.views(0);
    const auto cuda    = cuda_environment().context.execution_view();
    const auto rejects = [&](auto change) {
        auto copy = local;
        change(copy);
        try {
            f.launch(copy, cuda);
        } catch (const std::invalid_argument&) { return 0; }
        return 1;
    };
    return rejects([](auto& views) { views[1].row_begin = 1; }) +
           rejects([](auto& views) { views[0].pages.bytes = 4096; }) +
           rejects([](auto& views) { views[0].decode.ne[0] = 8; });
}

int invalid_ragged() {
    const RaggedFixture ragged({1, 1});
    Fixture f(1, 2, false);
    f.reset(1);
    const auto input   = f.input.view({2});
    auto result        = f.result.view({2560, 2});
    const auto cuda    = cuda_environment().context.execution_view();
    auto local         = f.views(0);
    const auto rejects = [&](int eos, auto before, const auto& hash) {
        try {
            ops::ngram_embedding_lookup(input, ragged.view, before, hash, eos, local, result, cuda);
        } catch (const std::invalid_argument&) { return 0; }
        cuda_synchronize();
        return 1;
    };
    int failures                  = rejects(-1, f.before, f.hash);
    auto before                   = f.before;
    before.token_ids.field.layers = 2;
    failures += rejects(f.eos, before, f.hash);
    auto hash               = f.hash;
    hash.vocab_sizes.back() = 0;
    failures += rejects(f.eos, f.before, hash);
    local.back().decode.data = result.data;
    return failures + rejects(f.eos, f.before, f.hash);
}

struct MultiFormatShard {
    std::uint32_t first, rows;
    int width;
    QType format;
    QuantLayout layout;
    std::vector<std::byte> bytes;
    std::vector<std::uint16_t> expected_rows; // rows * width BF16 words
    GuardedDeviceBuffer pages;

    MultiFormatShard(std::uint32_t begin, std::uint32_t count, int number, int w, QType fmt,
                     QuantLayout lay)
        : first(begin), rows(count), width(w), format(fmt), layout(lay),
          expected_rows(std::size_t(count) * w), pages(payload_size(count, w, fmt)) {
        bytes.assign(payload_size(count, w, fmt), std::byte{0});
        if (fmt == QType::Q8_G32_FP16) {
            const int row_bytes     = w + (w / 32) * 2;
            const int rows_per_page = 4096 / row_bytes;
            const std::array<std::uint16_t, 8> scales{0x3c00, 0xbc00, 0x3555, 0x0001,
                                                      0x0000, 0x8000, 0x4567, 0x2c00};
            for (std::uint32_t r = 0; r < count; ++r) {
                auto* dst =
                    bytes.data() + (r / rows_per_page) * 4096 + (r % rows_per_page) * row_bytes;
                for (int c = 0; c < w; ++c) {
                    const auto code = static_cast<std::int8_t>(
                        static_cast<int>((r * 73 + c * 29 + number * 17) % 256) - 128);
                    dst[c] = static_cast<std::byte>(code);
                }
                for (int g = 0; g < w / 32; ++g) {
                    const auto s = scales[(r + g + number) % scales.size()];
                    std::memcpy(dst + w + g * 2, &s, 2);
                }
                // Make row element 0 negative zero when scale is 0x8000 or code==0 to test sign.
                decode_q8_g32_row({dst, std::size_t(row_bytes)},
                                  std::span(expected_rows).subspan(std::size_t(r) * w, w));
            }
        } else {
            for (std::uint32_t r = 0; r < count; ++r) {
                for (int c = 0; c < w; ++c) {
                    std::uint16_t word =
                        static_cast<std::uint16_t>(((r * 131 + c * 17 + number * 7) & 0x7eff) |
                                                   (((r + c) & 1) ? 0x8000 : 0));
                    if ((word & 0x7f80) == 0x7f80) word &= 0x7eff;
                    expected_rows[std::size_t(r) * w + c] = word;
                }
            }
            std::memcpy(bytes.data(), expected_rows.data(), bytes.size());
        }
        pages.copy_from_host(bytes.data(), bytes.size());
    }

    static std::size_t payload_size(std::uint32_t count, int w, QType fmt) {
        if (fmt == QType::Q8_G32_FP16) {
            const int row_bytes     = w + (w / 32) * 2;
            const int rows_per_page = 4096 / row_bytes;
            return ((std::size_t(count) + rows_per_page - 1) / rows_per_page) * 4096;
        }
        return std::size_t(count) * w * sizeof(std::uint16_t);
    }

    ops::PleEmbeddingShard view() const {
        return {pages.span(), Tensor{}, first, rows, format, layout};
    }

    std::uint16_t at(std::uint32_t row, int feature) const {
        return expected_rows[std::size_t(row - first) * width + feature];
    }
};

int run_multiformat(int tokens, int batch, int partition, int width, QType fmt, QuantLayout lay,
                    bool ragged_mode) {
    Fixture f(tokens, batch, true, false, width);
    std::vector<std::unique_ptr<MultiFormatShard>> table;
    for (int i = 0; i < 128; ++i)
        table.push_back(std::make_unique<MultiFormatShard>(i * 93, 93, i, width, fmt, lay));
    std::vector<ops::PleEmbeddingShard> local;
    for (std::size_t i = 0; i < table.size(); ++i) {
        const bool take = partition == 0 || (partition == 1 && i < table.size() / 2) ||
                          (partition == 3 && i % 2 == 0);
        if (take) local.push_back(table[i]->view());
    }
    const auto reference = [&]() {
        std::vector<std::uint16_t> out(std::size_t(f.embedding) * f.t * f.b);
        for (int row = 0; row < f.b; ++row)
            for (int col = 0; col < f.valid[row]; ++col)
                for (int h = 0; h < 16; ++h) {
                    const auto index               = f.hash_for(h, col, row);
                    const MultiFormatShard* owner  = nullptr;
                    for (const auto& shard : local)
                        if (std::uint64_t(index) >= shard.row_begin &&
                            std::uint64_t(index) < std::uint64_t(shard.row_begin) + shard.rows) {
                            for (const auto& candidate : table)
                                if (candidate->first == shard.row_begin) owner = candidate.get();
                            break;
                        }
                    if (owner)
                        for (int c = 0; c < width; ++c)
                            out[(std::size_t(row) * f.t + col) * f.embedding + h * width + c] =
                                owner->at(index, c);
                }
        return out;
    };
    auto& device = cuda_environment().context;
    int failures = 0;
    if (!ragged_mode) {
        DecodeGraphDefinition definition;
        definition.capture(device.stream(), [&] {
            ops::ngram_embedding_lookup(f.input, f.counts, f.before, f.hash, f.eos, local,
                                        f.result, device.execution_view());
        });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        for (int phase = 0; phase < 2; ++phase) {
            f.reset(phase);
            graph.launch(device.stream());
            device.synchronize();
            failures += verify_exact(
                "multiformat lookup",
                from_device<std::uint16_t>(f.output.data(), std::size_t(f.embedding) * f.t * f.b),
                reference());
        }
    } else {
        RaggedFixture ragged({1, 5, 37});
        const int n = ragged.tokens(), rows = ragged.segments();
        Fixture rf(37, rows, true, false, width);
        GuardedDeviceBuffer ids(n * sizeof(int));
        GuardedDeviceBuffer output(std::size_t(rf.embedding) * n * 2ULL);
        Tensor input(ids.span(), DType::I32, {n});
        Tensor result(output.span(), DType::BF16, {rf.embedding, n});
        rf.reset(0);
        rf.valid = ragged.lengths;
        for (int s = 0; s < rows; ++s) {
            rf.selected[s] = (rows - 1 - s) % rf.slots;
            for (int t = 0; t < rf.valid[s]; ++t)
                rf.ids[s * rf.stride + t] = t % 4 == 1 ? rf.eos : (t * 97 + s * 31) % 251;
        }
        const auto offsets    = rf.selected_offsets();
        const auto packed_ids = ragged.pack(rf.ids, rf.stride, 1);
        rf.d_selected.copy_from_host(offsets.data(), offsets.size() * sizeof(std::int64_t));
        ids.copy_from_host(packed_ids.data(), packed_ids.size() * sizeof(int));
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        cuda_synchronize();
        ops::ngram_embedding_lookup(input, ragged.view, rf.before, rf.hash, rf.eos, local, result,
                                    device.execution_view());
        device.synchronize();
        std::vector<std::uint16_t> expected_dense(std::size_t(rf.embedding) * rf.t * rf.b);
        for (int row = 0; row < rf.b; ++row)
            for (int col = 0; col < rf.valid[row]; ++col)
                for (int h = 0; h < 16; ++h) {
                    const auto index              = rf.hash_for(h, col, row);
                    const MultiFormatShard* owner = nullptr;
                    for (const auto& shard : local)
                        if (std::uint64_t(index) >= shard.row_begin &&
                            std::uint64_t(index) < std::uint64_t(shard.row_begin) + shard.rows) {
                            for (const auto& candidate : table)
                                if (candidate->first == shard.row_begin) owner = candidate.get();
                            break;
                        }
                    if (owner)
                        for (int c = 0; c < width; ++c)
                            expected_dense[(std::size_t(row) * rf.t + col) * rf.embedding +
                                           h * width + c] = owner->at(index, c);
                }
        const auto expected = ragged.pack(expected_dense, rf.t, rf.embedding);
        failures += verify_exact("multiformat ragged lookup",
                                 from_device<std::uint16_t>(output.data(), expected.size()),
                                 expected);
    }
    for (const auto& shard : table) failures += shard->pages.verify_guards("multiformat pages");
    return failures + f.output.verify_guards("multiformat output");
}

int invalid_multiformat() {
    Fixture f(1, 1, false, false, 128);
    MultiFormatShard q8(0, 93, 0, 128, QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K);
    MultiFormatShard bf16(93, 93, 1, 128, QType::BF16, QuantLayout::Contiguous);
    const auto cuda    = cuda_environment().context.execution_view();
    const auto rejects = [&](std::vector<ops::PleEmbeddingShard> views) {
        try {
            ops::ngram_embedding_lookup(f.input, f.counts, f.before, f.hash, f.eos, views, f.result,
                                        cuda);
        } catch (const std::invalid_argument&) { return 0; }
        cuda_synchronize();
        return 1;
    };
    int failures = rejects({q8.view(), bf16.view()}); // mixed formats
    auto bad_q8  = q8.view();
    bad_q8.decode = f.table[0]->decode_view; // non-empty decode on Q8
    failures += rejects({bad_q8});
    auto trunc_q8        = q8.view();
    trunc_q8.pages.bytes = 4096; // 93 rows needs 4 pages (30/page)
    failures += rejects({trunc_q8});
    auto unaligned_q8 = q8.view();
    unaligned_q8.pages = q8.pages.span().subspan(1);
    failures += rejects({unaligned_q8});
    auto bad_bf16         = bf16.view();
    bad_bf16.pages.bytes -= 2; // truncated BF16
    failures += rejects({bad_bf16});
    return failures;
}
} // namespace

void add_ple_lookup_cases(ninfer::test::OpSuite& suite) {
    suite.add("ngram_embedding_lookup/w128/dense", [] { return run(6, 4, 0, true, false, 128); });
    suite.add("ngram_embedding_lookup/w128/aligned-prefill",
              [] { return run(257, 1, 0, false, false, 128); });
    suite.add("ngram_embedding_lookup/w128/ragged",
              [] { return ragged_lookup({1, 5, 137}, true, false, 128); });
    for (int width : {128, 160}) {
        suite.add("ngram_embedding_lookup/q8/w" + std::to_string(width) + "/dense",
                  [=] {
                      return run_multiformat(6, 4, 0, width, QType::Q8_G32_FP16,
                                             QuantLayout::RowPagedG32_4K, false);
                  },
                  {{"format", "q8"}, {"execution", "graph"}});
        suite.add("ngram_embedding_lookup/q8/w" + std::to_string(width) + "/partial",
                  [=] {
                      return run_multiformat(17, 4, 3, width, QType::Q8_G32_FP16,
                                             QuantLayout::RowPagedG32_4K, false);
                  },
                  {{"format", "q8"}, {"execution", "graph"}});
        suite.add("ngram_embedding_lookup/q8/w" + std::to_string(width) + "/ragged",
                  [=] {
                      return run_multiformat(37, 3, 3, width, QType::Q8_G32_FP16,
                                             QuantLayout::RowPagedG32_4K, true);
                  },
                  {{"format", "q8"}});
        suite.add("ngram_embedding_lookup/bf16/w" + std::to_string(width) + "/dense",
                  [=] {
                      return run_multiformat(6, 4, 0, width, QType::BF16, QuantLayout::Contiguous,
                                             false);
                  },
                  {{"format", "bf16"}, {"execution", "graph"}});
        suite.add("ngram_embedding_lookup/bf16/w" + std::to_string(width) + "/partial",
                  [=] {
                      return run_multiformat(17, 4, 3, width, QType::BF16, QuantLayout::Contiguous,
                                             false);
                  },
                  {{"format", "bf16"}, {"execution", "graph"}});
        suite.add("ngram_embedding_lookup/bf16/w" + std::to_string(width) + "/ragged",
                  [=] {
                      return run_multiformat(37, 3, 3, width, QType::BF16, QuantLayout::Contiguous,
                                             true);
                  },
                  {{"format", "bf16"}});
    }
    suite.add("ngram_embedding_lookup/multiformat/contract", invalid_multiformat);
    for (auto [t, b] :
         {std::pair{1, 1}, {1, 8}, {6, 4}, {7, 1}, {8, 1}, {9, 1}, {17, 8}, {128, 1}, {4096, 1}})
        for (int partition : {0, 1, 3, 4})
            suite.add("ngram_embedding_lookup/t" + std::to_string(t) + "/b" + std::to_string(b) +
                          "/partition" + std::to_string(partition),
                      [=] { return run(t, b, partition, t % 2); },
                      {{"format", "nf4"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/t3/b17", [] { return run(3, 17, 3, true); },
              {{"format", "nf4"}, {"execution", "graph"}, {"suite", "concurrency"}});
    suite.add("ngram_embedding_lookup/wide_hash", [] { return run(3, 1, 0, true, true); },
              {{"format", "nf4"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/ragged/single", [] { return ragged_lookup({9}, false); });
    suite.add("ngram_embedding_lookup/ragged/permuted_ids",
              [] { return ragged_lookup({1, 1}, false, true); });
    suite.add("ngram_embedding_lookup/ragged/small", [] { return ragged_lookup({1, 2, 4}, true); },
              {{"execution", "graph"}});
    suite.add("ngram_embedding_lookup/ragged/varied",
              [] { return ragged_lookup({1, 2, 3, 17, 65}, true); }, {{"execution", "graph"}});
    suite.add("ngram_embedding_lookup/ragged/short_last",
              [] { return ragged_lookup({4095, 1}, false); });
    suite.add("ngram_embedding_lookup/ragged/short_first",
              [] { return ragged_lookup({1, 4095}, false); });
    suite.add("ngram_embedding_lookup/combine_words", combine, {{"format", "nf4"}});
    suite.add("ngram_embedding_lookup/contract", invalid, {{"format", "nf4"}});
    suite.add("ngram_embedding_lookup/ragged/contract", invalid_ragged, {{"format", "nf4"}});
}
